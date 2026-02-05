#!/usr/bin/env python3

import warnings
import os

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["PYOPENGL_PLATFORM"] = "osmesa"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path

import hydra
import torch
import cv2
import numpy as np

import utils
from logger import Logger
from replay_buffer import make_expert_replay_loader
from video import VideoRecorder

warnings.filterwarnings("ignore", category=DeprecationWarning)
torch.backends.cudnn.benchmark = True


def make_agent(obs_spec, action_spec, cfg):
    obs_shape = {}
    for key in cfg.suite.pixel_keys:
        obs_shape[key] = obs_spec[key].shape
    if cfg.use_proprio:
        obs_shape[cfg.suite.proprio_key] = obs_spec[cfg.suite.proprio_key].shape
    obs_shape[cfg.suite.feature_key] = obs_spec[cfg.suite.feature_key].shape
    cfg.agent.obs_shape = obs_shape
    cfg.agent.action_shape = action_spec.shape
    return hydra.utils.instantiate(cfg.agent)


class WorkspaceIL:
    def __init__(self, cfg):
        self.work_dir = Path.cwd()
        print(f"workspace: {self.work_dir}")

        self.cfg = cfg
        utils.set_seed_everywhere(cfg.seed)
        self.device = torch.device(cfg.device)

        # load data
        dataset_iterable = hydra.utils.call(self.cfg.expert_dataset)
        self.expert_replay_loader = make_expert_replay_loader(
            dataset_iterable, self.cfg.batch_size
        )
        self.expert_replay_iter = iter(self.expert_replay_loader)
        self.stats = self.expert_replay_loader.dataset.stats

        # create logger
        self.logger = Logger(self.work_dir, use_tb=self.cfg.use_tb)
        # create envs
        self.cfg.suite.task_make_fn.max_episode_len = (
            self.expert_replay_loader.dataset._max_episode_len
        )
        self.cfg.suite.task_make_fn.max_state_dim = (
            self.expert_replay_loader.dataset._max_state_dim
        )
        if self.cfg.suite.name == "dmc":
            self.cfg.suite.task_make_fn.max_action_dim = (
                self.expert_replay_loader.dataset._max_action_dim
            )

        self.env, self.task_descriptions = hydra.utils.call(self.cfg.suite.task_make_fn)

        # create agent
        if self.env is not None:
            # Use environment specs
            obs_spec = self.env[0].observation_spec()
            action_spec = self.env[0].action_spec()
        else:
            # Training-only mode: derive specs from dataset
            obs_spec = self._get_obs_spec_from_dataset()
            action_spec = self._get_action_spec_from_dataset()
        self.agent = make_agent(obs_spec, action_spec, cfg)

        self.envs_till_idx = self.expert_replay_loader.dataset.envs_till_idx

        # Discretizer for BeT
        if repr(self.agent) != "mtact":
            if repr(self.agent) == "rt1" or self.cfg.agent.policy_head in [
                "bet",
                "vqbet",
            ]:
                self.agent.discretize(
                    self.expert_replay_loader.dataset.actions,
                    self.expert_replay_loader.dataset.preprocess,
                )

        self.timer = utils.Timer()
        self._global_step = 0
        self._global_episode = 0

        self.video_recorder = VideoRecorder(
            self.work_dir if self.cfg.save_video else None
        )

    def _get_obs_spec_from_dataset(self):
        """Derive observation spec from dataset for training-only mode."""
        from collections import namedtuple
        Spec = namedtuple('Spec', ['shape', 'dtype'])

        dataset = self.expert_replay_loader.dataset
        sample = next(iter(dataset))

        obs_spec = {}
        for key in self.cfg.suite.pixel_keys:
            if key in sample:
                # Sample shape is (history_len, C, H, W) after augmentation
                shape = tuple(sample[key].shape[1:])  # Remove history dimension, convert to tuple
                obs_spec[key] = Spec(shape=shape, dtype=np.float32)

        if self.cfg.use_proprio and self.cfg.suite.proprio_key in sample:
            shape = tuple(sample[self.cfg.suite.proprio_key].shape[-1:])
            obs_spec[self.cfg.suite.proprio_key] = Spec(shape=shape, dtype=np.float32)

        # Feature key (use max_state_dim if available, else derive from proprio)
        if hasattr(dataset, '_max_state_dim'):
            obs_spec[self.cfg.suite.feature_key] = Spec(
                shape=(dataset._max_state_dim,), dtype=np.float32
            )
        else:
            obs_spec[self.cfg.suite.feature_key] = Spec(
                shape=obs_spec.get(self.cfg.suite.proprio_key, Spec((8,), np.float32)).shape,
                dtype=np.float32
            )

        return obs_spec

    def _get_action_spec_from_dataset(self):
        """Derive action spec from dataset for training-only mode."""
        from collections import namedtuple
        Spec = namedtuple('Spec', ['shape', 'dtype'])

        dataset = self.expert_replay_loader.dataset
        sample = next(iter(dataset))

        # Actions shape: (history_len, num_queries, action_dim) or (history_len, action_dim)
        action_shape = sample['actions'].shape
        if len(action_shape) == 3:
            # Temporal aggregation: (history_len, num_queries, action_dim)
            action_dim = action_shape[-1]
        else:
            # No temporal aggregation: (history_len, action_dim)
            action_dim = action_shape[-1]

        return Spec(shape=(action_dim,), dtype=np.float32)

    @property
    def global_step(self):
        return self._global_step

    @property
    def global_episode(self):
        return self._global_episode

    @property
    def global_frame(self):
        return self.global_step * self.cfg.suite.action_repeat

    def eval(self):
        self.agent.train(False)
        episode_rewards = []
        successes = []

        num_envs = self.envs_till_idx

        for env_idx in range(num_envs):
            print(f"evaluating env {env_idx}")
            episode, total_reward = 0, 0
            eval_until_episode = utils.Until(self.cfg.suite.num_eval_episodes)
            success = []

            while eval_until_episode(episode):
                time_step = self.env[env_idx].reset()
                self.agent.buffer_reset()
                step = 0

                # prompt
                if self.cfg.prompt != None and self.cfg.prompt != "intermediate_goal":
                    prompt = self.expert_replay_loader.dataset.sample_test(env_idx)
                else:
                    prompt = None

                if episode == 0:
                    self.video_recorder.init(self.env[env_idx], enabled=True)

                # plot obs with cv2
                while not time_step.last():
                    if self.cfg.prompt == "intermediate_goal":
                        prompt = self.expert_replay_loader.dataset.sample_test(
                            env_idx, step
                        )
                    with torch.no_grad(), utils.eval_mode(self.agent):
                        action = self.agent.act(
                            time_step.observation,
                            prompt,
                            self.stats,
                            step,
                            self.global_step,
                            eval_mode=True,
                        )
                    time_step = self.env[env_idx].step(action)
                    self.video_recorder.record(self.env[env_idx])
                    total_reward += time_step.reward
                    step += 1

                episode += 1
                success.append(time_step.observation["goal_achieved"])
            self.video_recorder.save(f"{self.global_step}_env{env_idx}.mp4")
            episode_rewards.append(total_reward / episode)
            successes.append(np.mean(success))

        for _ in range(len(self.env) - num_envs):
            episode_rewards.append(0)
            successes.append(0)

        with self.logger.log_and_dump_ctx(self.global_step, ty="eval") as log:
            for env_idx, reward in enumerate(episode_rewards):
                log(f"episode_reward_env{env_idx}", reward)
                log(f"success_env{env_idx}", successes[env_idx])
            log("episode_reward", np.mean(episode_rewards[:num_envs]))
            log("success", np.mean(successes))
            log("episode_length", step * self.cfg.suite.action_repeat / episode)
            log("episode", self.global_episode)
            log("step", self.global_step)

        self.agent.train(True)

    def train(self):
        # predicates
        train_until_step = utils.Until(self.cfg.suite.num_train_steps, 1)
        log_every_step = utils.Every(self.cfg.suite.log_every_steps, 1)
        eval_every_step = utils.Every(self.cfg.suite.eval_every_steps, 1)
        save_every_step = utils.Every(self.cfg.suite.save_every_steps, 1)

        metrics = None
        while train_until_step(self.global_step):
            # try to evaluate
            if (
                self.cfg.eval
                and eval_every_step(self.global_step)
                and self.global_step > 0
            ):
                self.logger.log(
                    "eval_total_time", self.timer.total_time(), self.global_frame
                )
                self.eval()

            # update
            metrics = self.agent.update(self.expert_replay_iter, self.global_step)
            self.logger.log_metrics(metrics, self.global_frame, ty="train")

            # log
            if log_every_step(self.global_step):
                elapsed_time, total_time = self.timer.reset()
                with self.logger.log_and_dump_ctx(self.global_frame, ty="train") as log:
                    log("total_time", total_time)
                    log("actor_loss", metrics["actor_loss"])
                    log("step", self.global_step)

            # save snapshot
            if save_every_step(self.global_step):
                self.save_snapshot()

            self._global_step += 1

    def save_snapshot(self):
        snapshot_dir = self.work_dir / "snapshot"
        snapshot_dir.mkdir(exist_ok=True)
        snapshot = snapshot_dir / f"{self.global_step}.pt"
        self.agent.clear_buffers()
        keys_to_save = ["timer", "_global_step", "_global_episode", "stats"]
        payload = {k: self.__dict__[k] for k in keys_to_save}
        payload.update(self.agent.save_snapshot())
        with snapshot.open("wb") as f:
            torch.save(payload, f)

        self.agent.buffer_reset()

    def load_snapshot(self, snapshots):
        # bc
        with snapshots["bc"].open("rb") as f:
            payload = torch.load(f, weights_only=False)
        agent_payload = {}
        for k, v in payload.items():
            if k not in self.__dict__:
                agent_payload[k] = v
        if "vqvae" in snapshots:
            with snapshots["vqvae"].open("rb") as f:
                payload = torch.load(f, weights_only=False)
            agent_payload["vqvae"] = payload
        self.agent.load_snapshot(agent_payload, eval=False)

    def resume_from_checkpoint(self, checkpoint_path):
        """Resume training from a saved checkpoint."""
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Resuming from checkpoint: {checkpoint_path}")
        with checkpoint_path.open("rb") as f:
            payload = torch.load(f, weights_only=False)

        # Restore workspace state
        self.timer = payload["timer"]
        self._global_step = payload["_global_step"]
        self._global_episode = payload["_global_episode"]

        # Restore agent state
        agent_payload = {}
        for k, v in payload.items():
            if k not in ["timer", "_global_step", "_global_episode", "stats"]:
                agent_payload[k] = v
        self.agent.load_snapshot(agent_payload, eval=False)

        print(f"Resumed from step {self._global_step}")


@hydra.main(config_path="cfgs", config_name="config")
def main(cfg):
    from train import WorkspaceIL as W

    root_dir = Path.cwd()
    workspace = W(cfg)

    # Load weights
    if cfg.load_bc:
        snapshots = {}
        bc_snapshot = Path(cfg.bc_weight)
        if not bc_snapshot.exists():
            raise FileNotFoundError(f"bc weight not found: {bc_snapshot}")
        print(f"loading bc weight: {bc_snapshot}")
        snapshots["bc"] = bc_snapshot
        workspace.load_snapshot(snapshots)

    # Resume from checkpoint
    if cfg.resume:
        if cfg.resume_checkpoint is None:
            raise ValueError("resume_checkpoint must be specified when resume=true")
        workspace.resume_from_checkpoint(cfg.resume_checkpoint)

    workspace.train()


if __name__ == "__main__":
    main()
