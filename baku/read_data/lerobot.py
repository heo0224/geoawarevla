import io
import json
import random
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from PIL import Image

import cv2
import torch
from torch.utils.data import IterableDataset
from sentence_transformers import SentenceTransformer



def _decode_image(img_dict: dict) -> np.ndarray:
    """Decode image from parquet format (bytes + path dict)."""
    img_bytes = img_dict['bytes']
    img = Image.open(io.BytesIO(img_bytes))
    return np.array(img)


class BCDataset(IterableDataset):
    def __init__(
        self,
        path,
        tasks,
        num_demos_per_task,
        obs_type,
        history,
        history_len,
        prompt,
        temporal_agg,
        num_queries,
        img_size,
        pixel_keys,
        intermediate_goal_step=50,
        store_actions=True,
        action_rot_deg_to_rad=False,
        action_rot_indices=None,
        norm_clip_percentile=None,
    ):
        """
        LeRobot dataset loader for BAKU.

        Args:
            path: Path to LeRobot dataset root
            tasks: List of task descriptions to include (or None for all tasks)
            num_demos_per_task: Maximum number of demos per task
            obs_type: "pixels" or "features"
            history: Whether to use history
            history_len: Length of history window
            prompt: "text", "goal", or "intermediate_goal"
            temporal_agg: Whether to aggregate actions temporally
            num_queries: Number of action queries for temporal_agg
            img_size: Target image size (e.g., 128)
            pixel_keys: List of pixel keys to use (e.g., ["pixels", "pixels_egocentric"])
            intermediate_goal_step: Steps ahead for intermediate goal prompt
            store_actions: Whether to store all actions
            action_rot_deg_to_rad: Whether to convert rotation action dims from degrees to radians
            action_rot_indices: List of action indices that are rotation dims (e.g., [3, 4, 5])
            norm_clip_percentile: If set, use percentile-based clipping for normalization stats
                                  (e.g., 1.0 clips to 1st-99th percentile)
        """
        print(f"Loading LeRobot dataset from {path}")
        self._path = Path(path)
        self._obs_type = obs_type
        self._prompt = prompt
        self._history = history
        self._history_len = history_len if history else 1
        self._img_size = img_size
        self._intermediate_goal_step = intermediate_goal_step
        self._pixel_keys = pixel_keys
        self._action_rot_deg_to_rad = action_rot_deg_to_rad
        self._action_rot_indices = action_rot_indices or []
        self._norm_clip_percentile = norm_clip_percentile

        # Map from BAKU pixel keys to LeRobot column names
        self._pixel_key_mapping = {
            "pixels": "cam1_left",
            "pixels_egocentric": "cam1_right",
        }

        # Temporal aggregation
        self._temporal_agg = temporal_agg
        self._num_queries = num_queries

        # Load metadata
        self._load_metadata()

        # Filter tasks if specified
        if tasks is not None:
            self._filter_tasks(tasks)

        # Load task embeddings
        self._load_task_embeddings()

        # Load episodes
        self._load_episodes(num_demos_per_task)

        # Set max state dimension (proprioceptive state size)
        self._max_state_dim = 8  # 'state' feature has 8 dimensions

        # Store actions if requested
        if store_actions:
            self.actions = []
            for task_eps in self._episodes.values():
                for ep in task_eps:
                    self.actions.append(ep["action"])

        # Compute statistics
        self._compute_statistics()

        # Augmentation (direct numpy->tensor, avoids expensive PIL round-trip)
        self.aug = lambda img: torch.from_numpy(
            img.transpose(2, 0, 1).copy()
        ).float() / 255.0

        # Samples from envs
        self.envs_till_idx = len(self._episodes)
        print(f"Loaded {self.envs_till_idx} tasks with {self._num_samples} total samples")

    def _load_metadata(self):
        """Load dataset metadata files."""
        # Load tasks
        tasks_path = self._path / "meta" / "tasks.jsonl"
        self._task_descriptions = {}
        with open(tasks_path, 'r') as f:
            for line in f:
                task_data = json.loads(line)
                self._task_descriptions[task_data["task_index"]] = task_data["task"]
        print(f"Found {len(self._task_descriptions)} tasks")

        # Load episodes metadata
        episodes_path = self._path / "meta" / "episodes.jsonl"
        self._episode_metadata = {}
        with open(episodes_path, 'r') as f:
            for line in f:
                ep_data = json.loads(line)
                self._episode_metadata[ep_data["episode_index"]] = ep_data
        print(f"Found {len(self._episode_metadata)} episodes")

        # Load info
        info_path = self._path / "meta" / "info.json"
        with open(info_path, 'r') as f:
            self._info = json.load(f)

    def _filter_tasks(self, tasks):
        """Filter to only include specified tasks."""
        # Build mapping from task description to task index
        desc_to_idx = {v: k for k, v in self._task_descriptions.items()}

        # Filter task descriptions
        filtered_tasks = {}
        for task_desc in tasks:
            if task_desc in desc_to_idx:
                task_idx = desc_to_idx[task_desc]
                filtered_tasks[task_idx] = task_desc
            else:
                print(f"Warning: Task '{task_desc}' not found in dataset")

        self._task_descriptions = filtered_tasks
        print(f"Filtered to {len(self._task_descriptions)} tasks")

    def _load_task_embeddings(self):
        """Generate task embeddings using SentenceTransformer."""
        print("Loading SentenceTransformer for task embeddings...")
        self._lang_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        self._task_embeddings = {}
        for task_idx, task_desc in self._task_descriptions.items():
            self._task_embeddings[task_idx] = self._lang_encoder.encode(task_desc)
        print(f"Generated embeddings for {len(self._task_embeddings)} tasks")

    def _load_episodes(self, num_demos_per_task):
        """Load episode data from parquet files."""
        # Group episodes by task
        task_to_episodes = {task_idx: [] for task_idx in self._task_descriptions.keys()}

        for ep_idx, ep_meta in self._episode_metadata.items():
            # Get task index for this episode
            # Load first frame to get task_index
            parquet_path = self._path / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
            if not parquet_path.exists():
                continue

            df = pq.read_table(parquet_path).to_pandas()
            task_idx = df["task_index"].iloc[0]

            if task_idx in task_to_episodes:
                task_to_episodes[task_idx].append((ep_idx, df))

        # Load episodes, limiting per task
        self._episodes = {}
        self._max_episode_len = 0
        self._num_samples = 0

        for task_idx, episodes in task_to_episodes.items():
            self._episodes[task_idx] = []

            for ep_idx, df in episodes[:num_demos_per_task]:
                # Process episode
                episode = self._process_episode(df, task_idx)
                if episode is not None:
                    self._episodes[task_idx].append(episode)
                    ep_len = len(episode["observation"]["pixels"])
                    self._max_episode_len = max(self._max_episode_len, ep_len)
                    self._num_samples += ep_len

            print(f"Task {task_idx}: loaded {len(self._episodes[task_idx])} episodes")

    def _process_episode(self, df, task_idx):
        """Process a single episode dataframe into BAKU format."""
        n_frames = len(df)

        # Process images
        observations = {}
        for baku_key, lerobot_col in self._pixel_key_mapping.items():
            if baku_key not in self._pixel_keys:
                continue

            images = []
            for i in range(n_frames):
                img = _decode_image(df[lerobot_col].iloc[i])
                img = cv2.resize(img, (self._img_size, self._img_size))
                images.append(img)
            observations[baku_key] = np.array(images, dtype=np.uint8)

        # Process proprioceptive state (using 'state' column)
        observations["proprioceptive"] = np.stack(df["state"].values).astype(np.float32)

        # Process actions
        actions = np.stack(df["actions"].values).astype(np.float32)

        # Convert rotation dims from degrees to radians
        if self._action_rot_deg_to_rad and len(self._action_rot_indices) > 0:
            actions[:, self._action_rot_indices] = np.deg2rad(actions[:, self._action_rot_indices])

        # Get task embedding
        task_emb = self._task_embeddings[task_idx]

        # Pad for history (repeat last frame/action)
        for key in observations.keys():
            if key.startswith("pixel"):
                observations[key] = np.concatenate([
                    observations[key],
                    np.repeat(observations[key][-1:], self._history_len, axis=0)
                ], axis=0)
            else:
                observations[key] = np.concatenate([
                    observations[key],
                    np.repeat(observations[key][-1:], self._history_len, axis=0)
                ], axis=0)

        actions = np.concatenate([
            actions,
            np.repeat(actions[-1:], self._history_len, axis=0)
        ], axis=0)

        return {
            "observation": observations,
            "action": actions,
            "task_emb": task_emb,
        }

    def _compute_statistics(self):
        """Compute normalization statistics.

        If norm_clip_percentile is set, uses percentile-based clipping
        (e.g., 1.0 → 1st-99th percentile) instead of absolute min/max.
        Actions are also clipped to the computed range.
        """
        all_actions = []
        all_proprio = []

        for task_eps in self._episodes.values():
            for ep in task_eps:
                all_actions.append(ep["action"])
                all_proprio.append(ep["observation"]["proprioceptive"])

        if len(all_actions) > 0:
            all_actions = np.concatenate(all_actions, axis=0)
            all_proprio = np.concatenate(all_proprio, axis=0)

            p = self._norm_clip_percentile
            if p is not None and p > 0:
                action_min = np.percentile(all_actions, p, axis=0).astype(np.float32)
                action_max = np.percentile(all_actions, 100 - p, axis=0).astype(np.float32)
                proprio_min = np.percentile(all_proprio, p, axis=0).astype(np.float32)
                proprio_max = np.percentile(all_proprio, 100 - p, axis=0).astype(np.float32)
                print(f"Using {p}-{100-p} percentile clipping for normalization")
            else:
                action_min = np.min(all_actions, axis=0)
                action_max = np.max(all_actions, axis=0)
                proprio_min = np.min(all_proprio, axis=0)
                proprio_max = np.max(all_proprio, axis=0)

            self.stats = {
                "actions": {
                    "min": action_min,
                    "max": action_max,
                },
                "proprioceptive": {
                    "min": proprio_min,
                    "max": proprio_max,
                },
            }

            # Clip episode actions/proprio to the computed range
            if p is not None and p > 0:
                for task_eps in self._episodes.values():
                    for ep in task_eps:
                        ep["action"] = np.clip(ep["action"], action_min, action_max)
                        ep["observation"]["proprioceptive"] = np.clip(
                            ep["observation"]["proprioceptive"], proprio_min, proprio_max
                        )

            print(f"Action stats min: {self.stats['actions']['min']}")
            print(f"Action stats max: {self.stats['actions']['max']}")
            print(f"Action stats range: {self.stats['actions']['max'] - self.stats['actions']['min']}")
        else:
            self.stats = {
                "actions": {"min": 0, "max": 1},
                "proprioceptive": {"min": 0, "max": 1},
            }

        self.preprocess = {
            "actions": lambda x: np.clip(
                (x - self.stats["actions"]["min"])
                / (self.stats["actions"]["max"] - self.stats["actions"]["min"] + 1e-5),
                0.0, 1.0,
            ),
            "proprioceptive": lambda x: np.clip(
                (x - self.stats["proprioceptive"]["min"])
                / (self.stats["proprioceptive"]["max"] - self.stats["proprioceptive"]["min"] + 1e-5),
                0.0, 1.0,
            ),
        }

    def _sample_episode(self, env_idx=None):
        """Sample a random episode."""
        if env_idx is None:
            idx = random.choice(list(self._episodes.keys()))
        else:
            idx = env_idx

        episode = random.choice(self._episodes[idx])
        return (episode, idx) if env_idx is None else episode

    def _sample(self):
        """Sample a training batch."""
        episode, env_idx = self._sample_episode()
        observations = episode["observation"]
        actions = episode["action"]
        task_emb = episode["task_emb"]

        if self._obs_type == "pixels":
            # Sample starting index
            first_pixel_key = self._pixel_keys[0]
            max_idx = len(observations[first_pixel_key]) - self._history_len
            sample_idx = np.random.randint(0, max_idx)

            # Sample pixels for each key
            sampled_pixels = {}
            for key in self._pixel_keys:
                pixel_seq = observations[key][sample_idx:sample_idx + self._history_len]
                sampled_pixels[key] = torch.stack([
                    self.aug(pixel_seq[i]) for i in range(len(pixel_seq))
                ])

            # Sample proprioceptive state
            sampled_proprio = observations["proprioceptive"][
                sample_idx:sample_idx + self._history_len
            ]

            # Sample actions with temporal aggregation
            if self._temporal_agg:
                sampled_action = np.zeros(
                    (self._history_len, self._num_queries, actions.shape[-1])
                )
                num_actions = self._history_len + self._num_queries - 1
                act = np.zeros((num_actions, actions.shape[-1]))
                act[:min(len(actions), sample_idx + num_actions) - sample_idx] = \
                    actions[sample_idx:sample_idx + num_actions]
                if len(actions) < sample_idx + num_actions:
                    act[len(actions) - sample_idx:] = actions[-1]
                sampled_action = np.lib.stride_tricks.sliding_window_view(
                    act, (self._num_queries, actions.shape[-1])
                )
                sampled_action = sampled_action[:, 0]
            else:
                sampled_action = actions[sample_idx:sample_idx + self._history_len]

            # Build return dict
            return_dict = {}
            for key in self._pixel_keys:
                return_dict[key] = sampled_pixels[key]
            return_dict["proprioceptive"] = self.preprocess["proprioceptive"](sampled_proprio)
            return_dict["actions"] = self.preprocess["actions"](sampled_action)
            return_dict["task_emb"] = task_emb

            # Handle prompts
            if self._prompt == "text":
                return return_dict
            elif self._prompt == "goal":
                prompt_episode = self._sample_episode(env_idx)
                prompt_obs = prompt_episode["observation"]
                for key in self._pixel_keys:
                    return_dict[f"prompt_{key}"] = self.aug(prompt_obs[key][-1])[None]
                prompt_proprio = prompt_obs["proprioceptive"][-1:]
                return_dict["prompt_proprioceptive"] = self.preprocess["proprioceptive"](prompt_proprio)
                prompt_action = prompt_episode["action"][-1:]
                return_dict["prompt_actions"] = self.preprocess["actions"](prompt_action)
                return return_dict
            elif self._prompt == "intermediate_goal":
                prompt_obs = observations
                goal_step = self._intermediate_goal_step + np.random.randint(-30, 30)
                goal_idx = min(sample_idx + goal_step, len(prompt_obs[first_pixel_key]) - 1)
                for key in self._pixel_keys:
                    return_dict[f"prompt_{key}"] = self.aug(prompt_obs[key][goal_idx])[None]
                prompt_proprio = prompt_obs["proprioceptive"][goal_idx:goal_idx+1]
                return_dict["prompt_proprioceptive"] = self.preprocess["proprioceptive"](prompt_proprio)
                prompt_action = actions[goal_idx:goal_idx+1]
                return_dict["prompt_actions"] = self.preprocess["actions"](prompt_action)
                return return_dict

        elif self._obs_type == "features":
            raise NotImplementedError("Features mode not implemented for LeRobot dataset")

    def sample_test(self, env_idx, step=None):
        """Sample for evaluation."""
        episode = self._sample_episode(env_idx)
        observations = episode["observation"]
        task_emb = episode["task_emb"]

        return_dict = {"task_emb": task_emb}

        if self._obs_type == "pixels":
            first_pixel_key = self._pixel_keys[0]

            if self._prompt is None or self._prompt == "text":
                for key in self._pixel_keys:
                    return_dict[f"prompt_{key}"] = None
                return_dict["prompt_proprioceptive"] = None
                return_dict["prompt_actions"] = None
            elif self._prompt == "goal":
                for key in self._pixel_keys:
                    prompt_pixel = np.transpose(observations[key][-1:], (0, 3, 1, 2))
                    return_dict[f"prompt_{key}"] = prompt_pixel
                prompt_proprio = observations["proprioceptive"][-1:]
                return_dict["prompt_proprioceptive"] = self.preprocess["proprioceptive"](prompt_proprio)
                return_dict["prompt_actions"] = None
            elif self._prompt == "intermediate_goal":
                goal_idx = min(step + self._intermediate_goal_step, len(observations[first_pixel_key]) - 1)
                for key in self._pixel_keys:
                    prompt_pixel = np.transpose(observations[key][goal_idx:goal_idx+1], (0, 3, 1, 2))
                    return_dict[f"prompt_{key}"] = prompt_pixel
                prompt_proprio = observations["proprioceptive"][goal_idx:goal_idx+1]
                return_dict["prompt_proprioceptive"] = self.preprocess["proprioceptive"](prompt_proprio)
                return_dict["prompt_actions"] = None

            return return_dict

        elif self._obs_type == "features":
            raise NotImplementedError("Features mode not implemented for LeRobot dataset")

    def __iter__(self):
        while True:
            yield self._sample()

    def __len__(self):
        return self._num_samples
