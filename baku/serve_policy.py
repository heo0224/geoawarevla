#!/usr/bin/env python3
"""
WebSocket Policy Server for BAKU model.
Compatible with OpenPI's LIBERO client. Supports both LIBERO and LeRobot configs.

Usage:
    python serve_policy.py --checkpoint /path/to/checkpoint.pt --config /path/to/config.yaml --port 8000

Examples:
    # LIBERO
    python serve_policy.py \
        --checkpoint exp_local/libero_vggt_train/snapshot/100000.pt \
        --config cfgs/suite/libero_swap.yaml \
        --port 8000

    # LeRobot
    python serve_policy.py \
        --checkpoint exp_local/lerobot_train/snapshot/100000.pt \
        --config cfgs/suite/lerobot.yaml \
        --port 8000
"""

import argparse
import asyncio
import logging
import os
import sys
sys.path.append("/home/hyeongjun/project/openpi/src/openpi")
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Set environment variables before other imports
os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import cv2
from omegaconf import OmegaConf
from sentence_transformers import SentenceTransformer

# Add baku path for imports
baku_path = Path(__file__).parent.absolute()
if str(baku_path) not in sys.path:
    sys.path.insert(0, str(baku_path))

# Add vggt path
vggt_path = baku_path / 'vggt'
if str(vggt_path) not in sys.path:
    sys.path.insert(0, str(vggt_path))

from agent.baku import BCAgent

# Try to import openpi_client for msgpack serialization
try:
    from openpi_client import msgpack_numpy
    from openpi_client.base_policy import BasePolicy
    HAS_OPENPI = True
except ImportError:
    HAS_OPENPI = False
    # Fallback msgpack implementation
    import msgpack

    class BasePolicy:
        def infer(self, obs: Dict) -> Dict:
            raise NotImplementedError

        def reset(self) -> None:
            pass

import websockets.asyncio.server as ws_server
import websockets.frames

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SUITE_DEFAULTS = {
    "libero": {"img_size": 128, "proprio_dim": 9, "action_dim": 7},
    "lerobot": {"img_size": 252, "proprio_dim": 8, "action_dim": 7},
}


class BAKUPolicy(BasePolicy):
    """
    Wrapper around BCAgent that implements the BasePolicy interface
    expected by OpenPI's WebsocketPolicyServer.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config_path: Optional[str] = None,
        vqvae_path: Optional[str] = None,
        stats_path: Optional[str] = None,
        device: str = "cuda",
        img_size: Optional[int] = None,
        proprio_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        num_queries: int = 10,
        max_episode_len: int = 600,
        debug_dir: Optional[str] = None,
        action_rot_rad_to_deg: bool = False,
        action_rot_indices: Optional[list] = None,
    ):
        """
        Initialize BAKU policy.

        Args:
            checkpoint_path: Path to main checkpoint (.pt file)
            config_path: Path to config file (.yaml) for loading model settings
            vqvae_path: Path to VQ-VAE checkpoint (auto-detected if None)
            stats_path: Path to normalization stats JSON file (fallback if not in checkpoint)
            device: Device to run model on (cuda/cpu)
            img_size: Image size for model input (None = auto-detect from config/suite)
            proprio_dim: Proprioceptive state dimension (None = auto-detect from suite)
            action_dim: Action dimension (None = auto-detect from suite)
            num_queries: Number of action queries (default 10)
            max_episode_len: Maximum episode length (default 600)
            debug_dir: Directory to save debug visualizations (None = disabled)
        """
        self.device = torch.device(device)

        # Load config: try hydra config from checkpoint dir first, then explicit config_path
        checkpoint_dir = Path(checkpoint_path).parent.parent  # snapshot/ -> experiment_dir/
        self.cfg = self._load_hydra_config(checkpoint_dir)
        if self.cfg is None and config_path is not None:
            self.cfg = self._load_config(config_path)

        # Determine suite and resolve defaults
        self.suite_name = self._detect_suite()
        suite_defaults = SUITE_DEFAULTS.get(self.suite_name, SUITE_DEFAULTS["libero"])

        # Auto-detect settings from hydra config, with CLI overrides
        self.num_queries = num_queries if num_queries != 10 else self._get_root_config_value("num_queries", 10)
        self.max_episode_len = max_episode_len

        # Resolve img_size: CLI arg → hydra dataloader.bc_dataset.img_size → config height → suite default
        if img_size is not None:
            self.img_size = img_size
        else:
            hydra_img_size = self._get_root_config_value("dataloader.bc_dataset.img_size")
            cfg_height = self._get_config_value("task_make_fn.height")
            self.img_size = hydra_img_size or cfg_height or suite_defaults["img_size"]

        # Resolve proprio_dim and action_dim
        self.proprio_dim = proprio_dim if proprio_dim is not None else suite_defaults["proprio_dim"]
        self.action_dim = action_dim if action_dim is not None else suite_defaults["action_dim"]

        # Auto-detect action rotation settings from hydra config, with CLI overrides
        hydra_rot_deg_to_rad = self._get_root_config_value("dataloader.bc_dataset.action_rot_deg_to_rad", False)
        hydra_rot_indices = self._get_root_config_value("dataloader.bc_dataset.action_rot_indices")
        if not action_rot_rad_to_deg and hydra_rot_deg_to_rad:
            action_rot_rad_to_deg = True
            logger.info("Auto-detected action_rot_deg_to_rad=true from training config")
        if action_rot_indices is None and hydra_rot_indices is not None:
            action_rot_indices = list(hydra_rot_indices) if not isinstance(hydra_rot_indices, list) else hydra_rot_indices

        logger.info(f"Initializing BAKU policy on device: {device}")
        logger.info(f"Suite: {self.suite_name}, Image size: {self.img_size}, "
                     f"Proprio dim: {self.proprio_dim}, Action dim: {self.action_dim}, "
                     f"Num queries: {self.num_queries}")

        # Initialize sentence transformer for language embedding
        logger.info("Loading sentence transformer...")
        self.lang_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # Build and load the BAKU agent
        logger.info("Building BAKU agent...")
        self.agent = self._build_agent()

        # Load checkpoint (also loads stats if available)
        self._stats = None
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        self._load_checkpoint(checkpoint_path, vqvae_path)

        # Load stats from file if not found in checkpoint
        if self._stats is None and stats_path is not None:
            self._load_stats_from_file(stats_path)

        # Error if no stats available
        if self._stats is None:
            raise RuntimeError(
                "Normalization stats not found in checkpoint and no --stats file provided. "
                "Stats are required for correct action denormalization. "
                "Provide a stats JSON file via --stats or use a checkpoint that includes stats."
            )

        # Set to eval mode
        self.agent.train(False)

        # Action rotation conversion (rad→deg if model was trained with deg→rad)
        self._action_rot_rad_to_deg = action_rot_rad_to_deg
        self._action_rot_indices = action_rot_indices or []
        if self._action_rot_rad_to_deg:
            logger.info(f"Action rotation rad→deg enabled for indices: {self._action_rot_indices}")

        # Episode state tracking
        self._current_step = 0
        self._current_prompt = None
        self._prompt_embedding = None

        # Debug logging
        self._debug_dir = Path(debug_dir) if debug_dir else None
        self._episode_count = 0
        self._episode_debug_dir = None
        if self._debug_dir:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            self._init_episode_debug_dir()
            logger.info(f"Debug logging enabled: {self._debug_dir}")

        logger.info("BAKU policy initialized successfully!")

    def _init_episode_debug_dir(self):
        """Create a new episode directory for debug output."""
        self._episode_debug_dir = self._debug_dir / f"episode_{self._episode_count:04d}"
        self._episode_debug_dir.mkdir(parents=True, exist_ok=True)
        (self._episode_debug_dir / "images").mkdir(exist_ok=True)
        self._debug_actions = []

    def _save_debug_step(self, obs: Dict[str, Any], action: np.ndarray):
        """Save images and action for the current step."""
        if self._episode_debug_dir is None:
            return
        step = self._current_step - 1  # called after step increment

        # Save raw incoming images (before preprocessing)
        for img_key, filename in [("observation/image", "cam"), ("observation/wrist_image", "wrist")]:
            if img_key in obs:
                img = obs[img_key]
                if isinstance(img, list):
                    img = np.array(img, dtype=np.uint8)
                if isinstance(img, np.ndarray) and img.ndim == 3:
                    # Save as BGR for cv2 (input is RGB)
                    cv2.imwrite(
                        str(self._episode_debug_dir / "images" / f"{filename}_{step:04d}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    )

        # Accumulate actions
        self._debug_actions.append(action.flatten().tolist())

    def _save_debug_actions(self):
        """Save accumulated actions to a JSON file at episode end."""
        if self._episode_debug_dir is None or not self._debug_actions:
            return
        import json
        actions_path = self._episode_debug_dir / "actions.json"
        with open(actions_path, "w") as f:
            json.dump(self._debug_actions, f, indent=2)
        logger.info(f"Saved {len(self._debug_actions)} actions to {actions_path}")

    def _load_hydra_config(self, experiment_dir: Path) -> Optional[Dict]:
        """
        Load training config from .hydra/config.yaml in the experiment directory.
        This contains all resolved training settings (suite, dataloader, agent, etc.).
        """
        hydra_config_path = experiment_dir / ".hydra" / "config.yaml"
        if not hydra_config_path.exists():
            logger.info(f"No hydra config found at {hydra_config_path}")
            return None

        logger.info(f"Loading hydra training config from: {hydra_config_path}")
        cfg = OmegaConf.load(hydra_config_path)
        # Resolve interpolations where possible, skip unresolvable ones
        try:
            OmegaConf.resolve(cfg)
        except Exception:
            pass
        return cfg

    def _get_root_config_value(self, dotted_key: str, default=None):
        """Get a value from the root config using dotted key path (e.g. 'dataloader.bc_dataset.img_size')."""
        if self.cfg is None:
            return default
        parts = dotted_key.split(".")
        current = self.cfg
        for part in parts:
            if isinstance(current, (dict,)) or OmegaConf.is_config(current):
                try:
                    current = current.get(part)
                except Exception:
                    return default
                if current is None:
                    return default
            else:
                return default
        if isinstance(current, str) and current == "???":
            return default
        return current

    def _load_config(self, config_path: str) -> Dict:
        """
        Load configuration from YAML file.
        Supports both suite configs (e.g., libero_swap.yaml, lerobot.yaml) and full configs.
        """
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        logger.info(f"Loading config from: {config_path}")
        cfg = OmegaConf.load(config_path)

        # If this is a suite config (has 'pixel_keys' directly), wrap it
        if "pixel_keys" in cfg:
            return {"suite": cfg}
        else:
            return cfg

    def _detect_suite(self) -> str:
        """Detect suite type from config."""
        if self.cfg is None:
            return "libero"
        suite_cfg = self.cfg.get("suite", self.cfg)
        if isinstance(suite_cfg, dict) or OmegaConf.is_config(suite_cfg):
            suite_name = suite_cfg.get("suite", "libero")
        else:
            suite_name = str(suite_cfg)
        logger.info(f"Detected suite: {suite_name}")
        return suite_name

    def _get_config_value(self, dotted_key: str):
        """Get a value from the suite config using dotted key path (e.g. 'task_make_fn.height')."""
        if self.cfg is None:
            return None
        suite_cfg = self.cfg.get("suite", self.cfg)
        if not (isinstance(suite_cfg, dict) or OmegaConf.is_config(suite_cfg)):
            return None
        parts = dotted_key.split(".")
        current = suite_cfg
        for part in parts:
            if isinstance(current, (dict,)) or OmegaConf.is_config(current):
                current = current.get(part)
                if current is None:
                    return None
            else:
                return None
        # Return None for unresolved OmegaConf values (???)
        if isinstance(current, str) and current == "???":
            return None
        return current

    def _load_stats_from_file(self, stats_path: str):
        """Load normalization stats from a JSON file."""
        import json
        stats_path = Path(stats_path)
        if not stats_path.exists():
            raise FileNotFoundError(f"Stats file not found: {stats_path}")
        logger.info(f"Loading normalization stats from: {stats_path}")
        with open(stats_path, "r") as f:
            stats = json.load(f)
        # Convert lists to numpy arrays
        for key in ["actions", "proprioceptive"]:
            if key in stats:
                for stat_key in ["min", "max"]:
                    if stat_key in stats[key] and isinstance(stats[key][stat_key], list):
                        stats[key][stat_key] = np.array(stats[key][stat_key], dtype=np.float32)
        self._stats = stats
        logger.info("Normalization stats loaded from file.")

    def _build_agent(self) -> BCAgent:
        """
        Construct BCAgent with config from file or defaults.
        """
        # Get values from config or use defaults
        suite_cfg = self.cfg.get("suite", {}) if self.cfg else {}

        # Extract config values with defaults
        pixel_keys = list(suite_cfg.get("pixel_keys", ["pixels", "pixels_egocentric"]))
        proprio_key = suite_cfg.get("proprio_key", "proprioceptive")
        feature_key = suite_cfg.get("feature_key", "features")
        hidden_dim = suite_cfg.get("hidden_dim", 256)
        history = suite_cfg.get("history", False)
        history_len = suite_cfg.get("history_len", 1)
        eval_history_len = suite_cfg.get("eval_history_len", 5)

        # These might be in root config or have defaults
        root_cfg = self.cfg if self.cfg else {}
        encoder_type = root_cfg.get("encoder_type", "vggt")
        policy_type = root_cfg.get("policy_type", "gpt")
        policy_head = root_cfg.get("policy_head", "vqbet")
        temporal_agg = root_cfg.get("temporal_agg", True)
        use_language = root_cfg.get("use_language", True)
        prompt = root_cfg.get("prompt", "text")
        vggt_intermediate_layers = list(root_cfg.get("vggt_intermediate_layers", [4, 11, 17, 23]))

        logger.info(f"Config - pixel_keys: {pixel_keys}")
        logger.info(f"Config - proprio_key: {proprio_key}, feature_key: {feature_key}")
        logger.info(f"Config - encoder_type: {encoder_type}, policy_type: {policy_type}, policy_head: {policy_head}")

        # Observation shape spec
        obs_shape = {}
        for key in pixel_keys:
            obs_shape[key] = (3, self.img_size, self.img_size)
        obs_shape[proprio_key] = (self.proprio_dim,)
        obs_shape[feature_key] = (100,)  # max_state_dim placeholder

        action_shape = (self.action_dim,)

        agent = BCAgent(
            obs_shape=obs_shape,
            action_shape=action_shape,
            device=self.device,
            lr=1e-4,
            hidden_dim=hidden_dim,
            stddev_schedule="0.1",
            stddev_clip=0.3,
            use_tb=False,
            augment=True,
            obs_type="pixels",
            encoder_type=encoder_type,
            policy_type=policy_type,
            policy_head=policy_head,
            pixel_keys=pixel_keys,
            proprio_key=proprio_key,
            feature_key=feature_key,
            use_proprio=True,
            train_encoder=True,
            norm=False,
            history=history,
            history_len=history_len,
            eval_history_len=eval_history_len,
            separate_encoders=False,
            temporal_agg=temporal_agg,
            max_episode_len=self.max_episode_len,
            num_queries=self.num_queries,
            use_language=use_language,
            prompt=prompt,
            film=True,
            vggt_intermediate_layers=vggt_intermediate_layers,
        )

        return agent

    def _load_checkpoint(self, checkpoint_path: str, vqvae_path: Optional[str] = None):
        """
        Load model weights from checkpoint.
        """
        checkpoint_path = Path(checkpoint_path)

        # Load main checkpoint
        logger.info(f"Loading main checkpoint: {checkpoint_path}")
        with open(checkpoint_path, "rb") as f:
            payload = torch.load(f, map_location=self.device, weights_only=False)

        # Auto-detect VQ-VAE path if not provided
        if vqvae_path is None:
            potential_vqvae = checkpoint_path.parent.parent / "trained_vqvae.pt"
            if potential_vqvae.exists():
                vqvae_path = str(potential_vqvae)
                logger.info(f"Auto-detected VQ-VAE at: {vqvae_path}")

        # Load VQ-VAE if available and not in main checkpoint
        if vqvae_path and "vqvae" not in payload:
            logger.info(f"Loading VQ-VAE checkpoint: {vqvae_path}")
            with open(vqvae_path, "rb") as f:
                vqvae_payload = torch.load(f, map_location=self.device, weights_only=False)
            payload["vqvae"] = vqvae_payload

        # Extract normalization stats if present
        if "stats" in payload:
            self._stats = payload["stats"]
            logger.info("Normalization stats loaded from checkpoint.")

        # Load into agent
        self.agent.load_snapshot(payload, eval=True)
        logger.info("Checkpoint loaded successfully!")

    def _preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """
        Preprocess image from OpenPI format to BAKU format.

        Input: (H, W, 3) uint8
        Output: (3, img_size, img_size) uint8
        """
        # Resize if needed
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # Transpose from (H, W, C) to (C, H, W)
        img = img.transpose(2, 0, 1)/255  # (3, H, W)

        return img

    def _transform_observation(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Transform OpenPI observation format to BAKU format.
        """
        transformed = {}

        # Process main camera image
        img = obs["observation/image"]  # (H, W, 3) uint8

        # Convert to numpy array if it's a list
        if isinstance(img, list):
            img = np.array(img, dtype=np.uint8)
        elif isinstance(img, dict):
            # Handle case where msgpack deserialized incorrectly
            raise ValueError(f"observation/image is a dict with keys: {img.keys()}. Expected numpy array or list.")

        img = self._preprocess_image(img)
        transformed["pixels"] = img

        # Process wrist camera image
        wrist_img = obs["observation/wrist_image"]  # (H, W, 3) uint8

        # Convert to numpy array if it's a list
        if isinstance(wrist_img, list):
            wrist_img = np.array(wrist_img, dtype=np.uint8)
        elif isinstance(wrist_img, dict):
            raise ValueError(f"observation/wrist_image is a dict with keys: {wrist_img.keys()}. Expected numpy array or list.")

        wrist_img = self._preprocess_image(wrist_img)
        transformed["pixels_egocentric"] = wrist_img

        # Process proprioceptive state
        state = obs["observation/state"]

        # Convert to numpy array if it's a list
        if isinstance(state, list):
            state = np.array(state, dtype=np.float32)

        transformed["proprioceptive"] = state.astype(np.float32)

        return transformed

    def _get_prompt_dict(self, prompt: str) -> Dict[str, np.ndarray]:
        """
        Create prompt dictionary with task embedding.
        """
        if prompt != self._current_prompt:
            # Compute new embedding
            logger.debug(f"Computing embedding for prompt: {prompt}")
            self._prompt_embedding = self.lang_encoder.encode(prompt)
            self._current_prompt = prompt

        return {"task_emb": self._prompt_embedding}

    def infer(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """
        Main inference method called by WebsocketPolicyServer.

        Args:
            obs: Dictionary with keys:
                - "observation/image": (H, W, 3) uint8
                - "observation/wrist_image": (H, W, 3) uint8
                - "observation/state": (proprio_dim,) float32
                - "prompt": str task description

        Returns:
            Dictionary with:
                - "actions": (num_steps, action_dim) action chunk
        """
        # Transform observations
        transformed_obs = self._transform_observation(obs)

        # Handle language prompt
        prompt = obs.get("prompt", "")
        prompt_dict = self._get_prompt_dict(prompt)

        # Get action from agent
        with torch.no_grad():
            action = self.agent.act(
                transformed_obs,
                prompt_dict,
                self._stats,
                self._current_step,
                global_step=0,  # Not used in eval
                eval_mode=True,
            )

        self._current_step += 1

        # Format output - reshape to (1, action_dim) for OpenPI compatibility
        action = np.array(action, dtype=np.float32)
        if action.ndim == 1:
            action = action.reshape(1, -1)

        # Convert rotation dims from radians back to degrees and wrap to [-180, 180]
        if self._action_rot_rad_to_deg and len(self._action_rot_indices) > 0:
            deg = np.rad2deg(action[:, self._action_rot_indices])
            action[:, self._action_rot_indices] = (deg + 180) % 360 - 180

        # Debug: save images and actions
        if self._debug_dir:
            self._save_debug_step(obs, action)

        return {"actions": action}

    def flush_debug(self):
        """Flush any pending debug data (e.g. on connection close)."""
        if self._debug_dir and self._debug_actions:
            self._save_debug_actions()

    def reset(self) -> None:
        """Reset episode state."""
        logger.info("Resetting policy state")

        # Save debug data from previous episode and start new episode dir
        if self._debug_dir:
            if self._debug_actions:
                self._save_debug_actions()
                self._episode_count += 1
            self._init_episode_debug_dir()

        self._current_step = 0
        self._current_prompt = None
        self._prompt_embedding = None
        self.agent.buffer_reset()


class WebsocketPolicyServer:
    """
    WebSocket server that serves a BAKU policy.
    Compatible with OpenPI's websocket_client_policy.
    """

    def __init__(
        self,
        policy: BAKUPolicy,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: Optional[Dict] = None,
    ):
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        logger.info(f"Starting WebSocket server on ws://{self._host}:{self._port}")
        async with ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=self._health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket):
        logger.info(f"Connection from {websocket.remote_address} opened")

        # Reset policy for new connection
        self._policy.reset()

        # Create packer for msgpack serialization
        if HAS_OPENPI:
            packer = msgpack_numpy.Packer()
        else:
            packer = _FallbackPacker()

        # Send metadata
        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()

                # Receive and decode observation
                raw_data = await websocket.recv()
                if HAS_OPENPI:
                    obs = msgpack_numpy.unpackb(raw_data)
                else:
                    obs = _fallback_unpack(raw_data)

                # Check for reset signal
                if obs.get("reset", False):
                    self._policy.reset()
                    await websocket.send(packer.pack({"status": "reset"}))
                    continue

                # Debug: log the observation structure
                logger.debug(f"Received obs keys: {obs.keys()}")
                for key, val in obs.items():
                    if hasattr(val, 'shape'):
                        logger.debug(f"  {key}: shape={val.shape}, dtype={val.dtype}")
                    elif isinstance(val, dict):
                        logger.debug(f"  {key}: dict with keys {val.keys()}")
                    else:
                        logger.debug(f"  {key}: type={type(val)}")

                # Run inference
                infer_time = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - infer_time

                # Add timing info
                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                # Send response
                await websocket.send(packer.pack(action))

                prev_total_time = time.monotonic() - start_time
                logger.info(f"Processed request in {prev_total_time * 1000:.2f} ms")

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                self._policy.flush_debug()
                break
            except Exception as e:
                self._policy.flush_debug()
                logger.error(f"Error processing request: {e}", exc_info=True)
                import traceback
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    async def _health_check(self, connection, request):
        if request.path == "/healthz":
            return connection.respond(200, "OK\n")
        return None


# Fallback msgpack implementation if openpi_client is not available
class _FallbackPacker:
    def pack(self, data):
        return msgpack.packb(_numpy_to_list(data), use_bin_type=True)


def _numpy_to_list(obj):
    """Convert numpy arrays to lists for JSON/msgpack serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _numpy_to_list(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_numpy_to_list(x) for x in obj]
    else:
        return obj


def _fallback_unpack(data):
    """Unpack msgpack data and convert lists to numpy arrays."""
    unpacked = msgpack.unpackb(data, raw=False, strict_map_key=False)
    return _decode_msgpack_numpy(unpacked)


def _decode_msgpack_numpy(obj):
    """Decode msgpack data, handling msgpack_numpy encoded arrays."""
    if isinstance(obj, dict):
        # Check if this is a msgpack_numpy encoded array
        # Keys can be bytes or str depending on msgpack settings
        keys = set(obj.keys())
        numpy_keys_bytes = {b'__ndarray__', b'data', b'dtype', b'shape'}
        numpy_keys_str = {'__ndarray__', 'data', 'dtype', 'shape'}

        if keys == numpy_keys_bytes or keys == numpy_keys_str:
            # This is a msgpack_numpy encoded array - decode it
            if b'data' in obj:
                data = obj[b'data']
                dtype = obj[b'dtype']
                shape = obj[b'shape']
            else:
                data = obj['data']
                dtype = obj['dtype']
                shape = obj['shape']

            # dtype might be bytes
            if isinstance(dtype, bytes):
                dtype = dtype.decode('utf-8')

            # Reconstruct the numpy array
            arr = np.frombuffer(data, dtype=dtype)
            if shape:
                arr = arr.reshape(shape)
            return arr
        else:
            # Regular dict - recurse
            return {k: _decode_msgpack_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        # Try to convert to numpy array if it looks like array data
        try:
            arr = np.array(obj)
            if arr.dtype != object:
                return arr
            else:
                return [_decode_msgpack_numpy(x) for x in obj]
        except:
            return [_decode_msgpack_numpy(x) for x in obj]
    else:
        return obj


def parse_args():
    parser = argparse.ArgumentParser(description="BAKU WebSocket Policy Server")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (.yaml) for loading model settings (e.g., cfgs/suite/libero_swap.yaml)"
    )
    parser.add_argument(
        "--vqvae",
        type=str,
        default=None,
        help="Path to VQ-VAE checkpoint (if separate from main checkpoint)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to run the server on"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host address to bind to"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run model on (cuda/cpu)"
    )
    parser.add_argument(
        "--stats",
        type=str,
        default=None,
        help="Path to normalization stats JSON file (fallback if not in checkpoint)"
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Image size for model input (auto-detected from config if not specified)"
    )
    parser.add_argument(
        "--proprio-dim",
        type=int,
        default=None,
        help="Proprioceptive state dimension (auto-detected from suite if not specified)"
    )
    parser.add_argument(
        "--action-dim",
        type=int,
        default=None,
        help="Action dimension (auto-detected from suite if not specified)"
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        default=10,
        help="Number of action queries"
    )
    parser.add_argument(
        "--max-episode-len",
        type=int,
        default=600,
        help="Maximum episode length (libero_10 needs up to 520)"
    )
    parser.add_argument(
        "--debug-dir",
        type=str,
        default=None,
        help="Directory to save debug visualizations (images and actions per step)"
    )
    parser.add_argument(
        "--raw-action-chunk",
        action="store_true",
        help="Output raw action chunk (num_queries, action_dim) instead of temporally aggregated single action"
    )
    parser.add_argument(
        "--action-rot-rad-to-deg",
        action="store_true",
        help="Convert rotation action dims from radians to degrees (use if trained with action_rot_deg_to_rad=true)"
    )
    parser.add_argument(
        "--action-rot-indices",
        type=int,
        nargs="+",
        default=[3, 4, 5],
        help="Action indices that are rotation dims (default: 3 4 5)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve checkpoint path
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = baku_path / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Resolve config path if provided
    config_path = None
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = baku_path / config_path
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        config_path = str(config_path)

    # Resolve stats path if provided
    stats_path = None
    if args.stats:
        stats_path = Path(args.stats)
        if not stats_path.is_absolute():
            stats_path = baku_path / stats_path
        if not stats_path.exists():
            raise FileNotFoundError(f"Stats file not found: {stats_path}")
        stats_path = str(stats_path)

    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Config: {config_path}")
    logger.info(f"Stats: {stats_path}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Port: {args.port}")

    # Create policy
    policy = BAKUPolicy(
        checkpoint_path=str(checkpoint_path),
        config_path=config_path,
        vqvae_path=args.vqvae,
        stats_path=stats_path,
        device=args.device,
        img_size=args.img_size,
        proprio_dim=args.proprio_dim,
        action_dim=args.action_dim,
        num_queries=args.num_queries,
        max_episode_len=args.max_episode_len,
        debug_dir=args.debug_dir,
        action_rot_rad_to_deg=args.action_rot_rad_to_deg,
        action_rot_indices=args.action_rot_indices,
    )

    # Set raw action chunk mode
    if args.raw_action_chunk:
        policy.agent.use_raw_action_chunk = True
        logger.info("Raw action chunk mode enabled: outputting (num_queries, action_dim) per step")

    # Create metadata
    metadata = {
        "model_name": "BAKU-VGGT-VQ-BET",
        "model_type": "vqbet",
        "suite": policy.suite_name,
        "action_dim": policy.action_dim,
        "proprio_dim": policy.proprio_dim,
        "image_size": policy.img_size,
        "num_queries": args.num_queries,
    }

    # Create and start server
    server = WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )

    logger.info(f"Starting server on ws://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
