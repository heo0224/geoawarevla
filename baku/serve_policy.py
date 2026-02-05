#!/usr/bin/env python3
"""
WebSocket Policy Server for BAKU model.
Compatible with OpenPI's LIBERO client.

Usage:
    python serve_policy.py --checkpoint /path/to/checkpoint.pt --port 8000

Example:
    python serve_policy.py \
        --checkpoint exp_local/libero_vggt_train/0119_190638_vggt_libero_10_vqbet_seed_2/snapshot/100000.pt \
        --port 8000 \
        --device cuda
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


class BAKUPolicy(BasePolicy):
    """
    Wrapper around BCAgent that implements the BasePolicy interface
    expected by OpenPI's WebsocketPolicyServer.
    """

    def __init__(
        self,
        checkpoint_path: str,
        vqvae_path: Optional[str] = None,
        device: str = "cuda",
        img_size: int = 126,
        num_queries: int = 10,
        max_episode_len: int = 600,
    ):
        """
        Initialize BAKU policy.

        Args:
            checkpoint_path: Path to main checkpoint (.pt file)
            vqvae_path: Path to VQ-VAE checkpoint (auto-detected if None)
            device: Device to run model on (cuda/cpu)
            img_size: Image size for model input (default 126)
            num_queries: Number of action queries (default 10)
            max_episode_len: Maximum episode length (default 600, covers libero_10's max 520)
        """
        self.device = torch.device(device)
        self.img_size = img_size
        self.num_queries = num_queries
        self.max_episode_len = max_episode_len

        logger.info(f"Initializing BAKU policy on device: {device}")
        logger.info(f"Image size: {img_size}, Num queries: {num_queries}")

        # Initialize sentence transformer for language embedding
        logger.info("Loading sentence transformer...")
        self.lang_encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        # Build and load the BAKU agent
        logger.info("Building BAKU agent...")
        self.agent = self._build_agent()

        # Load checkpoint
        logger.info(f"Loading checkpoint from: {checkpoint_path}")
        self._load_checkpoint(checkpoint_path, vqvae_path)

        # Set to eval mode
        self.agent.train(False)

        # Episode state tracking
        self._current_step = 0
        self._current_prompt = None
        self._prompt_embedding = None

        # Normalization stats (hardcoded for LIBERO as in read_data/libero.py)
        self._stats = {
            "actions": {"min": 0, "max": 1},
            "proprioceptive": {"min": 0, "max": 1},
        }

        logger.info("BAKU policy initialized successfully!")

    def _build_agent(self) -> BCAgent:
        """
        Construct BCAgent with the exact same config as training.
        """
        # Observation shape spec for LIBERO
        obs_shape = {
            "pixels": (3, self.img_size, self.img_size),
            "pixels_egocentric": (3, self.img_size, self.img_size),
            "proprioceptive": (9,),  # joint_pos(7) + gripper_qpos(2)
            "features": (100,),  # max_state_dim placeholder
        }

        action_shape = (7,)  # LIBERO uses 7D actions

        agent = BCAgent(
            obs_shape=obs_shape,
            action_shape=action_shape,
            device=self.device,
            lr=1e-4,
            hidden_dim=256,
            stddev_schedule="0.1",
            stddev_clip=0.3,
            use_tb=False,
            augment=True,
            obs_type="pixels",
            encoder_type="vggt",
            policy_type="gpt",
            policy_head="vqbet",
            pixel_keys=["pixels", "pixels_egocentric"],
            proprio_key="proprioceptive",
            feature_key="features",
            use_proprio=True,
            train_encoder=True,
            norm=False,
            history=False,
            history_len=1,
            eval_history_len=5,
            separate_encoders=False,
            temporal_agg=True,
            max_episode_len=self.max_episode_len,
            num_queries=self.num_queries,
            use_language=True,
            prompt="text",
            film=True,
            vggt_intermediate_layers=[4, 11, 17, 23],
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

        # Load into agent
        self.agent.load_snapshot(payload, eval=True)
        logger.info("Checkpoint loaded successfully!")

    def _preprocess_image(self, img: np.ndarray) -> np.ndarray:
        """
        Preprocess image from OpenPI format to BAKU format.

        Input: (H, W, 3) uint8, typically 224x224
        Output: (3, img_size, img_size) uint8
        """
        # Resize if needed (224x224 -> 126x126)
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # Transpose from (H, W, C) to (C, H, W)
        img = img.transpose(2, 0, 1)  # (3, H, W)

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
        # Expected: [joint_pos(7), gripper_qpos(2)] = 9D
        state = obs["observation/state"]  # (9,) float32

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
                - "observation/state": (9,) float32 [joint_pos(7), gripper_qpos(2)]
                - "prompt": str task description

        Returns:
            Dictionary with:
                - "actions": (num_steps, 7) action chunk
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

        return {"actions": action}

    def reset(self) -> None:
        """Reset episode state."""
        logger.info("Resetting policy state")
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
                break
            except Exception as e:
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
        "--img-size",
        type=int,
        default=126,
        help="Image size for model input"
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
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve checkpoint path
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = baku_path / checkpoint_path

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Image size: {args.img_size}")
    logger.info(f"Port: {args.port}")

    # Create policy
    policy = BAKUPolicy(
        checkpoint_path=str(checkpoint_path),
        vqvae_path=args.vqvae,
        device=args.device,
        img_size=args.img_size,
        num_queries=args.num_queries,
        max_episode_len=args.max_episode_len,
    )

    # Create metadata
    metadata = {
        "model_name": "BAKU-VGGT-VQ-BET",
        "model_type": "vqbet",
        "action_dim": 7,
        "image_size": args.img_size,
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
