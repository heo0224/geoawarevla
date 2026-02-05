"""
LeRobot environment placeholder for BAKU.

This module provides a placeholder for evaluation environments.
For training-only mode, this returns None.
"""


def make(
    frame_stack,
    action_repeat,
    seed,
    height,
    width,
    max_episode_len,
    max_state_dim,
    pixel_keys,
    eval,
):
    """
    Create LeRobot evaluation environment.

    Note: Real robot evaluation requires hardware connection.
    For training-only mode, this returns None.

    Args:
        frame_stack: Number of frames to stack
        action_repeat: Number of action repeats
        seed: Random seed
        height: Image height
        width: Image width
        max_episode_len: Maximum episode length
        max_state_dim: Maximum state dimension
        pixel_keys: List of pixel observation keys
        eval: Whether in evaluation mode

    Returns:
        env: Environment instance (or None for training-only)
        task_descriptions: List of task descriptions (or None)
    """
    if not eval:
        # Return None for training-only mode
        return None, None

    # For real robot evaluation, implement appropriate environment wrapper
    raise NotImplementedError(
        "Real robot evaluation for LeRobot not implemented yet. "
        "Please set eval=false for training-only mode."
    )
