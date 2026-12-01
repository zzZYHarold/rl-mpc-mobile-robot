"""Shared observation-frame transforms for PPO training and deployment."""

from __future__ import annotations

import numpy as np


PPO_OBSERVATION_CONTRACT = "body_goal_v1"
LEGACY_PPO_OBSERVATION_CONTRACT = "world_goal_v0"
SUPPORTED_PPO_OBSERVATION_CONTRACTS = frozenset({
    PPO_OBSERVATION_CONTRACT,
    LEGACY_PPO_OBSERVATION_CONTRACT,
})


def body_relative_goal(
    state: np.ndarray,
    goal: np.ndarray,
    scale_m: float,
) -> np.ndarray:
    """Return normalized goal displacement in the robot body frame."""
    state_array = np.asarray(state, dtype=float)
    goal_array = np.asarray(goal, dtype=float)
    if state_array.shape[0] < 3 or goal_array.shape[0] < 2:
        raise ValueError("state/goal dimensions are insufficient for body-frame goal")
    if not np.isfinite(scale_m) or scale_m <= 0.0:
        raise ValueError("goal normalization scale must be finite and positive")
    delta = goal_array[:2] - state_array[:2]
    yaw = float(state_array[2])
    cosine = float(np.cos(yaw))
    sine = float(np.sin(yaw))
    body = np.array(
        [
            cosine * delta[0] + sine * delta[1],
            -sine * delta[0] + cosine * delta[1],
        ],
        dtype=float,
    )
    return np.clip(body / float(scale_m), -1.0, 1.0)
