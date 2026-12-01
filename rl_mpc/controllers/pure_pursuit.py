"""A compact goal-seeking controller used as the MPC sampling baseline."""

from __future__ import annotations

import numpy as np

from rl_mpc.utils.geometry import wrap_angle


class PurePursuitController:
    """Steer toward a point goal while slowing for large heading errors."""

    def __init__(
        self,
        max_speed: float = 0.6,
        max_omega: float = 1.5,
        heading_gain: float = 2.0,
        slow_radius: float = 1.0,
    ) -> None:
        self.max_speed = float(max_speed)
        self.max_omega = float(max_omega)
        self.heading_gain = float(heading_gain)
        self.slow_radius = float(slow_radius)

    def control(self, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        delta = np.asarray(goal, dtype=float) - np.asarray(state[:2], dtype=float)
        distance = float(np.linalg.norm(delta))
        desired_heading = float(np.arctan2(delta[1], delta[0]))
        heading_error = float(wrap_angle(desired_heading - state[2]))

        turn_scale = max(0.15, np.cos(heading_error))
        distance_scale = min(1.0, distance / max(self.slow_radius, 1e-6))
        speed = self.max_speed * turn_scale * distance_scale
        omega = float(np.clip(self.heading_gain * heading_error, -self.max_omega, self.max_omega))
        return np.array([speed, omega], dtype=float)
