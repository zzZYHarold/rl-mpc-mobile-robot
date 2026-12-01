"""Geometric 2D LiDAR for circular obstacles and square map boundaries."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rl_mpc.envs.world_generator import CircleObstacle
from rl_mpc.utils.geometry import ray_box_distance, ray_circle_distance


class Lidar2D:
    """A noise-free planar range sensor with uniformly spaced rays."""

    def __init__(self, num_rays: int = 32, max_range: float = 3.0) -> None:
        if num_rays <= 0 or max_range <= 0.0:
            raise ValueError("num_rays and max_range must be positive")
        self.num_rays = int(num_rays)
        self.max_range = float(max_range)
        self.relative_angles = np.linspace(-np.pi, np.pi, self.num_rays, endpoint=False)

    def scan(
        self,
        pose: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
        normalize: bool = True,
    ) -> np.ndarray:
        """Cast rays from [x, y, theta] and return clipped range readings."""
        pose = np.asarray(pose, dtype=float)
        angles = pose[2] + self.relative_angles
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        origin = pose[:2]

        distances = np.minimum(
            ray_box_distance(origin, directions, bounds),
            self.max_range,
        )
        for obstacle in obstacles:
            distances = np.minimum(
                distances,
                ray_circle_distance(origin, directions, obstacle.center, obstacle.radius),
            )
        distances = np.clip(distances, 0.0, self.max_range).astype(np.float32)
        if normalize:
            distances /= self.max_range
        return distances
