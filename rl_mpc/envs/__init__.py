"""Simulation environments and world generation utilities."""

from .world_generator import (
    CircleObstacle,
    WORLD_NAMES,
    generate_random_world,
    is_world_feasible,
)


def __getattr__(name: str):
    """Keep geometry utilities usable on the minimal ROS Python runtime."""
    if name == "MobileRobotEnv":
        from .mobile_robot_env import MobileRobotEnv

        return MobileRobotEnv
    raise AttributeError(name)

__all__ = [
    "CircleObstacle",
    "MobileRobotEnv",
    "WORLD_NAMES",
    "generate_random_world",
    "is_world_feasible",
]
