"""Matplotlib visualisation for a completed 2D robot trajectory."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from rl_mpc.envs.world_generator import CircleObstacle


def plot_trajectory(
    trajectory: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: Sequence[CircleObstacle],
    map_size: float,
    robot_radius: float,
    output_path: str | Path,
    title: str = "Sampling MPC trajectory",
) -> Path:
    """Save a square top-down plot of the map and robot path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7))
    for obstacle in obstacles:
        ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                facecolor="tab:red",
                edgecolor="darkred",
                alpha=0.65,
            )
        )
    ax.plot(trajectory[:, 0], trajectory[:, 1], color="tab:blue", linewidth=2, label="path")
    ax.scatter(start[0], start[1], marker="o", s=80, color="tab:green", label="start", zorder=4)
    ax.scatter(goal[0], goal[1], marker="*", s=180, color="gold", edgecolor="black", label="goal", zorder=4)
    ax.add_patch(
        Circle(
            trajectory[-1, :2],
            robot_radius,
            fill=False,
            edgecolor="tab:blue",
            linewidth=1.5,
        )
    )

    half = map_size / 2.0
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path
