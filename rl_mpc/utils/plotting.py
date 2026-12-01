"""Matplotlib visualisation for completed 2D robot trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from rl_mpc.envs.world_generator import CircleObstacle

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#C2410C"
SLATE = "#64748B"


def _draw_map_panel(
    ax,
    *,
    trajectory: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: Sequence[CircleObstacle],
    map_size: float,
    robot_radius: float,
    path_color: str,
    title: str,
    badge_text: str | None = None,
    badge_color: str = SLATE,
    badge_bg: str = "#F8FAFC",
    show_ylabel: bool = True,
    show_legend: bool = False,
) -> None:
    for obstacle in obstacles:
        ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                facecolor="#E2E8F0",
                edgecolor="#475569",
                linewidth=1.1,
                zorder=2,
            )
        )

    traj_arr = np.asarray(trajectory)
    ax.plot(
        traj_arr[:, 0],
        traj_arr[:, 1],
        color=path_color,
        linewidth=2.3,
        zorder=4,
    )
    ax.scatter(
        start[0],
        start[1],
        marker="o",
        s=68,
        color=NAVY,
        edgecolor="white",
        linewidth=1.1,
        label="Start",
        zorder=5,
    )
    ax.scatter(
        goal[0],
        goal[1],
        marker="*",
        s=190,
        color="#F59E0B",
        edgecolor=NAVY,
        linewidth=0.9,
        label="Goal",
        zorder=6,
    )
    ax.add_patch(
        Circle(
            traj_arr[-1, :2],
            robot_radius,
            fill=False,
            edgecolor=path_color,
            linewidth=1.7,
            zorder=5,
        )
    )

    half = map_size / 2.0
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, color="#E2E8F0", linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.2, colors="#334155")
    ax.set_xlabel("x [m]", fontsize=9.8, fontweight="bold", color="#1E293B")
    if show_ylabel:
        ax.set_ylabel("y [m]", fontsize=9.8, fontweight="bold", color="#1E293B")
    else:
        ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=11.0, fontweight="bold", color=NAVY, pad=9)

    if badge_text:
        ax.text(
            0.97,
            0.04,
            badge_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=badge_color,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=badge_bg, edgecolor=badge_color, linewidth=1.0),
            zorder=7,
        )
    if show_legend:
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(0.98, 0.21),
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            fontsize=8.4,
            handletextpad=0.4,
            borderpad=0.28,
        )


def plot_trajectory(
    trajectory: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: Sequence[CircleObstacle],
    map_size: float,
    robot_radius: float,
    output_path: str | Path,
    title: str = "Sampling MPC trajectory",
    *,
    label: str = "Trajectory",
    baseline_trajectory: np.ndarray | None = None,
    baseline_label: str | None = None,
    legend_loc: str = "best",
) -> Path:
    """Save a square top-down plot of the map and robot path(s)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for obstacle in obstacles:
        ax.add_patch(
            Circle(
                (obstacle.x, obstacle.y),
                obstacle.radius,
                facecolor="#E2E8F0",
                edgecolor="#475569",
                linewidth=1.2,
                zorder=2,
            )
        )

    if baseline_trajectory is not None:
        base_arr = np.asarray(baseline_trajectory)
        ax.plot(
            base_arr[:, 0],
            base_arr[:, 1],
            color=AMBER,
            linestyle="--",
            linewidth=2.0,
            alpha=0.85,
            label=baseline_label or "Baseline",
            zorder=3,
        )
        ax.add_patch(
            Circle(
                base_arr[-1, :2],
                robot_radius,
                fill=False,
                edgecolor=AMBER,
                linestyle="--",
                linewidth=1.4,
                zorder=4,
            )
        )

    traj_arr = np.asarray(trajectory)
    ax.plot(
        traj_arr[:, 0],
        traj_arr[:, 1],
        color=TEAL,
        linewidth=2.5,
        label=label,
        zorder=4,
    )
    ax.scatter(
        start[0],
        start[1],
        marker="o",
        s=85,
        color=NAVY,
        edgecolor="white",
        linewidth=1.2,
        label="Start",
        zorder=5,
    )
    ax.scatter(
        goal[0],
        goal[1],
        marker="*",
        s=220,
        color="#F59E0B",
        edgecolor=NAVY,
        linewidth=1.0,
        label="Goal",
        zorder=6,
    )
    ax.add_patch(
        Circle(
            traj_arr[-1, :2],
            robot_radius,
            fill=False,
            edgecolor=TEAL,
            linewidth=1.8,
            zorder=5,
        )
    )

    half = map_size / 2.0
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("x [m]", fontweight="bold", color="#1E293B")
    ax.set_ylabel("y [m]", fontweight="bold", color="#1E293B")
    ax.set_title(title, color=NAVY, fontweight="bold", pad=10)
    ax.legend(
        loc=legend_loc,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)
    return output_path


def plot_trajectory_comparison(
    panels: Sequence[dict],
    *,
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: Sequence[CircleObstacle],
    map_size: float,
    robot_radius: float,
    output_path: str | Path,
) -> Path:
    """Save a 1xN side-by-side comparison of controllers on the same map."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = len(panels)
    fig, axes = plt.subplots(1, count, figsize=(3.9 * count, 4.1), gridspec_kw={"wspace": 0.14})
    if count == 1:
        axes = [axes]

    for idx, (ax, panel) in enumerate(zip(axes, panels)):
        _draw_map_panel(
            ax,
            trajectory=panel["trajectory"],
            start=start,
            goal=goal,
            obstacles=obstacles,
            map_size=map_size,
            robot_radius=robot_radius,
            path_color=panel["color"],
            title=panel["title"],
            badge_text=panel.get("badge"),
            badge_color=panel.get("badge_color", SLATE),
            badge_bg=panel.get("badge_bg", "#F8FAFC"),
            show_ylabel=(idx == 0),
            show_legend=(idx == count - 1),
        )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.14)
    fig.savefig(output_path, dpi=200, facecolor="white")
    plt.close(fig)
    return output_path
