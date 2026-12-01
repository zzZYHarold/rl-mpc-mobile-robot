#!/usr/bin/env python3
"""Run one Sampling MPC obstacle-avoidance demonstration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_mpc.controllers import CONTROLLER_NAMES, create_controller
from rl_mpc.envs.mobile_robot_env import WORLD_NAMES, MobileRobotEnv
from rl_mpc.utils.config import load_yaml
from rl_mpc.utils.plotting import plot_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=CONTROLLER_NAMES, default="mpc")
    parser.add_argument("--world", choices=WORLD_NAMES, default="simple")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_config = load_yaml(ROOT / "configs" / "sim.yaml")
    mpc_config = load_yaml(ROOT / "configs" / "mpc.yaml")
    env = MobileRobotEnv(sim_config, world=args.world)
    controller = create_controller(args.controller, mpc_config, env.robot_radius)
    controller.reset(seed=args.seed)

    _, info = env.reset(seed=args.seed)
    trajectory = [env.state.copy()]
    for _ in trange(env.max_steps, desc=f"{args.controller.upper()} {args.world} demo", leave=False):
        action = controller.control(env.state, env.goal, env.obstacles, env.bounds)
        _, _, terminated, truncated, info = env.step(action)
        trajectory.append(env.state.copy())
        if terminated or truncated:
            break

    trajectory_array = np.asarray(trajectory)
    filename = "demo_mpc.png" if args.world == "simple" else f"demo_{args.controller}_{args.world}.png"
    output_path = plot_trajectory(
        trajectory=trajectory_array,
        start=env.start,
        goal=env.goal,
        obstacles=env.obstacles,
        map_size=env.map_size,
        robot_radius=env.robot_radius,
        output_path=ROOT / "results" / filename,
        title=f"{args.controller.upper()} trajectory ({args.world})",
    )
    print(
        "controller={controller} world={world} seed={seed} success={success} "
        "collision={collision} timeout={timeout} path_length={path_length:.3f} "
        "steps={steps} min_clearance={min_clearance:.3f}".format(
            controller=args.controller, seed=args.seed, **info
        )
    )
    print(f"trajectory_plot={output_path}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
