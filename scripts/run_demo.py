#!/usr/bin/env python3
"""Run a PPO + Sampling MPC, Pure MPC, Pure PPO, or 3-way comparison demo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from tqdm import trange

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl_mpc.controllers import CONTROLLER_NAMES, create_controller
from rl_mpc.envs.mobile_robot_env import WORLD_NAMES, MobileRobotEnv
from rl_mpc.envs.rl_mpc_env import make_rl_env
from rl_mpc.utils.config import load_yaml
from rl_mpc.utils.plotting import AMBER, NAVY, SLATE, TEAL, plot_trajectory, plot_trajectory_comparison

DEFAULT_RL_MPC_MODEL = ROOT / "models" / "ppo_rl_mpc_demo.npz"
DEFAULT_RL_ONLY_MODEL = ROOT / "models" / "ppo_rl_only_demo.npz"
DEMO_CONTROLLERS = ("rl_mpc", "rl_only", *CONTROLLER_NAMES)


def load_policy_predictor(model_path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Load deterministic PPO actor inference from lightweight .npz or SB3 .zip."""
    if not model_path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {model_path}")

    if model_path.suffix == ".npz":
        weights = dict(np.load(model_path))
        w0, b0 = weights["w0"], weights["b0"]
        w1, b1 = weights["w1"], weights["b1"]
        w2, b2 = weights["w2"], weights["b2"]
        low, high = weights["action_low"], weights["action_high"]

        def predict_npz(obs: np.ndarray) -> np.ndarray:
            x = np.asarray(obs, dtype=np.float32)
            h1 = np.tanh(x @ w0.T + b0)
            h2 = np.tanh(h1 @ w1.T + b1)
            return np.clip(h2 @ w2.T + b2, low, high)

        return predict_npz

    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError(
            "Loading .zip checkpoints requires stable-baselines3 (pip install -r requirements.txt)."
        ) from exc

    sb3_model = PPO.load(model_path, device="cpu")

    def predict_sb3(obs: np.ndarray) -> np.ndarray:
        action, _ = sb3_model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return predict_sb3


def run_pure_mpc(sim_config: dict, mpc_config: dict, world: str, seed: int) -> tuple[np.ndarray, dict, MobileRobotEnv]:
    env = MobileRobotEnv(sim_config, world=world)
    controller = create_controller("mpc", mpc_config, env.robot_radius)
    controller.reset(seed=seed)

    _, info = env.reset(seed=seed)
    trajectory = [env.state.copy()]
    for _ in trange(env.max_steps, desc=f"MPC {world}", leave=False):
        action = controller.control(env.state, env.goal, env.obstacles, env.bounds)
        _, _, terminated, truncated, info = env.step(action)
        trajectory.append(env.state.copy())
        if terminated or truncated:
            break
    return np.asarray(trajectory), info, env


def run_policy_mode(
    mode: str,
    sim_config: dict,
    mpc_config: dict,
    world: str,
    seed: int,
    model_path: Path,
) -> tuple[np.ndarray, dict, MobileRobotEnv]:
    predict = load_policy_predictor(model_path)
    env = make_rl_env(mode, sim_config, mpc_config, world=world)
    obs, info = env.reset(seed=seed)
    base = env.unwrapped
    trajectory = [base.state.copy()]
    for _ in trange(base.max_steps, desc=f"{mode.upper()} {world}", leave=False):
        action = predict(obs)
        obs, _, terminated, truncated, info = env.step(action)
        trajectory.append(base.state.copy())
        if terminated or truncated:
            break
    return np.asarray(trajectory), info, base


def _format_summary(name: str, seed: int, info: dict) -> str:
    return (
        f"{name:<7s} world={info['world']} seed={seed} success={str(info['success']):<5s} "
        f"collision={str(info['collision']):<5s} steps={info['steps']:>3d} "
        f"path={info['path_length']:.3f}m clr={info['min_clearance']:.3f}m"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=DEMO_CONTROLLERS, default="rl_mpc")
    parser.add_argument("--world", choices=WORLD_NAMES, default="hard")
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--model", type=Path, help="PPO actor .npz or SB3 .zip path")
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="run Pure PPO, Pure MPC, and PPO + MPC side by side on the same map",
    )
    parser.add_argument("--output", type=Path, help="optional trajectory PNG output path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sim_config = load_yaml(ROOT / "configs" / "sim.yaml")
    mpc_config = load_yaml(ROOT / "configs" / "mpc.yaml")

    if args.compare_all:
        rl_only_traj, rl_only_info, env_a = run_policy_mode(
            "rl_only", sim_config, mpc_config, args.world, args.seed, DEFAULT_RL_ONLY_MODEL
        )
        mpc_traj, mpc_info, env_b = run_pure_mpc(sim_config, mpc_config, args.world, args.seed)
        rl_mpc_traj, rl_mpc_info, env_c = run_policy_mode(
            "rl_mpc",
            sim_config,
            mpc_config,
            args.world,
            args.seed,
            args.model or DEFAULT_RL_MPC_MODEL,
        )

        def _badge(info: dict) -> tuple[str, str, str]:
            if info["success"]:
                return (
                    f"Goal · {info['steps']} steps\n{info['path_length']:.2f} m | clr {info['min_clearance']:.2f} m",
                    TEAL,
                    "#F0FDFA",
                )
            tag = "Collision" if info["collision"] else "Timeout"
            return (
                f"{tag} · {info['steps']} steps\n{info['path_length']:.2f} m | clr {info['min_clearance']:.2f} m",
                AMBER,
                "#FFF7ED",
            )

        b_rl, bc_rl, bg_rl = _badge(rl_only_info)
        b_mpc, bc_mpc, bg_mpc = _badge(mpc_info)
        b_hyb, bc_hyb, bg_hyb = _badge(rl_mpc_info)

        panels = [
            {
                "title": "(a) Pure PPO (RL-only)",
                "trajectory": rl_only_traj,
                "color": SLATE,
                "badge": b_rl,
                "badge_color": bc_rl,
                "badge_bg": bg_rl,
            },
            {
                "title": "(b) Pure Sampling MPC",
                "trajectory": mpc_traj,
                "color": AMBER,
                "badge": b_mpc,
                "badge_color": bc_mpc,
                "badge_bg": bg_mpc,
            },
            {
                "title": "(c) PPO + Sampling MPC",
                "trajectory": rl_mpc_traj,
                "color": TEAL,
                "badge": b_hyb,
                "badge_color": bc_hyb,
                "badge_bg": bg_hyb,
            },
        ]
        output_path = plot_trajectory_comparison(
            panels,
            start=env_c.start,
            goal=env_c.goal,
            obstacles=env_c.obstacles,
            map_size=env_c.map_size,
            robot_radius=env_c.robot_radius,
            output_path=args.output or (ROOT / "results" / f"demo_compare_{args.world}.png"),
        )
        print(_format_summary("rl_only", args.seed, rl_only_info))
        print(_format_summary("mpc", args.seed, mpc_info))
        print(_format_summary("rl_mpc", args.seed, rl_mpc_info))
        print(f"trajectory_plot={output_path}")
        env_a.close()
        env_b.close()
        env_c.close()
        return 0

    if args.controller in ("rl_mpc", "rl_only"):
        default_model = DEFAULT_RL_MPC_MODEL if args.controller == "rl_mpc" else DEFAULT_RL_ONLY_MODEL
        traj, info, env = run_policy_mode(
            args.controller, sim_config, mpc_config, args.world, args.seed, args.model or default_model
        )
        name_tag = "PPO + Sampling MPC" if args.controller == "rl_mpc" else "Pure PPO"
        default_name = f"demo_{args.controller}_{args.world}.png"
    else:
        traj, info, env = run_pure_mpc(sim_config, mpc_config, args.world, args.seed)
        name_tag = "Sampling MPC"
        default_name = "demo_mpc.png" if args.world == "simple" else f"demo_mpc_{args.world}.png"

    status = "success" if info["success"] else ("collision" if info["collision"] else "timeout")
    output_path = plot_trajectory(
        trajectory=traj,
        start=env.start,
        goal=env.goal,
        obstacles=env.obstacles,
        map_size=env.map_size,
        robot_radius=env.robot_radius,
        output_path=args.output or (ROOT / "results" / default_name),
        title=f"{name_tag} ({args.world} world, seed {args.seed})",
        label=f"{name_tag} ({status}, {info['steps']} steps)",
        legend_loc="lower right" if (args.world == "hard" and args.seed == 21) else "best",
    )
    print(_format_summary(args.controller, args.seed, info))
    print(f"trajectory_plot={output_path}")
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
