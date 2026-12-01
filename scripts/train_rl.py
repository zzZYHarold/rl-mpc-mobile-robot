#!/usr/bin/env python3
'''Train a Phase 3 PPO policy for direct control or RL+MPC control.'''

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from rl_mpc.envs.mobile_robot_env import WORLD_NAMES
from rl_mpc.envs.rl_mpc_env import (
    LOCAL_WAYPOINT_ACTION_CONTRACT,
    LOCAL_WAYPOINT_BEARING_LIMIT_RAD,
    LOCAL_WAYPOINT_DISTANCE_LIMITS_M,
    LOCAL_WAYPOINT_HOLD_STEPS,
    LOCAL_WAYPOINT_INTEGRATION_CONTRACT,
    POLICY_ACTION_PARAMETERIZATIONS,
    RL_MODES,
    make_rl_env,
)
from rl_mpc.utils.archive import sha256_file
from rl_mpc.utils.config import load_yaml
from rl_mpc.utils.observation import PPO_OBSERVATION_CONTRACT


def parse_args(train_config: dict[str, Any]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=RL_MODES, required=True)
    parser.add_argument(
        '--world',
        choices=WORLD_NAMES,
        default=str(train_config.get('default_world', 'random')),
    )
    parser.add_argument(
        '--total_timesteps',
        type=int,
        default=int(train_config.get('total_timesteps', 50000)),
    )
    parser.add_argument(
        '--seed', type=int, default=int(train_config.get('seed', 21))
    )
    parser.add_argument(
        '--model_dir',
        type=Path,
        default=Path(str(train_config.get('model_dir', 'results/models'))),
    )
    parser.add_argument(
        '--log_dir',
        type=Path,
        default=Path(str(train_config.get('log_dir', 'results/logs'))),
    )
    parser.add_argument(
        '--sim-config', type=Path, default=Path('configs/sim.yaml')
    )
    parser.add_argument(
        '--mpc-config', type=Path, default=Path('configs/mpc.yaml')
    )
    parser.add_argument(
        '--policy-action-parameterization',
        choices=POLICY_ACTION_PARAMETERIZATIONS,
        default='physical',
    )
    parser.add_argument('--correction-penalty-weight', type=float, default=0.0)
    parser.add_argument('--correction-rate-threshold', type=float, default=0.1)
    return parser.parse_args()


def _project_path(path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else ROOT / path


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _effective_batch_size(n_steps: int, configured_batch: int) -> int:
    upper = min(n_steps, configured_batch)
    for candidate in range(upper, 0, -1):
        if n_steps % candidate == 0:
            return candidate
    return 1


def _training_run_id(
    mode: str,
    world: str,
    seed: int,
    policy_action_parameterization: str,
) -> str:
    return (
        f'ppo_{mode}_{world}_seed{int(seed)}_'
        f'{policy_action_parameterization}'
    )


def _reserve_run_outputs(
    model_dir: Path,
    log_dir: Path,
    run_id: str,
) -> tuple[Path, Path, Path]:
    """Create a new log directory and refuse any completed-output collision."""
    model_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir = log_dir / run_id
    model_path = model_dir / f'{run_id}.zip'
    manifest_path = model_dir / f'{run_id}_manifest.json'
    collisions = [
        path for path in (run_log_dir, model_path, manifest_path) if path.exists()
    ]
    if collisions:
        joined = ', '.join(str(path) for path in collisions)
        raise FileExistsError(f'refusing to overwrite training output: {joined}')
    run_log_dir.mkdir(parents=True, exist_ok=False)
    return run_log_dir, model_path, manifest_path


def main() -> int:
    train_config = load_yaml(ROOT / 'configs' / 'train.yaml')
    args = parse_args(train_config)
    if args.total_timesteps < 2:
        raise ValueError('--total_timesteps must be at least 2')

    sim_config_path = _project_path(args.sim_config)
    mpc_config_path = _project_path(args.mpc_config)
    sim_config = load_yaml(sim_config_path)
    mpc_config = load_yaml(mpc_config_path)
    env = make_rl_env(
        args.mode,
        sim_config,
        mpc_config,
        world=args.world,
        correction_penalty_weight=float(args.correction_penalty_weight),
        correction_rate_threshold=float(args.correction_rate_threshold),
        policy_action_parameterization=str(args.policy_action_parameterization),
    )
    env.action_space.seed(args.seed)
    env.reset(seed=args.seed)

    run_id = _training_run_id(
        args.mode,
        args.world,
        args.seed,
        str(args.policy_action_parameterization),
    )
    model_dir = _project_path(args.model_dir)
    run_log_dir, model_path, manifest_path = _reserve_run_outputs(
        model_dir,
        _project_path(args.log_dir),
        run_id,
    )
    env = Monitor(env, filename=str(run_log_dir / 'monitor.csv'))

    if args.policy_action_parameterization == 'local_waypoint':
        configured_n_steps = int(
            train_config.get(
                'local_waypoint_n_steps',
                train_config.get('n_steps', 2048),
            )
        )
        gamma = float(
            train_config.get(
                'local_waypoint_gamma',
                float(train_config.get('gamma', 0.99))
                ** int(LOCAL_WAYPOINT_HOLD_STEPS),
            )
        )
    else:
        configured_n_steps = int(train_config.get('n_steps', 2048))
        gamma = float(train_config.get('gamma', 0.99))
    n_steps = min(configured_n_steps, args.total_timesteps)
    batch_size = _effective_batch_size(
        n_steps, int(train_config.get('batch_size', 64))
    )
    policy = str(train_config.get('policy', 'MlpPolicy'))
    device = str(train_config.get('device', 'cpu'))

    model = PPO(
        policy,
        env,
        learning_rate=float(train_config.get('learning_rate', 3e-4)),
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=int(train_config.get('n_epochs', 10)),
        gamma=gamma,
        gae_lambda=float(train_config.get('gae_lambda', 0.95)),
        clip_range=float(train_config.get('clip_range', 0.2)),
        seed=args.seed,
        device=device,
        verbose=1,
    )
    model.set_logger(configure(str(run_log_dir), ['stdout', 'csv']))
    model.learn(total_timesteps=args.total_timesteps)

    model.save(model_path)
    physical_low = [float(sim_config['v_limits'][0]), float(sim_config['omega_limits'][0])]
    physical_high = [float(sim_config['v_limits'][1]), float(sim_config['omega_limits'][1])]
    manifest = {
        'mode': args.mode,
        'world': args.world,
        'seed': args.seed,
        'total_timesteps': args.total_timesteps,
        'actual_timesteps': int(model.num_timesteps),
        'model_path': str(model_path.resolve()),
        'model_sha256': sha256_file(model_path),
        'log_dir': str(run_log_dir.resolve()),
        'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
        'git_commit': _get_git_commit(),
        'python_version': platform.python_version(),
        'observation_dim': int(np.prod(env.observation_space.shape)),
        'observation_contract': PPO_OBSERVATION_CONTRACT,
        'action_dim': int(np.prod(env.action_space.shape)),
        'policy_action_parameterization': str(args.policy_action_parameterization),
        'physical_action_bounds': [physical_low, physical_high],
        'sim_config_path': str(sim_config_path.resolve()),
        'sim_config_sha256': sha256_file(sim_config_path),
        'mpc_config_path': str(mpc_config_path.resolve()),
        'mpc_config_sha256': sha256_file(mpc_config_path),
        'reward_shaping': {
            'correction_penalty_weight': float(args.correction_penalty_weight),
            'correction_rate_threshold': float(args.correction_rate_threshold),
        },
        'dependencies': {
            'stable_baselines3': stable_baselines3.__version__,
            'torch': torch.__version__,
            'gymnasium': gymnasium.__version__,
            'numpy': np.__version__,
        },
        'ppo': {
            'policy': policy,
            'learning_rate': float(
                train_config.get('learning_rate', 3e-4)
            ),
            'n_steps': n_steps,
            'batch_size': batch_size,
            'n_epochs': int(train_config.get('n_epochs', 10)),
            'gamma': gamma,
            'gae_lambda': float(train_config.get('gae_lambda', 0.95)),
            'clip_range': float(train_config.get('clip_range', 0.2)),
            'device': device,
        },
    }
    if args.policy_action_parameterization == 'local_waypoint':
        manifest.update(
            {
                'waypoint_action_contract': LOCAL_WAYPOINT_ACTION_CONTRACT,
                'waypoint_integration_contract': LOCAL_WAYPOINT_INTEGRATION_CONTRACT,
                'waypoint_distance_limits_m': [
                    float(value) for value in LOCAL_WAYPOINT_DISTANCE_LIMITS_M
                ],
                'waypoint_bearing_limits_rad': [
                    -float(LOCAL_WAYPOINT_BEARING_LIMIT_RAD),
                    float(LOCAL_WAYPOINT_BEARING_LIMIT_RAD),
                ],
                'policy_action_bounds': [[-1.0, -1.0], [1.0, 1.0]],
                'waypoint_hold_steps': int(LOCAL_WAYPOINT_HOLD_STEPS),
            }
        )

    with manifest_path.open('w', encoding='utf-8') as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write('\n')

    print(f'mode={args.mode}')
    print(f'world={args.world}')
    print(f'total_timesteps={args.total_timesteps}')
    print(f'model_path={model_path}')
    print(f'manifest_path={manifest_path}')
    print(f'log_dir={run_log_dir}')
    env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
