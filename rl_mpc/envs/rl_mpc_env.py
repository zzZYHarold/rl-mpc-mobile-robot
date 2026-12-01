'''Gymnasium wrappers used by PPO controllers.'''

from __future__ import annotations

from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any

import gymnasium as gym
import numpy as np

from rl_mpc.controllers.mpc_controller import SamplingMPCController
from rl_mpc.controllers.rl_mpc_controller import RLMPCController
from rl_mpc.envs.mobile_robot_env import MobileRobotEnv


RL_MODES = ('rl_only', 'rl_mpc')
POLICY_ACTION_PARAMETERIZATIONS = ('physical', 'normalized_affine', 'local_waypoint')
NORMALIZED_POLICY_LOW = np.array([-1.0, -1.0], dtype=np.float32)
NORMALIZED_POLICY_HIGH = np.array([1.0, 1.0], dtype=np.float32)
PHYSICAL_ACTION_LOW = np.array([0.0, -1.5], dtype=np.float32)
PHYSICAL_ACTION_HIGH = np.array([0.6, 1.5], dtype=np.float32)
PPO_MPC_CORRECTION_SCALES = np.array([0.6, 1.5], dtype=float)
LOCAL_WAYPOINT_ACTION_CONTRACT = 'body_polar_waypoint_v1'
LOCAL_WAYPOINT_INTEGRATION_CONTRACT = 'proposal_guidance_global_goal_v1'
LOCAL_WAYPOINT_DISTANCE_LIMITS_M = (0.6, 1.8)
LOCAL_WAYPOINT_BEARING_LIMIT_RAD = float(np.pi / 2.0)
LOCAL_WAYPOINT_HOLD_STEPS = 5


def validate_local_waypoint_manifest_contract(
    manifest: Mapping[str, object],
) -> None:
    """Require a checkpoint manifest to match the fixed waypoint decoder."""
    try:
        hold_steps = int(manifest.get("waypoint_hold_steps", -1))
    except (TypeError, ValueError) as error:
        raise ValueError("local-waypoint manifest contract mismatch") from error
    if (
        manifest.get("waypoint_action_contract")
        != LOCAL_WAYPOINT_ACTION_CONTRACT
        or manifest.get("waypoint_integration_contract")
        != LOCAL_WAYPOINT_INTEGRATION_CONTRACT
        or hold_steps != LOCAL_WAYPOINT_HOLD_STEPS
    ):
        raise ValueError("local-waypoint manifest contract mismatch")

    distance_limits = np.asarray(
        manifest.get("waypoint_distance_limits_m"), dtype=float
    )
    bearing_limits = np.asarray(
        manifest.get("waypoint_bearing_limits_rad"), dtype=float
    )
    if (
        distance_limits.shape != (2,)
        or bearing_limits.shape != (2,)
        or not np.all(np.isfinite(distance_limits))
        or not np.all(np.isfinite(bearing_limits))
        or not np.allclose(
            distance_limits,
            np.asarray(LOCAL_WAYPOINT_DISTANCE_LIMITS_M, dtype=float),
        )
        or not np.allclose(
            bearing_limits,
            [-LOCAL_WAYPOINT_BEARING_LIMIT_RAD, LOCAL_WAYPOINT_BEARING_LIMIT_RAD],
        )
    ):
        raise ValueError("local-waypoint manifest geometry limits mismatch")

    policy_bounds = np.asarray(manifest.get("policy_action_bounds"), dtype=float)
    if policy_bounds.shape != (2, 2) or not np.allclose(
        policy_bounds,
        [NORMALIZED_POLICY_LOW, NORMALIZED_POLICY_HIGH],
    ):
        raise ValueError("local-waypoint manifest policy bounds mismatch")


def normalized_policy_to_physical(
    action: np.ndarray | Sequence[float],
    *,
    clip: bool = True,
    physical_low: np.ndarray | Sequence[float] = PHYSICAL_ACTION_LOW,
    physical_high: np.ndarray | Sequence[float] = PHYSICAL_ACTION_HIGH,
) -> np.ndarray:
    '''Map normalized policy coordinates affinely into physical [v, omega].'''
    values = np.asarray(action, dtype=float)
    low = np.asarray(physical_low, dtype=float)
    high = np.asarray(physical_high, dtype=float)
    if values.shape != (2,):
        raise ValueError('normalized policy action must have shape (2,)')
    if low.shape != (2,) or high.shape != (2,) or np.any(high <= low):
        raise ValueError('physical action bounds must be increasing two-axis vectors')
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
        raise ValueError('normalized policy action and physical bounds must be finite')
    if clip:
        values = np.clip(values, NORMALIZED_POLICY_LOW, NORMALIZED_POLICY_HIGH)
    return low + 0.5 * (values + 1.0) * (high - low)


def normalized_policy_to_local_waypoint(
    action: np.ndarray | Sequence[float],
    state: np.ndarray | Sequence[float],
    *,
    clip: bool = True,
    distance_limits_m: tuple[float, float] = LOCAL_WAYPOINT_DISTANCE_LIMITS_M,
    bearing_limit_rad: float = LOCAL_WAYPOINT_BEARING_LIMIT_RAD,
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized PPO output to body- and world-frame local waypoints."""
    values = np.asarray(action, dtype=float)
    state_array = np.asarray(state, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError('local waypoint policy action must be finite with shape (2,)')
    if state_array.shape[0] < 3 or not np.all(np.isfinite(state_array[:3])):
        raise ValueError('robot state must contain finite [x, y, theta]')
    d_min, d_max = (float(value) for value in distance_limits_m)
    bearing_limit = float(bearing_limit_rad)
    if (
        not np.isfinite(d_min)
        or not np.isfinite(d_max)
        or d_min <= 0.0
        or d_max <= d_min
        or not np.isfinite(bearing_limit)
        or bearing_limit <= 0.0
        or bearing_limit > np.pi
    ):
        raise ValueError('local waypoint limits are invalid')
    if clip:
        values = np.clip(values, NORMALIZED_POLICY_LOW, NORMALIZED_POLICY_HIGH)
    distance_m = d_min + 0.5 * (float(values[0]) + 1.0) * (d_max - d_min)
    bearing_rad = float(values[1]) * bearing_limit
    waypoint_body = np.array(
        [
            distance_m * np.cos(bearing_rad),
            distance_m * np.sin(bearing_rad),
        ],
        dtype=float,
    )
    theta = float(state_array[2])
    cosine = np.cos(theta)
    sine = np.sin(theta)
    waypoint_world = np.array(
        [
            float(state_array[0]) + cosine * waypoint_body[0] - sine * waypoint_body[1],
            float(state_array[1]) + sine * waypoint_body[0] + cosine * waypoint_body[1],
        ],
        dtype=float,
    )
    return waypoint_body, waypoint_world


class NormalizedPolicyActionEnv(gym.Wrapper):
    '''Expose symmetric policy bounds while preserving physical env semantics.'''

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        low = np.asarray(env.action_space.low, dtype=float)
        high = np.asarray(env.action_space.high, dtype=float)
        if low.shape != (2,) or high.shape != (2,):
            raise ValueError('normalized action wrapper requires a two-axis Box')
        if np.any(high <= low) or not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError('wrapped physical action bounds must be finite and increasing')
        self.physical_action_low = low.copy()
        self.physical_action_high = high.copy()
        self.action_space = gym.spaces.Box(
            low=NORMALIZED_POLICY_LOW.copy(),
            high=NORMALIZED_POLICY_HIGH.copy(),
            dtype=np.float32,
        )

    def step(
        self, action: np.ndarray | Sequence[float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        policy_action = np.asarray(action, dtype=float)
        if policy_action.shape != (2,) or not np.all(np.isfinite(policy_action)):
            raise ValueError('normalized policy action must be finite with shape (2,)')
        clipped = np.clip(
            policy_action, NORMALIZED_POLICY_LOW, NORMALIZED_POLICY_HIGH
        ).astype(float)
        physical = normalized_policy_to_physical(
            clipped, clip=False,
            physical_low=self.physical_action_low,
            physical_high=self.physical_action_high,
        )
        observation, reward, terminated, truncated, info = self.env.step(physical)
        info = dict(info)
        info['policy_action_normalized'] = clipped.copy()
        info['mapped_physical_action'] = physical.copy()
        return observation, reward, terminated, truncated, info

class TrainingWorldDistributionEnv(gym.Wrapper):
    '''Select a training world independently at every episode reset.

    The selector owns a RNG stream separate from the wrapped environment. A
    seeded reset reinitializes both streams; subsequent unseeded resets preserve
    the established map/controller RNG behavior while drawing a fresh world.
    '''

    def __init__(
        self,
        env: gym.Env,
        world_weights: Mapping[str, float],
        *,
        capture_step_metrics: bool = False,
    ) -> None:
        super().__init__(env)
        if not world_weights:
            raise ValueError('world_weights must not be empty')
        names = tuple(str(name) for name in world_weights)
        unsupported = sorted(set(names) - {'simple', 'random', 'hard'})
        if unsupported:
            raise ValueError(f'unsupported training worlds: {unsupported}')
        weights = np.asarray(
            [float(world_weights[name]) for name in names], dtype=float
        )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError('world weights must be finite and positive')
        self.world_names = names
        self.world_probabilities = weights / float(np.sum(weights))
        self._world_rng = np.random.default_rng(0)
        self.selected_world = names[0]
        self.episode_index = -1
        self.training_history: list[dict[str, Any]] = []
        self.training_step_history: list[dict[str, Any]] = []
        self.capture_step_metrics = bool(capture_step_metrics)
        self._episode_return = 0.0
        self._environment_return = 0.0
        self._correction_penalty_total = 0.0
        self._correction_magnitude_sum = 0.0
        self._correction_sq_sum = 0.0
        self._correction_triggered_steps = 0
        self._correction_steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            selector_seed = np.random.SeedSequence([int(seed), 0x35574449])
            self._world_rng = np.random.default_rng(selector_seed)
            self.episode_index = -1
        self.episode_index += 1
        self._episode_return = 0.0
        self._environment_return = 0.0
        self._correction_penalty_total = 0.0
        self._correction_magnitude_sum = 0.0
        self._correction_sq_sum = 0.0
        self._correction_triggered_steps = 0
        self._correction_steps = 0
        selected_index = int(
            self._world_rng.choice(
                len(self.world_names), p=self.world_probabilities
            )
        )
        self.selected_world = self.world_names[selected_index]
        reset_options = dict(options or {})
        reset_options['world'] = self.selected_world
        observation, info = self.env.reset(seed=seed, options=reset_options)
        info = dict(info)
        self.training_history.append({
            'training_episode_index': self.episode_index,
            'world': self.selected_world,
            'map_hash': str(info.get('map_hash', '')),
            'world_seed': info.get('world_seed', ''),
            'completed': False,
            'status': 'incomplete',
        })
        info.update({
            'training_world': self.selected_world,
            'training_episode_index': self.episode_index,
            'training_world_distribution': ','.join(
                f'{name}:{probability:.12g}'
                for name, probability in zip(
                    self.world_names, self.world_probabilities
                )
            ),
        })
        return observation, info

    def step(
        self, action: np.ndarray | Sequence[float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._episode_return += float(reward)
        info = dict(info)
        environment_reward = float(info.get('environment_reward', reward))
        correction_penalty = float(info.get('ppo_mpc_correction_penalty', 0.0))
        self._environment_return += environment_reward
        self._correction_penalty_total += correction_penalty
        if 'ppo_mpc_correction_magnitude' in info:
            magnitude = float(info['ppo_mpc_correction_magnitude'])
            correction_sq = float(info['ppo_mpc_correction_sq'])
            triggered = bool(info['ppo_mpc_correction_triggered'])
            self._correction_magnitude_sum += magnitude
            self._correction_sq_sum += correction_sq
            self._correction_triggered_steps += int(triggered)
            self._correction_steps += 1
            if self.capture_step_metrics:
                self.training_step_history.append({
                    'training_episode_index': self.episode_index,
                    'training_world': self.selected_world,
                    'episode_step': int(info.get('steps', self._correction_steps)),
                    'environment_reward': environment_reward,
                    'shaped_reward': float(reward),
                    'ppo_mpc_correction_sq': correction_sq,
                    'ppo_mpc_correction_magnitude': magnitude,
                    'ppo_mpc_correction_penalty': correction_penalty,
                    'ppo_mpc_correction_triggered': triggered,
                    'terminated': bool(terminated),
                    'truncated': bool(truncated),
                })
        correction_denominator = max(self._correction_steps, 1)
        self.training_history[-1].update({
            'steps': int(info.get('steps', self._correction_steps)),
            'episode_return': self._episode_return,
            'environment_return': self._environment_return,
            'correction_penalty_total': self._correction_penalty_total,
            'ppo_mpc_correction_mean': (
                self._correction_magnitude_sum / correction_denominator
            ),
            'ppo_mpc_correction_sq_mean': (
                self._correction_sq_sum / correction_denominator
            ),
            'ppo_mpc_correction_rate': (
                self._correction_triggered_steps / correction_denominator
            ),
            'ppo_mpc_correction_steps': self._correction_steps,
        })
        info['training_world'] = self.selected_world
        info['training_episode_index'] = self.episode_index
        if terminated or truncated:
            status = (
                'success' if info.get('success')
                else 'collision' if info.get('collision')
                else 'timeout'
            )
            self.training_history[-1].update({
                'completed': True,
                'status': status,
                'steps': int(info.get('steps', 0)),
                'episode_return': self._episode_return,
            })
        return observation, reward, terminated, truncated, info


class WaypointMPCEnv(gym.Wrapper):
    """Run a continuous high-level PPO waypoint policy over Sampling MPC.

    PPO selects a body-polar local reference. The corresponding world-frame
    waypoint guides the Sampling MPC proposal distribution for several low-level
    cycles, while the MPC rollout cost always retains the true global goal.
    """

    def __init__(
        self,
        env: gym.Env,
        mpc_config: dict[str, Any],
    ) -> None:
        super().__init__(env)
        base = self.base_env
        self.controller = SamplingMPCController(
            mpc_config, robot_radius=float(base.robot_radius)
        )
        self.action_space = gym.spaces.Box(
            low=NORMALIZED_POLICY_LOW.copy(),
            high=NORMALIZED_POLICY_HIGH.copy(),
            dtype=np.float32,
        )

    @property
    def base_env(self) -> Any:
        return self.env.unwrapped

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        reset_options = dict(options or {})
        controller_seed = reset_options.pop('controller_seed', seed)
        self.controller.reset(seed=controller_seed)
        observation, info = self.env.reset(seed=seed, options=reset_options or None)
        info = dict(info)
        info['controller_seed'] = (
            int(controller_seed) if controller_seed is not None else ''
        )
        info['controller_seed_applicable'] = True
        return observation, info

    def step(
        self, action: np.ndarray | Sequence[float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        base = self.base_env
        policy_action = np.asarray(action, dtype=float)
        if policy_action.shape != (2,) or not np.all(np.isfinite(policy_action)):
            raise ValueError('local waypoint policy action must be finite with shape (2,)')
        clipped = np.clip(
            policy_action, NORMALIZED_POLICY_LOW, NORMALIZED_POLICY_HIGH
        ).astype(float)
        waypoint_body, waypoint_world = normalized_policy_to_local_waypoint(
            clipped, base.state, clip=False
        )

        global_goal = np.asarray(base.goal, dtype=float)
        goal_delta = global_goal - np.asarray(base.state[:2], dtype=float)
        goal_distance = float(np.linalg.norm(goal_delta))
        waypoint_distance = float(np.linalg.norm(waypoint_world - base.state[:2]))
        if goal_distance < waypoint_distance and goal_distance > 1e-12:
            waypoint_world = global_goal.copy()
            theta = float(base.state[2])
            cosine = np.cos(theta)
            sine = np.sin(theta)
            waypoint_delta = waypoint_world - np.asarray(base.state[:2], dtype=float)
            waypoint_body = np.array(
                [
                    cosine * waypoint_delta[0] + sine * waypoint_delta[1],
                    -sine * waypoint_delta[0] + cosine * waypoint_delta[1],
                ],
                dtype=float,
            )

        total_reward = 0.0
        total_solve_time_ms = 0.0
        substeps = 0
        terminated = False
        truncated = False
        observation: np.ndarray | None = None
        info: dict[str, Any] = {}
        safe_action = np.zeros(2, dtype=float)
        hard_safety_gate_applied = False

        for _ in range(LOCAL_WAYPOINT_HOLD_STEPS):
            if hasattr(base, 'gateway_applied_command'):
                self.controller.set_prediction_applied_command_feedback(
                    np.asarray(base.gateway_applied_command, dtype=float)
                )
            solve_start = perf_counter()
            safe_action = self.controller.control_guided_by_waypoint(
                base.state,
                global_goal,
                waypoint_world,
                base.obstacles,
                base.bounds,
            )
            total_solve_time_ms += (perf_counter() - solve_start) * 1000.0
            if self.controller.last_hard_safety_immediate_stop_required:
                immediate_stop = getattr(base, 'apply_immediate_stop', None)
                if not callable(immediate_stop):
                    raise RuntimeError('simulation plant does not implement immediate stop')
                immediate_stop()
                safe_action = np.zeros(2, dtype=float)
            hard_safety_gate_applied = (
                hard_safety_gate_applied
                or bool(self.controller.last_hard_safety_gate_applied)
            )
            observation, reward, terminated, truncated, info = self.env.step(safe_action)
            total_reward += float(reward)
            substeps += 1
            if terminated or truncated:
                break

        if observation is None:
            raise RuntimeError('local waypoint hold loop executed zero substeps')
        info = dict(info)
        info.update(
            {
                'policy_action_normalized': clipped.copy(),
                'waypoint_action_contract': LOCAL_WAYPOINT_ACTION_CONTRACT,
                'waypoint_integration_contract': LOCAL_WAYPOINT_INTEGRATION_CONTRACT,
                'waypoint_hold_steps_executed': substeps,
                'waypoint_body_xy_m': waypoint_body.copy(),
                'waypoint_world_xy_m': waypoint_world.copy(),
                'filtered_action': safe_action.copy(),
                'executed_action': np.asarray(
                    info.get('applied_action', safe_action), dtype=float
                ).copy(),
                'mpc_solve_time_ms': total_solve_time_ms,
                'environment_reward': total_reward,
                'hard_safety_gate_applied': hard_safety_gate_applied,
                'hard_safety_current_clearance_m': float(
                    self.controller.last_hard_safety_current_clearance_m
                ),
                'hard_safety_next_clearance_m': float(
                    self.controller.last_hard_safety_next_clearance_m
                ),
            }
        )
        return observation, total_reward, terminated, truncated, info


class RLMPCEnv(gym.Wrapper):
    '''Interpret policy actions as references filtered by Sampling MPC.

    The wrapped environment must expose the mobile-robot control contract used
    by the 2D and MuJoCo environments: state, goal, obstacles, bounds, and
    robot_radius.
    '''

    def __init__(
        self,
        env: gym.Env,
        mpc_config: dict[str, Any],
        *,
        correction_penalty_weight: float = 0.0,
        correction_rate_threshold: float = 0.1,
    ) -> None:
        super().__init__(env)
        penalty_weight = float(correction_penalty_weight)
        rate_threshold = float(correction_rate_threshold)
        if not np.isfinite(penalty_weight) or penalty_weight < 0.0:
            raise ValueError('correction_penalty_weight must be finite and non-negative')
        if not np.isfinite(rate_threshold) or rate_threshold < 0.0:
            raise ValueError('correction_rate_threshold must be finite and non-negative')
        self.correction_penalty_weight = penalty_weight
        self.correction_rate_threshold = rate_threshold
        base = self.base_env
        self.controller = RLMPCController(
            mpc_config, robot_radius=float(base.robot_radius)
        )
        self.correction_scales = np.array(
            [
                max(abs(self.controller.v_min), abs(self.controller.v_max), 1e-9),
                max(abs(self.controller.omega_min), abs(self.controller.omega_max), 1e-9),
            ],
            dtype=float,
        )

    @property
    def base_env(self) -> Any:
        return self.env.unwrapped

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        reset_options = dict(options or {})
        controller_seed = reset_options.pop('controller_seed', seed)
        self.controller.reset(seed=controller_seed)
        observation, info = self.env.reset(seed=seed, options=reset_options or None)
        info = dict(info)
        info['controller_seed'] = int(controller_seed) if controller_seed is not None else ''
        info['controller_seed_applicable'] = True
        return observation, info

    def step(
        self, action: np.ndarray | Sequence[float]
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        base = self.base_env
        if hasattr(base, 'gateway_applied_command'):
            self.controller.set_prediction_applied_command_feedback(
                np.asarray(base.gateway_applied_command, dtype=float)
            )
        solve_start = perf_counter()
        safe_action = self.controller.filter(
            base.state,
            base.goal,
            base.obstacles,
            base.bounds,
            action,
        )
        solve_time_ms = (perf_counter() - solve_start) * 1000.0
        if self.controller.last_hard_safety_immediate_stop_required:
            immediate_stop = getattr(base, "apply_immediate_stop", None)
            if not callable(immediate_stop):
                raise RuntimeError(
                    "simulation plant does not implement immediate stop"
                )
            immediate_stop()
            safe_action = np.zeros(2, dtype=float)
        observation, reward, terminated, truncated, info = self.env.step(
            safe_action
        )
        reference_action = self.controller.last_reference_action.copy()
        normalized_delta = (reference_action - safe_action) / self.correction_scales
        correction_sq = float(np.dot(normalized_delta, normalized_delta))
        correction_magnitude = float(np.sqrt(correction_sq))
        correction_penalty = self.correction_penalty_weight * correction_sq
        shaped_reward = (
            reward
            if self.correction_penalty_weight == 0.0
            else float(reward) - correction_penalty
        )
        info = dict(info)
        info.update(
            {
                'reference_action': reference_action,
                'filtered_action': safe_action.copy(),
                'executed_action': np.asarray(
                    info.get('applied_action', safe_action), dtype=float
                ).copy(),
                'mpc_solve_time_ms': solve_time_ms,
                'environment_reward': float(reward),
                'ppo_mpc_correction_sq': correction_sq,
                'ppo_mpc_correction_magnitude': correction_magnitude,
                'ppo_mpc_correction_penalty': correction_penalty,
                'ppo_mpc_correction_triggered': (
                    correction_magnitude >= self.correction_rate_threshold
                ),
                'hard_safety_gate_applied': bool(self.controller.last_hard_safety_gate_applied),
                'hard_safety_current_clearance_m': float(self.controller.last_hard_safety_current_clearance_m),
                'hard_safety_next_clearance_m': float(self.controller.last_hard_safety_next_clearance_m),
            }
        )
        return observation, shaped_reward, terminated, truncated, info


def make_rl_env(
    mode: str,
    sim_config: dict[str, Any],
    mpc_config: dict[str, Any],
    world: str = 'random',
    world_weights: Mapping[str, float] | None = None,
    correction_penalty_weight: float = 0.0,
    correction_rate_threshold: float = 0.1,
    capture_step_metrics: bool = False,
    policy_action_parameterization: str = 'physical',
) -> gym.Env:
    '''Create a direct-action or MPC-filtered Phase 3 environment.'''
    if mode not in RL_MODES:
        raise ValueError(f'mode must be one of {RL_MODES}, got {mode!r}')
    if policy_action_parameterization not in POLICY_ACTION_PARAMETERIZATIONS:
        raise ValueError(
            f'policy_action_parameterization must be one of {POLICY_ACTION_PARAMETERIZATIONS}'
        )
    if policy_action_parameterization == 'local_waypoint' and mode != 'rl_mpc':
        raise ValueError('local_waypoint action parameterization requires rl_mpc mode')
    if (
        policy_action_parameterization == 'local_waypoint'
        and float(correction_penalty_weight) != 0.0
    ):
        raise ValueError(
            'local_waypoint does not use PPO-vs-MPC correction penalty'
        )
    env: gym.Env = MobileRobotEnv(sim_config, world=world)
    if mode == 'rl_mpc':
        if policy_action_parameterization == 'local_waypoint':
            env = WaypointMPCEnv(env, mpc_config)
        else:
            env = RLMPCEnv(
                env,
                mpc_config,
                correction_penalty_weight=correction_penalty_weight,
                correction_rate_threshold=correction_rate_threshold,
            )
    if policy_action_parameterization == 'normalized_affine':
        env = NormalizedPolicyActionEnv(env)
    if world_weights is not None:
        env = TrainingWorldDistributionEnv(
            env,
            world_weights,
            capture_step_metrics=capture_step_metrics,
        )
    return env
