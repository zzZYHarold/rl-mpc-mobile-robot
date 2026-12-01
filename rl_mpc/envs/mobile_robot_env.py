"""Gymnasium-compatible 2D kinematic mobile-robot environment."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_mpc.envs.world_generator import (
    CircleObstacle,
    WORLD_NAMES,
    build_world_record,
    generate_random_world,
    obstacles_from_config,
)
from rl_mpc.sensors.lidar import Lidar2D
from rl_mpc.utils.geometry import wrap_angle
from rl_mpc.utils.observation import body_relative_goal


class MobileRobotEnv(gym.Env):
    """A lightweight continuous-control world for MPC and future RL work."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any], world: str = "simple") -> None:
        super().__init__()
        if world not in WORLD_NAMES:
            raise ValueError(f"world must be one of {WORLD_NAMES}, got {world!r}")
        self.config = config
        self.world = world
        self.active_world = world
        self.dt = float(config.get("dt", 0.1))
        self.map_size = float(config.get("map_size", 8.0))
        self.bounds = (-self.map_size / 2.0, self.map_size / 2.0, -self.map_size / 2.0, self.map_size / 2.0)
        self.robot_radius = float(config.get("robot_radius", 0.18))
        footprint = dict(config.get("robot_footprint", {}))
        self.robot_footprint_type = str(footprint.get("type", "circle"))
        if self.robot_footprint_type not in {"circle", "rectangle"}:
            raise ValueError("robot_footprint.type must be circle or rectangle")
        self.robot_half_length = 0.0
        self.robot_half_width = 0.0
        if self.robot_footprint_type == "rectangle":
            length = float(footprint.get("length_m", 0.0))
            width = float(footprint.get("width_m", 0.0))
            margin = float(footprint.get("margin_m", 0.0))
            if not all(np.isfinite(v) and v >= 0.0 for v in (length, width, margin)) or length <= 0.0 or width <= 0.0:
                raise ValueError("rectangle robot footprint must have positive finite dimensions")
            self.robot_half_length = 0.5 * length + margin
            self.robot_half_width = 0.5 * width + margin
        self.goal_tolerance = float(config.get("goal_tolerance", 0.30))
        self.max_steps = int(config.get("max_steps", 350))
        self.v_limits = tuple(float(v) for v in config.get("v_limits", [0.0, 0.6]))
        self.execution_v_limits = tuple(
            float(v) for v in config.get("execution_v_limits", self.v_limits)
        )
        self.omega_limits = tuple(float(v) for v in config.get("omega_limits", [-1.5, 1.5]))
        if (
            len(self.v_limits) != 2
            or len(self.execution_v_limits) != 2
            or not all(np.isfinite(value) for value in (*self.v_limits, *self.execution_v_limits))
            or self.v_limits[0] >= self.v_limits[1]
            or self.execution_v_limits[0] >= self.execution_v_limits[1]
            or self.execution_v_limits[0] > self.v_limits[0]
            or self.execution_v_limits[1] < self.v_limits[1]
        ):
            raise ValueError("linear action and execution limits are invalid")
        self.v_scale = max(abs(self.v_limits[1]), 1e-9)
        self.omega_scale = max(abs(self.omega_limits[0]), abs(self.omega_limits[1]), 1e-9)
        self.start = np.asarray(config.get("start", [-3.0, -3.0, np.pi / 4.0]), dtype=float)
        self.goal = np.asarray(config.get("goal", [3.0, 3.0]), dtype=float)
        self.simple_obstacles = obstacles_from_config(config.get("obstacles", []))
        self.obstacles = list(self.simple_obstacles)
        self.world_record = build_world_record(
            self.config, "simple", rng=np.random.default_rng(0),
            world_seed=None, start=self.start, goal=self.goal,
            obstacles=self.simple_obstacles,
        )
        self.lidar = Lidar2D(
            num_rays=int(config.get("lidar_num_rays", 32)),
            max_range=float(config.get("lidar_max_range", 3.0)),
        )

        noise_config = config.get("noise", {})
        self.lidar_noise_std = float(noise_config.get("lidar_noise_std", 0.0))
        action_noise = noise_config.get("action_noise_std", [0.0, 0.0])
        if np.isscalar(action_noise):
            action_noise = [float(action_noise), float(action_noise)]
        self.action_noise_std = np.asarray(action_noise, dtype=float)
        self.action_delay_steps = int(noise_config.get("action_delay_steps", 0))
        self.command_slew = dict(config.get("command_slew", {})) or None
        self.actuator_model = dict(config.get("actuator_model", {})) or None
        if self.command_slew is not None:
            required = ("linear_acceleration_mps2", "linear_deceleration_mps2", "angular_acceleration_radps2")
            if any(key not in self.command_slew for key in required):
                raise ValueError("command_slew is incomplete")
            if any(not np.isfinite(float(self.command_slew[key])) or float(self.command_slew[key]) <= 0.0 for key in required):
                raise ValueError("command_slew rates must be finite and positive")
        if self.actuator_model is not None:
            required = ("v_state_decay", "v_command_gain", "omega_state_decay", "omega_command_gain")
            if any(key not in self.actuator_model for key in required):
                raise ValueError("actuator_model is incomplete")
            if any(not np.isfinite(float(self.actuator_model[key])) for key in required):
                raise ValueError("actuator_model values must be finite")
        if self.lidar_noise_std < 0.0:
            raise ValueError("lidar_noise_std must be non-negative")
        if self.action_noise_std.shape != (2,) or np.any(self.action_noise_std < 0.0):
            raise ValueError("action_noise_std must be a non-negative scalar or [v, omega]")
        if self.action_delay_steps < 0:
            raise ValueError("action_delay_steps must be non-negative")
        self._lidar_noise_rng = np.random.default_rng(0)
        self._action_noise_rng = np.random.default_rng(1)
        self._action_queue: deque[np.ndarray] = deque()

        reward_config = config.get("reward", {})
        self.progress_reward_weight = float(reward_config.get("progress", 10.0))
        self.step_penalty = float(reward_config.get("step", 0.01))
        self.angular_penalty_weight = float(reward_config.get("angular", 0.02))
        self.smoothness_penalty_weight = float(reward_config.get("smoothness", 0.01))
        self.success_reward = float(reward_config.get("success", 100.0))
        self.collision_penalty = float(reward_config.get("collision", 100.0))

        self.action_space = spaces.Box(
            low=np.array([self.v_limits[0], self.omega_limits[0]], dtype=np.float32),
            high=np.array([self.v_limits[1], self.omega_limits[1]], dtype=np.float32),
            dtype=np.float32,
        )
        # Phase 3 observation contract:
        # LiDAR -> [0, 1]; relative goal / map_size -> clipped [-1, 1];
        # current v / v_max -> [0, 1]; current omega / max|omega| -> [-1, 1].
        low = np.concatenate((np.zeros(self.lidar.num_rays, dtype=np.float32), np.array([-1.0, -1.0, 0.0, -1.0], dtype=np.float32)))
        high = np.ones(self.lidar.num_rays + 4, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.state = np.zeros(5, dtype=float)
        self.steps = 0
        self.path_length = 0.0
        self.min_clearance = np.inf
        self.control_energy_proxy = 0.0
        self._smoothness_total = 0.0
        self._previous_normalized_action = np.zeros(2, dtype=float)
        self._last_commanded_action = np.zeros(2, dtype=float)
        self._last_gateway_applied_command = np.zeros(2, dtype=float)
        self._last_applied_action = np.zeros(2, dtype=float)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # Noise uses independent streams so it cannot change map generation.
            lidar_seed, action_seed = np.random.SeedSequence(
                [int(seed), 0x524C4D50]
            ).spawn(2)
            self._lidar_noise_rng = np.random.default_rng(lidar_seed)
            self._action_noise_rng = np.random.default_rng(action_seed)
        options = options or {}
        requested_world = str(options.get("world", self.world))
        if requested_world not in WORLD_NAMES:
            raise ValueError(f"world must be one of {WORLD_NAMES}, got {requested_world!r}")
        self.active_world = requested_world

        self.goal = np.asarray(options.get("goal", self.goal), dtype=float)
        start = np.asarray(options.get("start", self.start), dtype=float)
        supplied_obstacles = None
        if "obstacles" in options:
            supplied: Sequence[CircleObstacle] | Sequence[Sequence[float]] = options["obstacles"]
            if all(isinstance(item, CircleObstacle) for item in supplied):
                supplied_obstacles = list(supplied)  # type: ignore[arg-type]
            else:
                supplied_obstacles = obstacles_from_config(supplied)
        self.world_record = build_world_record(
            self.config, self.active_world, rng=self.np_random,
            world_seed=seed, start=start, goal=self.goal,
            obstacles=supplied_obstacles,
        )
        self.start = np.asarray(self.world_record.start, dtype=float)
        self.goal = np.asarray(self.world_record.goal, dtype=float)
        self.obstacles = list(self.world_record.obstacles)
        start = self.start

        self.state = np.array([start[0], start[1], start[2], 0.0, 0.0], dtype=float)
        self.steps = 0
        self.path_length = 0.0
        self.min_clearance = self._clearance(self.state[:2], float(self.state[2]))
        self.control_energy_proxy = 0.0
        self._smoothness_total = 0.0
        self._previous_normalized_action = np.zeros(2, dtype=float)
        self._last_commanded_action = np.zeros(2, dtype=float)
        self._last_gateway_applied_command = np.zeros(2, dtype=float)
        self._last_applied_action = np.zeros(2, dtype=float)
        self._action_queue = deque(
            np.zeros(2, dtype=float) for _ in range(self.action_delay_steps)
        )
        return self._get_observation(), self._get_info(success=False, collision=False)

    def apply_immediate_stop(self) -> None:
        """Apply the simulation equivalent of gateway stop/disarm immediately."""
        self.state[3:5] = 0.0
        self._last_commanded_action[:] = 0.0
        self._last_gateway_applied_command[:] = 0.0
        self._last_applied_action[:] = 0.0
        self._action_queue = deque(
            np.zeros(2, dtype=float) for _ in range(self.action_delay_steps)
        )

    def step(self, action: np.ndarray | Sequence[float]) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_array = np.asarray(action, dtype=float)
        if action_array.shape != (2,):
            raise ValueError("action must have shape (2,) for [v_cmd, omega_cmd]")
        commanded_action = np.array(
            [
                np.clip(action_array[0], *self.execution_v_limits),
                np.clip(action_array[1], *self.omega_limits),
            ],
            dtype=float,
        )
        if self.action_delay_steps:
            self._action_queue.append(commanded_action.copy())
            delayed_action = self._action_queue.popleft()
        else:
            delayed_action = commanded_action
        applied_action = delayed_action.copy()
        if np.any(self.action_noise_std > 0.0):
            applied_action += self._action_noise_rng.normal(
                loc=0.0, scale=self.action_noise_std, size=2
            )
        applied_action[0] = np.clip(
            applied_action[0], *self.execution_v_limits
        )
        applied_action[1] = np.clip(applied_action[1], *self.omega_limits)
        target_command = applied_action.copy()
        gateway_applied = target_command
        if self.command_slew is not None:
            current = self._last_gateway_applied_command.copy()
            current_v = float(current[0])
            target_v = float(target_command[0])
            reversing = current_v * target_v < 0.0
            decelerating = abs(target_v) < abs(current_v) or reversing
            linear_rate = float(
                self.command_slew[
                    "linear_deceleration_mps2" if decelerating else "linear_acceleration_mps2"
                ]
            )
            linear_target = 0.0 if reversing else target_v
            gateway_applied = np.array([
                current_v + np.clip(linear_target - current_v, -linear_rate * self.dt, linear_rate * self.dt),
                float(current[1]) + np.clip(
                    float(target_command[1]) - float(current[1]),
                    -float(self.command_slew["angular_acceleration_radps2"]) * self.dt,
                    float(self.command_slew["angular_acceleration_radps2"]) * self.dt,
                ),
            ], dtype=float)
            gateway_applied[0] = np.clip(
                gateway_applied[0], *self.execution_v_limits
            )
            gateway_applied[1] = np.clip(gateway_applied[1], *self.omega_limits)
        actual_velocity = gateway_applied.copy()
        if self.actuator_model is not None:
            actual_velocity = np.array([
                float(self.actuator_model["v_state_decay"]) * float(self.state[3])
                + float(self.actuator_model["v_command_gain"]) * float(gateway_applied[0]),
                float(self.actuator_model["omega_state_decay"]) * float(self.state[4])
                + float(self.actuator_model["omega_command_gain"]) * float(gateway_applied[1]),
            ], dtype=float)
            actual_velocity[0] = np.clip(
                actual_velocity[0], *self.execution_v_limits
            )
            actual_velocity[1] = np.clip(actual_velocity[1], *self.omega_limits)
        self._last_commanded_action = commanded_action
        self._last_gateway_applied_command = gateway_applied.copy()
        self._last_applied_action = actual_velocity.copy()
        v, omega = (float(value) for value in actual_velocity)
        normalized_action = self._normalize_action(actual_velocity)
        action_delta_sq = float(np.sum((normalized_action - self._previous_normalized_action) ** 2))
        previous_goal_distance = float(np.linalg.norm(self.state[:2] - self.goal))
        x, y, theta = self.state[:3]
        next_x = x + v * np.cos(theta) * self.dt
        next_y = y + v * np.sin(theta) * self.dt
        next_theta = float(wrap_angle(theta + omega * self.dt))
        self.state = np.array([next_x, next_y, next_theta, v, omega], dtype=float)
        self.path_length += float(np.hypot(next_x - x, next_y - y))
        self.steps += 1
        self.control_energy_proxy += float(np.sum(normalized_action**2) * self.dt)
        self._smoothness_total += action_delta_sq
        self._previous_normalized_action = normalized_action
        self.min_clearance = min(
            self.min_clearance, self._clearance(self.state[:2], float(self.state[2]))
        )

        collision = self._has_collision(self.state[:2], float(self.state[2]))
        goal_distance = float(np.linalg.norm(self.state[:2] - self.goal))
        success = goal_distance <= self.goal_tolerance and not collision
        terminated = collision or success
        truncated = self.steps >= self.max_steps and not terminated
        progress = previous_goal_distance - goal_distance
        reward = (
            self.progress_reward_weight * progress
            - self.step_penalty
            - self.angular_penalty_weight * normalized_action[1] ** 2
            - self.smoothness_penalty_weight * action_delta_sq
        )
        if collision:
            reward -= self.collision_penalty
        elif success:
            reward += self.success_reward
        info = self._get_info(success=success, collision=collision)
        return self._get_observation(), float(reward), terminated, truncated, info

    def _generate_random_obstacles(self, world: str, start: np.ndarray) -> list[CircleObstacle]:
        defaults: dict[str, Any] = (
            {"num_obstacles": 4, "radius_range": [0.35, 0.65]}
            if world == "random"
            else {"num_obstacles": 7, "radius_range": [0.35, 0.60]}
        )
        legacy = self.config.get("random_world", {}) if world == "random" else {}
        world_config = {**defaults, **legacy, **self.config.get("worlds", {}).get(world, {})}
        return generate_random_world(
            rng=self.np_random,
            map_size=self.map_size,
            num_obstacles=int(world_config["num_obstacles"]),
            radius_range=tuple(float(v) for v in world_config["radius_range"]),
            start=(float(start[0]), float(start[1])),
            goal=(float(self.goal[0]), float(self.goal[1])),
            endpoint_clearance=float(world_config.get("endpoint_clearance", 0.75)),
            obstacle_clearance=float(world_config.get("obstacle_clearance", 0.15)),
            robot_radius=self.robot_radius,
            feasibility_clearance=float(world_config.get("feasibility_clearance", 0.05)),
            grid_resolution=float(world_config.get("grid_resolution", 0.10)),
            max_world_attempts=int(world_config.get("max_world_attempts", 200)),
        )

    def _get_observation(self) -> np.ndarray:
        lidar = self.lidar.scan(
            self.state[:3], self.obstacles, self.bounds, normalize=False
        )
        if self.lidar_noise_std > 0.0:
            lidar = lidar + self._lidar_noise_rng.normal(
                loc=0.0, scale=self.lidar_noise_std, size=lidar.shape
            )
        lidar = np.clip(lidar, 0.0, self.lidar.max_range) / self.lidar.max_range
        relative_goal = body_relative_goal(self.state, self.goal, self.map_size)
        normalized_velocity = np.array([
            np.clip(self.state[3] / self.v_scale, 0.0, 1.0),
            np.clip(self.state[4] / self.omega_scale, -1.0, 1.0),
        ])
        return np.concatenate((lidar, relative_goal, normalized_velocity)).astype(np.float32)

    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        linear = float(action[0])
        if linear >= 0.0:
            normalized_linear = linear / max(self.execution_v_limits[1], 1e-9)
        else:
            normalized_linear = linear / max(
                abs(self.execution_v_limits[0]), 1e-9
            )
        return np.array([
            np.clip(normalized_linear, -1.0, 1.0),
            np.clip(action[1] / self.omega_scale, -1.0, 1.0),
        ], dtype=float)

    @property
    def gateway_applied_command(self) -> np.ndarray:
        return self._last_gateway_applied_command.copy()

    def _clearance(self, position: np.ndarray, theta: float | None = None) -> float:
        x_min, x_max, y_min, y_max = self.bounds
        x, y = (float(value) for value in position)
        if self.robot_footprint_type == "circle":
            boundary_clearance = min(
                x - x_min - self.robot_radius, x_max - x - self.robot_radius,
                y - y_min - self.robot_radius, y_max - y - self.robot_radius,
            )
            obstacle_clearance = min(
                (float(np.linalg.norm(np.asarray(position, dtype=float) - obstacle.center))
                 - self.robot_radius - obstacle.radius for obstacle in self.obstacles),
                default=np.inf,
            )
            return float(min(boundary_clearance, obstacle_clearance))

        heading = float(self.state[2] if theta is None else theta)
        cosine, sine = float(np.cos(heading)), float(np.sin(heading))
        x_extent = abs(cosine) * self.robot_half_length + abs(sine) * self.robot_half_width
        y_extent = abs(sine) * self.robot_half_length + abs(cosine) * self.robot_half_width
        boundary_clearance = min(
            x - x_min - x_extent, x_max - x - x_extent,
            y - y_min - y_extent, y_max - y - y_extent,
        )
        obstacle_clearance = np.inf
        for obstacle in self.obstacles:
            dx = float(obstacle.x) - x
            dy = float(obstacle.y) - y
            local_x = cosine * dx + sine * dy
            local_y = -sine * dx + cosine * dy
            qx = abs(local_x) - self.robot_half_length
            qy = abs(local_y) - self.robot_half_width
            outside = float(np.hypot(max(qx, 0.0), max(qy, 0.0)))
            inside = min(max(qx, qy), 0.0)
            obstacle_clearance = min(
                obstacle_clearance, outside + inside - float(obstacle.radius)
            )
        return float(min(boundary_clearance, obstacle_clearance))

    def _has_collision(self, position: np.ndarray, theta: float | None = None) -> bool:
        return self._clearance(position, theta) <= 0.0

    def _get_info(self, success: bool, collision: bool) -> dict[str, Any]:
        elapsed_time = self.steps * self.dt
        timeout = self.steps >= self.max_steps and not success and not collision
        return {
            "world": self.active_world,
            "world_seed": self.world_record.world_seed,
            "map_hash": self.world_record.map_hash,
            "active_obstacle_count": self.world_record.active_obstacle_count,
            "obstacles": self.world_record.geometry_payload()["obstacles"],
            "success": success,
            "collision": collision,
            "timeout": timeout,
            "path_length": self.path_length,
            "steps": self.steps,
            "elapsed_time": elapsed_time,
            "time_to_goal": elapsed_time if success else None,
            "goal_distance": float(np.linalg.norm(self.state[:2] - self.goal)),
            "min_clearance": self.min_clearance,
            "control_energy_proxy": self.control_energy_proxy,
            "control_smoothness_proxy": self._smoothness_total / self.steps if self.steps else 0.0,
            "commanded_action": self._last_commanded_action.copy(),
            "gateway_applied_command": self._last_gateway_applied_command.copy(),
            "applied_action": self._last_applied_action.copy(),
        }
