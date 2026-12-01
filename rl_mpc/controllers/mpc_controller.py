"""Vectorized random-shooting MPC for circular-obstacle avoidance."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rl_mpc.controllers.pure_pursuit import PurePursuitController
from rl_mpc.envs.world_generator import CircleObstacle
from rl_mpc.utils.geometry import wrap_angle


class SamplingMPCController:
    """Sampling MPC with correlated controls, warm starts, and geometric costs."""

    _NOMINAL_INDEX = 0
    _WARM_START_INDEX = 1
    _STOP_INDEX = 2
    _TURN_DRIVE_INDEX = 3
    _GLOBAL_FALLBACK_INDEX = 4
    _MANEUVER_START_INDEX = 5
    _MANEUVER_COUNT = 22
    _RANDOM_START_INDEX = _MANEUVER_START_INDEX + _MANEUVER_COUNT

    def __init__(self, config: dict[str, Any], robot_radius: float = 0.18) -> None:
        self.horizon = int(config.get("horizon", 20))
        self.num_samples = int(config.get("num_samples", 1024))
        self.dt = float(config.get("dt", 0.1))
        self.v_min, self.v_max = (float(v) for v in config.get("v_limits", [0.0, 0.6]))
        self.omega_min, self.omega_max = (
            float(v) for v in config.get("omega_limits", [-1.5, 1.5])
        )
        prediction_v_limits = config.get("prediction_v_limits")
        prediction_omega_limits = config.get("prediction_omega_limits")
        self.prediction_v_limits = (
            None
            if prediction_v_limits is None
            else tuple(float(value) for value in prediction_v_limits)
        )
        self.prediction_omega_limits = (
            None
            if prediction_omega_limits is None
            else tuple(float(value) for value in prediction_omega_limits)
        )
        if self.prediction_v_limits is not None and (
            len(self.prediction_v_limits) != 2
            or self.prediction_v_limits[0] > self.prediction_v_limits[1]
        ):
            raise ValueError("prediction_v_limits must be an ordered pair")
        if self.prediction_omega_limits is not None and (
            len(self.prediction_omega_limits) != 2
            or self.prediction_omega_limits[0] > self.prediction_omega_limits[1]
        ):
            raise ValueError("prediction_omega_limits must be an ordered pair")
        actuator = config.get("prediction_actuator_model")
        self.prediction_actuator_model = None
        if actuator is not None:
            values = {
                "v_state_decay": float(actuator.get("v_state_decay", 0.0)),
                "v_command_gain": float(actuator.get("v_command_gain", 1.0)),
                "omega_state_decay": float(actuator.get("omega_state_decay", 0.0)),
                "omega_command_gain": float(actuator.get("omega_command_gain", 1.0)),
            }
            if (
                any(not np.isfinite(value) or value < 0.0 for value in values.values())
                or values["v_state_decay"] > 1.0
                or values["omega_state_decay"] > 1.0
            ):
                raise ValueError("prediction actuator model values are invalid")
            self.prediction_actuator_model = values
        command_slew = config.get("prediction_command_slew")
        self.prediction_command_slew = None
        if command_slew is not None:
            slew = {
                "linear_acceleration_mps2": float(
                    command_slew.get("linear_acceleration_mps2", 0.0)
                ),
                "linear_deceleration_mps2": float(
                    command_slew.get("linear_deceleration_mps2", 0.0)
                ),
                "angular_acceleration_radps2": float(
                    command_slew.get("angular_acceleration_radps2", 0.0)
                ),
            }
            if any(not np.isfinite(value) or value <= 0.0 for value in slew.values()):
                raise ValueError("prediction command slew values must be finite and positive")
            self.prediction_command_slew = slew
        self.v_noise = float(config.get("v_noise", 0.22))
        self.omega_noise = float(config.get("omega_noise", 0.9))
        self.control_hold = max(1, int(config.get("control_hold", 2)))
        self.prediction_step_durations_s = np.full(
            self.horizon, self.dt, dtype=float
        )
        prediction_timing = config.get("prediction_timing")
        if prediction_timing is not None:
            timing = dict(prediction_timing)
            near_steps = int(timing.get("near_steps", 0))
            minimum_travel_m = float(timing.get("minimum_travel_m", 0.0))
            minimum_turn_rad = float(timing.get("minimum_turn_rad", 0.0))
            max_far_dt_s = float(timing.get("max_far_dt_s", self.dt))
            if (
                near_steps < 0
                or near_steps >= self.horizon
                or not np.isfinite(minimum_travel_m)
                or minimum_travel_m < 0.0
                or not np.isfinite(minimum_turn_rad)
                or minimum_turn_rad < 0.0
                or not np.isfinite(max_far_dt_s)
                or max_far_dt_s < self.dt
            ):
                raise ValueError("prediction_timing configuration is invalid")

            prediction_v_max = (
                self.v_max
                if self.prediction_v_limits is None
                else max(float(self.prediction_v_limits[1]), 0.0)
            )
            prediction_omega_max = (
                max(abs(self.omega_min), abs(self.omega_max))
                if self.prediction_omega_limits is None
                else max(abs(float(value)) for value in self.prediction_omega_limits)
            )
            target_time_s = self.horizon * self.dt
            if minimum_travel_m > 0.0 and prediction_v_max > 1e-12:
                target_time_s = max(
                    target_time_s, minimum_travel_m / prediction_v_max
                )
            if minimum_turn_rad > 0.0 and prediction_omega_max > 1e-12:
                target_time_s = max(
                    target_time_s, minimum_turn_rad / prediction_omega_max
                )
            near_time_s = near_steps * self.dt
            far_steps = self.horizon - near_steps
            far_dt_s = max(
                self.dt,
                (target_time_s - near_time_s) / max(far_steps, 1),
            )
            far_dt_s = min(far_dt_s, max_far_dt_s)
            self.prediction_step_durations_s[near_steps:] = far_dt_s
        self.prediction_time_s = float(np.sum(self.prediction_step_durations_s))
        self.robot_radius = float(robot_radius)
        self.footprint_type = "circle"
        self.footprint_length_m = 2.0 * self.robot_radius
        self.footprint_width_m = 2.0 * self.robot_radius
        self.footprint_margin_m = 0.0
        footprint = config.get("robot_footprint")
        if footprint is not None:
            footprint_type = str(footprint.get("type", "circle")).lower()
            if footprint_type not in {"circle", "rectangle"}:
                raise ValueError("robot_footprint type must be 'circle' or 'rectangle'")
            if footprint_type == "rectangle":
                length_m = float(footprint.get("length_m", 0.0))
                width_m = float(footprint.get("width_m", 0.0))
                margin_m = float(footprint.get("margin_m", 0.0))
                if (
                    not np.isfinite(length_m)
                    or not np.isfinite(width_m)
                    or not np.isfinite(margin_m)
                    or length_m <= 0.0
                    or width_m <= 0.0
                    or margin_m < 0.0
                ):
                    raise ValueError("rectangle robot_footprint dimensions are invalid")
                self.footprint_type = "rectangle"
                self.footprint_length_m = length_m
                self.footprint_width_m = width_m
                self.footprint_margin_m = margin_m
        self.footprint_half_length_m = 0.5 * self.footprint_length_m + self.footprint_margin_m
        self.footprint_half_width_m = 0.5 * self.footprint_width_m + self.footprint_margin_m
        self.safety_margin = float(config.get("safety_margin", 0.22))
        self.hard_safety_buffer_m = float(config.get("hard_safety_buffer_m", 0.0))
        if (
            not np.isfinite(self.hard_safety_buffer_m)
            or self.hard_safety_buffer_m < 0.0
        ):
            raise ValueError("hard_safety_buffer_m must be finite and non-negative")
        self.last_hard_safety_gate_applied = False
        self.last_hard_safety_immediate_stop_required = False
        self.last_hard_safety_current_clearance_m = float("inf")
        self.last_hard_safety_next_clearance_m = float("inf")
        self.soft_obstacle_aggregation = str(
            config.get("soft_obstacle_aggregation", "sum")
        )
        if self.soft_obstacle_aggregation not in {"sum", "max"}:
            raise ValueError("soft_obstacle_aggregation must be 'sum' or 'max'")
        # Legacy MPC charged the full soft-clearance penalty at every prediction
        # step. Keep that behavior by default, but allow deployment to rescale
        # the per-step accumulation without changing the frozen obstacle weight
        # or hard-collision penalty.
        self.soft_obstacle_step_scale = float(
            config.get("soft_obstacle_step_scale", 1.0)
        )
        if (
            not np.isfinite(self.soft_obstacle_step_scale)
            or self.soft_obstacle_step_scale <= 0.0
        ):
            raise ValueError("soft_obstacle_step_scale must be finite and positive")

        # Explicit opt-in: archived configurations keep their original cost units.
        self.cost_profile = str(config.get("cost_profile", "legacy"))
        if self.cost_profile not in {"legacy", "normalized"}:
            raise ValueError("cost_profile must be legacy or normalized")
        self.smoothness_scales = np.ones(2, dtype=float)
        if self.cost_profile == "normalized":
            self.smoothness_scales = np.array([
                max(abs(self.v_min), abs(self.v_max), 1e-9),
                max(abs(self.omega_min), abs(self.omega_max), 1e-9),
            ])

        slowdown_time = config.get("goal_slowdown_time_s")
        slow_radius = 1.0
        if slowdown_time is not None:
            slowdown_time = float(slowdown_time)
            if not np.isfinite(slowdown_time) or slowdown_time <= 0.0:
                raise ValueError("goal_slowdown_time_s must be finite and positive")
            slow_radius = max(self.v_max * slowdown_time, 1e-6)

        weights = config.get("weights", {})
        self.goal_weight = float(weights.get("goal", 28.0))
        self.running_goal_weight = float(weights.get("running_goal", 0.5))
        self.heading_weight = float(weights.get("heading", 1.5))
        self.obstacle_weight = float(weights.get("obstacle", 900.0))
        self.collision_penalty = float(weights.get("collision", 1_000_000.0))
        self.control_weight = float(weights.get("control_effort", 0.05))
        self.smoothness_weight = float(weights.get("smoothness", 0.20))

        self.rng = np.random.default_rng(int(config.get("seed", 7)))
        self.goal_controller = PurePursuitController(
            max_speed=self.v_max,
            max_omega=max(abs(self.omega_min), abs(self.omega_max)),
            slow_radius=slow_radius,
        )
        self.previous_action = np.zeros(2, dtype=float)
        self.best_sequence: np.ndarray | None = None
        self.prediction_applied_command_feedback: np.ndarray | None = None

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.previous_action = np.zeros(2, dtype=float)
        self.best_sequence = None
        self.prediction_applied_command_feedback = None
        self.last_hard_safety_gate_applied = False
        self.last_hard_safety_immediate_stop_required = False
        self.last_hard_safety_current_clearance_m = float("inf")
        self.last_hard_safety_next_clearance_m = float("inf")

    def set_prediction_applied_command_feedback(self, command: np.ndarray) -> None:
        value = np.asarray(command, dtype=float)
        if value.shape != (2,) or not np.all(np.isfinite(value)):
            raise ValueError("prediction applied command feedback must be finite [v, omega]")
        self.prediction_applied_command_feedback = self._prediction_action(value).copy()

    def _prediction_initial_command_state(self) -> np.ndarray:
        if self.prediction_applied_command_feedback is not None:
            return self.prediction_applied_command_feedback.copy()
        return self._prediction_action(self.previous_action)

    def _prediction_step_dt(self, step: int) -> float:
        return float(self.prediction_step_durations_s[int(step)])

    def _prefix_steps_for_time_fraction(self, fraction: float) -> int:
        target_time_s = float(np.clip(fraction, 0.0, 1.0)) * self.prediction_time_s
        cumulative = np.cumsum(self.prediction_step_durations_s)
        return min(
            self.horizon,
            max(1, int(np.searchsorted(cumulative, target_time_s, side="left") + 1)),
        )

    def _suffix_steps_for_time_fraction(self, fraction: float) -> int:
        target_time_s = float(np.clip(fraction, 0.0, 1.0)) * self.prediction_time_s
        cumulative = np.cumsum(self.prediction_step_durations_s[::-1])
        return min(
            self.horizon,
            max(1, int(np.searchsorted(cumulative, target_time_s, side="left") + 1)),
        )

    def control(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Return the first action from the lowest-cost sampled sequence."""
        state_array = np.asarray(state, dtype=float)
        goal_array = np.asarray(goal, dtype=float)
        nominal = self._goal_seeking_sequence(state_array, goal_array)
        random_start = self._navigation_random_start_index()
        controls = self._sample_controls(
            nominal, random_start_index=random_start
        )
        if self.num_samples > self._TURN_DRIVE_INDEX:
            controls[self._TURN_DRIVE_INDEX] = self._waypoint_turn_then_drive_sequence(
                state_array, goal_array
            )
        for index, sequence in enumerate(
            self._symmetric_maneuver_sequences(state_array, goal_array),
            start=self._MANEUVER_START_INDEX,
        ):
            if index >= random_start:
                break
            controls[index] = sequence
        self._reserve_global_goal_fallback(
            controls, state_array, goal_array, sequence=nominal
        )
        costs = self._rollout_cost(controls, state_array, goal_array, obstacles, bounds)
        best_index = int(np.argmin(costs))
        self.best_sequence = controls[best_index].copy()
        action = self.best_sequence[0].copy()
        action = self._hard_safety_gate_action(
            action, state_array, obstacles, bounds
        )
        if self.last_hard_safety_gate_applied:
            self.best_sequence = np.repeat(action[None, :], self.horizon, axis=0)
        self.previous_action = action.copy()
        return action

    def control_guided_by_waypoint(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        waypoint: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Use a local waypoint to guide sampling while preserving global-goal cost.

        The learned waypoint changes where random shooting is centered, but the
        rollout objective remains the true global goal. A deterministic global
        goal-seeking fallback is always retained so a poor policy proposal cannot
        replace the navigation objective.
        """
        state_array = np.asarray(state, dtype=float)
        goal_array = np.asarray(goal, dtype=float)
        waypoint_array = np.asarray(waypoint, dtype=float)
        if waypoint_array.shape != (2,) or not np.all(np.isfinite(waypoint_array)):
            raise ValueError('waypoint must be a finite [x, y] vector')

        guided_nominal = self._goal_seeking_sequence(state_array, waypoint_array)
        random_start = self._navigation_random_start_index()
        controls = self._sample_controls(
            guided_nominal, random_start_index=random_start
        )
        if self.num_samples > self._TURN_DRIVE_INDEX:
            controls[self._TURN_DRIVE_INDEX] = self._waypoint_turn_then_drive_sequence(
                state_array, waypoint_array
            )
        for index, sequence in enumerate(
            self._symmetric_maneuver_sequences(state_array, goal_array),
            start=self._MANEUVER_START_INDEX,
        ):
            if index >= random_start:
                break
            controls[index] = sequence

        self._reserve_global_goal_fallback(controls, state_array, goal_array)

        costs = self._rollout_cost(
            controls, state_array, goal_array, obstacles, bounds
        )
        best_index = int(np.argmin(costs))
        self.best_sequence = controls[best_index].copy()
        action = self.best_sequence[0].copy()
        action = self._hard_safety_gate_action(
            action, state_array, obstacles, bounds
        )
        if self.last_hard_safety_gate_applied:
            self.best_sequence = np.repeat(action[None, :], self.horizon, axis=0)
        self.previous_action = action.copy()
        return action

    def _reserve_global_goal_fallback(
        self,
        controls: np.ndarray,
        state: np.ndarray,
        goal: np.ndarray,
        *,
        sequence: np.ndarray | None = None,
    ) -> None:
        """Reserve a global-goal candidate without destroying the warm start.

        Pure MPC already computes the same global-goal nominal before sampling,
        so callers may provide it directly rather than integrating an identical
        sequence a second time. Guided MPC leaves ``sequence`` unset because its
        nominal is centered on the PPO waypoint, not the global goal.
        """
        if self.num_samples > self._GLOBAL_FALLBACK_INDEX:
            fallback = (
                self._goal_seeking_sequence(state, goal)
                if sequence is None
                else np.asarray(sequence, dtype=float)
            )
            if fallback.shape != (self.horizon, 2):
                raise ValueError("global fallback sequence has invalid shape")
            controls[self._GLOBAL_FALLBACK_INDEX] = fallback

    def _goal_seeking_sequence(self, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        sequence = np.zeros((self.horizon, 2), dtype=float)
        simulated = state.copy()
        command_state = self._prediction_initial_command_state()
        for step in range(self.horizon):
            step_dt = self._prediction_step_dt(step)
            action = self.goal_controller.control(simulated, goal)
            sequence[step] = action
            command_state = self._prediction_applied_command(
                action, command_state, dt_s=step_dt
            )
            predicted_velocity = self._prediction_velocity_from_applied(
                command_state, simulated[3:5], dt_s=step_dt
            )
            simulated[0] += predicted_velocity[0] * np.cos(simulated[2]) * step_dt
            simulated[1] += predicted_velocity[0] * np.sin(simulated[2]) * step_dt
            simulated[2] = wrap_angle(
                simulated[2] + predicted_velocity[1] * step_dt
            )
            simulated[3:5] = predicted_velocity
        return sequence

    def _waypoint_turn_then_drive_sequence(
        self, state: np.ndarray, goal: np.ndarray
    ) -> np.ndarray:
        """Build a deterministic point-target primitive without recovery state.

        The primitive first aligns the chassis with the supplied point target,
        then hands motion back to the normal goal-seeking controller. It exists
        to give the random-shooting MPC a safe, deterministic way to represent
        large heading changes near obstacles without encoding a left/right bias.
        """
        sequence = np.zeros((self.horizon, 2), dtype=float)
        simulated = np.asarray(state, dtype=float).copy()
        target = np.asarray(goal, dtype=float)
        command_state = self._prediction_initial_command_state()
        heading_tolerance_rad = 0.08

        for step in range(self.horizon):
            step_dt = self._prediction_step_dt(step)
            delta = target - simulated[:2]
            desired_heading = float(np.arctan2(delta[1], delta[0]))
            heading_error = float(wrap_angle(desired_heading - simulated[2]))
            if abs(heading_error) > heading_tolerance_rad:
                action = np.array(
                    [
                        0.0,
                        np.clip(
                            self.goal_controller.heading_gain * heading_error,
                            self.omega_min,
                            self.omega_max,
                        ),
                    ],
                    dtype=float,
                )
            else:
                action = self.goal_controller.control(simulated, target)

            sequence[step] = action
            command_state = self._prediction_applied_command(
                action, command_state, dt_s=step_dt
            )
            predicted_velocity = self._prediction_velocity_from_applied(
                command_state, simulated[3:5], dt_s=step_dt
            )
            simulated[0] += predicted_velocity[0] * np.cos(simulated[2]) * step_dt
            simulated[1] += predicted_velocity[0] * np.sin(simulated[2]) * step_dt
            simulated[2] = wrap_angle(
                simulated[2] + predicted_velocity[1] * step_dt
            )
            simulated[3:5] = predicted_velocity
        return sequence

    def _goal_relative_turn_profiles(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        heading_offsets_rad: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorize turn-only profiles for several absolute bypass headings."""
        offsets = np.asarray(heading_offsets_rad, dtype=float)
        if offsets.ndim != 1 or offsets.size == 0:
            raise ValueError("heading_offsets_rad must be a non-empty vector")
        state_array = np.asarray(state, dtype=float)
        target = np.asarray(goal, dtype=float)
        goal_heading = float(
            np.arctan2(target[1] - state_array[1], target[0] - state_array[0])
        )
        target_headings = wrap_angle(goal_heading + offsets)
        count = offsets.size
        theta = np.full(count, float(state_array[2]), dtype=float)
        angular_velocity = np.full(
            count, float(state_array[4]) if len(state_array) >= 5 else 0.0, dtype=float
        )
        command_state = np.broadcast_to(
            self._prediction_initial_command_state(), (count, 2)
        ).copy()
        profiles = np.zeros((count, self.horizon, 2), dtype=float)
        drive_start = np.full(count, self.horizon, dtype=int)
        active = np.ones(count, dtype=bool)
        heading_tolerance_rad = 0.06

        for step in range(self.horizon):
            heading_error = wrap_angle(target_headings - theta)
            newly_ready = active & (np.abs(heading_error) <= heading_tolerance_rad)
            drive_start[newly_ready] = step
            active &= ~newly_ready
            if not np.any(active):
                break
            step_dt = self._prediction_step_dt(step)
            omega = np.clip(
                self.goal_controller.heading_gain * heading_error,
                self.omega_min,
                self.omega_max,
            )
            omega = np.where(active, omega, 0.0)
            action = np.column_stack((np.zeros(count, dtype=float), omega))
            profiles[:, step] = action
            command_state = self._prediction_applied_command(
                action, command_state, dt_s=step_dt
            )
            velocity_state = np.column_stack(
                (np.zeros(count, dtype=float), angular_velocity)
            )
            predicted_velocity = self._prediction_velocity_from_applied(
                command_state, velocity_state, dt_s=step_dt
            )
            angular_velocity = predicted_velocity[:, 1]
            theta = wrap_angle(theta + angular_velocity * step_dt)
        return profiles, drive_start

    def _symmetric_maneuver_sequences(
        self, state: np.ndarray, goal: np.ndarray
    ) -> list[np.ndarray]:
        """Build a symmetric trajectory lattice around the random batch.

        Random shooting is effective near a useful nominal, but a blocked straight
        nominal can leave every noisy sample on a colliding homotopy.  These
        deterministic motion primitives provide low-cost coverage of sustained
        arcs, S-curves, and state-anchored bypass headings.  Every primitive is
        paired with its exact steering mirror, so the lattice adds coverage
        without a built-in left/right preference or recovery state.
        """
        speed_span = max(self.v_max - self.v_min, 0.0)
        slow_speed = float(
            np.clip(self.v_min + 0.4 * speed_span, self.v_min, self.v_max)
        )
        medium_speed = float(
            np.clip(self.v_min + 0.6 * speed_span, self.v_min, self.v_max)
        )
        symmetric_omega = min(
            max(-self.omega_min, 0.0), max(self.omega_max, 0.0)
        )
        medium_omega = 0.6 * symmetric_omega

        sequences: list[np.ndarray] = []

        # Sustained arcs cover ordinary obstacle skirting.
        for speed, omega in (
            (slow_speed, medium_omega),
            (medium_speed, symmetric_omega),
        ):
            for sign in (-1.0, 1.0):
                sequence = np.empty((self.horizon, 2), dtype=float)
                sequence[:, 0] = speed
                sequence[:, 1] = sign * omega
                sequences.append(sequence)

        # S-curves provide a lateral shoulder displacement while approximately
        # recovering the original heading by the end of the horizon.
        shoulder_steps = self._prefix_steps_for_time_fraction(0.30)
        shoulder_end_steps = self._suffix_steps_for_time_fraction(0.30)
        for sign in (-1.0, 1.0):
            sequence = np.empty((self.horizon, 2), dtype=float)
            sequence[:, 0] = medium_speed
            sequence[:, 1] = 0.0
            sequence[:shoulder_steps, 1] = sign * symmetric_omega
            sequence[-shoulder_end_steps:, 1] = -sign * symmetric_omega
            sequences.append(sequence)

        # Goal-relative bypass headings avoid receding-horizon procrastination:
        # the required turn shrinks as the measured chassis heading approaches a
        # fixed absolute heading, so "turn now, drive later" cannot reset forever.
        heading_magnitudes = np.deg2rad((30.0, 45.0, 60.0, 75.0))
        signed_offsets = np.array(
            [sign * angle for angle in heading_magnitudes for sign in (-1.0, 1.0)],
            dtype=float,
        )
        turn_profiles, drive_starts = self._goal_relative_turn_profiles(
            state, goal, signed_offsets
        )
        for offset_index in range(0, signed_offsets.size, 2):
            for speed_fraction in (0.6, 1.0):
                drive_speed = float(
                    np.clip(
                        self.v_min + speed_fraction * speed_span,
                        self.v_min,
                        self.v_max,
                    )
                )
                for side_index in (offset_index, offset_index + 1):
                    sequence = turn_profiles[side_index].copy()
                    drive_start = int(drive_starts[side_index])
                    sequence[drive_start:, 0] = drive_speed
                    sequence[drive_start:, 1] = 0.0
                    sequences.append(sequence)

        if len(sequences) != self._MANEUVER_COUNT:
            raise RuntimeError("internal symmetric maneuver lattice size drift")
        return sequences

    def _navigation_random_start_index(self) -> int:
        """Adapt the paired lattice prefix while retaining random shooting."""
        available_maneuver_slots = max(
            self.num_samples - self._MANEUVER_START_INDEX - 2,
            0,
        )
        maneuver_count = min(
            self._MANEUVER_COUNT,
            available_maneuver_slots,
        )
        # Maneuver primitives are left/right adjacent pairs. Never split one to
        # make room for the first mirrored random pair.
        maneuver_count -= maneuver_count % 2
        return min(
            self._MANEUVER_START_INDEX + maneuver_count,
            self.num_samples,
        )

    def _sample_controls(
        self,
        nominal: np.ndarray,
        *,
        random_start_index: int = 4,
    ) -> np.ndarray:
        knot_count = int(np.ceil(self.horizon / self.control_hold))
        noise = np.zeros((self.num_samples, self.horizon, 2), dtype=float)

        # Callers explicitly reserve deterministic slots before the random batch.
        # Navigation reserves the full trajectory-lattice prefix; legacy/reference
        # callers keep the historical four-slot prefix.
        random_start = min(max(int(random_start_index), 0), self.num_samples)
        random_count = self.num_samples - random_start
        pair_count = random_count // 2
        if pair_count:
            pair_knots = self.rng.normal(size=(pair_count, knot_count, 2))
            pair_noise = np.repeat(pair_knots, self.control_hold, axis=1)[
                :, : self.horizon
            ]
            pair_noise[..., 0] *= self.v_noise
            pair_noise[..., 1] *= self.omega_noise
            mirrored_noise = pair_noise.copy()
            mirrored_noise[..., 1] *= -1.0
            pair_end = random_start + 2 * pair_count
            noise[random_start:pair_end:2] = pair_noise
            noise[random_start + 1 : pair_end : 2] = mirrored_noise

        if random_count % 2:
            center_knots = self.rng.normal(size=(1, knot_count, 2))
            center_noise = np.repeat(center_knots, self.control_hold, axis=1)[
                0, : self.horizon
            ]
            center_noise[..., 0] *= self.v_noise
            center_noise[..., 1] = 0.0
            noise[-1] = center_noise

        controls = nominal[None, :, :] + noise

        # Always retain deterministic goal-seeking, warm-start, and stop candidates.
        controls[self._NOMINAL_INDEX] = nominal
        if self.best_sequence is not None and self.num_samples > self._WARM_START_INDEX:
            controls[self._WARM_START_INDEX, :-1] = self.best_sequence[1:]
            controls[self._WARM_START_INDEX, -1] = nominal[-1]
        if self.num_samples > self._STOP_INDEX:
            controls[self._STOP_INDEX, :, 0] = 0.0
            controls[self._STOP_INDEX, :, 1] = 0.0

        controls[..., 0] = np.clip(controls[..., 0], self.v_min, self.v_max)
        controls[..., 1] = np.clip(controls[..., 1], self.omega_min, self.omega_max)
        return controls

    def _prediction_action(self, action: np.ndarray) -> np.ndarray:
        predicted = np.asarray(action, dtype=float).copy()
        if self.prediction_v_limits is not None:
            predicted[..., 0] = np.clip(
                predicted[..., 0], *self.prediction_v_limits
            )
        if self.prediction_omega_limits is not None:
            predicted[..., 1] = np.clip(
                predicted[..., 1], *self.prediction_omega_limits
            )
        return predicted

    @staticmethod
    def _move_toward_array(
        current: np.ndarray, target: np.ndarray, maximum_delta: np.ndarray | float
    ) -> np.ndarray:
        current_array = np.asarray(current, dtype=float)
        target_array = np.asarray(target, dtype=float)
        limit = np.maximum(np.asarray(maximum_delta, dtype=float), 0.0)
        delta = target_array - current_array
        return current_array + np.clip(delta, -limit, limit)

    def _prediction_applied_command(
        self,
        command: np.ndarray,
        command_state: np.ndarray,
        *,
        dt_s: float | None = None,
    ) -> np.ndarray:
        """Mirror the Pi gateway slew layer before chassis dynamics."""
        step_dt = self.dt if dt_s is None else float(dt_s)
        target = self._prediction_action(command)
        if self.prediction_command_slew is None:
            return target
        current = self._prediction_action(np.asarray(command_state, dtype=float))
        slew = self.prediction_command_slew

        current_v = current[..., 0]
        target_v = target[..., 0]
        reversing = current_v * target_v < 0.0
        decelerating = (np.abs(target_v) < np.abs(current_v)) | reversing
        linear_rate = np.where(
            decelerating,
            slew["linear_deceleration_mps2"],
            slew["linear_acceleration_mps2"],
        )
        linear_target = np.where(reversing, 0.0, target_v)
        applied = np.empty_like(target, dtype=float)
        applied[..., 0] = self._move_toward_array(
            current_v, linear_target, linear_rate * step_dt
        )
        applied[..., 1] = self._move_toward_array(
            current[..., 1],
            target[..., 1],
            slew["angular_acceleration_radps2"] * step_dt,
        )
        return self._prediction_action(applied)

    def _prediction_velocity_from_applied(
        self,
        applied_command: np.ndarray,
        velocity_state: np.ndarray,
        *,
        dt_s: float | None = None,
    ) -> np.ndarray:
        predicted_command = self._prediction_action(applied_command)
        if self.prediction_actuator_model is None:
            return predicted_command
        step_dt = self.dt if dt_s is None else float(dt_s)
        if not np.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError("prediction dt must be finite and positive")
        ratio = step_dt / self.dt
        state = np.asarray(velocity_state, dtype=float)
        model = self.prediction_actuator_model
        predicted = np.empty_like(predicted_command, dtype=float)
        v_decay = model["v_state_decay"] ** ratio
        omega_decay = model["omega_state_decay"] ** ratio
        if abs(1.0 - model["v_state_decay"]) > 1e-12:
            v_gain = model["v_command_gain"] * (
                (1.0 - v_decay) / (1.0 - model["v_state_decay"])
            )
        else:
            v_gain = model["v_command_gain"] * ratio
        if abs(1.0 - model["omega_state_decay"]) > 1e-12:
            omega_gain = model["omega_command_gain"] * (
                (1.0 - omega_decay) / (1.0 - model["omega_state_decay"])
            )
        else:
            omega_gain = model["omega_command_gain"] * ratio
        predicted[..., 0] = (
            v_decay * state[..., 0] + v_gain * predicted_command[..., 0]
        )
        predicted[..., 1] = (
            omega_decay * state[..., 1] + omega_gain * predicted_command[..., 1]
        )
        if self.prediction_v_limits is not None:
            predicted[..., 0] = np.clip(
                predicted[..., 0], *self.prediction_v_limits
            )
        if self.prediction_omega_limits is not None:
            predicted[..., 1] = np.clip(
                predicted[..., 1], *self.prediction_omega_limits
            )
        return predicted

    def _prediction_velocity(
        self, command: np.ndarray, velocity_state: np.ndarray
    ) -> np.ndarray:
        """Predict chassis velocity when ``command`` is already CAN-applied."""
        return self._prediction_velocity_from_applied(command, velocity_state)

    def _obstacle_clearance(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        theta: np.ndarray | float,
        obstacle: CircleObstacle,
    ) -> np.ndarray:
        """Signed clearance from the configured robot footprint to one circle obstacle."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        theta_arr = np.asarray(theta, dtype=float)
        if self.footprint_type == "circle":
            return (
                np.hypot(x_arr - float(obstacle.x), y_arr - float(obstacle.y))
                - float(obstacle.radius)
                - self.robot_radius
            )

        dx = float(obstacle.x) - x_arr
        dy = float(obstacle.y) - y_arr
        cosine = np.cos(theta_arr)
        sine = np.sin(theta_arr)
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        qx = np.abs(local_x) - self.footprint_half_length_m
        qy = np.abs(local_y) - self.footprint_half_width_m
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        signed_point_to_rectangle = outside + inside
        return signed_point_to_rectangle - float(obstacle.radius)

    def _obstacle_clearance_matrix(
        self,
        x: np.ndarray,
        y: np.ndarray,
        theta: np.ndarray,
        obstacle_x: np.ndarray,
        obstacle_y: np.ndarray,
        obstacle_radius: np.ndarray,
    ) -> np.ndarray:
        """Return sample-by-obstacle clearances without per-obstacle Python loops."""
        if self.footprint_type == "circle":
            return (
                np.hypot(
                    x[:, None] - obstacle_x[None, :],
                    y[:, None] - obstacle_y[None, :],
                )
                - obstacle_radius[None, :]
                - self.robot_radius
            )
        dx = obstacle_x[None, :] - x[:, None]
        dy = obstacle_y[None, :] - y[:, None]
        cosine = np.cos(theta)[:, None]
        sine = np.sin(theta)[:, None]
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        qx = np.abs(local_x) - self.footprint_half_length_m
        qy = np.abs(local_y) - self.footprint_half_width_m
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        return outside + inside - obstacle_radius[None, :]

    def _boundary_clearance(
        self,
        x: np.ndarray | float,
        y: np.ndarray | float,
        theta: np.ndarray | float,
        bounds: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Signed clearance from the footprint to axis-aligned world bounds."""
        x_arr = np.asarray(x, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        x_min, x_max, y_min, y_max = map(float, bounds)
        if self.footprint_type == "circle":
            return np.minimum.reduce((
                x_arr - x_min - self.robot_radius,
                x_max - x_arr - self.robot_radius,
                y_arr - y_min - self.robot_radius,
                y_max - y_arr - self.robot_radius,
            ))

        theta_arr = np.asarray(theta, dtype=float)
        cosine = np.abs(np.cos(theta_arr))
        sine = np.abs(np.sin(theta_arr))
        extent_x = (
            cosine * self.footprint_half_length_m
            + sine * self.footprint_half_width_m
        )
        extent_y = (
            sine * self.footprint_half_length_m
            + cosine * self.footprint_half_width_m
        )
        return np.minimum.reduce((
            x_arr - x_min - extent_x,
            x_max - x_arr - extent_x,
            y_arr - y_min - extent_y,
            y_max - y_arr - extent_y,
        ))

    def _minimum_obstacle_clearance(
        self,
        x: float,
        y: float,
        theta: float,
        obstacles: Sequence[CircleObstacle],
    ) -> float:
        return min(
            (
                float(self._obstacle_clearance(x, y, theta, obstacle))
                for obstacle in obstacles
            ),
            default=float("inf"),
        )

    def _straight_path_safe_distance_m(
        self,
        *,
        position_xy: np.ndarray,
        footprint_heading_rad: float,
        motion_heading_rad: float,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
        max_distance_m: float,
        hard_buffer_m: float,
    ) -> float:
        """Collision-free straight travel for circle or oriented-rectangle footprints."""
        position = np.asarray(position_xy, dtype=float)[:2]
        motion = np.array(
            [np.cos(motion_heading_rad), np.sin(motion_heading_rad)], dtype=float
        )
        limit = max(float(max_distance_m), 0.0)
        buffer_m = max(float(hard_buffer_m), 0.0)

        if self.footprint_type == "circle":
            for obstacle in obstacles:
                delta = np.array([obstacle.x, obstacle.y], dtype=float) - position
                inflated = float(obstacle.radius) + self.robot_radius + buffer_m
                distance_sq = float(delta @ delta)
                if distance_sq <= inflated * inflated:
                    return 0.0
                along = float(delta @ motion)
                perpendicular_sq = max(distance_sq - along * along, 0.0)
                discriminant = inflated * inflated - perpendicular_sq
                if discriminant < 0.0:
                    continue
                root = float(np.sqrt(discriminant))
                entry = along - root
                exit_distance = along + root
                if exit_distance < 0.0:
                    continue
                if entry <= 0.0:
                    return 0.0
                limit = min(limit, entry)
            extent_x = self.robot_radius + buffer_m
            extent_y = self.robot_radius + buffer_m
        else:
            heading = float(footprint_heading_rad)
            cosine = float(np.cos(heading))
            sine = float(np.sin(heading))
            forward = np.array([cosine, sine], dtype=float)
            lateral = np.array([-sine, cosine], dtype=float)
            alignment = float(motion @ forward)
            if abs(abs(alignment) - 1.0) > 1e-6:
                raise ValueError("rectangle straight-path motion must align with footprint heading")
            motion_sign = 1.0 if alignment >= 0.0 else -1.0
            for obstacle in obstacles:
                current_clearance = float(self._obstacle_clearance(
                    position[0], position[1], heading, obstacle
                ))
                if current_clearance <= buffer_m:
                    return 0.0
                delta = np.array([obstacle.x, obstacle.y], dtype=float) - position
                longitudinal = motion_sign * float(delta @ forward)
                lateral_offset = abs(float(delta @ lateral))
                inflated_radius = float(obstacle.radius) + buffer_m
                lateral_gap = max(lateral_offset - self.footprint_half_width_m, 0.0)
                if lateral_gap > inflated_radius:
                    continue
                longitudinal_reach = self.footprint_half_length_m + float(np.sqrt(
                    max(inflated_radius**2 - lateral_gap**2, 0.0)
                ))
                if longitudinal <= -longitudinal_reach:
                    continue
                if longitudinal <= longitudinal_reach:
                    return 0.0
                limit = min(limit, longitudinal - longitudinal_reach)
            abs_cos = abs(cosine)
            abs_sin = abs(sine)
            extent_x = (
                abs_cos * self.footprint_half_length_m
                + abs_sin * self.footprint_half_width_m
                + buffer_m
            )
            extent_y = (
                abs_sin * self.footprint_half_length_m
                + abs_cos * self.footprint_half_width_m
                + buffer_m
            )

        x_min, x_max, y_min, y_max = map(float, bounds)
        lower = np.array([x_min + extent_x, y_min + extent_y], dtype=float)
        upper = np.array([x_max - extent_x, y_max - extent_y], dtype=float)
        if np.any(position <= lower) or np.any(position >= upper):
            return 0.0
        for axis in range(2):
            component = float(motion[axis])
            if component > 1e-12:
                limit = min(limit, (upper[axis] - position[axis]) / component)
            elif component < -1e-12:
                limit = min(limit, (lower[axis] - position[axis]) / component)
        return max(0.0, min(float(max_distance_m), float(limit)))

    def _sequence_collision_free(
        self,
        controls: np.ndarray,
        state: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
        *,
        minimum_clearance_m: float = 0.0,
    ) -> bool:
        sequence = np.asarray(controls, dtype=float)
        x = float(state[0])
        y = float(state[1])
        theta = float(state[2])
        velocity = (
            np.asarray(state[3:5], dtype=float).copy()
            if len(state) >= 5
            else np.zeros(2, dtype=float)
        )
        command_state = self._prediction_initial_command_state()
        minimum_clearance = float(minimum_clearance_m)
        if not np.isfinite(minimum_clearance) or minimum_clearance < 0.0:
            raise ValueError('minimum_clearance_m must be finite and non-negative')
        x_min, x_max, y_min, y_max = bounds
        for step, raw_action in enumerate(sequence):
            step_dt = self._prediction_step_dt(step)
            command_state = self._prediction_applied_command(
                raw_action, command_state, dt_s=step_dt
            )
            velocity = np.asarray(
                self._prediction_velocity_from_applied(
                    command_state, velocity, dt_s=step_dt
                ),
                dtype=float,
            )
            x += float(velocity[0]) * np.cos(theta) * step_dt
            y += float(velocity[0]) * np.sin(theta) * step_dt
            theta += float(velocity[1]) * step_dt
            for obstacle in obstacles:
                if float(self._obstacle_clearance(x, y, theta, obstacle)) <= minimum_clearance:
                    return False
            if float(
                self._boundary_clearance(x, y, theta, (x_min, x_max, y_min, y_max))
            ) <= minimum_clearance:
                return False
        return True

    def _hard_buffer_violation(
        self,
        current_clearance: np.ndarray | float,
        next_clearance: np.ndarray | float,
        command: np.ndarray,
    ) -> np.ndarray:
        """Shared gate/rollout rule, including gradual escape from an intrusion.

        Inside the buffer, a nonzero command must improve the minimum clearance;
        zero commands may hold position. Once outside, re-entry is prohibited.
        Actual footprint collisions remain a separate rollout penalty.
        """
        current = np.asarray(current_clearance, dtype=float)
        following = np.asarray(next_clearance, dtype=float)
        if self.hard_safety_buffer_m <= 0.0:
            return np.zeros_like(following, dtype=bool)
        nonzero = np.any(np.abs(command) > 1e-9, axis=-1)
        inside_violation = (following < current - 1e-6) | (
            nonzero & (following <= current + 1e-6)
        )
        return np.where(
            current >= self.hard_safety_buffer_m,
            following < self.hard_safety_buffer_m,
            inside_violation,
        )

    def _hard_safety_gate_action(
        self,
        action: np.ndarray,
        state: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
    ) -> np.ndarray:
        '''Reject a first action that enters or worsens the hard footprint buffer.'''
        command = np.asarray(action, dtype=float).copy()
        state_array = np.asarray(state, dtype=float)
        current_obstacle = self._minimum_obstacle_clearance(
            float(state_array[0]), float(state_array[1]), float(state_array[2]), obstacles
        )
        current_boundary = float(
            self._boundary_clearance(
                float(state_array[0]), float(state_array[1]), float(state_array[2]), bounds
            )
        )
        current_clearance = min(current_obstacle, current_boundary)

        velocity_state = (
            state_array[3:5] if len(state_array) >= 5 else np.zeros(2, dtype=float)
        )
        predicted_command = self._prediction_applied_command(
            command, self._prediction_initial_command_state()
        )
        predicted_velocity = np.asarray(
            self._prediction_velocity_from_applied(predicted_command, velocity_state),
            dtype=float,
        )
        next_x = float(
            state_array[0] + predicted_velocity[0] * np.cos(state_array[2]) * self.dt
        )
        next_y = float(
            state_array[1] + predicted_velocity[0] * np.sin(state_array[2]) * self.dt
        )
        next_theta = float(
            wrap_angle(state_array[2] + predicted_velocity[1] * self.dt)
        )
        next_obstacle = self._minimum_obstacle_clearance(
            next_x, next_y, next_theta, obstacles
        )
        next_boundary = float(
            self._boundary_clearance(next_x, next_y, next_theta, bounds)
        )
        next_clearance = min(next_obstacle, next_boundary)
        self.last_hard_safety_current_clearance_m = float(current_clearance)
        self.last_hard_safety_next_clearance_m = float(next_clearance)
        self.last_hard_safety_gate_applied = False
        self.last_hard_safety_immediate_stop_required = False

        buffer_m = self.hard_safety_buffer_m
        if buffer_m <= 0.0:
            return command
        unsafe = bool(self._hard_buffer_violation(
            current_clearance, next_clearance, command
        ))
        if not unsafe:
            return command

        self.last_hard_safety_gate_applied = True
        stopping_sequence = np.zeros((self.horizon, 2), dtype=float)
        self.last_hard_safety_immediate_stop_required = not self._sequence_collision_free(
            stopping_sequence,
            state_array,
            obstacles,
            bounds,
            minimum_clearance_m=buffer_m,
        )
        return np.zeros(2, dtype=float)

    def _rollout_cost(
        self,
        controls: np.ndarray,
        state: np.ndarray,
        goal: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
    ) -> np.ndarray:
        sample_count = controls.shape[0]
        x = np.full(sample_count, state[0], dtype=float)
        y = np.full(sample_count, state[1], dtype=float)
        theta = np.full(sample_count, state[2], dtype=float)
        costs = np.zeros(sample_count, dtype=float)
        collision = np.zeros(sample_count, dtype=bool)
        previous = np.broadcast_to(
            self._prediction_action(self.previous_action), (sample_count, 2)
        ).copy()
        command_state = np.broadcast_to(
            self._prediction_initial_command_state(), (sample_count, 2)
        ).copy()
        if len(state) >= 5:
            velocity_state = np.broadcast_to(
                np.asarray(state[3:5], dtype=float), (sample_count, 2)
            ).copy()
        else:
            velocity_state = np.zeros((sample_count, 2), dtype=float)

        x_min, x_max, y_min, y_max = bounds
        prediction_v_limits = self.prediction_v_limits
        prediction_omega_limits = self.prediction_omega_limits
        step_durations = self.prediction_step_durations_s
        time_scales = step_durations / self.dt
        soft_step_scale = self.soft_obstacle_step_scale
        if self.cost_profile == "normalized":
            # Time-average clearance deficit, like the running-goal term. Extending
            # a low-speed horizon must not multiply the soft-clearance weight.
            soft_step_scale *= self.dt / self.prediction_time_s
        actuator = self.prediction_actuator_model
        if actuator is not None:
            ratios = step_durations / self.dt
            v_decay_steps = actuator["v_state_decay"] ** ratios
            omega_decay_steps = actuator["omega_state_decay"] ** ratios
            if abs(1.0 - actuator["v_state_decay"]) > 1e-12:
                v_gain_steps = actuator["v_command_gain"] * (
                    (1.0 - v_decay_steps) / (1.0 - actuator["v_state_decay"])
                )
            else:
                v_gain_steps = actuator["v_command_gain"] * ratios
            if abs(1.0 - actuator["omega_state_decay"]) > 1e-12:
                omega_gain_steps = actuator["omega_command_gain"] * (
                    (1.0 - omega_decay_steps) / (1.0 - actuator["omega_state_decay"])
                )
            else:
                omega_gain_steps = actuator["omega_command_gain"] * ratios
        else:
            v_decay_steps = omega_decay_steps = None
            v_gain_steps = omega_gain_steps = None

        if obstacles:
            obstacle_x = np.asarray([float(obstacle.x) for obstacle in obstacles], dtype=float)
            obstacle_y = np.asarray([float(obstacle.y) for obstacle in obstacles], dtype=float)
            obstacle_radius = np.asarray(
                [float(obstacle.radius) for obstacle in obstacles], dtype=float
            )
        else:
            obstacle_x = np.empty(0, dtype=float)
            obstacle_y = np.empty(0, dtype=float)
            obstacle_radius = np.empty(0, dtype=float)

        initial_clearance = min(
            self._minimum_obstacle_clearance(
                float(state[0]), float(state[1]), float(state[2]), obstacles
            ),
            float(self._boundary_clearance(state[0], state[1], state[2], bounds)),
        )
        current_clearance = np.full(sample_count, initial_clearance, dtype=float)
        collect = getattr(self, "collect_candidate_features", False)
        if collect:
            self.candidate_rollout = None
            minimum_clearance = current_clearance.copy()
            path_length = np.zeros(sample_count)

        capture_goal_distance = collect and getattr(self, 'collect_candidate_goal_distance', False)
        if capture_goal_distance:
            min_goal_distance = np.full(sample_count, np.inf)
        capture_goal_trace = collect and getattr(self, 'collect_candidate_goal_trace', False)
        if capture_goal_trace:
            goal_distances = np.empty((self.horizon, sample_count), dtype=float)

        for step in range(self.horizon):
            step_dt = float(step_durations[step])
            time_scale = float(time_scales[step])
            action_v = controls[:, step, 0].copy()
            action_omega = controls[:, step, 1].copy()
            if prediction_v_limits is not None:
                np.clip(
                    action_v,
                    prediction_v_limits[0],
                    prediction_v_limits[1],
                    out=action_v,
                )
            if prediction_omega_limits is not None:
                np.clip(
                    action_omega,
                    prediction_omega_limits[0],
                    prediction_omega_limits[1],
                    out=action_omega,
                )

            if self.prediction_command_slew is None:
                command_state[:, 0] = action_v
                command_state[:, 1] = action_omega
            else:
                slew = self.prediction_command_slew
                current_v = command_state[:, 0]
                reversing = current_v * action_v < 0.0
                decelerating = (np.abs(action_v) < np.abs(current_v)) | reversing
                linear_rate = np.where(
                    decelerating,
                    slew["linear_deceleration_mps2"],
                    slew["linear_acceleration_mps2"],
                )
                linear_target = np.where(reversing, 0.0, action_v)
                linear_delta = np.clip(
                    linear_target - current_v,
                    -linear_rate * step_dt,
                    linear_rate * step_dt,
                )
                command_state[:, 0] = current_v + linear_delta
                angular_limit = slew["angular_acceleration_radps2"] * step_dt
                command_state[:, 1] += np.clip(
                    action_omega - command_state[:, 1],
                    -angular_limit,
                    angular_limit,
                )

            if actuator is None:
                velocity_state[:, 0] = command_state[:, 0]
                velocity_state[:, 1] = command_state[:, 1]
            else:
                velocity_state[:, 0] = (
                    v_decay_steps[step] * velocity_state[:, 0]
                    + v_gain_steps[step] * command_state[:, 0]
                )
                velocity_state[:, 1] = (
                    omega_decay_steps[step] * velocity_state[:, 1]
                    + omega_gain_steps[step] * command_state[:, 1]
                )
                if prediction_v_limits is not None:
                    np.clip(
                        velocity_state[:, 0],
                        prediction_v_limits[0],
                        prediction_v_limits[1],
                        out=velocity_state[:, 0],
                    )
                if prediction_omega_limits is not None:
                    np.clip(
                        velocity_state[:, 1],
                        prediction_omega_limits[0],
                        prediction_omega_limits[1],
                        out=velocity_state[:, 1],
                    )

            cosine_theta = np.cos(theta)
            sine_theta = np.sin(theta)
            x += velocity_state[:, 0] * cosine_theta * step_dt
            y += velocity_state[:, 0] * sine_theta * step_dt
            theta = wrap_angle(theta + velocity_state[:, 1] * step_dt)
            if collect:
                path_length += np.abs(velocity_state[:, 0]) * step_dt

            goal_distance = np.hypot(x - goal[0], y - goal[1])
            if capture_goal_distance:
                np.minimum(min_goal_distance, goal_distance, out=min_goal_distance)
            if capture_goal_trace:
                goal_distances[step] = goal_distance
            costs += (
                self.running_goal_weight
                * goal_distance
                * step_dt
                / self.prediction_time_s
            )

            if obstacle_x.size:
                clearance = self._obstacle_clearance_matrix(
                    x, y, theta, obstacle_x, obstacle_y, obstacle_radius
                )
                obstacle_clearance = np.min(clearance, axis=1)
                deficit = np.maximum(self.safety_margin - clearance, 0.0)
                soft_cost = (
                    time_scale
                    * soft_step_scale
                    * self.obstacle_weight
                    * deficit**2
                )
                if self.soft_obstacle_aggregation == "max":
                    costs += np.max(soft_cost, axis=1)
                else:
                    costs += np.sum(soft_cost, axis=1)

            boundary_clearance = self._boundary_clearance(
                x, y, theta, (x_min, x_max, y_min, y_max)
            )
            next_clearance = (
                np.minimum(obstacle_clearance, boundary_clearance)
                if obstacle_x.size else boundary_clearance
            )
            collision |= next_clearance <= 0.0
            collision |= self._hard_buffer_violation(
                current_clearance, next_clearance, controls[:, step, :]
            )
            current_clearance = next_clearance
            if collect:
                minimum_clearance = np.minimum(minimum_clearance, next_clearance)
            boundary_deficit = np.maximum(self.safety_margin - boundary_clearance, 0.0)
            costs += (
                time_scale
                * soft_step_scale
                * self.obstacle_weight
                * boundary_deficit**2
            )

            costs += time_scale * self.control_weight * (
                0.25 * action_v**2 + action_omega**2
            )
            costs += self.smoothness_weight * (
                ((action_v - previous[:, 0]) / self.smoothness_scales[0]) ** 2
                + ((action_omega - previous[:, 1]) / self.smoothness_scales[1]) ** 2
            )
            previous[:, 0] = action_v
            previous[:, 1] = action_omega

        final_distance = np.hypot(x - goal[0], y - goal[1])
        desired_heading = np.arctan2(goal[1] - y, goal[0] - x)
        heading_error = np.abs(wrap_angle(desired_heading - theta))
        costs += self.goal_weight * final_distance + self._terminal_heading_cost(final_distance, heading_error)
        collision = self._planning_collision_flags(collision, controls, state, obstacles, bounds)
        costs += collision.astype(float) * self.collision_penalty
        if collect:
            self.candidate_rollout = dict(
                endpoint=np.column_stack((x, y, theta)),
                min_clearance=minimum_clearance, path_length=path_length,
                violation=collision.copy())
            if capture_goal_distance:
                self.candidate_rollout['min_goal_distance'] = min_goal_distance
            if capture_goal_trace:
                self.candidate_rollout['goal_distances'] = goal_distances
        return costs

    def _planning_collision_flags(self, collision, controls, state, obstacles, bounds):
        """Identity hook; experimental scoring may add flags without double charging."""
        return collision

    def _terminal_heading_cost(self, final_distance, heading_error):
        """Default terminal objective; experimental evaluators may override."""
        return self.heading_weight * heading_error
