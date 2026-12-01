"""Fail-closed, ROS-independent autonomy mode and command-routing framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Callable, Protocol, Sequence

import numpy as np

from rl_mpc.controllers.mpc_controller import SamplingMPCController
from rl_mpc.envs.world_generator import CircleObstacle
from rl_mpc.utils.observation import (
    LEGACY_PPO_OBSERVATION_CONTRACT,
    PPO_OBSERVATION_CONTRACT,
    SUPPORTED_PPO_OBSERVATION_CONTRACTS,
    body_relative_goal,
)


class AutonomyMode(str, Enum):
    SIM = "sim"
    REPLAY = "replay"
    SHADOW = "shadow"
    LIVE = "live"

    @classmethod
    def parse(cls, value: str | None) -> "AutonomyMode":
        """Return shadow for an omitted mode and reject unknown spellings."""
        if value is None or not str(value).strip():
            return cls.SHADOW
        try:
            return cls(str(value).strip().lower())
        except ValueError as error:
            raise ValueError(
                "autonomy mode must be one of sim/replay/shadow/live"
            ) from error


class LiveModeBlockedError(PermissionError):
    """Raised before any controller or transport is created for blocked live mode."""


@dataclass(frozen=True)
class AutonomyPermissions:
    sim_allowed: bool = True
    replay_allowed: bool = True
    shadow_allowed: bool = True
    live_allowed: bool = False
    autonomous_motion_allowed: bool = False
    physical_output_enabled: bool = False
    can_transmit_allowed: bool = False

    def require(self, mode: AutonomyMode) -> None:
        allowed = {
            AutonomyMode.SIM: self.sim_allowed,
            AutonomyMode.REPLAY: self.replay_allowed,
            AutonomyMode.SHADOW: self.shadow_allowed,
            AutonomyMode.LIVE: (
                self.live_allowed
                and self.autonomous_motion_allowed
                and self.physical_output_enabled
                and self.can_transmit_allowed
            ),
        }[mode]
        if not allowed:
            if mode == AutonomyMode.LIVE:
                raise LiveModeBlockedError(
                    "live_mode_rejected:autonomous_motion_not_authorized"
                )
            raise PermissionError(f"autonomy_mode_not_allowed:{mode.value}")


@dataclass(frozen=True)
class SensorFrame:
    """Controller-neutral snapshot with explicit clocks and geometry."""

    timestamp_s: float
    lidar_timestamp_s: float
    localization_timestamp_s: float
    base_status_timestamp_s: float
    lidar_ranges_m: np.ndarray
    state: np.ndarray
    goal: np.ndarray
    obstacles: tuple[CircleObstacle, ...]
    bounds: tuple[float, float, float, float]
    base_connected: bool = True
    estop_released: bool = True
    source: str = "unknown"

    def __post_init__(self) -> None:
        if np.asarray(self.lidar_ranges_m).shape != (32,):
            raise ValueError("SensorFrame lidar_ranges_m must have shape (32,)")
        if np.asarray(self.state).shape != (5,):
            raise ValueError("SensorFrame state must have shape (5,)")
        if np.asarray(self.goal).shape != (2,):
            raise ValueError("SensorFrame goal must have shape (2,)")
        if len(self.bounds) != 4:
            raise ValueError("SensorFrame bounds must contain four values")


@dataclass(frozen=True)
class ControlContext:
    frame: SensorFrame
    observation: np.ndarray


@dataclass(frozen=True)
class RuntimeConfig:
    lidar_max_range_m: float = 3.0
    map_size_m: float = 8.0
    observation_contract: str = PPO_OBSERVATION_CONTRACT
    # v_max_m_s / omega_max_rad_s are the frozen observation-normalization
    # scales used by the PPO contract. Command limits are separate so live
    # deployment can be physically bounded without silently changing PPO input.
    v_max_m_s: float = 0.6
    v_reverse_max_m_s: float = 0.0
    omega_max_rad_s: float = 1.5
    command_v_max_m_s: float | None = None
    command_omega_max_rad_s: float | None = None
    lidar_stale_s: float = 0.20
    localization_stale_s: float = 0.20
    base_status_stale_s: float = 0.20
    controller_compute_limit_s: float = 0.08

    def __post_init__(self) -> None:
        values = (
            self.lidar_max_range_m,
            self.map_size_m,
            self.v_max_m_s,
            self.omega_max_rad_s,
            self.lidar_stale_s,
            self.localization_stale_s,
            self.base_status_stale_s,
            self.controller_compute_limit_s,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("autonomy runtime limits must be finite and positive")
        if self.observation_contract not in SUPPORTED_PPO_OBSERVATION_CONTRACTS:
            raise ValueError("unsupported PPO observation contract")
        command_v_max = self.command_forward_limit_m_s
        command_omega_max = self.command_angular_limit_rad_s
        if (
            not math.isfinite(command_v_max)
            or command_v_max <= 0.0
            or not math.isfinite(command_omega_max)
            or command_omega_max <= 0.0
        ):
            raise ValueError("autonomy command limits must be finite and positive")
        if (
            not math.isfinite(self.v_reverse_max_m_s)
            or self.v_reverse_max_m_s < 0.0
            or self.v_reverse_max_m_s > command_v_max
        ):
            raise ValueError(
                "autonomy reverse limit must be finite and within command_v_max_m_s"
            )

    @property
    def command_forward_limit_m_s(self) -> float:
        return float(
            self.v_max_m_s
            if self.command_v_max_m_s is None
            else self.command_v_max_m_s
        )

    @property
    def command_angular_limit_rad_s(self) -> float:
        return float(
            self.omega_max_rad_s
            if self.command_omega_max_rad_s is None
            else self.command_omega_max_rad_s
        )


@dataclass(frozen=True)
class ControlDecision:
    sequence: int
    timestamp_s: float
    mode: str
    source: str
    observation_valid: bool
    raw_action: tuple[float, float]
    filtered_action: tuple[float, float]
    emitted_action: tuple[float, float]
    command_suppressed: bool
    reason: str
    controller_compute_s: float
    lidar_age_s: float
    localization_age_s: float
    base_status_age_s: float

    def as_record(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "timestamp_s": self.timestamp_s,
            "mode": self.mode,
            "source": self.source,
            "observation_valid": self.observation_valid,
            "raw_v_m_s": self.raw_action[0],
            "raw_omega_rad_s": self.raw_action[1],
            "filtered_v_m_s": self.filtered_action[0],
            "filtered_omega_rad_s": self.filtered_action[1],
            "emitted_v_m_s": self.emitted_action[0],
            "emitted_omega_rad_s": self.emitted_action[1],
            "command_suppressed": self.command_suppressed,
            "reason": self.reason,
            "controller_compute_s": self.controller_compute_s,
            "lidar_age_s": self.lidar_age_s,
            "localization_age_s": self.localization_age_s,
            "base_status_age_s": self.base_status_age_s,
        }


def build_observation(
    frame: SensorFrame, config: RuntimeConfig,
) -> np.ndarray:
    """Build the 36-D PPO observation with LiDAR and goal in the robot frame."""
    lidar = np.asarray(frame.lidar_ranges_m, dtype=float)
    state = np.asarray(frame.state, dtype=float)
    goal = np.asarray(frame.goal, dtype=float)
    numeric = np.concatenate(
        (
            np.array(
                [
                    frame.timestamp_s,
                    frame.lidar_timestamp_s,
                    frame.localization_timestamp_s,
                    frame.base_status_timestamp_s,
                    *frame.bounds,
                ],
                dtype=float,
            ),
            lidar,
            state,
            goal,
        )
    )
    if not np.all(np.isfinite(numeric)):
        raise ValueError("nonfinite_sensor_frame")
    if np.any(lidar < 0.0):
        raise ValueError("negative_lidar_range")
    normalized_lidar = (
        np.clip(lidar, 0.0, config.lidar_max_range_m)
        / config.lidar_max_range_m
    )
    if config.observation_contract == PPO_OBSERVATION_CONTRACT:
        relative_goal = body_relative_goal(state, goal, config.map_size_m)
    elif config.observation_contract == LEGACY_PPO_OBSERVATION_CONTRACT:
        relative_goal = np.clip(
            (goal[:2] - state[:2]) / config.map_size_m, -1.0, 1.0
        )
    else:  # RuntimeConfig validates this, but keep the builder fail-closed.
        raise ValueError("unsupported PPO observation contract")
    normalized_velocity = np.array(
        [
            np.clip(state[3] / config.v_max_m_s, 0.0, 1.0),
            np.clip(
                state[4] / config.omega_max_rad_s, -1.0, 1.0
            ),
        ]
    )
    observation = np.concatenate(
        (normalized_lidar, relative_goal, normalized_velocity)
    ).astype(np.float32)
    if observation.shape != (36,):
        raise AssertionError("frozen autonomy observation must have shape (36,)")
    return observation


class Controller(Protocol):
    def reset(self, seed: int | None = None) -> None: ...
    def compute(self, context: ControlContext) -> np.ndarray: ...


class CommandSink(Protocol):
    hardware_capable: bool
    destination: str

    def write(self, decision: ControlDecision) -> None: ...


class MpcControllerAdapter:
    """Adapt the existing geometry-aware Sampling MPC to the unified runtime."""

    def __init__(self, controller: SamplingMPCController) -> None:
        self.controller = controller

    def reset(self, seed: int | None = None) -> None:
        self.controller.reset(seed=seed)

    def compute(self, context: ControlContext) -> np.ndarray:
        frame = context.frame
        return self.controller.control(
            np.asarray(frame.state, dtype=float),
            np.asarray(frame.goal, dtype=float),
            frame.obstacles,
            frame.bounds,
        )


@dataclass
class LogOnlySink:
    """Record decisions while making hardware publication structurally absent."""

    destination: str = "log_only"
    hardware_capable: bool = False
    decisions: list[ControlDecision] = field(default_factory=list)
    hardware_publish_count: int = 0

    def write(self, decision: ControlDecision) -> None:
        if decision.emitted_action != (0.0, 0.0):
            raise RuntimeError("log-only sink refuses a nonzero emitted action")
        self.decisions.append(decision)


@dataclass
class SimulationSink:
    """Apply emitted commands only to an injected in-memory simulation."""

    apply: Callable[[np.ndarray], None]
    destination: str = "simulation"
    hardware_capable: bool = False
    decisions: list[ControlDecision] = field(default_factory=list)
    hardware_publish_count: int = 0

    def write(self, decision: ControlDecision) -> None:
        self.decisions.append(decision)
        self.apply(np.asarray(decision.emitted_action, dtype=float))


class AutonomyRuntime:
    """One controller loop whose mode fixes whether any action can be emitted."""

    def __init__(
        self,
        *,
        mode: str | AutonomyMode | None,
        controller: Controller,
        sink: CommandSink,
        config: RuntimeConfig | None = None,
        permissions: AutonomyPermissions | None = None,
        monotonic_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.mode = (
            mode if isinstance(mode, AutonomyMode) else AutonomyMode.parse(mode)
        )
        self.permissions = permissions or AutonomyPermissions()
        self.permissions.require(self.mode)
        self.config = config or RuntimeConfig()
        self.controller = controller
        self.sink = sink
        self.monotonic_clock = monotonic_clock
        self.sequence = 0
        if self.mode != AutonomyMode.LIVE and sink.hardware_capable:
            raise PermissionError(
                "non_live_mode_rejects_hardware_capable_sink"
            )
        if self.mode == AutonomyMode.SIM and sink.destination != "simulation":
            raise ValueError("sim mode requires a simulation sink")
        if self.mode in (AutonomyMode.REPLAY, AutonomyMode.SHADOW):
            if sink.destination != "log_only":
                raise ValueError(f"{self.mode.value} mode requires log-only sink")

    def reset(self, seed: int | None = None) -> None:
        self.sequence = 0
        self.controller.reset(seed=seed)

    def _decision(
        self,
        frame: SensorFrame,
        *,
        observation_valid: bool,
        raw: Sequence[float] = (0.0, 0.0),
        filtered: Sequence[float] = (0.0, 0.0),
        emitted: Sequence[float] = (0.0, 0.0),
        suppressed: bool,
        reason: str,
        compute_s: float = 0.0,
        ages: tuple[float, float, float],
    ) -> ControlDecision:
        decision = ControlDecision(
            sequence=self.sequence,
            timestamp_s=float(frame.timestamp_s),
            mode=self.mode.value,
            source=str(frame.source),
            observation_valid=bool(observation_valid),
            raw_action=(float(raw[0]), float(raw[1])),
            filtered_action=(float(filtered[0]), float(filtered[1])),
            emitted_action=(float(emitted[0]), float(emitted[1])),
            command_suppressed=bool(suppressed),
            reason=str(reason),
            controller_compute_s=float(compute_s),
            lidar_age_s=float(ages[0]),
            localization_age_s=float(ages[1]),
            base_status_age_s=float(ages[2]),
        )
        self.sequence += 1
        self.sink.write(decision)
        return decision

    def step(self, frame: SensorFrame, *, now_s: float) -> ControlDecision:
        ages = (
            float(now_s - frame.lidar_timestamp_s),
            float(now_s - frame.localization_timestamp_s),
            float(now_s - frame.base_status_timestamp_s),
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in ages):
            return self._decision(
                frame, observation_valid=False, suppressed=True,
                reason="invalid_sensor_age", ages=ages,
            )
        stale = (
            ("lidar_stale", ages[0], self.config.lidar_stale_s),
            (
                "localization_stale",
                ages[1],
                self.config.localization_stale_s,
            ),
            (
                "base_status_stale",
                ages[2],
                self.config.base_status_stale_s,
            ),
        )
        for reason, age, limit in stale:
            if age > limit:
                return self._decision(
                    frame, observation_valid=False, suppressed=True,
                    reason=reason, ages=ages,
                )
        if not frame.base_connected:
            return self._decision(
                frame, observation_valid=False, suppressed=True,
                reason="base_disconnected", ages=ages,
            )
        if not frame.estop_released:
            return self._decision(
                frame, observation_valid=False, suppressed=True,
                reason="estop_not_verified_released", ages=ages,
            )
        try:
            observation = build_observation(frame, self.config)
        except (TypeError, ValueError) as error:
            return self._decision(
                frame, observation_valid=False, suppressed=True,
                reason=str(error), ages=ages,
            )
        started = self.monotonic_clock()
        try:
            raw = np.asarray(
                self.controller.compute(ControlContext(frame, observation)),
                dtype=float,
            )
        except Exception as error:
            compute_s = max(0.0, self.monotonic_clock() - started)
            return self._decision(
                frame, observation_valid=True, suppressed=True,
                reason=f"controller_error:{type(error).__name__}",
                compute_s=compute_s, ages=ages,
            )
        compute_s = max(0.0, self.monotonic_clock() - started)
        if raw.shape != (2,) or not np.all(np.isfinite(raw)):
            return self._decision(
                frame, observation_valid=True, suppressed=True,
                reason="invalid_controller_action",
                compute_s=compute_s, ages=ages,
            )
        filtered = np.array(
            [
                np.clip(
                    raw[0],
                    -self.config.v_reverse_max_m_s,
                    self.config.command_forward_limit_m_s,
                ),
                np.clip(
                    raw[1],
                    -self.config.command_angular_limit_rad_s,
                    self.config.command_angular_limit_rad_s,
                ),
            ],
            dtype=float,
        )
        if bool(getattr(self.controller, "immediate_stop_requested", False)):
            return self._decision(
                frame, observation_valid=True, raw=raw,
                filtered=(0.0, 0.0), suppressed=True,
                reason="hard_safety_immediate_stop_required",
                compute_s=compute_s, ages=ages,
            )
        if compute_s > self.config.controller_compute_limit_s:
            return self._decision(
                frame, observation_valid=True, raw=raw, filtered=filtered,
                suppressed=True, reason="controller_compute_timeout",
                compute_s=compute_s, ages=ages,
            )
        if self.mode == AutonomyMode.SIM:
            return self._decision(
                frame, observation_valid=True, raw=raw, filtered=filtered,
                emitted=filtered, suppressed=False,
                reason="accepted_simulation", compute_s=compute_s, ages=ages,
            )
        if self.mode == AutonomyMode.LIVE:
            return self._decision(
                frame, observation_valid=True, raw=raw, filtered=filtered,
                emitted=filtered, suppressed=False,
                reason="accepted_live", compute_s=compute_s, ages=ages,
            )
        return self._decision(
            frame, observation_valid=True, raw=raw, filtered=filtered,
            emitted=(0.0, 0.0), suppressed=True,
            reason=f"{self.mode.value}_log_only",
            compute_s=compute_s, ages=ages,
        )
