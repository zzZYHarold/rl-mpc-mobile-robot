"""Software-only C0 candidate interface; no PPO import or deployment registration."""
import copy
from dataclasses import dataclass
from typing import ClassVar
from time import perf_counter

import numpy as np

from .planning_reserve_mpc import ReserveCandidateController


FEATURE_NAMES = (
    'first_v', 'first_omega', 'endpoint_body_x', 'endpoint_body_y',
    'endpoint_yaw_sin', 'endpoint_yaw_cos', 'goal_progress_m',
    'min_clearance_m', 'path_length_m', 'first_forward_s', 'has_forward',
    'v_tv', 'omega_tv', 'delta_first_v', 'delta_first_omega', 'is_warm',
)


def feature_scales(config, horizon, map_size_m, lidar_range_m):
    speed = np.max(np.abs([config['v_limits'], config['omega_limits']]), axis=1)
    spans = np.ptp([config['v_limits'], config['omega_limits']], axis=1)
    return np.array([*speed, map_size_m, map_size_m, 1, 1, map_size_m,
        lidar_range_m, map_size_m, horizon*config['dt'], 1,
        *(spans*max(horizon-1, 1)), *speed, 1], dtype=float)


def candidate_features(controls, rollout, state, goal, applied, warm_available, dt):
    """Summaries of the native rollout; no second dynamics integration."""
    endpoint = rollout['endpoint']
    offset = endpoint[:, :2] - state[:2]
    cosine, sine = np.cos(state[2]), np.sin(state[2])
    relative_yaw = endpoint[:, 2] - state[2]
    moving = controls[:, :, 0] > 1e-8
    any_forward = moving.any(axis=1)
    first = np.where(any_forward, moving.argmax(axis=1), controls.shape[1])
    warm = np.zeros(len(controls))
    warm[1] = bool(warm_available)
    return np.column_stack((controls[:, 0],
        cosine*offset[:, 0]+sine*offset[:, 1],
        -sine*offset[:, 0]+cosine*offset[:, 1],
        np.sin(relative_yaw), np.cos(relative_yaw),
        np.linalg.norm(goal-state[:2])-np.linalg.norm(endpoint[:, :2]-goal, axis=1),
        rollout['min_clearance'], rollout['path_length'], first*dt, any_forward,
        np.abs(np.diff(controls, axis=1)).sum(axis=1), controls[:, 0]-applied, warm))


@dataclass(frozen=True)
class CandidateBatch:
    schema: ClassVar[str] = 'c0_candidate_batch_v1'
    decision_id: tuple[int, int]
    controls: np.ndarray
    costs: np.ndarray
    valid_mask: np.ndarray
    raw_features: np.ndarray
    features: np.ndarray
    warm_available: bool

    def __post_init__(self):
        shapes = dict(controls=(256, None, 2), costs=(256,), valid_mask=(256,),
                      raw_features=(256, 16), features=(256, 16))
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name))
            if (value.ndim != len(shape) or any(n is not None and n != v for n, v in zip(shape, value.shape))
                    or not np.isfinite(value).all()):
                raise ValueError('invalid candidate batch '+name)
            if name == 'valid_mask' and value.dtype != np.dtype(bool):
                raise ValueError('valid_mask must be boolean')
            value = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
            object.__setattr__(self, name, value)
        if self.controls.shape[1] == 0:
            raise ValueError('empty candidate horizon')


def validate_index(index, valid_mask):
    if (isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(valid_mask) or not valid_mask[index]):
        raise ValueError('selector returned an invalid or masked candidate index')
    return int(index)


class CandidateSelectorController(ReserveCandidateController):
    """Global-goal candidates; select(observation, valid_mask) returns a slot.

    native_cost is compatibility-only (unmasked). masked_cost is the common
    baseline for a later learned selector; callback receives no original costs.
    """
    def __init__(self, config, *, selector=None, mode='masked_cost', map_size_m=8., lidar_range_m=3.):
        if mode not in ('native_cost', 'masked_cost', 'callback') or (mode == 'callback') != callable(selector):
            raise ValueError('invalid selector mode/callback')
        if config['num_samples'] != 256 or config['v_limits'][0] != 0:
            raise ValueError('v1 requires 256 forward-only C0 candidates')
        if not np.isfinite([map_size_m, lidar_range_m]).all() or min(map_size_m, lidar_range_m) <= 0:
            raise ValueError('invalid observation scales')
        super().__init__(config)
        self._evaluator.reserve_enabled = False
        self._evaluator.collect_candidate_features = True
        self.selector, self.mode = selector, mode
        self.scales = feature_scales(config, len(self._clock_indices), map_size_m, lidar_range_m)
        if not np.isfinite(self.scales).all() or np.any(self.scales <= 0):
            raise ValueError('invalid candidate feature scales')
        self.command_scale = self.scales[:2]
        self._episode = -1
        self.reset()

    def reset(self, seed=None):
        super().reset(seed)
        self._episode += 1
        self._decision = 0
        self._observation = None
        self._pending = None
        self.last_batch = None
        self.last_timings = None
        self._evaluator.candidate_rollout = None

    def set_observation(self, observation):
        if self._pending is not None:
            self.reset()
            raise RuntimeError('observation cannot change while a batch is pending')
        value = np.asarray(observation, dtype=np.float32)
        lower = np.r_[np.zeros(32), -1., -1., 0., -1.]
        if (value.shape != (36,) or not np.isfinite(value).all()
                or np.any(value < lower) or np.any(value > 1)):
            raise ValueError('invalid body_goal_v1 observation')
        self._observation = value.copy()

    def control_guided_by_waypoint(self, *args, **kwargs):
        self.reset()
        raise ValueError('candidate selector does not accept PPO waypoints')

    def control(self, state, goal, obstacles, bounds):
        try:
            if self._pending is not None:
                raise RuntimeError('submit or reset the pending candidate batch first')
            state, goal, obstacles, bounds = self._planning_inputs(state, goal, obstacles, bounds)
            return super().control(state, goal, obstacles, bounds)
        except BaseException:
            self.reset()
            raise
        finally:
            self._observation = None

    def _make_batch(self, controls, costs, state, goal, warm_available):
        started = perf_counter()
        rollout = self._evaluator.candidate_rollout
        if rollout is None:
            raise ValueError('native candidate rollout missing')
        if np.any(controls < [self.v_min, self.omega_min]) or np.any(controls > [self.v_max, self.omega_max]):
            raise ValueError('candidate command outside limits')
        applied = self._prediction_initial_command_state()
        raw = candidate_features(controls, rollout, state, goal, applied, warm_available, self.dt)
        batch = CandidateBatch((self._episode, self._decision), controls, costs,
            ~rollout['violation'], raw, (raw/self.scales).astype(np.float32), warm_available)
        self.last_batch = batch
        self._decision += 1
        self.feature_seconds = perf_counter()-started
        return batch

    def _select_candidate(self, controls, costs, state, goal, warm_available):
        batch = self._make_batch(controls, costs, state, goal, warm_available)
        applied = self._prediction_initial_command_state()
        if self.mode == 'native_cost':
            return int(np.argmin(costs))
        if not batch.valid_mask.any():
            return None
        if self.mode == 'masked_cost':
            return int(np.argmin(np.where(batch.valid_mask, costs, np.inf)))
        observation = dict(state=self._observation.copy(),
            applied_command=(applied/self.command_scale).astype(np.float32),
            candidates=batch.features.copy())
        index = self.selector(observation, batch.valid_mask.copy())
        return validate_index(index, batch.valid_mask)

    def _planning_inputs(self, state, goal, obstacles, bounds):
        if self._observation is None:
            raise ValueError('set current observation before each decision')
        state, goal, bounds = (np.array(v, dtype=float, copy=True) for v in (state, goal, bounds))
        if (state.shape != (5,) or goal.shape != (2,) or bounds.shape != (4,)
                or not all(np.isfinite(v).all() for v in (state, goal, bounds))
                or not (bounds[0] < bounds[1] and bounds[2] < bounds[3])):
            raise ValueError('invalid candidate planning input')
        obstacles = copy.deepcopy(tuple(obstacles))
        if any(not np.isfinite([o.x, o.y, o.radius]).all() or o.radius <= 0 for o in obstacles):
            raise ValueError('invalid obstacle')
        return state, goal, obstacles, bounds

    def prepare(self, state, goal, obstacles, bounds):
        """Prepare one external decision without selecting, gating or advancing."""
        try:
            if self._pending is not None:
                raise RuntimeError('candidate batch already pending')
            state, goal, obstacles, bounds = self._planning_inputs(state, goal, obstacles, bounds)
            prepared = self._prepare_control_clock(state, goal, goal, obstacles, bounds)
            batch = self._make_batch(prepared['controls'], prepared['costs'], state, goal,
                                     prepared['warm_available'])
            self._pending = (prepared, batch)
            started, generated, scored = prepared['timing']
            self.last_timings = dict(generation_s=generated-started, rollout_s=scored-generated,
                                    features_s=self.feature_seconds, selection_s=0.)
            return batch
        except BaseException:
            self.reset()
            raise
        finally:
            self._observation = None

    def submit(self, decision_id, index):
        """Consume a prepared batch once; 256 requests a stop only for an empty mask."""
        try:
            pending, self._pending = self._pending, None
            if pending is None:
                raise RuntimeError('no candidate batch pending')
            prepared, batch = pending
            if (not isinstance(decision_id, tuple) or len(decision_id) != 2
                    or any(type(v) is not int for v in decision_id)
                    or decision_id != batch.decision_id):
                raise ValueError('stale or invalid decision_id')
            mask = np.r_[batch.valid_mask, not batch.valid_mask.any()]
            index = validate_index(index, mask)
            started = perf_counter()
            command = self._commit_control_clock(prepared, None if index == 256 else index)
            self.last_timings['selection_s'] = perf_counter()-started
            return command
        except BaseException:
            self.reset()
            raise

    def set_prediction_applied_command_feedback(self, command):
        if getattr(self, '_pending', None) is not None:
            self.reset()
            raise RuntimeError('feedback cannot change while a batch is pending')
        return super().set_prediction_applied_command_feedback(command)

    def advance_plan(self, executed_ticks=1):
        if self._pending is not None:
            self.reset()
            raise RuntimeError('plan cannot advance while a batch is pending')
        return super().advance_plan(executed_ticks)
