"""Software selector lifecycle and reward contract, without a PPO or hardware runtime."""
import copy
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from rl_mpc.autonomy.core import RuntimeConfig, build_observation
from rl_mpc.controllers.candidate_selector import CandidateSelectorController
from rl_mpc.envs.low_speed_plant import clearance
from rl_mpc.reward_reference import PositionPathReference, reward_parts_path_v1

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/ppo_selector_contract.json'


class EpisodeInterrupted(RuntimeError):
    """An aborted prefix is not a terminal training transition."""


class SelectorBudgetStop(RuntimeError):
    """Raised by an external budget check before starting another operation."""


def command(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (2,) or not np.isfinite(value).all()
            or np.any(value < [0., -.1]) or np.any(value > [.05, .1])):
        raise ValueError('invalid applied command')
    return value.copy()


def scene_for(frame):
    return dict(bounds=list(frame.bounds), goal=np.asarray(frame.goal).tolist(),
                obstacles=[[o.x, o.y, o.radius] for o in frame.obstacles])


def event_from_metrics(clearance_m, goal_distance_m, tolerance, tick, deadline):
    if not math.isfinite(clearance_m) or not math.isfinite(goal_distance_m) or goal_distance_m < 0:
        raise ValueError('invalid event measurements')
    if clearance_m <= 0:
        return 'collision'
    if goal_distance_m <= tolerance:
        return 'goal'
    return 'timeout' if tick >= deadline else 'ongoing'


def transition_metrics(frame, scene, adapter, tick, deadline):
    values = dict(clearance_m=clearance(frame.state, scene, adapter['mpc']),
                  goal_distance_m=math.dist(frame.state[:2], frame.goal))
    return dict(event=event_from_metrics(**values, tolerance=adapter['goal_tolerance_m'],
                                       tick=tick, deadline=deadline), **values)


def total_reward(parts, config):
    return sum(parts[k] for k in ('time', 'task', 'timeout')) - config['command_change_lambda']*parts['command_change']


class SelectorSession:
    """prepare once -> submit once -> validate receipt -> advance once.

    execute(command, immediate_stop) acknowledges one software tick by returning
    (next_frame, actual_applied). Keep events on errors; never retry a receipt.
    A record callback can persist every event before the next operation.
    """
    def __init__(self, *, controller=None, reference_factory=PositionPathReference,
                 check=lambda: None, record=None):
        self.config = json.loads(CONFIG.read_text())
        self.adapter = json.loads((ROOT/self.config['adapter']).read_text())
        if self.config['schema'] != 'ppo_selector_contract_v1' or self.adapter['mpc']['dt'] != .1:
            raise ValueError('unsupported selector contract or control clock')
        self.observation_config = RuntimeConfig(**self.adapter['observation'])
        self.controller = controller if controller is not None else CandidateSelectorController(self.adapter['mpc'])
        self.reference_factory, self.check, self.record = reference_factory, check, record
        self.events = []
        self._busy = False
        self._cancelled = False
        self.episode = -1
        self.stop_reason = 'not_started'
        self.counts = {}
        self.reference = None
        self.batch = None
        original = self.controller._evaluator._rollout_cost
        def metered_rollout(*args, **kwargs):
            self._check()
            self.counts['rollout_attempts'] += 1
            return original(*args, **kwargs)
        self.controller._evaluator._rollout_cost = metered_rollout

    def _emit(self, phase, **data):
        row = dict(schema='ppo_selector_event_v1', episode=self.episode, phase=phase,
                   counts=dict(self.counts), **data)
        # Detach logs from mutable observations, inputs and user callbacks.
        row = json.loads(json.dumps(row, allow_nan=False))
        self.events.append(row)
        if self.record is not None:
            self.record(copy.deepcopy(row))

    def save_records(self, path):
        with Path(path).open('x', encoding='utf-8') as stream:
            for row in self.events:
                stream.write(json.dumps(row, allow_nan=False)+'\n')

    def _check(self):
        if self._cancelled:
            raise EpisodeInterrupted('cancelled')
        self.check()

    def _finish(self, reason):
        self.stop_reason = reason
        self.batch = None
        self.controller.reset()

    def _abort(self, exc):
        reason = ('cancelled' if self._cancelled or isinstance(exc, KeyboardInterrupt) else
                  'budget_stop' if isinstance(exc, (SelectorBudgetStop, MemoryError)) else 'error')
        self._finish(reason)
        self._emit('interrupted', reason=reason, error=type(exc).__name__+': '+str(exc))

    def cancel(self):
        self._cancelled = True
        if not self._busy and self.stop_reason is None:
            self._finish('cancelled')
            self._emit('interrupted', reason='cancelled')

    @staticmethod
    def _owned_frame(frame):
        return replace(copy.deepcopy(frame), state=np.array(frame.state, dtype=float, copy=True),
                       goal=np.array(frame.goal, dtype=float, copy=True),
                       lidar_ranges_m=np.array(frame.lidar_ranges_m, dtype=float, copy=True))

    def _validate_frame(self, frame):
        build_observation(frame, self.observation_config)
        state = np.asarray(frame.state)
        if (not frame.bounds[0] < frame.bounds[1] or not frame.bounds[2] < frame.bounds[3]
                or any(not np.isfinite([o.x, o.y, o.radius]).all() or o.radius <= 0 for o in frame.obstacles)
                or not 0 <= state[3] <= .05 or not -.1 <= state[4] <= .1):
            raise ValueError('invalid software frame geometry/velocity')

    def _query_position(self, role):
        self._check()
        self.counts['position_queries'] += 1
        self._emit('position_query_attempt', role=role, position=self.frame.state[:2].tolist())
        value = self.reference.query_position(self.frame.state[:2])
        self._check()
        if value is None:
            raise ValueError('missing position reference')
        reward_parts_path_v1([0., 0.], [0., 0.], 'ongoing', self.config['reward'],
                             initial_position=value, final_position=None)
        self._emit('position_reference', role=role, result=value)
        return copy.deepcopy(value)

    def reset(self, frame, applied_command, *, seed=None):
        if self._busy:
            raise RuntimeError('reset during an operation')
        self._busy = True
        self.episode += 1
        self.counts = dict.fromkeys(('candidate_prepares', 'rollout_attempts', 'selections',
            'execute_attempts', 'returned_receipts', 'confirmed_ticks', 'reference_builds',
            'position_queries', 'heading_queries'), 0)
        self._cancelled = False
        self.stop_reason = 'error'
        self.reference = self.batch = None
        self.initial_position = None
        self.completed_ticks = 0
        self.controller.reset(seed=seed)
        try:
            self._check()
            self._validate_frame(frame)
            self.frame = self._owned_frame(frame)
            self.applied = command(applied_command)
            self.scene = scene_for(frame)
            self._emit('reset', scene=self.scene, state=np.asarray(frame.state).tolist(),
                       applied=self.applied.tolist(), controller_seed=seed, config=self.config,
                       adapter=self.adapter)
            event = transition_metrics(frame, self.scene, self.adapter, 0, self.config['deadline_ticks'])['event']
            if event == 'collision':
                raise ValueError('initial state is in collision')
            if event == 'goal':
                self._finish('goal')
                self._emit('initial_goal', reward=0., ticks=0)
                return None
            self._check()
            self.counts['reference_builds'] += 1
            self._emit('reference_build_attempt')
            self.reference = self.reference_factory(self.scene, self.adapter['mpc'],
                **self.config['reference'], goal_tolerance=self.adapter['goal_tolerance_m'], check=self._check)
            self.reference.build()
            original_query = self.reference.query
            def metered_query(*args, **kwargs):
                self._check()
                self.counts['heading_queries'] += 1
                return original_query(*args, **kwargs)
            self.reference.query = metered_query
            self.initial_position = self._query_position('initial')
            if self.initial_position['distance_m'] == 0:
                raise ValueError('zero reference outside initial goal')
            self.stop_reason = None
            return self._prepare()
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._busy = False

    def _prepare(self):
        self._check()
        self.controller.set_prediction_applied_command_feedback(self.applied)
        self.controller.set_observation(build_observation(self.frame, self.observation_config))
        self.counts['candidate_prepares'] += 1
        self._emit('candidate_prepare_attempt', tick=self.completed_ticks)
        self.batch = self.controller.prepare(self.frame.state, self.frame.goal,
                                              self.frame.obstacles, self.frame.bounds)
        self._check()
        self._emit('candidates_ready', decision_id=self.batch.decision_id,
                   mask=self.batch.valid_mask.tolist())
        return self.observation()

    def observation(self):
        terminal = self.stop_reason is not None
        mask = np.zeros(257, dtype=np.int8)
        if not terminal:
            if self.batch is None:
                raise RuntimeError('no observation batch')
            mask[:256] = self.batch.valid_mask
            mask[256] = not self.batch.valid_mask.any()
        return dict(state=build_observation(self.frame, self.observation_config),
                    applied_command=(self.applied/self.controller.command_scale).astype(np.float32),
                    candidates=np.zeros((256, 16), dtype=np.float32) if terminal else self.batch.features.copy(),
                    remaining_time=np.array([max(0., 1-self.completed_ticks/self.config['deadline_ticks'])], dtype=np.float32),
                    action_mask=mask)

    def step(self, decision_id, action, execute):
        if self._busy or self.stop_reason is not None:
            raise RuntimeError('episode inactive or operation in progress')
        self._busy = True
        try:
            self._check()
            self.counts['selections'] += 1
            self._emit('selection_attempt', decision_id=decision_id)
            before = self.applied.copy()
            output = command(self.controller.submit(decision_id, action))
            self.batch = None
            decision = copy.deepcopy(self.controller.last_decision)
            gate = bool(self.controller.last_hard_safety_gate_applied)
            immediate = bool(self.controller.last_hard_safety_immediate_stop_required)
            self._emit('selected', decision_id=decision_id, action=int(action),
                       selected_command=decision['selected_first_action'], gate_command=output.tolist(),
                       hard_gate=gate, immediate_stop=immediate)
            self._check()
            self.counts['execute_attempts'] += 1
            self._emit('execute_attempt', tick=self.completed_ticks)
            receipt = execute(output.copy(), immediate)
            self.counts['returned_receipts'] += 1
            self._emit('execute_returned')
            next_frame, applied = receipt
            applied = command(applied)
            self._validate_frame(next_frame)
            if (scene_for(next_frame) != self.scene
                    or not math.isclose(next_frame.timestamp_s, self.frame.timestamp_s+.1, rel_tol=0, abs_tol=1e-10)):
                raise ValueError('receipt scene or control clock mismatch')
            if immediate and (np.any(applied != 0) or np.any(np.asarray(next_frame.state)[3:] != 0)):
                raise ValueError('executor did not honor immediate stop')
            self.frame, self.applied = self._owned_frame(next_frame), applied
            self.completed_ticks += 1
            self.counts['confirmed_ticks'] += 1
            self._emit('receipt_validated', tick=self.completed_ticks,
                       state=self.frame.state.tolist(), applied=applied.tolist())
            self._check()
            self.controller.advance_plan(1)
            self.controller.set_prediction_applied_command_feedback(applied)
            metrics = transition_metrics(self.frame, self.scene, self.adapter,
                                         self.completed_ticks, self.config['deadline_ticks'])
            event = metrics['event']
            end = self._query_position('final') if event == 'timeout' else None
            parts = reward_parts_path_v1(applied, before, event, self.config['reward'],
                                         initial_position=self.initial_position, final_position=end)
            reward = total_reward(parts, self.config['reward'])
            self._emit('transition', tick=self.completed_ticks, **metrics,
                       state_after=self.frame.state.tolist(), applied_before=before.tolist(),
                       applied_after=applied.tolist(), parts=parts, reward=reward)
            terminal = event != 'ongoing'
            if terminal:
                self._finish(event)
                observation = self.observation()
            else:
                observation = self._prepare()
            self._check()
            info = dict(schema='ppo_selector_transition_v1', event=event,
                        decision_id=decision_id, bootstrap_allowed=not terminal,
                        parts=copy.deepcopy(parts), counts=dict(self.counts))
            self._emit('transition_ready', tick=self.completed_ticks)
            self._check()
            return observation, float(reward), terminal, False, info
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._busy = False


def verify_rewards(events):
    """Recompute recorded rewards without constructing a field or controller."""
    count = 0
    initial = final = config = adapter = None
    tick = 0
    terminal = False
    for row in events:
        if row['phase'] == 'reset':
            config, adapter = row['config'], row['adapter']
            initial = final = None
            tick = 0
            terminal = False
        elif row['phase'] == 'position_reference':
            if row['role'] == 'initial': initial = row['result']
            else: final = row['result']
        elif row['phase'] == 'transition':
            if terminal or row['tick'] != tick+1:
                raise ValueError('duplicate or non-prefix reward transition')
            tick += 1
            event = event_from_metrics(row['clearance_m'], row['goal_distance_m'],
                adapter['goal_tolerance_m'], tick, config['deadline_ticks'])
            if row['event'] != event:
                raise ValueError('recorded task event differs')
            parts = reward_parts_path_v1(row['applied_after'], row['applied_before'], event,
                config['reward'], initial_position=initial, final_position=final if event == 'timeout' else None)
            if row['parts'].keys() != parts.keys(): raise ValueError('reward parts differ')
            for key, value in parts.items():
                if isinstance(value, str):
                    if row['parts'][key] != value: raise ValueError('reward schema differs')
                elif not math.isclose(row['parts'][key], value, rel_tol=0, abs_tol=1e-10):
                    raise ValueError('reward component differs: '+key)
            if not math.isclose(row['reward'], total_reward(parts, config['reward']), rel_tol=0, abs_tol=1e-10):
                raise ValueError('reward total differs')
            terminal = event != 'ongoing'
            count += 1
    return count
