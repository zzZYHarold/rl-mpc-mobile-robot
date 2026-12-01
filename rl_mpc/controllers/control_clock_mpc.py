"""Experimental control-clock MPC. Not wired into deployment entry points.

Proposal generation remains the main controller's coarse grid. Every proposal is
scored on the same executable dt grid. Exact continuation retains that command
grid and requires the caller to report executed ticks with advance_plan().
"""
from __future__ import annotations
import copy
from time import perf_counter
import numpy as np
from .mpc_controller import SamplingMPCController


class ControlTickPlan:
    """A value object: one held [v, omega] command per actual control tick."""
    def __init__(self, commands):
        value = np.asarray(commands, dtype=float)
        if value.ndim != 2 or value.shape[1] != 2 or not len(value) or not np.all(np.isfinite(value)):
            raise ValueError("commands must be a nonempty finite (ticks, 2) array")
        self._commands = value.copy()
        self._commands.flags.writeable = False

    @property
    def commands(self):
        return self._commands.copy()

    def advance(self, executed_ticks):
        if isinstance(executed_ticks, bool) or not isinstance(executed_ticks, (int, np.integer)) or executed_ticks < 0:
            raise ValueError("executed_ticks must be a non-negative integer")
        if executed_ticks >= len(self._commands):
            return None
        return ControlTickPlan(self._commands[executed_ticks:])

    def extend(self, total_ticks, tail):
        if isinstance(total_ticks, bool) or not isinstance(total_ticks, (int, np.integer)) or total_ticks < len(self._commands):
            raise ValueError("total_ticks must cover the remaining plan")
        tail = np.asarray(tail, dtype=float)
        if tail.shape != (2,) or not np.all(np.isfinite(tail)):
            raise ValueError("tail must be finite [v, omega]")
        return ControlTickPlan(np.vstack([self._commands, np.repeat(tail[None],total_ticks-len(self._commands),axis=0)]))


def control_clock_indices(durations, dt):
    durations = np.asarray(durations,dtype=float)
    if durations.ndim != 1 or not len(durations) or not np.all(np.isfinite(durations)) or np.any(durations <= 0):
        raise ValueError("durations must be positive and finite")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    ticks = int(round(float(durations.sum())/dt))
    if ticks < 1 or not np.isclose(ticks*dt,durations.sum(),rtol=0,atol=1e-10):
        raise ValueError("experimental horizon must span an integer number of control ticks")
    # A knot that falls between control ticks becomes active on the next tick.
    indices = np.searchsorted(np.cumsum(durations),np.arange(ticks)*dt+1e-10,side="right")
    return np.minimum(indices,len(durations)-1)


class ControlClockMPCController(SamplingMPCController):
    """Pure/fixed-waypoint software candidate, with index/exact ablation modes.

    best_control_plan is the executable command sequence. In exact mode the
    legacy best_sequence is deliberately unused; there is no lossy projection
    of a retained plan back onto proposal slots. Caller must reset on unrelated
    episodes and call advance_plan only after actual simulated execution.
    """
    _evaluator_class = SamplingMPCController

    def __init__(self, config, robot_radius=0.18, *, continuation="exact"):
        if continuation not in ("index","exact"):
            raise ValueError("continuation must be index or exact")
        super().__init__(config,robot_radius)
        self.continuation = continuation
        self._clock_indices = control_clock_indices(self.prediction_step_durations_s,self.dt)
        evaluation_config = copy.deepcopy(config)
        evaluation_config.pop("prediction_timing",None)
        evaluation_config["horizon"] = len(self._clock_indices)
        self._evaluator = self._evaluator_class(evaluation_config,robot_radius)
        self.best_control_plan = None
        self.last_decision = None

    def reset(self, seed=None):
        super().reset(seed)
        self.best_control_plan = None
        self.last_decision = None
        self._evaluator.reset(seed)

    def advance_plan(self, executed_ticks=1):
        # Validate even when no plan exists.
        if isinstance(executed_ticks,bool) or not isinstance(executed_ticks,(int,np.integer)) or executed_ticks < 0:
            raise ValueError("executed_ticks must be a non-negative integer")
        if self.best_control_plan is not None:
            self.best_control_plan = self.best_control_plan.advance(executed_ticks)

    def control(self, state, goal, obstacles, bounds):
        return self._control_clock(state,goal,goal,obstacles,bounds)

    def control_guided_by_waypoint(self,state,goal,waypoint,obstacles,bounds):
        waypoint = np.asarray(waypoint,dtype=float)
        if waypoint.shape != (2,) or not np.all(np.isfinite(waypoint)):
            raise ValueError("waypoint must be finite [x, y]")
        return self._control_clock(state,goal,waypoint,obstacles,bounds)

    def _replace_control_clock_candidates(self, controls):
        """Identity hook for experimental fixed-budget proposal banks."""
        return controls

    def _warm_tail_command(self, state, target, nominal):
        """Default tail preserves historical continuation behavior exactly."""
        return nominal[-1]

    def _select_candidate(self, controls, costs, state, goal, warm_available):
        """Return a bank index, or None to request a gated stop without a plan."""
        return int(np.argmin(costs))

    def _control_clock(self,state,goal,target,obstacles,bounds):
        prepared = self._prepare_control_clock(state, goal, target, obstacles, bounds)
        winner = self._select_candidate(prepared['controls'], prepared['costs'],
            prepared['state'], prepared['goal'], prepared['warm_available'])
        if prepared['timing'] is not None:
            started, generated, scored = prepared['timing']
            feature_seconds = getattr(self, 'feature_seconds', 0.)
            self.last_timings = dict(generation_s=generated-started,
                rollout_s=scored-generated, features_s=feature_seconds,
                selection_s=perf_counter()-scored-feature_seconds)
        return self._commit_control_clock(prepared, winner)

    def _prepare_control_clock(self,state,goal,target,obstacles,bounds):
        timed = getattr(self._evaluator, "collect_candidate_features", False)
        if timed:
            started = perf_counter()
        state,goal,target = map(lambda x:np.asarray(x,dtype=float),(state,goal,target))
        nominal = self._goal_seeking_sequence(state,target)
        random_start = self._navigation_random_start_index()
        proposals = self._sample_controls(nominal,random_start_index=random_start)
        if self.num_samples > self._TURN_DRIVE_INDEX:
            proposals[self._TURN_DRIVE_INDEX] = self._waypoint_turn_then_drive_sequence(state,target)
        for index,sequence in enumerate(self._symmetric_maneuver_sequences(state,goal),start=self._MANEUVER_START_INDEX):
            if index >= random_start:
                break
            proposals[index] = sequence
        self._reserve_global_goal_fallback(proposals,state,goal)
        controls = self._replace_control_clock_candidates(proposals[:,self._clock_indices].copy())
        warm_available = self.best_control_plan is not None
        if self.continuation == "exact" and warm_available and self.num_samples > self._WARM_START_INDEX:
            tail = self._warm_tail_command(state, target, nominal)
            controls[self._WARM_START_INDEX] = self.best_control_plan.extend(len(self._clock_indices),tail).commands
        evaluator = self._evaluator
        evaluator.previous_action = self.previous_action.copy()
        evaluator.set_prediction_applied_command_feedback(self._prediction_initial_command_state())
        if timed:
            generated = perf_counter()
        costs = evaluator._rollout_cost(controls,state,goal,obstacles,bounds)
        if timed:
            scored = perf_counter()
        return dict(state=state, goal=goal, obstacles=obstacles, bounds=bounds,
            proposals=proposals, controls=controls, costs=costs, warm_available=warm_available,
            timing=(started, generated, scored) if timed else None)

    def _commit_control_clock(self, prepared, winner):
        state, obstacles, bounds = (prepared[k] for k in ('state', 'obstacles', 'bounds'))
        proposals, controls, costs = (prepared[k] for k in ('proposals', 'controls', 'costs'))
        warm_available = prepared['warm_available']
        evaluator = self._evaluator
        chosen = np.zeros_like(controls[0]) if winner is None else controls[winner]
        first = np.flatnonzero(np.abs(chosen[:,0]) > 1e-8)
        self.last_decision = {
            "winner":winner,"cost":None if winner is None else float(costs[winner]),
            "warm_available":warm_available,
            "warm_cost":None if self.num_samples <= self._WARM_START_INDEX else float(costs[self._WARM_START_INDEX]),
            "first_motion_s":None if not len(first) else float(first[0]*self.dt),
            "selected_first_action":chosen[0].tolist(),
        }
        action = evaluator._hard_safety_gate_action(chosen[0],state,obstacles,bounds)
        for field in ("last_hard_safety_gate_applied","last_hard_safety_immediate_stop_required",
                      "last_hard_safety_current_clearance_m","last_hard_safety_next_clearance_m"):
            setattr(self,field,getattr(evaluator,field))
        if self.last_hard_safety_gate_applied or winner is None:
            self.best_control_plan = None
            self.best_sequence = None
        else:
            self.best_control_plan = ControlTickPlan(chosen)
            self.best_sequence = proposals[winner].copy() if self.continuation == "index" else None
        self.previous_action = action.copy()
        return action
