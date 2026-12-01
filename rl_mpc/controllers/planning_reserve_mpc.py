"""M1 experimental scoring reserve. No deployment wiring or execution-gate change."""
import math
import numpy as np
from .mpc_controller import SamplingMPCController, wrap_angle
from .terminal_heading_mpc import GoalRegionHeadingEvaluator, GoalRegionHeadingMPCController
from .drive_arc_mpc import DriveArcMPCController


class PlanningReserveMixin:
    reserve_enabled = True

    def _planning_collision_flags(self, original, controls, state, obstacles, bounds):
        if not self.reserve_enabled:
            return original
        if (self.footprint_type != 'rectangle' or self.prediction_actuator_model is None
                or not np.all(self.prediction_step_durations_s == self.dt)):
            raise ValueError('M1 requires rectangle, actuator and control-clock prediction')
        if not np.isfinite(controls).all() or not np.isfinite(state).all():
            raise ValueError('Nonfinite M1 input')
        models = reserve_models(self.prediction_actuator_model)
        count = len(controls)
        total = 4*count
        x, y, theta = [np.full(total, value) for value in state[:3]]
        velocity = np.tile(state[3:5], (total, 1)) if len(state) >= 5 else np.zeros((total, 2))
        applied = np.tile(self._prediction_initial_command_state(), (total, 1))
        decay = np.repeat([[m['v_state_decay'], m['omega_state_decay']] for m in models], count, axis=0)
        # Same control-clock coefficient arithmetic as the nominal rollout.
        powered = decay**1.0
        gain = np.repeat([[m['v_command_gain'], m['omega_command_gain']] for m in models], count, axis=0)
        gain = gain*(1-powered)/(1-decay)
        if not np.isfinite(gain).all():
            raise ValueError('Nonfinite M1 model')
        radius = math.hypot(self.footprint_half_length_m, self.footprint_half_width_m)
        fixed = 2*math.sqrt(2)*.005+2*radius*math.sin(.01)
        slope = 2*math.sin(.01/2)
        path = np.zeros(total)
        ox, oy, radii = [np.asarray([getattr(o, field) for o in obstacles]) for field in ('x','y','radius')]

        def clearance():
            value = self._boundary_clearance(x, y, theta, bounds)
            if len(ox):
                value = np.minimum(value, self._obstacle_clearance_matrix(x,y,theta,ox,oy,radii).min(axis=1))
            return value

        previous = clearance()-fixed
        initial_intrusion = bool(np.any(previous < self.hard_safety_buffer_m))
        minimum = previous.copy()
        violation = np.zeros(total, dtype=bool)
        for step in range(self.horizon):
            commands = np.tile(controls[:,step], (4,1))
            applied = self._prediction_applied_command(commands, applied)
            velocity = powered*velocity+gain*applied
            if self.prediction_v_limits is not None:
                velocity[:,0] = np.clip(velocity[:,0], *self.prediction_v_limits)
            if self.prediction_omega_limits is not None:
                velocity[:,1] = np.clip(velocity[:,1], *self.prediction_omega_limits)
            x += velocity[:,0]*np.cos(theta)*self.dt
            y += velocity[:,0]*np.sin(theta)*self.dt
            theta = wrap_angle(theta+velocity[:,1]*self.dt)
            path += np.abs(velocity[:,0])*self.dt
            following = clearance()-fixed-slope*path
            if not np.isfinite(following).all():
                raise ValueError('Nonfinite M1 clearance')
            violation |= (following <= 0) | self._hard_buffer_violation(previous, following, commands)
            minimum = np.minimum(minimum, following)
            previous = following
        reserve = violation.reshape(4,count).any(axis=0)
        combined = original | reserve
        self.reserve_diagnostics = dict(
            initial_reserve_intrusion=initial_intrusion,
            violating_candidate_count=int(combined.sum()),
            reserve_unavailable=bool(combined.all()),
            reserve_flags=reserve, combined_flags=combined,
            min_lower_clearance=minimum.reshape(4,count).min(axis=0))
        return combined


def reserve_models(nominal):
    if any(not math.isfinite(x) for x in nominal.values()):
        raise ValueError('Nonfinite actuator model')
    lag = dict(nominal)
    for axis in ('v','omega'):
        a,b = nominal[axis+'_state_decay'],nominal[axis+'_command_gain']
        if not 0 < a < 1 or b < 0:
            raise ValueError('Unsupported actuator model')
        aa = a**(1/1.5)
        lag[axis+'_state_decay'] = aa
        lag[axis+'_command_gain'] = b*(1-aa)/(1-a)
    return [dict(nominal),lag,
            {**nominal,'v_command_gain':nominal['v_command_gain']*.9},
            {**nominal,'omega_command_gain':nominal['omega_command_gain']*1.1}]


class ReserveEvaluator(PlanningReserveMixin, SamplingMPCController):
    pass


class ReserveHeadingEvaluator(PlanningReserveMixin, GoalRegionHeadingEvaluator):
    pass


class ReserveControllerMixin:
    def _control_clock(self, *args):
        action = super()._control_clock(*args)
        if self._evaluator.reserve_enabled:
            d = self._evaluator.reserve_diagnostics
            winner = self.last_decision['winner']
            self.last_decision['planning_reserve'] = dict(
                initial_reserve_intrusion=d['initial_reserve_intrusion'],
                violating_candidate_count=d['violating_candidate_count'],
                reserve_unavailable=d['reserve_unavailable'],
                winner_reserve_violation=bool(d['reserve_flags'][winner]),
                winner_violation=bool(d['combined_flags'][winner]),
                winner_min_lower_clearance_m=float(d['min_lower_clearance'][winner]))
        return action


class ReserveBaselineController(ReserveControllerMixin, DriveArcMPCController):
    _evaluator_class = ReserveEvaluator


class ReserveCandidateController(ReserveControllerMixin, GoalRegionHeadingMPCController):
    _evaluator_class = ReserveHeadingEvaluator
