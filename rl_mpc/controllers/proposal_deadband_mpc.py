"""Experimental pursuit-proposal regularization; no deployment entry uses it."""
import numpy as np
from .pure_pursuit import PurePursuitController
from .drive_arc_mpc import DriveArcMPCController
from rl_mpc.utils.geometry import wrap_angle


class ProposalDeadbandPursuit(PurePursuitController):
    """Soft-threshold bearing feedback inside proposals, not executed output."""
    def __init__(self, original, deadband_rad):
        if not np.isfinite(deadband_rad) or deadband_rad < 0:
            raise ValueError("deadband must be finite and nonnegative")
        super().__init__(original.max_speed, original.max_omega,
                         original.heading_gain, original.slow_radius)
        self.deadband_rad = float(deadband_rad)

    def control(self, state, goal):
        action = super().control(state, goal)
        if self.deadband_rad == 0:
            return action
        delta = goal - state[:2]
        error = float(wrap_angle(np.arctan2(delta[1], delta[0]) - state[2]))
        error = np.sign(error) * max(0., abs(error) - self.deadband_rad)
        action[1] = np.clip(self.heading_gain * error, -self.max_omega, self.max_omega)
        return action


class ProposalDeadbandMPCController(DriveArcMPCController):
    """Same evaluator, clock, continuation, random draws and 256-slot budget."""
    def __init__(self, config, robot_radius=0.18, *, deadband_rad=0.02):
        super().__init__(config, robot_radius)
        self.goal_controller = ProposalDeadbandPursuit(self.goal_controller, deadband_rad)
