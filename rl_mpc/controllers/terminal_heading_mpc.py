"""Single experimental terminal-heading intervention; no deployment wiring."""
import numpy as np
from .mpc_controller import SamplingMPCController
from .warm_tail_mpc import OriginalWarmTailMPCController


class GoalRegionHeadingEvaluator(SamplingMPCController):
    # Existing episode goal tolerance, checked against every scheduled job.
    goal_region_radius_m = 0.15

    def _terminal_heading_cost(self, final_distance, heading_error):
        return np.where(final_distance <= self.goal_region_radius_m,
                        0.0, self.heading_weight * heading_error)


class GoalRegionHeadingMPCController(OriginalWarmTailMPCController):
    _evaluator_class = GoalRegionHeadingEvaluator
