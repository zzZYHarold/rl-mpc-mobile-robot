"""Single-factor software experiment: original pursuit only for warm extension."""
import copy
from .mpc_controller import SamplingMPCController
from .proposal_deadband_mpc import ProposalDeadbandMPCController


class OriginalWarmTailMPCController(ProposalDeadbandMPCController):
    """Keep PR56 proposals; append the unregularized nominal's final command.

    The auxiliary generator uses the original coarse prediction timing and
    actuator model. It never samples, scores, selects or executes a command.
    No deployment entry point instantiates this experimental controller.
    """
    def __init__(self, config, robot_radius=0.18):
        super().__init__(config, robot_radius, deadband_rad=.02)
        self._tail_generator = SamplingMPCController(copy.deepcopy(config), robot_radius)

    def _warm_tail_command(self, state, target, nominal):
        self._tail_generator.set_prediction_applied_command_feedback(
            self._prediction_initial_command_state())
        return self._tail_generator._goal_seeking_sequence(state, target)[-1]
