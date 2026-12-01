"""Experimental symmetric drive-then-arc coverage at a fixed shooting budget."""
import numpy as np
from .control_clock_mpc import ControlClockMPCController


class DriveArcMPCController(ControlClockMPCController):
    """Replace 64 random proposals; preserve exact continuation and cost/gate."""
    PREFIX_FRACTIONS = (0., 1/48, 1/24, 1/12, 1/6, 1/3, 1/2, 2/3)
    COVERAGE_COUNT = 64

    def __init__(self, config, robot_radius=0.18):
        super().__init__(config, robot_radius, continuation="exact")
        self.coverage_start = self._navigation_random_start_index()
        if self.num_samples - self.coverage_start < self.COVERAGE_COUNT + 64:
            raise ValueError("Drive-arc experiment requires at least 64 remaining random slots")
        if self.v_min != 0 or self.v_max <= 0 or min(-self.omega_min, self.omega_max) <= 0:
            raise ValueError("Drive-arc experiment requires nonnegative forward speed and two steering signs")
        self._drive_arc_bank = self._build_drive_arc_bank()

    def _build_drive_arc_bank(self):
        ticks = len(self._clock_indices)
        time = np.arange(ticks) * self.dt
        horizon = ticks * self.dt
        maximum_turn = min(-self.omega_min, self.omega_max)
        bank = []
        for fraction in self.PREFIX_FRACTIONS:
            prefix = time < fraction * horizon - 1e-10
            for speed_fraction in (.5, 1.):
                for turn_fraction in (.5, 1.):
                    for sign in (-1., 1.):
                        sequence = np.empty((ticks, 2))
                        sequence[:, 0] = speed_fraction * self.v_max
                        sequence[:, 1] = sign * turn_fraction * maximum_turn
                        sequence[prefix, 1] = 0.
                        bank.append(sequence)
        return np.asarray(bank)

    def _replace_control_clock_candidates(self, controls):
        # Start at the first random pair, so no retained mirror pair is split.
        # All original random samples are still generated: RNG/retained slots match.
        start = self.coverage_start
        controls[start:start + self.COVERAGE_COUNT] = self._drive_arc_bank
        return controls
