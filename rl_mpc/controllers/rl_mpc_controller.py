'''RL-reference tracking controller built on the Sampling MPC.'''

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rl_mpc.controllers.mpc_controller import SamplingMPCController
from rl_mpc.envs.world_generator import CircleObstacle


class RLMPCController(SamplingMPCController):
    '''Sampling MPC that tracks an RL reference and applies a hard safety gate.'''

    def __init__(self, config: dict[str, Any], robot_radius: float = 0.18) -> None:
        super().__init__(config, robot_radius=robot_radius)
        self.tracking_weight = float(config.get('weights', {}).get('tracking', 10.0))
        self.last_reference_action = np.zeros(2, dtype=float)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed=seed)
        self.last_reference_action = np.zeros(2, dtype=float)

    def filter(
        self,
        state: np.ndarray,
        goal: np.ndarray,
        obstacles: Sequence[CircleObstacle],
        bounds: tuple[float, float, float, float],
        reference_action: np.ndarray | Sequence[float],
    ) -> np.ndarray:
        '''Track a clipped RL reference with MPC, then apply the hard safety gate.'''
        reference = np.asarray(reference_action, dtype=float)
        if reference.shape != (2,):
            raise ValueError(
                'reference_action must have shape (2,) for [v_ref, omega_ref]'
            )
        reference = np.array(
            [
                np.clip(reference[0], self.v_min, self.v_max),
                np.clip(reference[1], self.omega_min, self.omega_max),
            ],
            dtype=float,
        )
        self.last_reference_action = reference.copy()

        nominal = np.repeat(reference[None, :], self.horizon, axis=0)
        controls = self._sample_controls(nominal)
        if self.num_samples > 3:
            # Slot 3 is deterministic and otherwise duplicates the nominal
            # reference. Keep slot 1 as the warm start and leave the mirrored
            # random pair in slots 4/5 intact.
            controls[3] = self._goal_seeking_sequence(
                np.asarray(state, dtype=float), np.asarray(goal, dtype=float)
            )

        costs = self._rollout_cost(controls, state, goal, obstacles, bounds)
        scales = np.array(
            [
                max(abs(self.v_min), abs(self.v_max), 1e-9),
                max(abs(self.omega_min), abs(self.omega_max), 1e-9),
            ],
            dtype=float,
        )
        normalized_error = (controls - reference[None, None, :]) / scales
        tracking_cost = np.mean(np.sum(normalized_error**2, axis=2), axis=1)
        costs += self.tracking_weight * tracking_cost

        best_index = int(np.argmin(costs))
        self.best_sequence = controls[best_index].copy()
        action = self.best_sequence[0].copy()
        action = self._hard_safety_gate_action(
            action, np.asarray(state, dtype=float), obstacles, bounds
        )
        if self.last_hard_safety_gate_applied:
            self.best_sequence = np.repeat(action[None, :], self.horizon, axis=0)
        self.previous_action = action.copy()
        return action
