'''Factory for standalone state-based controllers used by the demo.'''

from __future__ import annotations

from typing import Any

from rl_mpc.controllers.mpc_controller import SamplingMPCController


CONTROLLER_NAMES = ('mpc',)


def create_controller(
    name: str, config: dict[str, Any], robot_radius: float
) -> SamplingMPCController:
    '''Create the standalone MPC controller selected by the demo CLI.'''
    if name == 'mpc':
        return SamplingMPCController(config, robot_radius=robot_radius)
    # Policy-aware RL modes are constructed by training/evaluation paths.
    raise ValueError(
        f'controller must be one of {CONTROLLER_NAMES}, got {name!r}'
    )
