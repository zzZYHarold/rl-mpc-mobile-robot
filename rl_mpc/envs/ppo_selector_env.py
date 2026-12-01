"""Gym candidate-selector contract; no policy network, trainer or hardware transport."""
import copy
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from rl_mpc.autonomy.core import SensorFrame
from rl_mpc.autonomy.selector_session import SelectorSession
from rl_mpc.envs.low_speed_plant import plant_step
from rl_mpc.envs.world_generator import CircleObstacle
from rl_mpc.sensors.lidar import Lidar2D


class InitialGoalReached(RuntimeError):
    """Zero-transition episode: collector must record completion, not invent a step."""


class PpoSelectorEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, scene, *, initial_state=(0., 0., 0., 0., 0.),
                 initial_applied=(0., 0.), session=None):
        super().__init__()
        self.scene = copy.deepcopy(scene)
        self.initial_state = np.array(initial_state, dtype=float, copy=True)
        self.initial_applied = np.array(initial_applied, dtype=float, copy=True)
        self.session = session if session is not None else SelectorSession()
        self.lidar = Lidar2D(32, 3.)
        self.action_space = spaces.Discrete(257)
        self.observation_space = spaces.Dict(dict(
            state=spaces.Box(np.r_[np.zeros(32), -1., -1., 0., -1.].astype(np.float32),
                             np.ones(36, dtype=np.float32)),
            applied_command=spaces.Box(np.array([0., -1.], dtype=np.float32), np.ones(2, dtype=np.float32)),
            candidates=spaces.Box(-np.inf, np.inf, (256, 16), dtype=np.float32),
            remaining_time=spaces.Box(0., 1., (1,), dtype=np.float32),
            action_mask=spaces.MultiBinary(257)))

    def _frame(self):
        obstacles = tuple(CircleObstacle(*o) for o in self.scene['obstacles'])
        stamp = self.tick*.1
        return SensorFrame(stamp, stamp, stamp, stamp,
            self.lidar.scan(self.state[:3], obstacles, self.scene['bounds'], normalize=False),
            self.state.copy(), np.asarray(self.scene['goal'], dtype=float), obstacles,
            tuple(self.scene['bounds']), source='ppo_selector_sim')

    def reset(self, *, seed=None, options=None):
        if self.session._busy:
            raise RuntimeError('reset during an operation')
        self.session.cancel()
        super().reset(seed=seed)
        if options:
            raise ValueError('v1 has no reset overrides or automatic resampling')
        self.state, self.applied = self.initial_state.copy(), self.initial_applied.copy()
        self.tick = 0
        observation = self.session.reset(self._frame(), self.applied, seed=seed)
        if observation is None:
            raise InitialGoalReached('initial goal reached: zero steps and zero reward')
        return observation, dict(decision_id=self.session.batch.decision_id)

    def _execute(self, command, immediate_stop):
        self.state, self.applied = plant_step(self.state, command, self.applied,
                                             self.session.adapter['mpc'], immediate_stop)
        self.tick += 1
        return self._frame(), self.applied.copy()

    def step(self, action):
        if self.session.batch is None:
            raise RuntimeError('reset required; no active candidate batch')
        return self.session.step(self.session.batch.decision_id, action, self._execute)

    def close(self):
        self.session.cancel()
