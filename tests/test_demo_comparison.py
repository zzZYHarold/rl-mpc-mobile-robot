"""Regression tests for bundled lightweight NumPy demo policies."""

from __future__ import annotations

import unittest
from pathlib import Path

from rl_mpc.utils.config import load_yaml
from scripts.run_demo import (
    DEFAULT_RL_MPC_MODEL,
    DEFAULT_RL_ONLY_MODEL,
    run_policy_mode,
    run_pure_mpc,
)

ROOT = Path(__file__).resolve().parents[1]


class DemoComparisonTests(unittest.TestCase):
    def test_bundled_demo_models_hard_seed21(self) -> None:
        sim_config = load_yaml(ROOT / "configs" / "sim.yaml")
        mpc_config = load_yaml(ROOT / "configs" / "mpc.yaml")

        _, rl_only_info, env_a = run_policy_mode(
            "rl_only", sim_config, mpc_config, "hard", 21, DEFAULT_RL_ONLY_MODEL
        )
        _, mpc_info, env_b = run_pure_mpc(sim_config, mpc_config, "hard", 21)
        _, rl_mpc_info, env_c = run_policy_mode(
            "rl_mpc", sim_config, mpc_config, "hard", 21, DEFAULT_RL_MPC_MODEL
        )
        env_a.close()
        env_b.close()
        env_c.close()

        self.assertFalse(rl_only_info["success"])
        self.assertFalse(mpc_info["success"])
        self.assertTrue(rl_mpc_info["success"])
        self.assertFalse(rl_mpc_info["collision"])
        self.assertEqual(rl_mpc_info["steps"], 187)


if __name__ == "__main__":
    unittest.main()
