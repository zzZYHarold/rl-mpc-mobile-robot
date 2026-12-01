'''Tests for the Phase 3 RL reference filter and Gymnasium wrapper.'''

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from rl_mpc.controllers.rl_mpc_controller import RLMPCController
from rl_mpc.envs.mobile_robot_env import MobileRobotEnv
from rl_mpc.envs.rl_mpc_env import RLMPCEnv
from rl_mpc.envs.world_generator import CircleObstacle
from rl_mpc.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


class RLMPCControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sim_config = load_yaml(ROOT / 'configs' / 'sim.yaml')
        cls.mpc_config = load_yaml(ROOT / 'configs' / 'mpc.yaml')

    def test_filter_is_bounded_and_seed_reproducible(self) -> None:
        env = MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple')
        env.reset(seed=17)
        first = RLMPCController(
            copy.deepcopy(self.mpc_config), env.robot_radius
        )
        second = RLMPCController(
            copy.deepcopy(self.mpc_config), env.robot_radius
        )
        first.reset(seed=17)
        second.reset(seed=17)
        reference = np.array([0.5, -0.4])
        first_action = first.filter(
            env.state, env.goal, env.obstacles, env.bounds, reference
        )
        second_action = second.filter(
            env.state, env.goal, env.obstacles, env.bounds, reference
        )
        np.testing.assert_allclose(first_action, second_action)
        self.assertTrue(env.action_space.contains(first_action.astype(np.float32)))

    def test_filter_rejects_bad_shape_and_clips_reference(self) -> None:
        env = MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple')
        env.reset(seed=3)
        controller = RLMPCController(self.mpc_config, env.robot_radius)
        with self.assertRaises(ValueError):
            controller.filter(
                env.state, env.goal, env.obstacles, env.bounds, [0.2]
            )
        controller.filter(
            env.state,
            env.goal,
            env.obstacles,
            env.bounds,
            [10.0, -10.0],
        )
        np.testing.assert_allclose(
            controller.last_reference_action, [0.6, -1.5]
        )

    def test_prediction_limits_only_clip_rollout_action(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['prediction_v_limits'] = [0.0, 0.05]
        config['prediction_omega_limits'] = [-0.2, 0.2]
        controller = RLMPCController(config, robot_radius=0.18)
        raw = np.array([0.6, -1.5])
        predicted = controller._prediction_action(raw)
        np.testing.assert_allclose(predicted, [0.05, -0.2])
        np.testing.assert_allclose(raw, [0.6, -1.5])
        self.assertEqual(controller.v_max, 0.6)
        self.assertEqual(controller.omega_min, -1.5)
        self.assertEqual(controller.omega_max, 1.5)

    def test_rectangle_footprint_catches_front_corner_collision_missed_by_circle(self) -> None:
        circle = RLMPCController(copy.deepcopy(self.mpc_config), robot_radius=0.18)
        rectangle_config = copy.deepcopy(self.mpc_config)
        rectangle_config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.03,
        }
        rectangle = RLMPCController(rectangle_config, robot_radius=0.18)
        obstacle = CircleObstacle(0.40, -0.30, 0.10)
        circle_clearance = float(circle._obstacle_clearance(0.0, 0.0, 0.0, obstacle))
        rectangle_clearance = float(
            rectangle._obstacle_clearance(0.0, 0.0, 0.0, obstacle)
        )
        self.assertGreater(circle_clearance, 0.0)
        self.assertLessEqual(rectangle_clearance, 0.0)
        self.assertEqual(rectangle.footprint_type, 'rectangle')
        self.assertAlmostEqual(rectangle.footprint_half_length_m, 0.34)
        self.assertAlmostEqual(rectangle.footprint_half_width_m, 0.3225)

    def test_rectangle_footprint_rotation_changes_corner_clearance(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.03,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        obstacle = CircleObstacle(0.46, 0.0, 0.10)
        straight = float(controller._obstacle_clearance(0.0, 0.0, 0.0, obstacle))
        quarter_turn = float(
            controller._obstacle_clearance(0.0, 0.0, np.pi / 2.0, obstacle)
        )
        self.assertLess(straight, quarter_turn)
        self.assertAlmostEqual(straight, 0.02, places=6)
        self.assertAlmostEqual(quarter_turn, 0.0375, places=6)

    def test_rectangle_reverse_ray_keeps_body_orientation(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.03,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        safe = controller._straight_path_safe_distance_m(
            position_xy=np.zeros(2),
            footprint_heading_rad=0.0,
            motion_heading_rad=np.pi,
            obstacles=[CircleObstacle(-0.55, 0.0, 0.10)],
            bounds=(-4.0, 4.0, -4.0, 4.0),
            max_distance_m=0.50,
            hard_buffer_m=0.03,
        )
        self.assertAlmostEqual(safe, 0.08, places=6)

    def test_hard_safety_gate_blocks_entry_into_rectangle_buffer(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.0,
        }
        config['hard_safety_buffer_m'] = 0.03
        config['prediction_v_limits'] = [-0.05, 0.05]
        controller = RLMPCController(config, robot_radius=0.18)
        state = np.zeros(5, dtype=float)
        obstacle = [CircleObstacle(0.342, 0.0, 0.0)]
        action = controller._hard_safety_gate_action(
            np.array([0.05, 0.0]), state, obstacle, (-4.0, 4.0, -4.0, 4.0)
        )
        np.testing.assert_allclose(action, [0.0, 0.0])
        self.assertTrue(controller.last_hard_safety_gate_applied)
        self.assertAlmostEqual(controller.last_hard_safety_current_clearance_m, 0.032)
        self.assertLess(controller.last_hard_safety_next_clearance_m, 0.03)

    def test_hard_safety_gate_requests_immediate_stop_when_zero_coasting_is_unsafe(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.0,
        }
        config['hard_safety_buffer_m'] = 0.03
        config['prediction_v_limits'] = [-0.05, 0.05]
        controller = RLMPCController(config, robot_radius=0.18)
        state = np.zeros(5, dtype=float)
        obstacle = [CircleObstacle(0.342, 0.0, 0.0)]
        controller._sequence_collision_free = lambda *args, **kwargs: False
        action = controller._hard_safety_gate_action(
            np.array([0.05, 0.0]), state, obstacle, (-4.0, 4.0, -4.0, 4.0)
        )
        np.testing.assert_allclose(action, [0.0, 0.0])
        self.assertTrue(controller.last_hard_safety_gate_applied)
        self.assertTrue(controller.last_hard_safety_immediate_stop_required)

    def test_hard_safety_gate_escalates_zero_coasting_inside_buffer(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.0,
        }
        config['hard_safety_buffer_m'] = 0.03
        config['prediction_v_limits'] = [-0.03, 0.20]
        config['prediction_actuator_model'] = {
            'v_state_decay': 0.69,
            'v_command_gain': 0.31,
            'omega_state_decay': 0.86,
            'omega_command_gain': 0.14,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        state = np.array([0.0, 0.0, 0.0, 0.20, 0.0])
        obstacle = [CircleObstacle(0.335, 0.0, 0.0)]
        action = controller._hard_safety_gate_action(
            np.zeros(2), state, obstacle, (-4.0, 4.0, -4.0, 4.0)
        )
        np.testing.assert_allclose(action, [0.0, 0.0])
        self.assertLess(
            controller.last_hard_safety_next_clearance_m,
            controller.last_hard_safety_current_clearance_m,
        )
        self.assertTrue(controller.last_hard_safety_gate_applied)
        self.assertTrue(controller.last_hard_safety_immediate_stop_required)

    def test_hard_safety_gate_blocks_tangential_motion_inside_buffer(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.0,
        }
        config['hard_safety_buffer_m'] = 0.03
        config['prediction_v_limits'] = [-0.05, 0.05]
        controller = RLMPCController(config, robot_radius=0.18)
        state = np.zeros(5, dtype=float)
        obstacle = [CircleObstacle(0.0, -0.301, 0.0)]
        action = controller._hard_safety_gate_action(
            np.array([0.05, 0.0]), state, obstacle, (-4.0, 4.0, -4.0, 4.0)
        )
        np.testing.assert_allclose(action, [0.0, 0.0])
        self.assertTrue(controller.last_hard_safety_gate_applied)
        self.assertLess(controller.last_hard_safety_current_clearance_m, 0.03)
        self.assertAlmostEqual(
            controller.last_hard_safety_next_clearance_m,
            controller.last_hard_safety_current_clearance_m,
        )

    def test_hard_safety_gate_allows_escape_from_buffer(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['robot_footprint'] = {
            'type': 'rectangle',
            'length_m': 0.620,
            'width_m': 0.585,
            'margin_m': 0.0,
        }
        config['hard_safety_buffer_m'] = 0.03
        config['prediction_v_limits'] = [-0.05, 0.05]
        controller = RLMPCController(config, robot_radius=0.18)
        state = np.zeros(5, dtype=float)
        obstacle = [CircleObstacle(0.335, 0.0, 0.0)]
        action = controller._hard_safety_gate_action(
            np.array([-0.05, 0.0]), state, obstacle, (-4.0, 4.0, -4.0, 4.0)
        )
        np.testing.assert_allclose(action, [-0.05, 0.0])
        self.assertFalse(controller.last_hard_safety_gate_applied)
        self.assertGreater(
            controller.last_hard_safety_next_clearance_m,
            controller.last_hard_safety_current_clearance_m,
        )

    def test_max_soft_obstacle_aggregation_avoids_duplicate_ray_penalty(self) -> None:
        sum_config = copy.deepcopy(self.mpc_config)
        max_config = copy.deepcopy(self.mpc_config)
        max_config['soft_obstacle_aggregation'] = 'max'
        sum_controller = RLMPCController(sum_config, robot_radius=0.18)
        max_controller = RLMPCController(max_config, robot_radius=0.18)
        controls = np.zeros((1, sum_controller.horizon, 2), dtype=float)
        state = np.zeros(5, dtype=float)
        goal = np.array([2.0, 0.0])
        duplicate = CircleObstacle(0.45, 0.0, 0.10)
        bounds = (-4.0, 4.0, -4.0, 4.0)
        sum_cost = sum_controller._rollout_cost(
            controls, state, goal, [duplicate, duplicate], bounds
        )[0]
        max_cost = max_controller._rollout_cost(
            controls, state, goal, [duplicate, duplicate], bounds
        )[0]
        self.assertGreater(sum_cost, max_cost)
        self.assertEqual(sum_controller.soft_obstacle_aggregation, 'sum')
        self.assertEqual(max_controller.soft_obstacle_aggregation, 'max')

    def test_soft_obstacle_step_scale_defaults_to_legacy_and_scales_only_soft_cost(self) -> None:
        legacy_config = copy.deepcopy(self.mpc_config)
        scaled_config = copy.deepcopy(self.mpc_config)
        for config in (legacy_config, scaled_config):
            config['soft_obstacle_aggregation'] = 'max'
            config['weights'] = {
                **config['weights'],
                'goal': 0.0,
                'running_goal': 0.0,
                'heading': 0.0,
                'control_effort': 0.0,
                'smoothness': 0.0,
            }
        scaled_config['soft_obstacle_step_scale'] = 0.20
        legacy = RLMPCController(legacy_config, robot_radius=0.18)
        scaled = RLMPCController(scaled_config, robot_radius=0.18)
        self.assertEqual(legacy.soft_obstacle_step_scale, 1.0)
        self.assertEqual(scaled.soft_obstacle_step_scale, 0.20)
        controls = np.zeros((1, legacy.horizon, 2), dtype=float)
        state = np.zeros(5, dtype=float)
        goal = np.array([2.0, 0.0])
        obstacle = [CircleObstacle(0.45, 0.0, 0.10)]
        bounds = (-4.0, 4.0, -4.0, 4.0)
        legacy_cost = legacy._rollout_cost(controls, state, goal, obstacle, bounds)[0]
        scaled_cost = scaled._rollout_cost(controls, state, goal, obstacle, bounds)[0]
        self.assertAlmostEqual(scaled_cost, 0.20 * legacy_cost, places=10)

    def test_soft_obstacle_step_scale_rejects_nonpositive_values(self) -> None:
        for value in (0.0, -0.1, float('nan')):
            config = copy.deepcopy(self.mpc_config)
            config['soft_obstacle_step_scale'] = value
            with self.assertRaises(ValueError):
                RLMPCController(config, robot_radius=0.18)

    def test_prediction_actuator_model_applies_first_order_response(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['prediction_v_limits'] = [0.0, 0.05]
        config['prediction_omega_limits'] = [-0.2, 0.2]
        config['prediction_actuator_model'] = {
            'v_state_decay': 0.75,
            'v_command_gain': 0.08,
            'omega_state_decay': 0.85,
            'omega_command_gain': 0.04,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        predicted = controller._prediction_velocity(
            np.array([0.05, 0.2]), np.array([0.02, -0.04])
        )
        np.testing.assert_allclose(
            predicted, [0.75 * 0.02 + 0.08 * 0.05, 0.85 * -0.04 + 0.04 * 0.2]
        )

    def test_prediction_command_slew_matches_pi_gateway_interpolation(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['dt'] = 0.1
        config['prediction_v_limits'] = [-0.03, 0.20]
        config['prediction_omega_limits'] = [-0.10, 0.10]
        config['prediction_command_slew'] = {
            'linear_acceleration_mps2': 1.0,
            'linear_deceleration_mps2': 2.0,
            'angular_acceleration_radps2': 4.0,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        first = controller._prediction_applied_command(
            np.array([0.20, 0.10]), np.array([0.0, 0.0])
        )
        np.testing.assert_allclose(first, [0.10, 0.10])
        second = controller._prediction_applied_command(
            np.array([0.20, 0.10]), first
        )
        np.testing.assert_allclose(second, [0.20, 0.10])

    def test_prediction_command_slew_stops_translation_before_reversing(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['dt'] = 0.1
        config['prediction_v_limits'] = [-0.03, 0.20]
        config['prediction_omega_limits'] = [-0.10, 0.10]
        config['prediction_command_slew'] = {
            'linear_acceleration_mps2': 1.0,
            'linear_deceleration_mps2': 2.0,
            'angular_acceleration_radps2': 4.0,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        stopped = controller._prediction_applied_command(
            np.array([-0.03, 0.0]), np.array([0.20, 0.0])
        )
        np.testing.assert_allclose(stopped, [0.0, 0.0])
        reversed_command = controller._prediction_applied_command(
            np.array([-0.03, 0.0]), stopped
        )
        np.testing.assert_allclose(reversed_command, [-0.03, 0.0])

    def test_fitted_chassis_response_has_unit_dc_gain(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['prediction_v_limits'] = [-0.03, 0.20]
        config['prediction_omega_limits'] = [-0.10, 0.10]
        config['prediction_actuator_model'] = {
            'v_state_decay': 0.69,
            'v_command_gain': 0.31,
            'omega_state_decay': 0.86,
            'omega_command_gain': 0.14,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        self.assertAlmostEqual(
            controller.prediction_actuator_model['v_state_decay']
            + controller.prediction_actuator_model['v_command_gain'], 1.0
        )
        self.assertAlmostEqual(
            controller.prediction_actuator_model['omega_state_decay']
            + controller.prediction_actuator_model['omega_command_gain'], 1.0
        )
        velocity = np.zeros(2)
        for _ in range(100):
            velocity = controller._prediction_velocity_from_applied(
                np.array([0.20, 0.10]), velocity
            )
        np.testing.assert_allclose(velocity, [0.20, 0.10], atol=1e-6)

    def test_prediction_applied_feedback_seeds_rollout_command_state(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['dt'] = 0.1
        config['prediction_v_limits'] = [-0.03, 0.20]
        config['prediction_omega_limits'] = [-0.10, 0.10]
        config['prediction_command_slew'] = {
            'linear_acceleration_mps2': 1.0,
            'linear_deceleration_mps2': 2.0,
            'angular_acceleration_radps2': 4.0,
        }
        controller = RLMPCController(config, robot_radius=0.18)
        controller.previous_action = np.array([0.20, 0.10])
        controller.set_prediction_applied_command_feedback(
            np.array([0.05, -0.02])
        )
        np.testing.assert_allclose(
            controller._prediction_initial_command_state(), [0.05, -0.02]
        )
        next_applied = controller._prediction_applied_command(
            np.array([0.20, 0.10]), controller._prediction_initial_command_state()
        )
        np.testing.assert_allclose(next_applied, [0.15, 0.10])
        controller.reset(seed=5)
        self.assertIsNone(controller.prediction_applied_command_feedback)
        np.testing.assert_allclose(controller._prediction_initial_command_state(), [0.0, 0.0])

    def test_prediction_velocity_without_model_matches_clipped_command(self) -> None:
        config = copy.deepcopy(self.mpc_config)
        config['prediction_v_limits'] = [0.0, 0.05]
        config['prediction_omega_limits'] = [-0.2, 0.2]
        controller = RLMPCController(config, robot_radius=0.18)
        predicted = controller._prediction_velocity(
            np.array([0.6, -1.5]), np.array([0.01, 0.03])
        )
        np.testing.assert_allclose(predicted, [0.05, -0.2])

    def test_dangerous_reference_can_be_overridden(self) -> None:
        controller = RLMPCController(self.mpc_config, robot_radius=0.18)
        controller.reset(seed=9)
        state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        reference = np.array([0.6, 0.0])
        action = controller.filter(
            state,
            np.array([2.0, 0.0]),
            [CircleObstacle(0.65, 0.0, 0.25)],
            (-4.0, 4.0, -4.0, 4.0),
            reference,
        )
        self.assertFalse(np.allclose(action, reference))

    def test_wrapper_reports_reference_execution_and_solve_time(self) -> None:
        base = MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple')
        env = RLMPCEnv(base, copy.deepcopy(self.mpc_config))
        observation, _ = env.reset(seed=13)
        self.assertTrue(env.observation_space.contains(observation))
        observation, reward, _, _, info = env.step(np.array([0.4, 0.2]))
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(np.asarray(info['reference_action']).shape, (2,))
        self.assertEqual(np.asarray(info['executed_action']).shape, (2,))
        self.assertGreater(float(info['mpc_solve_time_ms']), 0.0)
        self.assertEqual(reward, info['environment_reward'])
        self.assertEqual(info['ppo_mpc_correction_penalty'], 0.0)
        self.assertGreaterEqual(info['ppo_mpc_correction_sq'], 0.0)
        self.assertAlmostEqual(
            info['ppo_mpc_correction_magnitude'] ** 2,
            info['ppo_mpc_correction_sq'],
        )

    def test_correction_penalty_formula_and_zero_weight_parity(self) -> None:
        zero_env = RLMPCEnv(
            MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple'),
            copy.deepcopy(self.mpc_config),
        )
        shaped_env = RLMPCEnv(
            MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple'),
            copy.deepcopy(self.mpc_config),
            correction_penalty_weight=0.25,
            correction_rate_threshold=0.0,
        )
        zero_env.reset(seed=29)
        shaped_env.reset(seed=29)
        action = np.array([0.6, 1.5])
        _, zero_reward, _, _, zero_info = zero_env.step(action)
        _, shaped_reward, _, _, shaped_info = shaped_env.step(action)
        np.testing.assert_allclose(
            zero_info['filtered_action'], shaped_info['filtered_action']
        )
        expected_sq = (
            ((action[0] - shaped_info['filtered_action'][0]) / 0.6) ** 2
            + ((action[1] - shaped_info['filtered_action'][1]) / 1.5) ** 2
        )
        self.assertAlmostEqual(shaped_info['ppo_mpc_correction_sq'], expected_sq)
        self.assertAlmostEqual(
            shaped_info['ppo_mpc_correction_penalty'], 0.25 * expected_sq
        )
        self.assertAlmostEqual(shaped_reward, zero_reward - 0.25 * expected_sq)
        self.assertEqual(zero_reward, zero_info['environment_reward'])
        self.assertTrue(shaped_info['ppo_mpc_correction_triggered'])

    def test_correction_penalty_parameters_are_validated(self) -> None:
        base = MobileRobotEnv(copy.deepcopy(self.sim_config), world='simple')
        with self.assertRaises(ValueError):
            RLMPCEnv(
                base,
                copy.deepcopy(self.mpc_config),
                correction_penalty_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            RLMPCEnv(
                base,
                copy.deepcopy(self.mpc_config),
                correction_rate_threshold=float('nan'),
            )


if __name__ == '__main__':
    unittest.main()
