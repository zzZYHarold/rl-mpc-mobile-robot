"""Existing matched-model software plant and rectangle clearance; no hardware IO."""
import math
import numpy as np


def plant_step(state, command, applied, config, immediate_stop=False):
    """Independent matched-model Euler plant; immediate stop is idealized."""
    state = np.array(state, dtype=float, copy=True)
    if immediate_stop:
        state[3:] = 0.
        return state, np.zeros(2)
    dt = config["dt"]
    slew = config["prediction_command_slew"]
    target = np.clip(command, [config["v_limits"][0], config["omega_limits"][0]],
                     [config["v_limits"][1], config["omega_limits"][1]])
    reversing = applied[0] * target[0] < 0
    rate = slew["linear_deceleration_mps2"] if reversing or abs(target[0]) < abs(applied[0]) else slew["linear_acceleration_mps2"]
    desired = target.copy()
    if reversing:
        desired[0] = 0.
    maximum_delta = np.array([rate, slew["angular_acceleration_radps2"]]) * dt
    delta = desired - applied
    # Reachable targets are exact: subtract/add can otherwise overshoot a bound by one ULP.
    applied = np.where(np.abs(delta) <= maximum_delta, desired,
                       applied + np.clip(delta, -maximum_delta, maximum_delta))
    model = config["prediction_actuator_model"]
    state[3] = model["v_state_decay"] * state[3] + model["v_command_gain"] * applied[0]
    state[4] = model["omega_state_decay"] * state[4] + model["omega_command_gain"] * applied[1]
    state[3] = np.clip(state[3], *config["prediction_v_limits"])
    state[4] = np.clip(state[4], *config["prediction_omega_limits"])
    state[0] += state[3] * math.cos(state[2]) * dt
    state[1] += state[3] * math.sin(state[2]) * dt
    state[2] = (state[2] + state[4] * dt + math.pi) % (2 * math.pi) - math.pi
    return state, applied


def clearance(state, scene, config):
    half = np.array([config["robot_footprint"]["length_m"], config["robot_footprint"]["width_m"]]) / 2
    half += config["robot_footprint"].get("margin_m", 0)
    c, s = math.cos(state[2]), math.sin(state[2])
    xmin, xmax, ymin, ymax = scene["bounds"]
    extent = np.array([abs(c)*half[0]+abs(s)*half[1], abs(s)*half[0]+abs(c)*half[1]])
    values = [state[0]-extent[0]-xmin, xmax-state[0]-extent[0],
              state[1]-extent[1]-ymin, ymax-state[1]-extent[1]]
    for x, y, radius in scene["obstacles"]:
        dx, dy = x-state[0], y-state[1]
        local = np.array([c*dx+s*dy, -s*dx+c*dy])
        delta = np.abs(local)-half
        signed = np.linalg.norm(np.maximum(delta, 0)) + min(max(delta), 0)
        values.append(float(signed-radius))
    return float(min(values))
