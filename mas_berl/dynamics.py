from __future__ import annotations

import numpy as np

from .config import ExperimentConfig
from .features import feature_jacobian, features, value_gradient


def drag_acceleration(velocities: np.ndarray, drag: np.ndarray) -> np.ndarray:
    speeds = np.linalg.norm(velocities, axis=1, keepdims=True)
    return -drag[:, None] * speeds * velocities


def tracking_and_graph_errors(
    config: ExperimentConfig,
    positions: np.ndarray,
    velocities: np.ndarray,
    reference_position: np.ndarray,
    reference_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    position_error = positions - reference_position - config.formation_offsets
    velocity_error = velocities - reference_velocity
    graph = config.graph_matrix
    z_position = graph @ position_error
    z_velocity = graph @ velocity_error
    return position_error, velocity_error, z_position, z_velocity


def learned_nominal_control(
    config: ExperimentConfig,
    z_position: np.ndarray,
    z_velocity: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    controls = np.zeros((config.n_agents, config.dimension), dtype=float)
    graph = config.graph_matrix
    for i in range(config.n_agents):
        z = np.concatenate((z_position[i], z_velocity[i]))
        gradient_velocity = value_gradient(z, weights[i])[3:]
        controls[i] = (
            -0.5
            * graph[i, i]
            / config.control_weight
            * gradient_velocity
        )
    return np.clip(controls, -config.input_limit, config.input_limit)


def pd_nominal_control(
    config: ExperimentConfig,
    position_error: np.ndarray,
    velocity_error: np.ndarray,
    reference_acceleration: np.ndarray,
    drift_acceleration: np.ndarray,
) -> np.ndarray:
    controls = (
        reference_acceleration[None, :]
        - drift_acceleration
        - config.pd_kp * position_error
        - config.pd_kv * velocity_error
    )
    return np.clip(controls, -config.input_limit, config.input_limit)


def unified_nominal_control(
    config: ExperimentConfig,
    position_error: np.ndarray,
    velocity_error: np.ndarray,
    reference_acceleration: np.ndarray,
    drift_acceleration: np.ndarray,
    disturbance_estimate: np.ndarray,
    learned_control: np.ndarray,
    learning_weight: np.ndarray,
) -> np.ndarray:
    """Return the single model, feedback, and learning policy reference."""
    return (
        reference_acceleration[None, :]
        - drift_acceleration
        - disturbance_estimate
        - config.unified_position_gain * position_error
        - config.unified_velocity_gain * velocity_error
        + learning_weight[:, None] * learned_control
    )


def projected_aggregate_adversary(
    config: ExperimentConfig,
    z: np.ndarray,
    weights: np.ndarray,
    acceleration_bound: np.ndarray,
) -> np.ndarray:
    gradient = value_gradient(z, weights)
    raw = gradient / (2.0 * config.game_gamma**2)
    result = np.zeros(6, dtype=float)
    result[3:] = np.clip(raw[3:], -acceleration_bound, acceleration_bound)
    return result


def local_model_matrices(
    config: ExperimentConfig,
    agent: int,
) -> tuple[np.ndarray, np.ndarray]:
    state_matrix = np.zeros((6, 6), dtype=float)
    state_matrix[:3, 3:] = np.eye(3)
    input_matrix = np.zeros((6, 3), dtype=float)
    input_matrix[3:, :] = config.graph_matrix[agent, agent] * np.eye(3)
    return state_matrix, input_matrix


def bellman_pair(
    config: ExperimentConfig,
    agent: int,
    z_position: np.ndarray,
    z_velocity: np.ndarray,
    safe_control: np.ndarray,
    weights: np.ndarray,
    acceleration_bound: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    z = np.concatenate((z_position[agent], z_velocity[agent]))
    phi = features(z)
    jacobian = feature_jacobian(z)
    state_matrix, input_matrix = local_model_matrices(config, agent)
    adversary = projected_aggregate_adversary(
        config, z, weights, acceleration_bound
    )
    implemented_flow = (
        state_matrix @ z + input_matrix @ safe_control[agent] + adversary
    )
    sigma = jacobian @ implemented_flow - config.discount_rate * phi
    state_cost = (
        config.critic_q_position * float(z_position[agent] @ z_position[agent])
        + config.critic_q_velocity * float(z_velocity[agent] @ z_velocity[agent])
    )
    control_cost = config.control_weight * float(
        safe_control[agent] @ safe_control[agent]
    )
    disturbance_credit = config.game_gamma**2 * float(adversary @ adversary)
    eta = state_cost + control_cost - disturbance_credit
    return sigma, float(eta), adversary


def actual_local_residual(
    config: ExperimentConfig,
    agent: int,
    z_position: np.ndarray,
    z_velocity: np.ndarray,
    drift_acceleration: np.ndarray,
    reference_acceleration: np.ndarray,
    controls: np.ndarray,
    disturbances: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    graph = config.graph_matrix
    actual_acceleration = (
        graph[agent]
        @ (drift_acceleration + controls + disturbances - reference_acceleration)
    )
    z = np.concatenate((z_position[agent], z_velocity[agent]))
    state_matrix, input_matrix = local_model_matrices(config, agent)
    actual_flow = np.concatenate((z_velocity[agent], actual_acceleration))
    nominal_flow = state_matrix @ z + input_matrix @ controls[agent]
    residual = actual_flow - nominal_flow

    drag_bound = float(np.max(config.drag)) * config.velocity_limit**2
    acceleration_reference_bound = config.reference_acceleration_bound
    component_bound = graph[agent, agent] * (
        drag_bound
        + config.disturbance_bound
        + acceleration_reference_bound
    )
    for j in range(config.n_agents):
        if j == agent:
            continue
        component_bound += abs(graph[agent, j]) * (
            drag_bound
            + config.input_limit
            + config.disturbance_bound
            + acceleration_reference_bound
        )
    bound = np.concatenate((np.zeros(3), np.full(3, component_bound)))
    ratio = float(
        np.max(np.abs(residual[3:]) / np.maximum(bound[3:], 1.0e-12))
    )
    return residual, bound, ratio


def rk4_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    controls: np.ndarray,
    disturbances: np.ndarray,
    drag: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    def derivative(p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        del p
        acceleration = drag_acceleration(v, drag) + controls + disturbances
        return v, acceleration

    k1_p, k1_v = derivative(positions, velocities)
    k2_p, k2_v = derivative(
        positions + 0.5 * dt * k1_p, velocities + 0.5 * dt * k1_v
    )
    k3_p, k3_v = derivative(
        positions + 0.5 * dt * k2_p, velocities + 0.5 * dt * k2_v
    )
    k4_p, k4_v = derivative(positions + dt * k3_p, velocities + dt * k3_v)
    next_positions = positions + dt * (k1_p + 2 * k2_p + 2 * k3_p + k4_p) / 6.0
    next_velocities = velocities + dt * (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6.0
    return next_positions, next_velocities
