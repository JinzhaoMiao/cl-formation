from __future__ import annotations

import numpy as np

from .config import ExperimentConfig
from .dynamics import actual_local_residual
from .scenario import SphereObstacle


def fixed_slot_dimension(config: ExperimentConfig, obstacle_count: int) -> int:
    return 6 + 6 * (config.n_agents - 1) + 6 * obstacle_count


def build_fixed_slot_lifting(
    config: ExperimentConfig,
    time: float,
    positions: np.ndarray,
    velocities: np.ndarray,
    z_position: np.ndarray,
    z_velocity: np.ndarray,
    drift_acceleration: np.ndarray,
    reference_acceleration: np.ndarray,
    controls: np.ndarray,
    disturbances: np.ndarray,
    obstacles: list[SphereObstacle],
    active_obstacles: list[set[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct chi_i and audit the full fixed-slot residual inclusion.

    The ordering is [z_i, all other-agent relative-state slots, all obstacle
    relative-state slots]. Inactive obstacle slots and their flow residuals are
    zero. The calculation is performed on flow samples; discrete slot activation
    is recorded separately as a safety-graph event.
    """

    dimension = fixed_slot_dimension(config, len(obstacles))
    local_state = np.zeros((config.n_agents, dimension), dtype=float)
    residual = np.zeros_like(local_state)
    bound = np.zeros_like(local_state)
    ratios = np.zeros(config.n_agents, dtype=float)

    for i in range(config.n_agents):
        cursor = 0
        local_state[i, cursor : cursor + 6] = np.concatenate(
            (z_position[i], z_velocity[i])
        )
        z_residual, z_bound, _ = actual_local_residual(
            config,
            i,
            z_position,
            z_velocity,
            drift_acceleration,
            reference_acceleration,
            controls,
            disturbances,
        )
        residual[i, cursor : cursor + 6] = z_residual
        bound[i, cursor : cursor + 6] = z_bound
        cursor += 6

        for j in range(config.n_agents):
            if j == i:
                continue
            local_state[i, cursor : cursor + 3] = positions[i] - positions[j]
            local_state[i, cursor + 3 : cursor + 6] = velocities[i] - velocities[j]
            # The predictor retains own control and measured drifts. The omitted
            # neighbor input and the two physical disturbances form the residual.
            residual[i, cursor + 3 : cursor + 6] = (
                -controls[j] + disturbances[i] - disturbances[j]
            )
            bound[i, cursor + 3 : cursor + 6] = (
                config.input_limit + 2.0 * config.disturbance_bound
            )
            cursor += 6

        for obstacle_index, obstacle in enumerate(obstacles):
            if obstacle_index in active_obstacles[i]:
                center, obstacle_velocity, _ = obstacle.kinematics(time)
                local_state[i, cursor : cursor + 3] = positions[i] - center
                local_state[i, cursor + 3 : cursor + 6] = (
                    velocities[i] - obstacle_velocity
                )
                residual[i, cursor + 3 : cursor + 6] = disturbances[i]
                bound[i, cursor + 3 : cursor + 6] = (
                    config.disturbance_bound
                    + config.obstacle_acceleration_uncertainty
                )
            cursor += 6

        positive = bound[i] > 0.0
        if np.any(positive):
            ratios[i] = float(
                np.max(np.abs(residual[i, positive]) / bound[i, positive])
            )

    return local_state, residual, bound, ratios
