from __future__ import annotations
import numpy as np
from .dynamics import drag_acceleration
from .scenario import SphereObstacle
from .literature_baselines import LinDDRMPCController as BaseDDRController, _unit, _solve_qp


def _prediction_maps(
    position: np.ndarray,
    velocity: np.ndarray,
    drift: np.ndarray,
    dt: float,
    horizon: int,
    motion,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    dimension = 3 * horizon
    affine = motion(position[None], velocity[None], drift[None], dt, np.zeros((1, horizon, 3)))[0]
    p_map = np.zeros((3, dimension), dtype=float)
    v_map = np.zeros((3, dimension), dtype=float)
    p_maps: list[np.ndarray] = []
    v_maps: list[np.ndarray] = []
    for step in range(horizon):
        next_p_map = p_map + dt * v_map
        next_v_map = v_map.copy()
        block = slice(3 * step, 3 * step + 3)
        next_p_map[:, block] += 0.5 * dt**2 * np.eye(3)
        next_v_map[:, block] += dt * np.eye(3)
        p_map, v_map = next_p_map, next_v_map
        p_maps.append(p_map.copy())
        v_maps.append(v_map.copy())
    return affine[:, :3], affine[:, 3:], p_maps, v_maps


class LinDDRMPCController(BaseDDRController):
    def _solve_agent_plan(
        self,
        *,
        agent_index: int,
        time: float,
        dt: float,
        initial_position: np.ndarray,
        initial_velocity: np.ndarray,
        shifted: np.ndarray,
        predictions: np.ndarray,
        obstacles: list[SphereObstacle],
        active_obstacles: list[set[int]],
        previous_control: np.ndarray,
        risk_reserve_scale: float = 1.0,
    ) -> tuple[np.ndarray, str, int, float, np.ndarray]:
        config = self.config
        i = int(agent_index)
        drift_i = drag_acceleration(
            np.asarray(initial_velocity, dtype=float)[None, :],
            np.asarray([config.drag[i]], dtype=float),
        )[0]
        p_aff, v_aff, p_maps, v_maps = _prediction_maps(
            initial_position,
            initial_velocity,
            drift_i,
            dt,
            self.horizon,
            self.motion,
        )
        dimension = 3 * self.horizon
        p_qp = 2.0 * config.ddr_mpc_control_weight * np.eye(dimension)
        q_qp = np.zeros(dimension, dtype=float)
        agent_guess = self.agent_rollout(
            i,
            np.asarray(initial_position, dtype=float)[None, :],
            np.asarray(initial_velocity, dtype=float)[None, :],
            drift_i[None, :],
            dt,
            shifted[i : i + 1],
        )[0]

        matrices, offsets, weights = [], [], []

        def add_least_squares(
            matrix: np.ndarray, offset: np.ndarray, weight: float
        ) -> None:
            matrices.append(matrix)
            offsets.append(offset)
            weights.append(weight)

        for horizon_index in range(self.horizon):
            future_time = time + (horizon_index + 1) * dt
            reference_position, reference_velocity, _ = (
                self.reference_function(future_time)
            )
            desired_position = reference_position + config.formation_offsets[i]
            multiplier = (
                config.ddr_mpc_terminal_multiplier
                if horizon_index == self.horizon - 1
                else 1.0
            )
            add_least_squares(
                p_maps[horizon_index],
                p_aff[horizon_index] - desired_position,
                multiplier * config.ddr_mpc_position_weight,
            )
            add_least_squares(
                v_maps[horizon_index],
                v_aff[horizon_index] - reference_velocity,
                multiplier * config.ddr_mpc_velocity_weight,
            )
            for j in range(config.n_agents):
                if i == j or config.adjacency[i, j] <= 0.0:
                    continue
                desired_relative = (
                    config.formation_offsets[i] - config.formation_offsets[j]
                )
                add_least_squares(
                    p_maps[horizon_index],
                    p_aff[horizon_index]
                    - predictions[j, horizon_index, :3]
                    - desired_relative,
                    config.ddr_mpc_formation_weight * config.adjacency[i, j],
                )
        self.add_costs(p_qp, q_qp, matrices, offsets, weights)

        rows: list[np.ndarray] = []
        lower: list[float] = []
        upper: list[float] = []
        identity = np.eye(dimension)
        for index in range(dimension):
            rows.append(identity[index])
            lower.append(-config.input_limit)
            upper.append(config.input_limit)
        maximum_change = config.control_rate_limit * dt
        for axis in range(3):
            first = identity[axis]
            rows.append(first)
            lower.append(previous_control[i, axis] - maximum_change)
            upper.append(previous_control[i, axis] + maximum_change)
            for horizon_index in range(1, self.horizon):
                row = np.zeros(dimension, dtype=float)
                row[3 * horizon_index + axis] = 1.0
                row[3 * (horizon_index - 1) + axis] = -1.0
                rows.append(row)
                lower.append(-maximum_change)
                upper.append(maximum_change)

        for horizon_index in range(self.horizon):
            velocity_margin = risk_reserve_scale * self._velocity_margin(
                horizon_index + 1, dt
            )
            for axis in range(3):
                rows.append(v_maps[horizon_index][axis])
                lower.append(
                    -config.velocity_limit
                    + velocity_margin
                    - v_aff[horizon_index][axis]
                )
                upper.append(
                    config.velocity_limit
                    - velocity_margin
                    - v_aff[horizon_index][axis]
                )

            future_time = time + (horizon_index + 1) * dt
            guess_position = agent_guess[horizon_index, :3]
            reference_position, _, _ = self.reference_function(future_time)
            for obstacle_index in sorted(active_obstacles[i]):
                obstacle = obstacles[obstacle_index]
                if not obstacle.is_present(future_time):
                    continue
                center, _, _ = obstacle.kinematics(future_time)
                normal = _unit(
                    guess_position - center,
                    reference_position + config.formation_offsets[i] - center,
                )
                margin = risk_reserve_scale * self._position_margin(
                    horizon_index + 1, dt
                )
                required = (
                    normal @ center
                    + config.agent_radius
                    + obstacle.radius
                    + margin
                )
                rows.append(normal @ p_maps[horizon_index])
                lower.append(required - normal @ p_aff[horizon_index])
                upper.append(np.inf)

            for j in range(config.n_agents):
                if i == j:
                    continue
                neighbor_guess = predictions[j, horizon_index, :3]
                if (
                    np.linalg.norm(guess_position - neighbor_guess)
                    > config.pair_detection_distance
                ):
                    continue
                normal = _unit(
                    guess_position - neighbor_guess,
                    config.formation_offsets[i] - config.formation_offsets[j],
                )
                margin = risk_reserve_scale * self._position_margin(
                    horizon_index + 1, dt, pair=True
                )
                required = (
                    normal @ neighbor_guess
                    + 2.0 * config.agent_radius
                    + margin
                )
                rows.append(normal @ p_maps[horizon_index])
                lower.append(required - normal @ p_aff[horizon_index])
                upper.append(np.inf)

        warm_start = shifted[i].ravel()
        decision, status, iterations, objective = _solve_qp(
            config,
            p_qp + 1.0e-8 * np.eye(dimension),
            q_qp,
            rows,
            lower,
            upper,
            warm_start=warm_start,
            label="Lin DDR-MPC",
            time=time,
        )
        plan = decision.reshape(self.horizon, 3)
        updated_prediction = self.agent_rollout(
            i,
            np.asarray(initial_position, dtype=float)[None, :],
            np.asarray(initial_velocity, dtype=float)[None, :],
            drift_i[None, :],
            dt,
            plan[None, :, :],
        )[0]
        return plan, status, iterations, objective, updated_prediction
