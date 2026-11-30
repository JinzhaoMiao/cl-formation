from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from .short_qp_protocol import STOPPING, new_solver
from scipy import sparse
from scipy.linalg import solve_continuous_lyapunov

from .config import ExperimentConfig
from .dynamics import drag_acceleration
from .safety import QPResult, SafetyRecord
from .scenario import SphereObstacle


ReferenceFunction = Callable[
    [float], tuple[np.ndarray, np.ndarray, np.ndarray]
]


class BaselineQPError(RuntimeError):
    """The baseline exhausted its solver attempts for this control sample."""


@dataclass(frozen=True)
class LiteratureStep:
    qp_result: QPResult
    nominal_control: np.ndarray


def _unit(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1.0e-9:
        return np.asarray(vector, dtype=float) / norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm > 1.0e-9:
        return np.asarray(fallback, dtype=float) / fallback_norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


def _solve_qp(
    config: ExperimentConfig,
    p_matrix: np.ndarray,
    q_vector: np.ndarray,
    rows: list[np.ndarray],
    lower: list[float],
    upper: list[float],
    *,
    warm_start: np.ndarray | None = None,
    label: str,
    time: float,
) -> tuple[np.ndarray, str, int, float]:
    solver = new_solver()
    solver.setup(
        P=sparse.csc_matrix(0.5 * (p_matrix + p_matrix.T)),
        q=np.asarray(q_vector, dtype=float),
        A=sparse.csc_matrix(np.vstack(rows)),
        l=np.asarray(lower, dtype=float),
        u=np.asarray(upper, dtype=float),
        verbose=False,
        polishing=False,
        max_iter=config.qp_max_iter,
        adaptive_rho=True,
        **STOPPING,
    )
    if warm_start is not None:
        solver.warm_start(x=np.asarray(warm_start, dtype=float))
    solution = solver.solve(raise_error=False)
    status = str(solution.info.status)
    if solution.x is None or solution.info.status_val not in (1, 2):
        raise BaselineQPError(
            f"{label} failed at t={time:.3f}s with status {status}; "
            f"primal residual={solution.info.prim_res:.3e}, "
            f"dual residual={solution.info.dual_res:.3e}, "
            f"iterations={solution.info.iter}"
        )
    return (
        np.asarray(solution.x, dtype=float),
        status,
        int(solution.info.iter),
        float(solution.info.obj_val),
    )


def _current_safety_records(
    config: ExperimentConfig,
    time: float,
    positions: np.ndarray,
    velocities: np.ndarray,
    obstacles: list[SphereObstacle],
    active_obstacles: list[set[int]],
    *,
    distance_margin: float = 0.0,
) -> tuple[SafetyRecord, ...]:
    records: list[SafetyRecord] = []
    for i in range(config.n_agents):
        for j in range(i + 1, config.n_agents):
            relative_position = positions[i] - positions[j]
            distance = float(np.linalg.norm(relative_position))
            if distance > config.pair_detection_distance:
                continue
            hard_distance = 2.0 * config.agent_radius
            hard_value = distance**2 - hard_distance**2
            buffered_distance = hard_distance + distance_margin
            buffered_value = distance**2 - buffered_distance**2
            b_dot = 2.0 * float(
                relative_position @ (velocities[i] - velocities[j])
            )
            records.append(
                SafetyRecord(
                    key=f"A{i + 1}-A{j + 1}",
                    kind="agent",
                    agent_i=i,
                    agent_j=j,
                    hard_value=hard_value,
                    margin=buffered_distance**2 - hard_distance**2,
                    buffered_value=buffered_value,
                    psi1=b_dot,
                    center_distance=distance,
                    hard_distance=hard_distance,
                )
            )
        for obstacle_index in sorted(active_obstacles[i]):
            obstacle = obstacles[obstacle_index]
            if not obstacle.is_present(time):
                continue
            center, obstacle_velocity, _ = obstacle.kinematics(time)
            relative_position = positions[i] - center
            distance = float(np.linalg.norm(relative_position))
            hard_distance = config.agent_radius + obstacle.radius
            hard_value = distance**2 - hard_distance**2
            buffered_distance = hard_distance + distance_margin
            buffered_value = distance**2 - buffered_distance**2
            b_dot = 2.0 * float(
                relative_position @ (velocities[i] - obstacle_velocity)
            )
            records.append(
                SafetyRecord(
                    key=f"A{i + 1}-{obstacle.name}",
                    kind="obstacle",
                    agent_i=i,
                    agent_j=obstacle_index,
                    hard_value=hard_value,
                    margin=buffered_distance**2 - hard_distance**2,
                    buffered_value=buffered_value,
                    psi1=b_dot,
                    center_distance=distance,
                    hard_distance=hard_distance,
                )
            )
    return tuple(records)


class YanCLFECBFQPController:
    """Attack-free physical-layer specialization of Yan et al. (2024).

    Each agent solves its own CLF-ECBF-QP.  Pairwise ECBF responsibility is
    split using the paper's input-authority ratio; identical limits give 1/2.
    The common quadratic-drag plant and measured obstacle derivatives enter
    the Lie derivatives, but no proposed-method margin or learning mechanism
    is used.
    """

    family = "yan_clf_ecbf_qp"

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        closed_loop = np.array(
            [[0.0, 1.0], [-config.pd_kp, -config.pd_kv]], dtype=float
        )
        p2 = solve_continuous_lyapunov(closed_loop.T, -np.eye(2))
        self.p_matrix = np.kron(p2, np.eye(3))

    def step(
        self,
        *,
        time: float,
        dt: float,
        positions: np.ndarray,
        velocities: np.ndarray,
        reference_acceleration: np.ndarray,
        position_error: np.ndarray,
        velocity_error: np.ndarray,
        obstacles: list[SphereObstacle],
        active_obstacles: list[set[int]],
        previous_control: np.ndarray,
    ) -> LiteratureStep:
        config = self.config
        drift = drag_acceleration(velocities, config.drag)
        controls = np.zeros((config.n_agents, 3), dtype=float)
        slacks = np.zeros(config.n_agents, dtype=float)
        clf_values = np.zeros(config.n_agents, dtype=float)
        clf_rhs = np.zeros(config.n_agents, dtype=float)
        statuses: list[str] = []
        total_iterations = 0
        total_objective = 0.0
        maximum_change = config.control_rate_limit * dt

        for i in range(config.n_agents):
            n_variables = 4
            p_qp = np.diag(
                [
                    2.0 * config.yan_control_weight,
                    2.0 * config.yan_control_weight,
                    2.0 * config.yan_control_weight,
                    2.0 * config.yan_clf_slack_weight,
                ]
            )
            q_qp = np.zeros(n_variables, dtype=float)
            rows: list[np.ndarray] = []
            lower: list[float] = []
            upper: list[float] = []

            identity = np.eye(n_variables)
            for axis in range(3):
                rows.append(identity[axis])
                lower.append(
                    max(
                        -config.input_limit,
                        previous_control[i, axis] - maximum_change,
                    )
                )
                upper.append(
                    min(
                        config.input_limit,
                        previous_control[i, axis] + maximum_change,
                    )
                )
            rows.append(identity[3])
            lower.append(0.0)
            upper.append(np.inf)

            error = np.concatenate((position_error[i], velocity_error[i]))
            gradient = 2.0 * self.p_matrix @ error
            value = float(error @ self.p_matrix @ error)
            lie_drift = float(
                gradient[:3] @ velocity_error[i]
                + gradient[3:]
                @ (drift[i] - reference_acceleration)
            )
            rhs = -config.yan_clf_rate * value - lie_drift
            clf_row = np.zeros(n_variables, dtype=float)
            clf_row[:3] = gradient[3:]
            clf_row[3] = -1.0
            rows.append(clf_row)
            lower.append(-np.inf)
            upper.append(rhs)
            clf_values[i] = value
            clf_rhs[i] = rhs

            for j in range(config.n_agents):
                if i == j:
                    continue
                relative_position = positions[i] - positions[j]
                distance = float(np.linalg.norm(relative_position))
                if distance > config.pair_detection_distance:
                    continue
                relative_velocity = velocities[i] - velocities[j]
                hard_distance = 2.0 * config.agent_radius
                cbf_distance = hard_distance + config.yan_fixed_safety_buffer
                barrier = distance**2 - cbf_distance**2
                barrier_dot = 2.0 * float(
                    relative_position @ relative_velocity
                )
                constant = (
                    2.0 * float(relative_velocity @ relative_velocity)
                    + 2.0
                    * float(relative_position @ (drift[i] - drift[j]))
                    + config.yan_ecbf_k1 * barrier_dot
                    + config.yan_ecbf_k0 * barrier
                )
                row = np.zeros(n_variables, dtype=float)
                row[:3] = 2.0 * relative_position
                rows.append(row)
                lower.append(-0.5 * constant)
                upper.append(np.inf)

            for obstacle_index in sorted(active_obstacles[i]):
                obstacle = obstacles[obstacle_index]
                if not obstacle.is_present(time):
                    continue
                center, obstacle_velocity, obstacle_acceleration = (
                    obstacle.kinematics(time)
                )
                relative_position = positions[i] - center
                relative_velocity = velocities[i] - obstacle_velocity
                distance = float(np.linalg.norm(relative_position))
                hard_distance = config.agent_radius + obstacle.radius
                cbf_distance = hard_distance + config.yan_fixed_safety_buffer
                barrier = distance**2 - cbf_distance**2
                barrier_dot = 2.0 * float(
                    relative_position @ relative_velocity
                )
                constant = (
                    2.0 * float(relative_velocity @ relative_velocity)
                    + 2.0
                    * float(
                        relative_position
                        @ (drift[i] - obstacle_acceleration)
                    )
                    + config.yan_ecbf_k1 * barrier_dot
                    + config.yan_ecbf_k0 * barrier
                )
                row = np.zeros(n_variables, dtype=float)
                row[:3] = 2.0 * relative_position
                rows.append(row)
                lower.append(-constant)
                upper.append(np.inf)

            decision, status, iterations, objective = _solve_qp(
                config,
                p_qp,
                q_qp,
                rows,
                lower,
                upper,
                warm_start=np.concatenate(
                    (previous_control[i], np.array([0.0]))
                ),
                label="Yan CLF-ECBF-QP",
                time=time,
            )
            lower_control = np.maximum(
                -config.input_limit,
                previous_control[i] - maximum_change,
            )
            upper_control = np.minimum(
                config.input_limit,
                previous_control[i] + maximum_change,
            )
            controls[i] = np.clip(decision[:3], lower_control, upper_control)
            slacks[i] = max(float(decision[3]), 0.0)
            statuses.append(status)
            total_iterations += iterations
            total_objective += objective

        records = _current_safety_records(
            config,
            time,
            positions,
            velocities,
            obstacles,
            active_obstacles,
            distance_margin=config.yan_fixed_safety_buffer,
        )
        result = QPResult(
            control=controls,
            clf_slack=slacks,
            status="; ".join(statuses),
            iterations=total_iterations,
            objective=total_objective,
            records=records,
            clf_value=clf_values,
            clf_rhs=clf_rhs,
        )
        return LiteratureStep(result, controls.copy())

    def metadata(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "source_method": "attack-free physical-layer CLF-ECBF-QP",
            "independent_from_proposed_safety_layer": True,
            "pairwise_responsibility_split": 0.5,
            "ecbf_k0": self.config.yan_ecbf_k0,
            "ecbf_k1": self.config.yan_ecbf_k1,
            "clf_rate": self.config.yan_clf_rate,
            "fixed_safety_buffer_m": self.config.yan_fixed_safety_buffer,
            "adaptations": [
                "relative-degree-two three-dimensional output model",
                "quadratic-drag term retained in Lie derivatives",
                "measured obstacle velocity and acceleration retained",
                "DoS observer removed; common reference supplied directly",
            ],
        }


class JankovicPCCAController:
    """Predictor--Corrector for Collision Avoidance (PCCA).

    This is the three-dimensional double-integrator adaptation of the PCCA
    co-optimization policy in Jankovic, Santillo, and Wang (IEEE TCST,
    2024).  Each host optimizes its implemented control together with local
    virtual controls for the other detected entities.  A low-pass
    predictor--corrector state estimates the difference between those
    virtual controls and the accelerations that are actually observed.
    """

    family = "jankovic_pcca"

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.virtual_predictions: dict[
            tuple[int, tuple[str, int]], np.ndarray
        ] = {}
        self.disturbance_estimates: dict[
            tuple[int, tuple[str, int]], np.ndarray
        ] = {}
        self.maximum_decision_variables = 3 * config.n_agents
        self.maximum_entity_count = config.n_agents

    def _corrector_update(
        self,
        host: int,
        entity_key: tuple[str, int],
        observed_acceleration: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        key = (host, entity_key)
        previous_virtual = self.virtual_predictions.get(
            key, np.zeros(3, dtype=float)
        )
        target = np.asarray(observed_acceleration, dtype=float) - previous_virtual
        previous = self.disturbance_estimates.get(
            key, np.zeros(3, dtype=float)
        )
        tau = max(self.config.pcca_filter_time_constant, 1.0e-9)
        blend = 1.0 - np.exp(-float(dt) / tau)
        estimate = previous + blend * (target - previous)
        self.disturbance_estimates[key] = estimate
        return estimate

    def step(
        self,
        *,
        time: float,
        dt: float,
        positions: np.ndarray,
        velocities: np.ndarray,
        reference_acceleration: np.ndarray,
        position_error: np.ndarray,
        velocity_error: np.ndarray,
        obstacles: list[SphereObstacle],
        active_obstacles: list[set[int]],
        previous_control: np.ndarray,
    ) -> LiteratureStep:
        config = self.config
        drift = drag_acceleration(velocities, config.drag)
        nominal = (
            reference_acceleration[None, :]
            - drift
            - config.pcca_position_gain * position_error
            - config.pcca_velocity_gain * velocity_error
        )
        controls = np.zeros_like(nominal)
        statuses: list[str] = []
        total_iterations = 0
        total_objective = 0.0
        maximum_change = config.control_rate_limit * dt

        for host in range(config.n_agents):
            entity_keys: list[tuple[str, int]] = [
                ("agent", index) for index in range(config.n_agents)
            ]
            for obstacle_index in sorted(active_obstacles[host]):
                if obstacles[obstacle_index].is_present(time):
                    entity_keys.append(("obstacle", obstacle_index))

            entity_count = len(entity_keys)
            decision_dimension = 3 * entity_count
            self.maximum_entity_count = max(
                self.maximum_entity_count, entity_count
            )
            self.maximum_decision_variables = max(
                self.maximum_decision_variables, decision_dimension
            )

            entity_positions = np.zeros((entity_count, 3), dtype=float)
            entity_velocities = np.zeros((entity_count, 3), dtype=float)
            entity_radii = np.zeros(entity_count, dtype=float)
            observed_accelerations = np.zeros((entity_count, 3), dtype=float)
            correction = np.zeros((entity_count, 3), dtype=float)

            for entity_index, entity_key in enumerate(entity_keys):
                kind, index = entity_key
                if kind == "agent":
                    entity_positions[entity_index] = positions[index]
                    entity_velocities[entity_index] = velocities[index]
                    entity_radii[entity_index] = config.agent_radius
                    observed_accelerations[entity_index] = (
                        previous_control[index] + drift[index]
                    )
                else:
                    center, obstacle_velocity, obstacle_acceleration = (
                        obstacles[index].kinematics(time)
                    )
                    entity_positions[entity_index] = center
                    entity_velocities[entity_index] = obstacle_velocity
                    entity_radii[entity_index] = obstacles[index].radius
                    observed_accelerations[entity_index] = obstacle_acceleration

                if entity_key != ("agent", host):
                    correction[entity_index] = self._corrector_update(
                        host,
                        entity_key,
                        observed_accelerations[entity_index],
                        dt,
                    )

            weights = np.full(
                decision_dimension,
                config.pcca_virtual_control_weight,
                dtype=float,
            )
            host_slice = slice(3 * host, 3 * host + 3)
            weights[host_slice] = 1.0
            p_qp = 2.0 * np.diag(weights)
            q_qp = np.zeros(decision_dimension, dtype=float)
            q_qp[host_slice] = -2.0 * nominal[host]

            rows: list[np.ndarray] = []
            lower: list[float] = []
            upper: list[float] = []
            for axis in range(3):
                row = np.zeros(decision_dimension, dtype=float)
                row[3 * host + axis] = 1.0
                rows.append(row)
                lower.append(
                    max(
                        -config.input_limit,
                        previous_control[host, axis] - maximum_change,
                    )
                )
                upper.append(
                    min(
                        config.input_limit,
                        previous_control[host, axis] + maximum_change,
                    )
                )

            for first in range(entity_count):
                for second in range(first + 1, entity_count):
                    first_kind, _ = entity_keys[first]
                    second_kind, _ = entity_keys[second]
                    if first_kind == second_kind == "obstacle":
                        continue
                    relative_position = (
                        entity_positions[first] - entity_positions[second]
                    )
                    relative_velocity = (
                        entity_velocities[first] - entity_velocities[second]
                    )
                    safe_distance = (
                        entity_radii[first]
                        + entity_radii[second]
                        + config.pcca_safety_buffer
                    )
                    barrier = float(
                        relative_position @ relative_position
                        - safe_distance**2
                    )
                    a_term = (
                        2.0 * float(relative_velocity @ relative_velocity)
                        + 2.0
                        * config.pcca_cbf_l1
                        * float(relative_position @ relative_velocity)
                        + config.pcca_cbf_l0 * barrier
                    )
                    b_vector = 2.0 * relative_position
                    row = np.zeros(decision_dimension, dtype=float)
                    row[3 * first : 3 * first + 3] = b_vector
                    row[3 * second : 3 * second + 3] = -b_vector
                    correction_term = float(
                        b_vector @ (correction[first] - correction[second])
                    )
                    rows.append(row)
                    lower.append(-a_term - correction_term)
                    upper.append(np.inf)

            warm_start = np.zeros(decision_dimension, dtype=float)
            for entity_index, entity_key in enumerate(entity_keys):
                entity_slice = slice(3 * entity_index, 3 * entity_index + 3)
                if entity_key == ("agent", host):
                    warm_start[entity_slice] = previous_control[host]
                else:
                    warm_start[entity_slice] = self.virtual_predictions.get(
                        (host, entity_key), np.zeros(3, dtype=float)
                    )

            decision, status, iterations, objective = _solve_qp(
                config,
                p_qp,
                q_qp,
                rows,
                lower,
                upper,
                warm_start=warm_start,
                label=f"Jankovic PCCA QP (host {host + 1})",
                time=time,
            )
            controls[host] = np.clip(
                decision[host_slice],
                np.maximum(
                    -config.input_limit,
                    previous_control[host] - maximum_change,
                ),
                np.minimum(
                    config.input_limit,
                    previous_control[host] + maximum_change,
                ),
            )
            for entity_index, entity_key in enumerate(entity_keys):
                if entity_key == ("agent", host):
                    continue
                self.virtual_predictions[(host, entity_key)] = decision[
                    3 * entity_index : 3 * entity_index + 3
                ].copy()
            statuses.append(status)
            total_iterations += iterations
            total_objective += objective

        records = _current_safety_records(
            config,
            time,
            positions,
            velocities,
            obstacles,
            active_obstacles,
            distance_margin=config.pcca_safety_buffer,
        )
        result = QPResult(
            control=controls,
            clf_slack=np.zeros(config.n_agents),
            status="; ".join(statuses),
            iterations=total_iterations,
            objective=total_objective,
            records=records,
            clf_value=0.5 * np.sum(position_error**2, axis=1),
            clf_rhs=np.zeros(config.n_agents),
        )
        return LiteratureStep(result, nominal.copy())

    def metadata(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "source_method": (
                "predictor-corrector for collision avoidance (PCCA)"
            ),
            "source_publication": (
                "Jankovic, Santillo, and Wang, IEEE Transactions on "
                "Control Systems Technology, 2024"
            ),
            "independent_from_proposed_safety_layer": True,
            "cbf_l0": self.config.pcca_cbf_l0,
            "cbf_l1": self.config.pcca_cbf_l1,
            "predictor_corrector_time_constant_s": (
                self.config.pcca_filter_time_constant
            ),
            "fixed_safety_buffer_m": self.config.pcca_safety_buffer,
            "maximum_entity_count": self.maximum_entity_count,
            "maximum_decision_variables": self.maximum_decision_variables,
            "safety_optimization": (
                "per-host PCCA co-optimization over implemented and virtual controls"
            ),
            "adaptations": [
                "paper's planar holonomic double integrator extended componentwise to three dimensions",
                "moving and stationary obstacles represented as locally detected virtual agents",
                "known drag canceled in the LQR-style moving-reference nominal controller",
                "common input and control-rate bounds imposed on the implemented host control only",
                "no UCMG or retained core critic is used",
            ],
        }


def _prediction_maps(
    position: np.ndarray,
    velocity: np.ndarray,
    drift: np.ndarray,
    dt: float,
    horizon: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    dimension = 3 * horizon
    p_affine = np.asarray(position, dtype=float).copy()
    v_affine = np.asarray(velocity, dtype=float).copy()
    p_map = np.zeros((3, dimension), dtype=float)
    v_map = np.zeros((3, dimension), dtype=float)
    p_affines: list[np.ndarray] = []
    v_affines: list[np.ndarray] = []
    p_maps: list[np.ndarray] = []
    v_maps: list[np.ndarray] = []
    for step in range(horizon):
        next_p_affine = p_affine + dt * v_affine + 0.5 * dt**2 * drift
        next_v_affine = v_affine + dt * drift
        next_p_map = p_map + dt * v_map
        next_v_map = v_map.copy()
        block = slice(3 * step, 3 * step + 3)
        next_p_map[:, block] += 0.5 * dt**2 * np.eye(3)
        next_v_map[:, block] += dt * np.eye(3)
        p_affine, v_affine = next_p_affine, next_v_affine
        p_map, v_map = next_p_map, next_v_map
        p_affines.append(p_affine.copy())
        v_affines.append(v_affine.copy())
        p_maps.append(p_map.copy())
        v_maps.append(v_map.copy())
    return p_affines, v_affines, p_maps, v_maps


class LinDDRMPCController:
    """Finite-horizon sequential DDR-MPC adaptation of Lin et al. (2025)."""

    family = "lin_ddr_mpc"

    def __init__(
        self,
        config: ExperimentConfig,
        reference_function: ReferenceFunction,
    ) -> None:
        self.config = config
        self.reference_function = reference_function
        self.horizon = int(config.ddr_mpc_horizon)
        self.plans = np.zeros((config.n_agents, self.horizon, 3), dtype=float)
        self.last_predictions: np.ndarray | None = None
        self.binary_initialization_retry_count = 0
        self.binary_initialization_success_count = 0
        self.risk_reserve_relaxation_count = 0
        self.minimum_risk_reserve_scale = 1.0

    def _risk_factor(self) -> float:
        probability = float(self.config.ddr_mpc_risk_probability)
        return float(np.sqrt(probability / max(1.0 - probability, 1.0e-9)))

    def _position_margin(
        self, step: int, dt: float, *, pair: bool = False
    ) -> float:
        config = self.config
        sigma_acceleration = config.disturbance_bound / 3.0
        coefficients = (
            dt**2
            * (np.arange(step, 0, -1, dtype=float) - 0.5)
        )
        variance = (
            config.ddr_mpc_position_sigma**2
            + sigma_acceleration**2 * float(coefficients @ coefficients)
        )
        if pair:
            variance *= 2.0
        return self._risk_factor() * np.sqrt(variance)

    def _velocity_margin(self, step: int, dt: float) -> float:
        config = self.config
        sigma_acceleration = config.disturbance_bound / 3.0
        variance = (
            config.ddr_mpc_velocity_sigma**2
            + step
            * (sigma_acceleration * dt) ** 2
        )
        return self._risk_factor() * np.sqrt(variance)

    def _rollout(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        drift: np.ndarray,
        dt: float,
        plans: np.ndarray,
    ) -> np.ndarray:
        agent_count = int(positions.shape[0])
        predictions = np.zeros((agent_count, self.horizon, 6), dtype=float)
        for i in range(agent_count):
            p = positions[i].copy()
            v = velocities[i].copy()
            for step in range(self.horizon):
                acceleration = drift[i] + plans[i, step]
                p = p + dt * v + 0.5 * dt**2 * acceleration
                v = v + dt * acceleration
                predictions[i, step, :3] = p
                predictions[i, step, 3:] = v
        return predictions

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
        )
        dimension = 3 * self.horizon
        p_qp = 2.0 * config.ddr_mpc_control_weight * np.eye(dimension)
        q_qp = np.zeros(dimension, dtype=float)
        agent_guess = self._rollout(
            np.asarray(initial_position, dtype=float)[None, :],
            np.asarray(initial_velocity, dtype=float)[None, :],
            drift_i[None, :],
            dt,
            shifted[i : i + 1],
        )[0]

        def add_least_squares(
            matrix: np.ndarray, offset: np.ndarray, weight: float
        ) -> None:
            nonlocal p_qp, q_qp
            p_qp += 2.0 * weight * (matrix.T @ matrix)
            q_qp += 2.0 * weight * (matrix.T @ offset)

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
        updated_prediction = self._rollout(
            np.asarray(initial_position, dtype=float)[None, :],
            np.asarray(initial_velocity, dtype=float)[None, :],
            drift_i[None, :],
            dt,
            plan[None, :, :],
        )[0]
        return plan, status, iterations, objective, updated_prediction

    def step(
        self,
        *,
        time: float,
        dt: float,
        positions: np.ndarray,
        velocities: np.ndarray,
        reference_acceleration: np.ndarray,
        position_error: np.ndarray,
        velocity_error: np.ndarray,
        obstacles: list[SphereObstacle],
        active_obstacles: list[set[int]],
        previous_control: np.ndarray,
    ) -> LiteratureStep:
        del reference_acceleration, position_error, velocity_error
        config = self.config
        drift = drag_acceleration(velocities, config.drag)
        shifted = np.concatenate(
            (self.plans[:, 1:], self.plans[:, -1:, :]), axis=1
        )
        predictions = self._rollout(
            positions, velocities, drift, dt, shifted
        )
        statuses: list[str] = []
        total_iterations = 0
        total_objective = 0.0

        for i in range(config.n_agents):
            candidates = [
                (positions[i], velocities[i], "measured", scale)
                for scale in (1.0, 0.75, 0.50, 0.25, 0.0)
            ]
            if self.last_predictions is not None:
                candidates.append(
                    (
                        self.last_predictions[i, 0, :3],
                        self.last_predictions[i, 0, 3:],
                        "previous_nominal",
                        1.0,
                    )
                )
            last_error: RuntimeError | None = None
            solved: tuple[
                np.ndarray, str, int, float, np.ndarray
            ] | None = None
            initialization_mode = "measured"
            selected_risk_scale = 1.0
            for initial_position, initial_velocity, mode, risk_scale in candidates:
                try:
                    solved = self._solve_agent_plan(
                        agent_index=i,
                        time=time,
                        dt=dt,
                        initial_position=initial_position,
                        initial_velocity=initial_velocity,
                        shifted=shifted,
                        predictions=predictions,
                        obstacles=obstacles,
                        active_obstacles=active_obstacles,
                        previous_control=previous_control,
                        risk_reserve_scale=risk_scale,
                    )
                    initialization_mode = mode
                    selected_risk_scale = risk_scale
                    break
                except BaselineQPError as exc:
                    last_error = exc
                    if (
                        mode == "measured"
                        and risk_scale == 0.0
                        and self.last_predictions is not None
                    ):
                        self.binary_initialization_retry_count += 1
            if solved is None:
                if last_error is None:
                    raise RuntimeError("Lin DDR-MPC produced no QP attempt")
                raise BaselineQPError(
                    f"{last_error}; binary initialization retry was infeasible"
                ) from last_error
            plan, status, iterations, objective, updated_prediction = solved
            if initialization_mode == "previous_nominal":
                self.binary_initialization_success_count += 1
            elif selected_risk_scale < 1.0:
                self.risk_reserve_relaxation_count += 1
                self.minimum_risk_reserve_scale = min(
                    self.minimum_risk_reserve_scale,
                    selected_risk_scale,
                )
            self.plans[i] = plan
            shifted[i] = plan
            predictions[i] = updated_prediction
            statuses.append(status)
            total_iterations += iterations
            total_objective += objective

        self.last_predictions = predictions.copy()
        controls = self.plans[:, 0, :].copy()
        maximum_change = config.control_rate_limit * dt
        controls = np.minimum(
            np.maximum(controls, previous_control - maximum_change),
            previous_control + maximum_change,
        )
        controls = np.clip(controls, -config.input_limit, config.input_limit)
        current_margin = self._position_margin(1, dt)
        records = _current_safety_records(
            config,
            time,
            positions,
            velocities,
            obstacles,
            active_obstacles,
            distance_margin=current_margin,
        )
        result = QPResult(
            control=controls,
            clf_slack=np.zeros(config.n_agents),
            status="; ".join(statuses),
            iterations=total_iterations,
            objective=total_objective,
            records=records,
            clf_value=np.zeros(config.n_agents),
            clf_rhs=np.zeros(config.n_agents),
        )
        return LiteratureStep(result, controls.copy())

    def metadata(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "source_method": "DDR-MPC",
            "independent_from_proposed_safety_layer": True,
            "prediction_horizon": self.horizon,
            "risk_probability": self.config.ddr_mpc_risk_probability,
            "ambiguity_model": "zero-mean moment ambiguity with covariance bounds",
            "optimization": "sequential distributed local finite-horizon QPs",
            "binary_initialization": (
                "measured state first; previous predicted nominal state on infeasibility"
            ),
            "binary_initialization_retry_count": (
                self.binary_initialization_retry_count
            ),
            "binary_initialization_success_count": (
                self.binary_initialization_success_count
            ),
            "risk_reserve_relaxation_count": (
                self.risk_reserve_relaxation_count
            ),
            "minimum_risk_reserve_scale": self.minimum_risk_reserve_scale,
            "adaptations": [
                "exact zero-order-hold discretization of the common acceleration channel",
                "quadratic drag frozen over each prediction horizon",
                "moving obstacle geometry refreshed at every prediction step",
                "sphere/cylinder/box geometry represented by conservative support distances",
                "risk reserve is reduced only when the measured-state QP is otherwise infeasible; hard geometric separation is retained",
                "source paper's binary nominal-state initialization used for feasibility recovery",
            ],
        }


def create_literature_controller(
    family: str,
    config: ExperimentConfig,
    reference_function: ReferenceFunction,
    seed: int,
) -> (
    YanCLFECBFQPController
    | JankovicPCCAController
    | LinDDRMPCController
):
    if family == YanCLFECBFQPController.family:
        return YanCLFECBFQPController(config)
    if family == LinDDRMPCController.family:
        from .scheme1 import ddr_controller
        return ddr_controller()(config, reference_function)
    if family == JankovicPCCAController.family:
        return JankovicPCCAController(config)
    raise ValueError(f"Unknown literature-controller family {family!r}")
