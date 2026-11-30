from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .short_qp_protocol import STOPPING, new_solver
from scipy import sparse

from .config import ExperimentConfig
from .dynamics import drag_acceleration
from .scenario import SphereObstacle


@dataclass(frozen=True)
class SafetyRecord:
    key: str
    kind: str
    agent_i: int
    agent_j: int
    hard_value: float
    margin: float
    buffered_value: float
    psi1: float
    center_distance: float
    hard_distance: float


@dataclass(frozen=True)
class QPResult:
    control: np.ndarray
    clf_slack: np.ndarray
    status: str
    iterations: int
    objective: float
    records: tuple[SafetyRecord, ...]
    clf_value: np.ndarray
    clf_rhs: np.ndarray


def _append_pair_constraint(
    config: ExperimentConfig,
    rows: list[np.ndarray],
    lower: list[float],
    upper: list[float],
    records: list[SafetyRecord],
    positions: np.ndarray,
    velocities: np.ndarray,
    drift: np.ndarray,
    i: int,
    j: int,
    margin: float,
    n_variables: int,
) -> None:
    relative_position = positions[i] - positions[j]
    relative_velocity = velocities[i] - velocities[j]
    distance = float(np.linalg.norm(relative_position))
    hard_distance = 2.0 * config.agent_radius
    hard_value = distance**2 - hard_distance**2
    buffered = hard_value - margin
    b_dot = 2.0 * float(relative_position @ relative_velocity)
    psi1 = b_dot + config.hocbf_alpha1 * buffered
    disturbance_margin = (
        2.0
        * distance
        * (config.disturbance_bound + config.disturbance_bound)
    )
    constant = (
        2.0 * float(relative_velocity @ relative_velocity)
        + 2.0 * float(relative_position @ (drift[i] - drift[j]))
        + config.hocbf_alpha1 * b_dot
        + config.hocbf_alpha2 * psi1
        - disturbance_margin
    )
    row = np.zeros(n_variables, dtype=float)
    row[3 * i : 3 * i + 3] = 2.0 * relative_position
    row[3 * j : 3 * j + 3] = -2.0 * relative_position
    rows.append(row)
    lower.append(-constant)
    upper.append(np.inf)
    records.append(
        SafetyRecord(
            key=f"A{i + 1}-A{j + 1}",
            kind="agent",
            agent_i=i,
            agent_j=j,
            hard_value=hard_value,
            margin=margin,
            buffered_value=buffered,
            psi1=psi1,
            center_distance=distance,
            hard_distance=hard_distance,
        )
    )


def _append_obstacle_constraint(
    config: ExperimentConfig,
    rows: list[np.ndarray],
    lower: list[float],
    upper: list[float],
    records: list[SafetyRecord],
    time: float,
    positions: np.ndarray,
    velocities: np.ndarray,
    drift: np.ndarray,
    obstacle: SphereObstacle,
    obstacle_index: int,
    agent: int,
    margin: float,
    n_variables: int,
) -> None:
    center, obstacle_velocity, obstacle_acceleration = obstacle.kinematics(time)
    relative_position = positions[agent] - center
    relative_velocity = velocities[agent] - obstacle_velocity
    distance = float(np.linalg.norm(relative_position))
    hard_distance = config.agent_radius + obstacle.radius
    hard_value = distance**2 - hard_distance**2
    buffered = hard_value - margin
    b_dot = 2.0 * float(relative_position @ relative_velocity)
    psi1 = b_dot + config.hocbf_alpha1 * buffered
    disturbance_margin = 2.0 * distance * (
        config.disturbance_bound + config.obstacle_acceleration_uncertainty
    )
    constant = (
        2.0 * float(relative_velocity @ relative_velocity)
        + 2.0
        * float(relative_position @ (drift[agent] - obstacle_acceleration))
        + config.hocbf_alpha1 * b_dot
        + config.hocbf_alpha2 * psi1
        - disturbance_margin
    )
    row = np.zeros(n_variables, dtype=float)
    row[3 * agent : 3 * agent + 3] = 2.0 * relative_position
    rows.append(row)
    lower.append(-constant)
    upper.append(np.inf)
    records.append(
        SafetyRecord(
            key=f"A{agent + 1}-{obstacle.name}",
            kind="obstacle",
            agent_i=agent,
            agent_j=obstacle_index,
            hard_value=hard_value,
            margin=margin,
            buffered_value=buffered,
            psi1=psi1,
            center_distance=distance,
            hard_distance=hard_distance,
        )
    )


def solve_safety_qp(
    config: ExperimentConfig,
    time: float,
    positions: np.ndarray,
    velocities: np.ndarray,
    reference_acceleration: np.ndarray,
    z_position: np.ndarray,
    z_velocity: np.ndarray,
    nominal_control: np.ndarray,
    obstacles: list[SphereObstacle],
    active_obstacles: list[set[int]],
    margins: np.ndarray,
    include_hocbf: bool = True,
    previous_control: np.ndarray | None = None,
    dt: float | None = None,
    control_smoothing_weight: float | np.ndarray | None = None,
) -> QPResult:
    n_agents = config.n_agents
    n_controls = 3 * n_agents
    n_variables = n_controls + n_agents
    drift = drag_acceleration(velocities, config.drag)

    base_smoothing_weight = np.asarray(
        config.control_smoothing_weight
        if control_smoothing_weight is None
        else control_smoothing_weight,
        dtype=float,
    )
    if base_smoothing_weight.ndim == 0:
        smoothing_by_control = np.full(
            n_controls, float(base_smoothing_weight), dtype=float
        )
    elif base_smoothing_weight.shape == (n_agents,):
        smoothing_by_control = np.repeat(base_smoothing_weight, 3)
    elif base_smoothing_weight.shape == (n_controls,):
        smoothing_by_control = base_smoothing_weight.copy()
    else:
        raise ValueError(
            "control_smoothing_weight must be a scalar, one value per "
            "agent, or one value per control component"
        )
    if (
        np.any(~np.isfinite(smoothing_by_control))
        or np.any(smoothing_by_control < 0.0)
    ):
        raise ValueError("control_smoothing_weight must be finite and nonnegative")
    if previous_control is not None and dt is not None:
        smoothing_by_control *= (
            config.control_smoothing_reference_dt
            / max(float(dt), 1.0e-12)
        )
    else:
        smoothing_by_control.fill(0.0)
    diagonal = np.concatenate(
        (
            config.control_weight + smoothing_by_control,
            np.full(n_agents, config.clf_slack_penalty),
        )
    )
    p_matrix = sparse.diags(diagonal, format="csc")
    q_vector = np.zeros(n_variables, dtype=float)
    q_vector[:n_controls] = -config.control_weight * nominal_control.ravel()
    if previous_control is not None:
        q_vector[:n_controls] -= smoothing_by_control * np.asarray(
            previous_control
        ).ravel()

    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []
    records: list[SafetyRecord] = []
    control_lower = np.full(n_controls, -config.input_limit, dtype=float)
    control_upper = np.full(n_controls, config.input_limit, dtype=float)

    identity = np.eye(n_variables)
    for index in range(n_controls):
        component_lower = -config.input_limit
        component_upper = config.input_limit
        if previous_control is not None and dt is not None:
            previous_component = float(np.asarray(previous_control).ravel()[index])
            maximum_change = config.control_rate_limit * float(dt)
            component_lower = max(
                component_lower, previous_component - maximum_change
            )
            component_upper = min(
                component_upper, previous_component + maximum_change
            )
        control_lower[index] = component_lower
        control_upper[index] = component_upper
        rows.append(identity[index])
        lower.append(component_lower)
        upper.append(component_upper)
    for i in range(n_agents):
        rows.append(identity[n_controls + i])
        lower.append(0.0)
        upper.append(np.inf)

    if include_hocbf:
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                if np.linalg.norm(positions[i] - positions[j]) <= config.pair_detection_distance:
                    pair_margin = max(margins[i], margins[j])
                    _append_pair_constraint(
                        config,
                        rows,
                        lower,
                        upper,
                        records,
                        positions,
                        velocities,
                        drift,
                        i,
                        j,
                        pair_margin,
                        n_variables,
                    )
        for i in range(n_agents):
            for obstacle_index in sorted(active_obstacles[i]):
                _append_obstacle_constraint(
                    config,
                    rows,
                    lower,
                    upper,
                    records,
                    time,
                    positions,
                    velocities,
                    drift,
                    obstacles[obstacle_index],
                    obstacle_index,
                    i,
                    margins[i],
                    n_variables,
                )

    graph = config.graph_matrix
    clf_p12 = 1.0 / (2.0 * config.clf_shape_kp)
    clf_p22 = (
        1.0 + 1.0 / config.clf_shape_kp
    ) / (2.0 * config.clf_shape_kv)
    clf_p11 = (
        config.clf_shape_kv * clf_p12
        + config.clf_shape_kp * clf_p22
    )
    clf_values = np.zeros(n_agents, dtype=float)
    clf_rhs = np.zeros(n_agents, dtype=float)
    drift_error_acceleration = graph @ (
        drift - reference_acceleration[None, :]
    )
    for i in range(n_agents):
        value = (
            clf_p11 * float(z_position[i] @ z_position[i])
            + 2.0 * clf_p12 * float(z_position[i] @ z_velocity[i])
            + clf_p22 * float(z_velocity[i] @ z_velocity[i])
        )
        clf_values[i] = value
        gradient_position = 2.0 * (
            clf_p11 * z_position[i] + clf_p12 * z_velocity[i]
        )
        gradient_velocity = 2.0 * (
            clf_p12 * z_position[i] + clf_p22 * z_velocity[i]
        )
        lie_drift = float(gradient_position @ z_velocity[i]) + float(
            gradient_velocity @ drift_error_acceleration[i]
        )
        disturbance_term = (
            np.linalg.norm(gradient_velocity)
            * np.sum(np.abs(graph[i]))
            * config.disturbance_bound
        )
        rhs = (
            -config.clf_a1 * np.sqrt(max(value, 0.0))
            - config.clf_a2 * value**2
            - lie_drift
            - disturbance_term
        )
        row = np.zeros(n_variables, dtype=float)
        for j in range(n_agents):
            row[3 * j : 3 * j + 3] = (
                graph[i, j] * gradient_velocity
            )
        row[n_controls + i] = -1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(rhs)
        clf_rhs[i] = rhs

    constraint_matrix = sparse.csc_matrix(np.vstack(rows))
    solver = new_solver()
    solver.setup(
        P=p_matrix,
        q=q_vector,
        A=constraint_matrix,
        l=np.asarray(lower),
        u=np.asarray(upper),
        verbose=False,
        polishing=False,
        max_iter=config.qp_max_iter,
        adaptive_rho=True,
        **STOPPING,
    )
    solution = solver.solve(raise_error=False)
    status = str(solution.info.status)
    if solution.x is None or solution.info.status_val not in (1, 2):
        hocbf_offset = n_controls + n_agents
        individual_deficits: list[tuple[float, str]] = []
        for record_index, record in enumerate(records):
            row = np.asarray(rows[hocbf_offset + record_index])[:n_controls]
            maximum = float(
                np.sum(
                    np.where(
                        row >= 0.0,
                        row * control_upper,
                        row * control_lower,
                    )
                )
            )
            required = float(lower[hocbf_offset + record_index])
            individual_deficits.append((required - maximum, record.key))
        worst_deficit, worst_key = max(
            individual_deficits,
            default=(float("nan"), "none"),
            key=lambda item: item[0],
        )
        raise RuntimeError(
            f"Safety QP failed at t={time:.3f}s with status {status}; "
            f"primal residual={solution.info.prim_res:.3e}, "
            f"dual residual={solution.info.dual_res:.3e}, "
            f"iterations={solution.info.iter}; "
            f"worst individual HOCBF box deficit={worst_deficit:.3e} "
            f"for {worst_key}"
        )
    decision = np.asarray(solution.x)
    # OSQP may stop within its feasibility tolerance a few microunits beyond a
    # box face. Project only that numerical residue back to the declared
    # actuator/rate box before the command is applied to the plant.
    applied_control = np.clip(
        decision[:n_controls], control_lower, control_upper
    ).reshape(n_agents, 3)
    return QPResult(
        control=applied_control,
        clf_slack=decision[n_controls:],
        status=status,
        iterations=int(solution.info.iter),
        objective=float(solution.info.obj_val),
        records=tuple(records),
        clf_value=clf_values,
        clf_rhs=clf_rhs,
    )
