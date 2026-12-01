from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.linalg import solve_continuous_are

from .config import ExperimentConfig
from .critic import RetainedCoreCritic
from .learning_case import ReviewController, timed_call
from .taes_critic import ControllerFailure, parameters_for_method, positive_quadratic_initial_weights
from .taes_basis import analytic_reference_jerk, extend_positive_initial_weights
from .dynamics import (
    bellman_pair,
    drag_acceleration,
    learned_nominal_control,
    pd_nominal_control,
    rk4_step,
    tracking_and_graph_errors,
    unified_nominal_control,
)
from .lifting import build_fixed_slot_lifting, fixed_slot_dimension
from .literature_baselines import BaselineQPError, create_literature_controller
from .plant import PlantBackend, PlantDiagnostics
from .safety import solve_safety_qp
from .scenario import (
    MissionScenario,
    SphereObstacle,
    build_mission_scenario,
    build_obstacles,
    build_scenario_metadata,
    deterministic_disturbance,
    initial_state,
    reference_kinematics,
)


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    learned_actor: bool
    update_critic: bool
    include_hocbf: bool = True
    critic_update_mode: str = "retained_core"
    normalization_mode: str = "two_signal"
    controller_family: str = "shared_qp"


METHODS: dict[str, MethodSpec] = {
    "proposed": MethodSpec(
        "proposed",
        "TAES",
        True,
        True,
        include_hocbf=True,
        critic_update_mode="dynamic_history",
        normalization_mode="1 + squared tracking-error norm",
        controller_family="taes",
    ),
    "lin_ddr_mpc": MethodSpec(
        "lin_ddr_mpc",
        "Lin et al. DDR-MPC",
        False,
        False,
        include_hocbf=False,
        controller_family="lin_ddr_mpc",
    ),
    "yan_clf_ecbf_qp": MethodSpec(
        "yan_clf_ecbf_qp",
        "Yan et al. CLF-ECBF-QP",
        False,
        False,
        include_hocbf=False,
        controller_family="yan_clf_ecbf_qp",
    ),
    "jankovic_pcca": MethodSpec(
        "jankovic_pcca",
        "Jankovic et al. PCCA",
        False,
        False,
        include_hocbf=False,
        controller_family="jankovic_pcca",
    ),
}


def quadratic_oracle_weights(config: ExperimentConfig) -> np.ndarray:
    """Discounted LQR collocation reference, used only for evaluation/warm start."""
    dimension = config.dimension
    a_matrix = np.block(
        [
            [np.zeros((dimension, dimension)), np.eye(dimension)],
            [np.zeros((dimension, dimension)), np.zeros((dimension, dimension))],
        ]
    )
    q_matrix = np.diag(
        [config.critic_q_position] * dimension
        + [config.critic_q_velocity] * dimension
    )
    r_matrix = config.control_weight * np.eye(dimension)
    weights = np.zeros((config.n_agents, 3), dtype=float)
    for i in range(config.n_agents):
        b_matrix = np.vstack(
            (
                np.zeros((dimension, dimension)),
                config.graph_matrix[i, i] * np.eye(dimension),
            )
        )
        discounted_a = a_matrix - 0.5 * config.discount_rate * np.eye(2 * dimension)
        riccati = solve_continuous_are(discounted_a, b_matrix, q_matrix, r_matrix)
        weights[i, 0] = 2.0 * float(np.trace(riccati[:3, :3]) / 3.0)
        weights[i, 1] = 2.0 * float(np.trace(riccati[:3, 3:]) / 3.0)
        weights[i, 2] = 2.0 * float(np.trace(riccati[3:, 3:]) / 3.0)
    return weights


def _critic_initial_weights(
    config: ExperimentConfig,
    oracle_weights: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    if mode == "zero":
        return np.zeros_like(oracle_weights)
    if mode == "random":
        scale = config.critic_random_initial_scale * np.maximum(
            np.abs(oracle_weights), 1.0
        )
        lower = 0.0 if config.critic_nonnegative_projection else -config.critic_weight_limit
        return np.clip(
            rng.normal(size=oracle_weights.shape) * scale,
            lower,
            config.critic_weight_limit,
        )
    if mode == "oracle":
        return oracle_weights.copy()
    raise ValueError(
        f"Unsupported critic initialization {mode!r}; "
        "choose 'zero', 'random', or 'oracle'"
    )


def _first_hold_time(
    time: np.ndarray,
    signal: np.ndarray,
    threshold: float,
    hold_time: float,
    *,
    require_remainder: bool = False,
) -> float | None:
    """First entry into a numerical residual set for a complete hold window."""
    if len(time) < 2:
        return None
    dt = float(np.median(np.diff(time)))
    window = max(1, int(np.ceil(hold_time / max(dt, 1.0e-12))))
    inside = np.asarray(signal) <= threshold
    if require_remainder:
        outside = np.flatnonzero(~inside)
        start = int(outside[-1] + 1) if outside.size else 0
        return float(time[start]) if len(inside) - start >= window else None
    if window > len(inside):
        return None
    counts = np.convolve(inside.astype(np.int32), np.ones(window, dtype=np.int32), mode="valid")
    hits = np.flatnonzero(counts == window)
    return float(time[hits[0]]) if hits.size else None


@dataclass
class SimulationResult:
    method: MethodSpec
    config: ExperimentConfig
    arrays: dict[str, np.ndarray]
    summary: dict[str, Any]
    detection_events: list[dict[str, Any]] = field(default_factory=list)
    environment_events: list[dict[str, Any]] = field(default_factory=list)
    scenario_metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, output_directory: Path) -> None:
        output_directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_directory / "timeseries.npz", **self.arrays)
        metadata = {
            "method": self.method.name,
            "method_label": self.method.label,
            "summary": self.summary,
            "detection_events": self.detection_events,
            "environment_events": self.environment_events,
            "scenario": self.scenario_metadata,
            "config": self.config.as_serializable_dict(),
        }
        (output_directory / "summary.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (output_directory / "scenario.json").write_text(
            json.dumps(self.scenario_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._write_detection_events_csv(output_directory / "detection_events.csv")
        self._write_timeseries_csv(output_directory / "metrics.csv")

    def _write_detection_events_csv(self, path: Path) -> None:
        if not self.detection_events:
            return
        fields = list(self.detection_events[0])
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for event in self.detection_events:
                writer.writerow(
                    {
                        key: (
                            json.dumps(value, ensure_ascii=False)
                            if isinstance(value, (list, dict))
                            else value
                        )
                        for key, value in event.items()
                    }
                )

    def _write_timeseries_csv(self, path: Path) -> None:
        fields = [
            "time",
            "tracking_mse",
            "control_energy",
            "maximum_control_rate_norm",
            "min_agent_clearance",
            "min_obstacle_clearance",
            "min_hard_safety_value",
            "min_buffered_value",
            "max_clf_slack",
            "max_ucmg_ratio",
            "active_obstacle_constraints",
            "mean_qp_iterations",
            "cycle_compute_time_ms",
            "qp_compute_time_ms",
            "critic_compute_time_ms",
            "critic_reference_error",
            "max_critic_residual",
            "agents_learning_active",
        ]
        has_physics = "plant_collision_count" in self.arrays
        if has_physics:
            fields.extend(
                (
                    "physical_collision_pairs",
                    "physical_contact_points",
                    "maximum_roll_pitch_rad",
                    "maximum_acceleration_tracking_residual",
                    "maximum_adapter_saturation",
                    "plant_step_compute_time_ms",
                )
            )
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for k, time in enumerate(self.arrays["time"]):
                row: dict[str, Any] = {
                        "time": f"{time:.8f}",
                        "tracking_mse": f"{self.arrays['tracking_mse'][k]:.10e}",
                        "control_energy": f"{self.arrays['control_energy'][k]:.10e}",
                        "maximum_control_rate_norm": f"{np.max(np.linalg.norm(self.arrays['control_rate'][k], axis=1)):.10e}",
                        "min_agent_clearance": f"{self.arrays['min_agent_clearance'][k]:.10e}",
                        "min_obstacle_clearance": f"{self.arrays['min_obstacle_clearance'][k]:.10e}",
                        "min_hard_safety_value": f"{self.arrays['min_hard_safety_value'][k]:.10e}",
                        "min_buffered_value": f"{self.arrays['min_buffered_value'][k]:.10e}",
                        "max_clf_slack": f"{self.arrays['clf_slack'][k].max():.10e}",
                        "max_ucmg_ratio": f"{self.arrays['ucmg_ratio'][k].max():.10e}",
                        "active_obstacle_constraints": int(
                            self.arrays["active_obstacle_count"][k].sum()
                        ),
                        "mean_qp_iterations": f"{self.arrays['qp_iterations'][k]:.3f}",
                        "cycle_compute_time_ms": f"{1e3 * self.arrays['cycle_compute_time'][k]:.6f}",
                        "qp_compute_time_ms": f"{1e3 * self.arrays['qp_compute_time'][k]:.6f}",
                        "critic_compute_time_ms": f"{1e3 * self.arrays['critic_compute_time'][k]:.6f}",
                        "critic_reference_error": f"{self.arrays['critic_reference_error'][k]:.10e}",
                        "max_critic_residual": f"{self.arrays['critic_residual_norm'][k].max():.10e}",
                        "agents_learning_active": int(
                            np.count_nonzero(self.arrays["learned_actor_blend"][k])
                        ),
                    }
                if has_physics:
                    row.update(
                        {
                            "physical_collision_pairs": int(
                                self.arrays["plant_collision_count"][k]
                            ),
                            "physical_contact_points": int(
                                self.arrays["plant_contact_point_count"][k]
                            ),
                            "maximum_roll_pitch_rad": f"{np.max(np.abs(self.arrays['plant_attitude_rpy'][k, :, :2])):.10e}",
                            "maximum_acceleration_tracking_residual": f"{np.max(np.linalg.norm(self.arrays['plant_acceleration_tracking_residual'][k], axis=1)):.10e}",
                            "maximum_adapter_saturation": f"{np.max(np.linalg.norm(self.arrays['plant_adapter_saturation'][k], axis=1)):.10e}",
                            "plant_step_compute_time_ms": f"{1e3 * self.arrays['plant_step_compute_time'][k]:.6f}",
                        }
                    )
                writer.writerow(row)


def _initial_active_sets(
    config: ExperimentConfig,
    time: float,
    positions: np.ndarray,
    obstacles: list[SphereObstacle],
) -> list[set[int]]:
    active = [set() for _ in range(config.n_agents)]
    for i in range(config.n_agents):
        for obstacle_index, obstacle in enumerate(obstacles):
            if not obstacle.is_present(time):
                continue
            center, _, _ = obstacle.kinematics(time)
            threshold = config.agent_radius + obstacle.radius + config.detection_buffer
            if np.linalg.norm(positions[i] - center) <= threshold:
                active[i].add(obstacle_index)
    return active


def _update_active_sets(
    config: ExperimentConfig,
    time: float,
    previous_time: float | None,
    positions: np.ndarray,
    obstacles: list[SphereObstacle],
    active: list[set[int]],
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for i in range(config.n_agents):
        for obstacle_index, obstacle in enumerate(obstacles):
            center, _, _ = obstacle.kinematics(time)
            distance = float(np.linalg.norm(positions[i] - center))
            threshold = config.agent_radius + obstacle.radius + config.detection_buffer
            present = obstacle.is_present(time)
            previously_present = (
                present if previous_time is None else obstacle.is_present(previous_time)
            )
            if not present:
                if obstacle_index in active[i]:
                    active[i].remove(obstacle_index)
                    events.append(
                        {
                            "time": float(time),
                            "agent": i + 1,
                            "obstacle": obstacle.name,
                            "event": "remove",
                            "reason": "global_disappearance",
                            "event_class": "obstacle_detection_change",
                            "changes_learning_model": False,
                            "distance": distance,
                        }
                    )
                continue
            if obstacle_index not in active[i] and distance <= threshold:
                active[i].add(obstacle_index)
                events.append(
                    {
                        "time": float(time),
                        "agent": i + 1,
                        "obstacle": obstacle.name,
                        "event": "insert",
                        "reason": (
                            "global_appearance" if not previously_present else "detection_entry"
                        ),
                        "event_class": "obstacle_detection_change",
                        "changes_learning_model": False,
                        "distance": distance,
                    }
                )
            elif (
                obstacle_index in active[i]
                and distance >= threshold + config.detection_hysteresis
            ):
                active[i].remove(obstacle_index)
                events.append(
                    {
                        "time": float(time),
                        "agent": i + 1,
                        "obstacle": obstacle.name,
                        "event": "remove",
                        "reason": "detection_exit",
                        "event_class": "obstacle_detection_change",
                        "changes_learning_model": False,
                        "distance": distance,
                    }
                )
    return events


def _validate_control_configuration(config: ExperimentConfig, method: MethodSpec) -> None:
    if method.controller_family != "shared_qp":
        return
    if not np.isfinite(config.base_barrier_margin) or config.base_barrier_margin <= 0.0:
        raise ValueError("base_barrier_margin must be finite and positive")
    if method.learned_actor and not 0.0 < config.learned_policy_weight <= 1.0:
        raise ValueError("learned_policy_weight must lie in (0, 1]")


def _global_clearances(
    config: ExperimentConfig,
    time: float,
    positions: np.ndarray,
    obstacles: list[SphereObstacle],
) -> tuple[float, float, float]:
    pair_clearance = np.inf
    pair_safety_value = np.inf
    for i in range(config.n_agents):
        for j in range(i + 1, config.n_agents):
            distance = float(np.linalg.norm(positions[i] - positions[j]))
            hard = 2.0 * config.agent_radius
            pair_clearance = min(pair_clearance, distance - hard)
            pair_safety_value = min(pair_safety_value, distance**2 - hard**2)
    obstacle_clearance = np.inf
    obstacle_safety_value = np.inf
    for i in range(config.n_agents):
        for obstacle in obstacles:
            if not obstacle.is_present(time):
                continue
            center, _, _ = obstacle.kinematics(time)
            distance = float(np.linalg.norm(positions[i] - center))
            hard = config.agent_radius + obstacle.radius
            obstacle_clearance = min(obstacle_clearance, distance - hard)
            obstacle_safety_value = min(
                obstacle_safety_value, distance**2 - hard**2
            )
    return (
        float(pair_clearance),
        float(obstacle_clearance),
        float(min(pair_safety_value, obstacle_safety_value)),
    )


def _timing_summary(arrays, dt):
    seconds = arrays["cycle_compute_time"][:-1]
    cycle_ms = 1e3 * seconds
    misses = int(np.count_nonzero(seconds > dt))
    return {
        "mean_cycle_compute_time_ms": float(np.mean(cycle_ms)) if seconds.size else None,
        "p95_cycle_compute_time_ms": float(np.percentile(cycle_ms, 95)) if seconds.size else None,
        "maximum_cycle_compute_time_ms": float(np.max(cycle_ms)) if seconds.size else None,
        "mean_qp_compute_time_ms": float(1e3 * np.mean(arrays["qp_compute_time"][:-1])) if seconds.size else None,
        "mean_critic_compute_time_ms": float(1e3 * np.mean(arrays["critic_compute_time"][:-1])) if seconds.size else None,
        "deadline_miss_count": misses,
        "deadline_miss_fraction": misses / seconds.size if seconds.size else None,
    }


GRID_TOLERANCE_CYCLES = 1e-8


def control_cycle_count(duration, dt):
    intervals = duration / dt
    nearest = round(intervals)
    if abs(intervals - nearest) <= GRID_TOLERANCE_CYCLES:
        return nearest
    return int(np.floor(intervals))


def run_simulation(
    config: ExperimentConfig,
    method: str | MethodSpec = "proposed",
    *,
    duration: float | None = None,
    dt: float | None = None,
    seed: int | None = None,
    disturbance_scale: float = 1.0,
    disturbance_profile: str = "mission",
    obstacles: list[SphereObstacle] | None = None,
    scenario: MissionScenario | None = None,
    reference_function: Callable[
        [float], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] | None = None,
    plant_backend: PlantBackend | None = None,
    critic_initialization: str | None = None,
    critic_seed: int | None = None,
    reference_jerk_function: Callable[[float], np.ndarray] | None = None,
    learning_case: dict | None = None,
    controller_options: tuple | None = None,
    review_log: list | None = None,
    controller_timing: tuple[list, list] | None = None,
) -> SimulationResult:
    if isinstance(method, str):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}")
        method_spec = METHODS[method]
    else:
        method_spec = method
    if method_spec.controller_family == "taes" and plant_backend is not None:
        raise ValueError("TAES experiments use only the common second order RK4 plant")
    _validate_control_configuration(config, method_spec)
    duration = config.profile.duration if duration is None else float(duration)
    dt = config.profile.dt if dt is None else float(dt)
    simulation_seed = config.seed if seed is None else int(seed)
    disturbance_rng = np.random.default_rng(simulation_seed)
    initialization_rng = np.random.default_rng(
        simulation_seed + 700_001 if critic_seed is None else int(critic_seed)
    )
    selected_scenario = (
        build_mission_scenario() if scenario is None else scenario
    )
    obstacles = (
        build_obstacles(selected_scenario) if obstacles is None else obstacles
    )
    selected_reference = (
        reference_kinematics
        if reference_function is None
        else reference_function
    )
    literature_controller = (
        None
        if method_spec.controller_family in ("shared_qp", "taes")
        else create_literature_controller(
            method_spec.controller_family,
            config,
            selected_reference,
            simulation_seed,
        )
    )
    if literature_controller is not None and controller_timing is not None:
        literature_controller.step = timed_call(literature_controller.step, controller_timing[0])
    steps = control_cycle_count(duration, dt) + 1
    time_grid = np.arange(steps, dtype=float) * dt
    n_agents = config.n_agents

    positions, velocities = initial_state(config, selected_reference)
    plant_diagnostics: PlantDiagnostics = {}
    if plant_backend is not None:
        positions, velocities, plant_diagnostics = plant_backend.reset(
            positions,
            velocities,
            obstacles,
            dt,
            simulation_seed,
        )
    active_obstacles = _initial_active_sets(config, 0.0, positions, obstacles)
    is_taes = method_spec.controller_family == "taes"
    taes_parameters = parameters_for_method(method_spec.name) if is_taes else None
    has_feedforward = is_taes and taes_parameters.feedforward_basis
    basis_dimension = 5 if has_feedforward else 3
    oracle_weights = (np.full((n_agents, basis_dimension), np.nan) if is_taes
                      else quadratic_oracle_weights(config))
    if is_taes:
        initialization_mode = taes_parameters.default_initialization if critic_initialization is None else critic_initialization
        if initialization_mode == "positive_quadratic":
            initial_weights = positive_quadratic_initial_weights(config, taes_parameters.basis_scale)
            if has_feedforward:
                initial_reference = selected_reference(0.0)
                initial_weights = extend_positive_initial_weights(
                    config, initial_weights, taes_parameters.basis_scale,
                    initial_reference[1], initial_reference[2],
                )
        elif initialization_mode == "zero":
            initial_weights = np.zeros((n_agents, basis_dimension))
        elif initialization_mode == "random":
            initial_weights = initialization_rng.normal(size=(n_agents, basis_dimension))*config.critic_random_initial_scale
        else:
            raise ValueError("TAES supports positive_quadratic/zero/random initialization; an exact HJI oracle is not available")
    elif method_spec.name == "oracle":
        initial_weights = oracle_weights
        initialization_mode = "oracle"
    else:
        initialization_mode = (
            config.critic_initialization
            if critic_initialization is None
            else critic_initialization
        )
        initial_weights = _critic_initial_weights(
            config, oracle_weights, initialization_mode, initialization_rng
        )
    taes_controller = (ReviewController(config, initial_weights, method_spec.name, disturbance_scale,
                                        case=learning_case, reference_function=selected_reference,
                                        review_log=review_log, timing=controller_timing, options=controller_options)
                       if is_taes else None)
    if is_taes:
        basis_dimension = len(taes_controller.critics[0].weights)
        oracle_weights = np.full((n_agents, basis_dimension), np.nan)
    critics = taes_controller.critics if is_taes else [
        RetainedCoreCritic(
            config,
            initial_weights[i],
            update_mode=method_spec.critic_update_mode,
            normalization_mode=method_spec.normalization_mode,
        )
        for i in range(n_agents)
    ]

    arrays: dict[str, np.ndarray] = {
        "time": time_grid,
        "position": np.zeros((steps, n_agents, 3)),
        "velocity": np.zeros((steps, n_agents, 3)),
        "reference_position": np.zeros((steps, 3)),
        "reference_velocity": np.zeros((steps, 3)),
        "reference_acceleration": np.zeros((steps, 3)),
        "desired_position": np.zeros((steps, n_agents, 3)),
        "control": np.zeros((steps, n_agents, 3)),
        "control_rate": np.zeros((steps, n_agents, 3)),
        "nominal_control": np.zeros((steps, n_agents, 3)),
        "learned_actor_control": np.zeros((steps, n_agents, 3)),
        "learned_actor_blend": np.zeros((steps, n_agents)),
        "control_smoothing_weight": np.zeros((steps, n_agents)),
        "disturbance": np.zeros((steps, n_agents, 3)),
        "disturbance_estimate": np.zeros((steps, n_agents, 3)),
        "position_error": np.zeros((steps, n_agents, 3)),
        "velocity_error": np.zeros((steps, n_agents, 3)),
        "z_position": np.zeros((steps, n_agents, 3)),
        "z_velocity": np.zeros((steps, n_agents, 3)),
        "tracking_mse": np.zeros(steps),
        "position_error_rms": np.zeros(steps),
        "control_energy": np.zeros(steps),
        "min_agent_clearance": np.zeros(steps),
        "min_obstacle_clearance": np.zeros(steps),
        "min_hard_safety_value": np.zeros(steps),
        "min_buffered_value": np.full(steps, np.nan),
        "min_psi1": np.full(steps, np.nan),
        "clf_slack": np.zeros((steps, n_agents)),
        "critic_weights": np.full((steps, n_agents, basis_dimension), np.nan),
        "oracle_weights": np.repeat(oracle_weights[None, :, :], steps, axis=0),
        "critic_reference_error": np.zeros(steps),
        "critic_residual_norm": np.zeros((steps, n_agents)),
        "critic_update_norm": np.zeros((steps, n_agents)),
        "lambda_min_core": np.zeros((steps, n_agents)),
        "fe_detected": np.zeros((steps, n_agents), dtype=np.int8),
        "fe_timed_out": np.zeros((steps, n_agents), dtype=np.int8),
        "margin": np.zeros((steps, n_agents)),
        "active_obstacle_count": np.zeros((steps, n_agents), dtype=np.int16),
        "active_obstacle_mask": np.zeros(
            (steps, n_agents, len(obstacles)), dtype=np.int8
        ),
        "ucmg_ratio": np.zeros((steps, n_agents)),
        "local_state": np.zeros(
            (steps, n_agents, fixed_slot_dimension(config, len(obstacles)))
        ),
        "ucmg_residual": np.zeros(
            (steps, n_agents, fixed_slot_dimension(config, len(obstacles)))
        ),
        "ucmg_bound": np.zeros(
            (steps, n_agents, fixed_slot_dimension(config, len(obstacles)))
        ),
        "qp_iterations": np.zeros(steps),
        "qp_objective": np.zeros(steps),
        "qp_constraint_count": np.zeros(steps, dtype=np.int32),
        "cycle_compute_time": np.zeros(steps),
        "qp_compute_time": np.zeros(steps),
        "critic_compute_time": np.zeros(steps),
        "lifting_compute_time": np.zeros(steps),
        "present_obstacle_count": np.zeros(steps, dtype=np.int16),
        "obstacle_center": np.zeros((steps, len(obstacles), 3)),
        "obstacle_velocity": np.zeros((steps, len(obstacles), 3)),
        "obstacle_acceleration": np.zeros((steps, len(obstacles), 3)),
        "obstacle_present": np.zeros((steps, len(obstacles)), dtype=np.int8),
    }
    if not is_taes:
        arrays["aggregate_adversary"] = np.zeros((steps, n_agents, 6))
    if is_taes:
        arrays.update({
            "taes_sigma": np.zeros((steps, n_agents, basis_dimension)),
            "taes_eta": np.zeros((steps, n_agents)),
            "taes_varphi": np.ones((steps, n_agents)),
            "taes_tracking_value": np.zeros((steps, n_agents)),
            "taes_tracking_slack": np.zeros((steps, n_agents)),
            "taes_history_matrix": np.zeros((steps, n_agents, basis_dimension, basis_dimension)),
            "taes_history_vector": np.zeros((steps, n_agents, basis_dimension)),
            "taes_weights_after_update": np.zeros((steps, n_agents, basis_dimension)),
            "taes_learning_end_time": np.zeros(steps),
            "taes_forgetting": np.zeros((steps, n_agents)),
            "taes_rk4_substeps": np.zeros((steps, n_agents), dtype=int),
            "taes_rk4_rejected_steps": np.zeros((steps, n_agents), dtype=int),
            "taes_rk4_minimum_step": np.full((steps, n_agents), np.nan),
            "taes_history_eigenvalues": np.zeros((steps, n_agents, basis_dimension)),
            "taes_safety_min_slack": np.full(steps, np.inf),
            "taes_clearance_chi_min": np.full(steps, np.inf),
            "taes_safety_correction": np.zeros((steps, n_agents, 3)),
            "taes_allocation_reference": np.zeros((steps, n_agents, 3)),
            "taes_reconstructed_disturbance": np.zeros((steps, n_agents, 3)),
            "local_state": np.zeros((steps, n_agents, 6)),
            "ucmg_residual": np.full((steps, n_agents, 6), np.nan),
            "ucmg_bound": np.full((steps, n_agents, 6), np.nan),
            "ucmg_ratio": np.full((steps, n_agents), np.nan),
        })
        if taes_parameters.projection_direction_weight > 0:
            arrays["taes_projection_metric"] = np.zeros((steps, 3, 3))
        if has_feedforward:
            arrays.update({
                "taes_reference_jerk": np.zeros((steps, 3)),
                "taes_feedforward_reference": np.zeros((steps, n_agents, 3)),
                "taes_reference_nu": np.zeros((steps, n_agents, 3)),
                "taes_reference_nu_rate": np.zeros((steps, n_agents, 3)),
                "taes_basis_values": np.zeros((steps, n_agents, basis_dimension)),
                "taes_basis_time_rate": np.zeros((steps, n_agents, basis_dimension)),
                "taes_feedforward_gain": np.zeros((steps, n_agents)),
            })
    if literature_controller is not None and hasattr(
        literature_controller, "weights"
    ):
        arrays["literature_critic_weights"] = np.zeros(
            (steps, *np.asarray(literature_controller.weights).shape),
            dtype=float,
        )
    if plant_backend is not None:
        arrays.update(
            {
                "plant_attitude_rpy": np.zeros((steps, n_agents, 3)),
                "plant_angular_velocity": np.zeros((steps, n_agents, 3)),
                "plant_motor_rpm": np.zeros((steps, n_agents, 4)),
                "plant_actual_acceleration": np.zeros((steps, n_agents, 3)),
                "plant_acceleration_tracking_residual": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_adapter_target_position": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_adapter_target_velocity": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_adapter_target_attitude": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_adapter_feasible_acceleration": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_adapter_saturation": np.zeros(
                    (steps, n_agents, 3)
                ),
                "plant_collision_count": np.zeros(steps, dtype=np.int16),
                "plant_contact_point_count": np.zeros(steps, dtype=np.int32),
                "plant_step_compute_time": np.zeros(steps),
            }
        )
    detection_events: list[dict[str, Any]] = []
    environment_events: list[dict[str, Any]] = []
    insertion_violations = 0
    initial_hocbf_condition_violations = 0
    obstacle_insertion_count = 0
    obstacle_insertion_violations = 0
    pair_insertion_count = 0
    pair_insertion_violations = 0
    minimum_insertion_buffered_value = np.inf
    minimum_insertion_psi1 = np.inf
    previous_active_pair_keys: set[str] | None = None
    white_noise = disturbance_rng.normal(size=(steps, n_agents, 3))
    noise = np.empty_like(white_noise)
    noise[0] = white_noise[0]
    correlation = float(
        np.exp(-dt / max(config.disturbance_correlation_time, 1.0e-12))
    )
    innovation_scale = float(np.sqrt(max(1.0 - correlation**2, 0.0)))
    for k in range(1, steps):
        noise[k] = correlation * noise[k - 1] + innovation_scale * white_noise[k]
    previous_control = np.zeros((n_agents, 3), dtype=float)
    previous_velocity = velocities.copy()
    disturbance_estimate = np.zeros((n_agents, 3), dtype=float)

    def store_plant_diagnostics(
        index: int, diagnostics: PlantDiagnostics
    ) -> None:
        if plant_backend is None:
            return
        mappings = {
            "attitude_rpy": "plant_attitude_rpy",
            "angular_velocity": "plant_angular_velocity",
            "motor_rpm": "plant_motor_rpm",
            "actual_acceleration": "plant_actual_acceleration",
            "acceleration_tracking_residual": (
                "plant_acceleration_tracking_residual"
            ),
            "adapter_target_position": "plant_adapter_target_position",
            "adapter_target_velocity": "plant_adapter_target_velocity",
            "adapter_target_attitude": "plant_adapter_target_attitude",
            "adapter_feasible_acceleration": (
                "plant_adapter_feasible_acceleration"
            ),
            "adapter_saturation": "plant_adapter_saturation",
            "collision_count": "plant_collision_count",
            "contact_point_count": "plant_contact_point_count",
        }
        for source, target in mappings.items():
            if source in diagnostics:
                arrays[target][index] = np.asarray(diagnostics[source])

    for k, time in enumerate(time_grid):
        cycle_start = perf_counter()
        store_plant_diagnostics(k, plant_diagnostics)
        velocity_at_sample = velocities.copy()
        if k > 0 and method_spec.learned_actor and not is_taes:
            measured_residual = (
                (velocities - previous_velocity) / dt
                - drag_acceleration(previous_velocity, config.drag)
                - previous_control
            )
            observer_step = np.clip(
                config.unified_disturbance_observer_rate * dt,
                0.0,
                1.0,
            )
            disturbance_estimate += observer_step * (
                measured_residual - disturbance_estimate
            )
            disturbance_estimate = np.clip(
                disturbance_estimate,
                -config.unified_disturbance_estimate_limit,
                config.unified_disturbance_estimate_limit,
            )
        if k > 0:
            previous_time = float(time_grid[k - 1])
            for obstacle in obstacles:
                was_present = obstacle.is_present(previous_time)
                is_present = obstacle.is_present(float(time))
                if was_present != is_present:
                    event_center, _, _ = obstacle.kinematics(float(time))
                    event_distances = np.linalg.norm(
                        positions - event_center[None, :], axis=1
                    )
                    event_detection_threshold = (
                        config.agent_radius
                        + obstacle.radius
                        + config.detection_buffer
                    )
                    environment_events.append(
                        {
                            "time": float(time),
                            "obstacle": obstacle.name,
                            "event": "appearance" if is_present else "disappearance",
                            "minimum_agent_center_distance": float(
                                np.min(event_distances)
                            ),
                            "detection_threshold": float(
                                event_detection_threshold
                            ),
                            "outside_all_local_detection_regions": bool(
                                np.all(event_distances > event_detection_threshold)
                            ),
                        }
                    )
        new_events = _update_active_sets(
            config,
            time,
            None if k == 0 else float(time_grid[k - 1]),
            positions,
            obstacles,
            active_obstacles,
        )
        if is_taes:
            for event in new_events:
                event["changes_learning_model"] = True
        detection_events.extend(new_events)

        reference_position, reference_velocity, reference_acceleration = (
            selected_reference(time)
        )
        if is_taes:
            position_error = positions-reference_position-config.formation_offsets
            velocity_error = velocities-reference_velocity
            z_position, z_velocity = position_error, velocity_error
        else:
            position_error, velocity_error, z_position, z_velocity = (
                tracking_and_graph_errors(
                    config,
                    positions,
                    velocities,
                    reference_position,
                    reference_velocity,
                )
            )
        drift = drag_acceleration(velocities, config.drag)
        weight_matrix = np.vstack([critic.weights for critic in critics])
        margins = (np.zeros(n_agents) if is_taes
                   else np.full(n_agents, config.base_barrier_margin))
        qp_start = perf_counter()
        learned_actor_control = np.zeros((n_agents, 3), dtype=float)
        learned_actor_blend = np.zeros(n_agents, dtype=float)
        effective_smoothing_weight = np.full(
            n_agents, config.control_smoothing_weight, dtype=float
        )
        if is_taes:
            try:
                basis_arguments = {"reference_acceleration": reference_acceleration}
                if has_feedforward:
                    reference_jerk = (reference_jerk_function(float(time))
                        if reference_jerk_function is not None
                        else analytic_reference_jerk(selected_reference, float(time)))
                    basis_arguments = {"reference_acceleration": reference_acceleration,
                                       "reference_jerk": reference_jerk}
                nominal_control, qp_result = taes_controller.control(
                    float(time), dt, positions, velocities, reference_position,
                    reference_velocity, obstacles, active_obstacles, previous_control,
                    **basis_arguments,
                )
            except ControllerFailure as exc:
                exc.diagnostics.update({
                    "requested_flight_duration_s": float(duration), "control_dt_s": float(dt),
                    "completed_samples": int(k), "position": positions.tolist(),
                    "velocity": velocities.tolist(), "reference_position": reference_position.tolist(),
                })
                exc.partial_arrays = {name: value[:k].copy() for name, value in arrays.items()}
                raise
            learned_actor_control = nominal_control.copy()
            learned_actor_blend.fill(1.0)
            effective_smoothing_weight.fill(0.0)
        elif literature_controller is None:
            if method_spec.learned_actor:
                learned_actor_control = learned_nominal_control(
                    config, z_position, z_velocity, weight_matrix
                )
                learned_actor_blend = np.full(
                    n_agents, config.learned_policy_weight, dtype=float
                )
                nominal_control = unified_nominal_control(
                    config,
                    position_error,
                    velocity_error,
                    reference_acceleration,
                    drift,
                    disturbance_estimate,
                    learned_actor_control,
                    learned_actor_blend,
                )
                effective_smoothing_weight = np.full(
                    n_agents,
                    config.proposed_control_smoothing_weight,
                    dtype=float,
                )
            else:
                nominal_control = pd_nominal_control(
                    config,
                    position_error,
                    velocity_error,
                    reference_acceleration,
                    drift,
                )
            qp_result = solve_safety_qp(
                config,
                time,
                positions,
                velocities,
                reference_acceleration,
                z_position,
                z_velocity,
                nominal_control,
                obstacles,
                active_obstacles,
                margins,
                include_hocbf=method_spec.include_hocbf,
                previous_control=previous_control,
                dt=dt,
                control_smoothing_weight=(
                    effective_smoothing_weight
                    if method_spec.learned_actor
                    else None
                ),
            )
        else:
            try:
                literature_step = literature_controller.step(
                    time=float(time),
                    dt=dt,
                    positions=positions,
                    velocities=velocities,
                    reference_acceleration=reference_acceleration,
                    position_error=position_error,
                    velocity_error=velocity_error,
                    obstacles=obstacles,
                    active_obstacles=active_obstacles,
                    previous_control=previous_control,
                )
            except BaselineQPError as exc:
                exc.diagnostics = {"failure_phase": "control", "control_time_s": float(time)}
                exc.partial_arrays = {name: value[:k].copy() for name, value in arrays.items()}
                raise
            nominal_control = literature_step.nominal_control
            qp_result = literature_step.qp_result
        qp_elapsed = perf_counter() - qp_start
        disturbance = deterministic_disturbance(
            time,
            n_agents,
            disturbance_scale * config.disturbance_bound,
            noise[k],
            profile=disturbance_profile,
        )
        critic_start = perf_counter()
        if is_taes:
            learning_dt = dt if k+1 < steps else 0.0
            try:
                taes_controller.learn(float(time), learning_dt, positions, velocities,
                    reference_acceleration, qp_result.control, drift+qp_result.control+disturbance,
                    obstacles, active_obstacles)
            except ControllerFailure as exc:
                exc.diagnostics.setdefault("failure_phase", "learning")
                pair_gap, obstacle_gap, hard_value = _global_clearances(
                    config, time, positions, obstacles)
                exc.diagnostics.update({
                    "control_time_s": float(time),
                    "requested_flight_duration_s": float(duration), "control_dt_s": float(dt),
                    "completed_samples": int(k), "position": positions.tolist(),
                    "velocity": velocities.tolist(), "reference_position": reference_position.tolist(),
                    "reference_velocity": reference_velocity.tolist(),
                    "minimum_agent_clearance_m": float(pair_gap),
                    "minimum_obstacle_clearance_m": float(obstacle_gap),
                    "minimum_hard_safety_value": float(hard_value),
                    "safety_min_slack": float(taes_controller.last_min_slack),
                    "safety_clearance_chi_min": float(taes_controller.last_min_chi),
                })
                exc.partial_arrays = {name: value[:k].copy() for name, value in arrays.items()}
                raise
            for field in ("sigma", "eta", "varphi"):
                arrays[f"taes_{field}"][k] = taes_controller.last_data[field]
            arrays["taes_reconstructed_disturbance"][k] = taes_controller.last_data["physical_disturbance"]
            arrays["taes_safety_correction"][k] = qp_result.control-nominal_control
            arrays["taes_allocation_reference"][k] = taes_controller.allocation_reference
            if taes_parameters.projection_direction_weight > 0:
                arrays["taes_projection_metric"][k] = taes_controller.projection_metric
            arrays["taes_safety_min_slack"][k] = taes_controller.last_min_slack
            arrays["taes_clearance_chi_min"][k] = taes_controller.last_min_chi
            arrays["taes_learning_end_time"][k] = time+learning_dt
            if has_feedforward:
                arrays["taes_reference_jerk"][k] = reference_jerk
                arrays["taes_feedforward_reference"][k] = taes_controller.feedforward_reference
                arrays["taes_reference_nu"][k] = taes_controller.reference_nu
                arrays["taes_reference_nu_rate"][k] = taes_controller.reference_nu_rate
                arrays["taes_basis_values"][k] = [data[0]/taes_parameters.basis_scale
                                                for data in taes_controller.basis_data]
                arrays["taes_basis_time_rate"][k] = [data[2]/taes_parameters.basis_scale
                                                   for data in taes_controller.basis_data]
                arrays["taes_feedforward_gain"][k] = taes_controller.last_weights[:, 3]/taes_parameters.basis_scale
            for i, critic in enumerate(critics):
                arrays["taes_tracking_value"][k, i] = taes_controller.tracking_values[i]
                arrays["taes_tracking_slack"][k, i] = taes_controller.tracking_slacks[i]
                arrays["taes_history_matrix"][k, i] = critic.phi
                arrays["taes_history_vector"][k, i] = critic.psi
                arrays["taes_weights_after_update"][k, i] = critic.weights
                arrays["taes_forgetting"][k, i] = critic.last_forgetting
                arrays["taes_rk4_substeps"][k, i] = critic.last_substeps
                arrays["taes_history_eigenvalues"][k, i] = np.linalg.eigvalsh(critic.phi)
                if learning_dt > 0:
                    arrays["taes_rk4_rejected_steps"][k, i] = critic.last_diagnostics["rejected_steps"]
                    arrays["taes_rk4_minimum_step"][k, i] = critic.last_diagnostics["minimum_accepted_step_s"]
        elif method_spec.update_critic:
            for i, critic in enumerate(critics):
                residual_bound = np.maximum(
                    arrays["ucmg_bound"][max(k - 1, 0), i, 3:6],
                    config.disturbance_bound,
                )
                sigma, eta, aggregate_adversary = bellman_pair(
                    config,
                    i,
                    z_position,
                    z_velocity,
                    qp_result.control,
                    critic.weights,
                    residual_bound,
                )
                critic.update(time, dt, sigma, eta)
                arrays["aggregate_adversary"][k, i] = aggregate_adversary
        critic_elapsed = perf_counter() - critic_start
        cycle_elapsed = perf_counter() - cycle_start

        lifting_start = perf_counter()
        if is_taes:
            local_state = np.concatenate((positions, velocities), axis=1)
            residual = np.full((n_agents, 6), np.nan)
            bound = residual.copy()
            ratios = np.full(n_agents, np.nan)
        else:
            local_state, residual, bound, ratios = build_fixed_slot_lifting(
            config,
            time,
            positions,
            velocities,
            z_position,
            z_velocity,
            drift,
            reference_acceleration,
            qp_result.control,
            disturbance,
            obstacles,
            active_obstacles,
            )
        lifting_elapsed = perf_counter() - lifting_start
        arrays["local_state"][k] = local_state
        arrays["ucmg_residual"][k] = residual
        arrays["ucmg_bound"][k] = bound
        arrays["ucmg_ratio"][k] = ratios

        pair_clearance, obstacle_clearance, hard_value = _global_clearances(
            config, time, positions, obstacles
        )
        arrays["position"][k] = positions
        arrays["velocity"][k] = velocities
        arrays["reference_position"][k] = reference_position
        arrays["reference_velocity"][k] = reference_velocity
        arrays["reference_acceleration"][k] = reference_acceleration
        arrays["desired_position"][k] = (
            reference_position[None, :] + config.formation_offsets
        )
        arrays["control"][k] = qp_result.control
        arrays["control_rate"][k] = (qp_result.control - previous_control) / dt
        arrays["nominal_control"][k] = nominal_control
        arrays["learned_actor_control"][k] = learned_actor_control
        arrays["learned_actor_blend"][k] = learned_actor_blend
        arrays["control_smoothing_weight"][k] = effective_smoothing_weight
        arrays["disturbance"][k] = disturbance
        arrays["disturbance_estimate"][k] = disturbance_estimate
        arrays["position_error"][k] = position_error
        arrays["velocity_error"][k] = velocity_error
        arrays["z_position"][k] = z_position
        arrays["z_velocity"][k] = z_velocity
        arrays["tracking_mse"][k] = float(
            np.mean(np.sum(position_error**2 + velocity_error**2, axis=1))
        )
        arrays["position_error_rms"][k] = float(
            np.sqrt(np.mean(np.sum(position_error**2, axis=1)))
        )
        arrays["control_energy"][k] = float(
            np.mean(np.sum(qp_result.control**2, axis=1))
        )
        arrays["min_agent_clearance"][k] = pair_clearance
        arrays["min_obstacle_clearance"][k] = obstacle_clearance
        arrays["min_hard_safety_value"][k] = hard_value
        if qp_result.records:
            arrays["min_buffered_value"][k] = min(
                record.buffered_value for record in qp_result.records
            )
            arrays["min_psi1"][k] = min(record.psi1 for record in qp_result.records)
        arrays["clf_slack"][k] = qp_result.clf_slack
        arrays["margin"][k] = margins
        arrays["active_obstacle_count"][k] = np.array(
            [len(items) for items in active_obstacles]
        )
        for i, items in enumerate(active_obstacles):
            if items:
                arrays["active_obstacle_mask"][k, i, list(items)] = 1
        arrays["qp_iterations"][k] = qp_result.iterations
        arrays["qp_objective"][k] = qp_result.objective
        arrays["qp_constraint_count"][k] = len(qp_result.records)
        arrays["cycle_compute_time"][k] = cycle_elapsed
        arrays["qp_compute_time"][k] = qp_elapsed
        arrays["critic_compute_time"][k] = critic_elapsed
        arrays["lifting_compute_time"][k] = lifting_elapsed
        arrays["present_obstacle_count"][k] = sum(
            obstacle.is_present(time) for obstacle in obstacles
        )
        for obstacle_index, obstacle in enumerate(obstacles):
            center, obstacle_velocity, obstacle_acceleration = obstacle.kinematics(time)
            arrays["obstacle_center"][k, obstacle_index] = center
            arrays["obstacle_velocity"][k, obstacle_index] = obstacle_velocity
            arrays["obstacle_acceleration"][k, obstacle_index] = obstacle_acceleration
            arrays["obstacle_present"][k, obstacle_index] = int(
                obstacle.is_present(time)
            )
        for i, critic in enumerate(critics):
            arrays["critic_weights"][k, i] = critic.weights
            arrays["lambda_min_core"][k, i] = critic.lambda_min_core
            arrays["fe_detected"][k, i] = int(critic.detected)
            arrays["fe_timed_out"][k, i] = int(critic.timed_out)
            arrays["critic_residual_norm"][k, i] = critic.last_xi_norm
            arrays["critic_update_norm"][k, i] = critic.last_update_norm
        arrays["critic_reference_error"][k] = float(
            np.linalg.norm(np.vstack([critic.weights for critic in critics]) - oracle_weights)
        )
        if is_taes:
            arrays["critic_weights"][k] = taes_controller.last_weights
        if "literature_critic_weights" in arrays:
            arrays["literature_critic_weights"][k] = np.asarray(
                literature_controller.weights
            )

        inserted_obstacle_keys = {
            f"A{event['agent']}-{event['obstacle']}"
            for event in new_events
            if event["event"] == "insert"
        }
        current_active_pair_keys = {
            record.key for record in qp_result.records if record.kind == "agent"
        }
        inserted_pair_keys = (
            set()
            if previous_active_pair_keys is None
            else current_active_pair_keys - previous_active_pair_keys
        )
        if previous_active_pair_keys is None:
            initial_records = list(qp_result.records)
            initial_hocbf_condition_violations += sum(
                record.buffered_value < -1.0e-8 or record.psi1 < -1.0e-8
                for record in initial_records
            )
        obstacle_insertion_count += len(inserted_obstacle_keys)
        pair_insertion_count += len(inserted_pair_keys)
        for record in qp_result.records:
            inserted_obstacle = record.key in inserted_obstacle_keys
            inserted_pair = record.key in inserted_pair_keys
            if not inserted_obstacle and not inserted_pair:
                continue
            minimum_insertion_buffered_value = min(
                minimum_insertion_buffered_value, record.buffered_value
            )
            minimum_insertion_psi1 = min(
                minimum_insertion_psi1, record.psi1
            )
            violated = bool(
                record.buffered_value < -1.0e-8 or record.psi1 < -1.0e-8
            )
            if inserted_obstacle and violated:
                obstacle_insertion_violations += 1
            if inserted_pair and violated:
                pair_insertion_violations += 1
        insertion_violations = (
            obstacle_insertion_violations + pair_insertion_violations
        )
        previous_active_pair_keys = current_active_pair_keys

        if k + 1 < steps:
            if plant_backend is None:
                positions, velocities = rk4_step(
                    positions,
                    velocities,
                    qp_result.control,
                    disturbance,
                    config.drag,
                    dt,
                )
            else:
                plant_start = perf_counter()
                positions, velocities, plant_diagnostics = plant_backend.step(
                    qp_result.control,
                    disturbance,
                    float(time),
                    dt,
                    obstacles,
                )
                arrays["plant_step_compute_time"][k] = (
                    perf_counter() - plant_start
                )
        previous_control = qp_result.control.copy()
        previous_velocity = velocity_at_sample

    finite_buffer = arrays["min_buffered_value"][np.isfinite(arrays["min_buffered_value"])]
    position_entry_time = _first_hold_time(
        time_grid,
        arrays["position_error_rms"],
        config.tracking_residual_radius,
        config.settling_hold_time,
        require_remainder=True,
    )
    critic_residual_signal = np.max(arrays["critic_residual_norm"], axis=1)
    critic_residual_signal[~np.all(arrays["fe_detected"].astype(bool), axis=1)] = np.inf
    critic_entry_time = (
        _first_hold_time(
            time_grid,
            critic_residual_signal,
            config.critic_residual_tolerance,
            config.settling_hold_time,
            require_remainder=True,
        )
        if method_spec.update_critic
        else None
    )
    finite_detection_times = [
        float(critic.detection_time)
        for critic in critics
        if np.isfinite(critic.detection_time)
    ]
    control_rate_norm = np.linalg.norm(arrays["control_rate"], axis=2)
    component_rate = np.abs(arrays["control_rate"])
    position_increments = np.linalg.norm(
        np.diff(arrays["position"], axis=0), axis=2
    )
    agent_path_lengths = np.sum(position_increments, axis=0)
    reference_path_length = float(
        np.sum(
            np.linalg.norm(
                np.diff(arrays["reference_position"], axis=0), axis=1
            )
        )
    )
    mean_agent_path_length = float(np.mean(agent_path_lengths))
    safety_violation_integral = float(
        np.trapezoid(
            np.maximum(-arrays["min_hard_safety_value"], 0.0),
            time_grid,
        )
    )
    clearance_violation_integral = float(
        np.trapezoid(
            np.maximum(-arrays["min_obstacle_clearance"], 0.0),
            time_grid,
        )
    )
    physical_collision_samples = 0
    physical_collision_episodes = 0
    maximum_attitude_rad = 0.0
    acceleration_residual_p95 = None
    adapter_saturation_p95 = None
    adapter_saturation_fraction = None
    mean_plant_step_ms = None
    if plant_backend is not None:
        collision_signal = arrays["plant_collision_count"] > 0
        physical_collision_samples = int(np.count_nonzero(collision_signal))
        physical_collision_episodes = int(
            np.count_nonzero(
                collision_signal
                & ~np.concatenate(
                    (np.array([False]), collision_signal[:-1])
                )
            )
        )
        maximum_attitude_rad = float(
            np.max(np.abs(arrays["plant_attitude_rpy"][:, :, :2]))
        )
        acceleration_residual_norm = np.linalg.norm(
            arrays["plant_acceleration_tracking_residual"], axis=2
        )
        acceleration_residual_p95 = float(
            np.percentile(acceleration_residual_norm[:-1], 95.0)
        )
        adapter_saturation_norm = np.linalg.norm(
            arrays["plant_adapter_saturation"], axis=2
        )
        adapter_saturation_p95 = float(
            np.percentile(adapter_saturation_norm[:-1], 95.0)
        )
        adapter_saturation_fraction = float(
            np.mean(adapter_saturation_norm[:-1] > 1.0e-8)
        )
        valid_plant_steps = arrays["plant_step_compute_time"][:-1]
        mean_plant_step_ms = float(1.0e3 * np.mean(valid_plant_steps))
    final_position_error_rms = float(arrays["position_error_rms"][-1])
    hard_safety_violation_samples = int(
        np.count_nonzero(arrays["min_hard_safety_value"] < -1.0e-6)
    )
    mission_success = bool(
        hard_safety_violation_samples == 0
        and physical_collision_samples == 0
        and final_position_error_rms <= config.tracking_residual_radius
    )
    summary: dict[str, Any] = {
        "method": method_spec.name,
        "label": method_spec.label,
        "seed": simulation_seed,
        "duration": duration,
        "dt": dt,
        "disturbance_profile": disturbance_profile,
        "disturbance_scale": disturbance_scale,
        "disturbance_correlation_time": config.disturbance_correlation_time,
        "state_tracking_rmse": float(np.sqrt(np.mean(arrays["tracking_mse"]))),
        "position_tracking_rmse": float(
            np.sqrt(np.mean(np.sum(arrays["position_error"] ** 2, axis=2)))
        ),
        "velocity_tracking_rmse": float(
            np.sqrt(np.mean(np.sum(arrays["velocity_error"] ** 2, axis=2)))
        ),
        "position_residual_radius": config.tracking_residual_radius,
        "position_residual_hold_time": config.settling_hold_time,
        "position_residual_entry_time": position_entry_time,
        "mean_control_energy": float(np.mean(arrays["control_energy"])),
        "cumulative_mean_control_energy": float(
            np.trapezoid(arrays["control_energy"], time_grid)
        ),
        "agent_path_lengths": agent_path_lengths.tolist(),
        "mean_agent_path_length": mean_agent_path_length,
        "reference_path_length": reference_path_length,
        "path_length_ratio": (
            mean_agent_path_length / max(reference_path_length, 1.0e-12)
        ),
        "final_position_error_rms": final_position_error_rms,
        "mission_success": mission_success,
        "control_rate_limit": config.control_rate_limit,
        "effective_control_smoothing_weight": float(
            np.mean(arrays["control_smoothing_weight"])
            * config.control_smoothing_reference_dt
            / dt
        ),
        "minimum_effective_control_smoothing_weight": float(
            np.min(arrays["control_smoothing_weight"])
            * config.control_smoothing_reference_dt
            / dt
        ),
        "maximum_effective_control_smoothing_weight": float(
            np.max(arrays["control_smoothing_weight"])
            * config.control_smoothing_reference_dt
            / dt
        ),
        "p95_control_rate_norm": float(np.percentile(control_rate_norm, 95.0)),
        "maximum_control_rate_norm": float(np.max(control_rate_norm)),
        "maximum_control_component_rate": float(np.max(component_rate)),
        "control_rate_active_fraction": float(
            np.mean(component_rate >= 0.999 * config.control_rate_limit)
        ),
        "min_agent_clearance": float(np.min(arrays["min_agent_clearance"])),
        "min_inter_agent_center_distance": float(
            np.min(arrays["min_agent_clearance"]) + 2.0 * config.agent_radius
        ),
        "min_obstacle_clearance": float(np.min(arrays["min_obstacle_clearance"])),
        "min_hard_safety_value": float(np.min(arrays["min_hard_safety_value"])),
        "min_active_buffered_value": (
            float(np.min(finite_buffer)) if finite_buffer.size else None
        ),
        "hard_safety_violation_samples": hard_safety_violation_samples,
        "hard_safety_violation_duration_s": float(
            hard_safety_violation_samples * dt
        ),
        "safety_value_violation_integral": safety_violation_integral,
        "obstacle_clearance_violation_integral": (
            clearance_violation_integral
        ),
        "plant_backend": (
            "general_second_order_rk4"
            if plant_backend is None
            else plant_backend.name
        ),
        "physical_collision_samples": physical_collision_samples,
        "physical_collision_duration_s": float(
            physical_collision_samples * dt
        ),
        "physical_collision_episodes": physical_collision_episodes,
        "maximum_roll_pitch_rad": maximum_attitude_rad,
        "p95_acceleration_tracking_residual": acceleration_residual_p95,
        "p95_adapter_saturation": adapter_saturation_p95,
        "adapter_saturation_fraction": adapter_saturation_fraction,
        "mean_plant_step_compute_time_ms": mean_plant_step_ms,
        "qp_failure_count": 0,
        "insertion_condition_violations": int(insertion_violations),
        "initial_hocbf_condition_violations": int(
            initial_hocbf_condition_violations
        ),
        "obstacle_insertion_count": int(obstacle_insertion_count),
        "obstacle_insertion_condition_violations": int(
            obstacle_insertion_violations
        ),
        "pair_insertion_count": int(pair_insertion_count),
        "pair_insertion_condition_violations": int(
            pair_insertion_violations
        ),
        "minimum_insertion_buffered_value": (
            float(minimum_insertion_buffered_value)
            if np.isfinite(minimum_insertion_buffered_value)
            else None
        ),
        "minimum_insertion_psi1": (
            float(minimum_insertion_psi1)
            if np.isfinite(minimum_insertion_psi1)
            else None
        ),
        "maximum_clf_slack": float(np.max(arrays["clf_slack"])),
        "mean_qp_iterations": float(np.mean(arrays["qp_iterations"])),
        **_timing_summary(arrays, dt),
        "control_frequency_hz": float(1.0 / dt),
        "communication_frequency_hz": float(1.0 / dt),
        "critic_update_frequency_hz": float(1.0 / dt) if method_spec.update_critic else 0.0,
        "qp_decision_variables": int(4 * n_agents),
        "critic_initialization": initialization_mode,
        "critic_update_mode": method_spec.critic_update_mode,
        "critic_normalization_mode": method_spec.normalization_mode,
        "learned_actor_composition": (
            "unified_single_qp_policy"
            if method_spec.learned_actor
            else None
        ),
        "learned_control_gain": (
            config.learned_policy_weight
            if method_spec.learned_actor
            else None
        ),
        "mean_learned_actor_blend": (
            float(np.mean(arrays["learned_actor_blend"]))
            if method_spec.learned_actor
            else None
        ),
        "clf_shape_position_gain": config.clf_shape_kp,
        "clf_shape_velocity_gain": config.clf_shape_kv,
        "unified_position_gain": (
            config.unified_position_gain if method_spec.learned_actor else None
        ),
        "unified_velocity_gain": (
            config.unified_velocity_gain if method_spec.learned_actor else None
        ),
        "disturbance_observer_enabled": bool(method_spec.learned_actor),
        "disturbance_observer_rate": (
            config.unified_disturbance_observer_rate
            if method_spec.learned_actor
            else None
        ),
        "disturbance_estimate_limit": (
            config.unified_disturbance_estimate_limit
            if method_spec.learned_actor
            else None
        ),
        "disturbance_estimation_rmse": (
            float(
                np.sqrt(
                    np.mean(
                        (
                            arrays["disturbance"]
                            - arrays["disturbance_estimate"]
                        )
                        ** 2
                    )
                )
            )
            if method_spec.learned_actor
            else None
        ),
        "proposed_control_smoothing_weight": (
            config.proposed_control_smoothing_weight
            if method_spec.learned_actor
            else None
        ),
        "local_learning_model": "single fixed local model",
        "obstacle_detection_role": "updates safety constraints only",
        "critic_reference_initial_error": float(arrays["critic_reference_error"][0]),
        "critic_reference_final_error": float(arrays["critic_reference_error"][-1]),
        "critic_residual_tolerance": config.critic_residual_tolerance,
        "critic_residual_entry_time": critic_entry_time,
        "maximum_fe_detection_time": max(finite_detection_times) if finite_detection_times else None,
        "fe_detected_agent_count": len(finite_detection_times),
        "fe_timeout_agent_count": int(sum(critic.timed_out for critic in critics)),
        "max_ucmg_residual_ratio": float(np.max(arrays["ucmg_ratio"])),
        "barrier_margin_rule": "fixed and independent of critic state",
        "local_detection_event_count": len(detection_events),
        "global_appearance_events": int(
            sum(event["event"] == "appearance" for event in environment_events)
        ),
        "global_disappearance_events": int(
            sum(event["event"] == "disappearance" for event in environment_events)
        ),
        "global_event_detection_condition_violations": int(
            sum(
                not event["outside_all_local_detection_regions"]
                for event in environment_events
            )
        ),
        "fixed_local_state_dimension": int(
            fixed_slot_dimension(config, len(obstacles))
        ),
        "maximum_active_obstacle_slots": int(
            np.max(arrays["active_obstacle_count"])
        ),
    }
    if literature_controller is not None:
        controller_metadata = literature_controller.metadata()
        summary["literature_baseline"] = controller_metadata
        summary["effective_control_smoothing_weight"] = 0.0
        summary["minimum_effective_control_smoothing_weight"] = 0.0
        summary["maximum_effective_control_smoothing_weight"] = 0.0
        summary["critic_update_frequency_hz"] = 0.0
        summary["critic_update_mode"] = None
        summary["critic_normalization_mode"] = None
        summary["local_learning_model"] = None
        if method_spec.controller_family == "jankovic_pcca":
            summary["qp_decision_variables"] = int(
                getattr(
                    literature_controller,
                    "maximum_decision_variables",
                    3 * config.n_agents,
                )
            )
        else:
            summary["qp_decision_variables"] = {
                "yan_clf_ecbf_qp": 4,
                "lin_ddr_mpc": 3 * config.ddr_mpc_horizon,
            }[method_spec.controller_family]
        summary["maximum_current_safety_records"] = int(
            np.max(arrays["qp_constraint_count"])
        )
    elif method_spec.include_hocbf:
        summary["maximum_active_hocbf_constraints"] = int(np.max(arrays["qp_constraint_count"]))
    scenario_metadata = build_scenario_metadata(
        config,
        duration,
        dt,
        obstacles,
        simulation_seed,
        scenario=selected_scenario,
    )
    scenario_metadata["plant"] = (
        {
            "backend": "general_second_order_rk4",
            "purpose": "theory-isolation experiment",
        }
        if plant_backend is None
        else plant_backend.metadata()
    )
    if literature_controller is not None:
        scenario_metadata["literature_baseline"] = (
            literature_controller.metadata()
        )
        scenario_metadata["local_learning_model"] = None
    elif is_taes:
        summary.update({
            "method_family": "TAES",
            "taes_method": taes_controller.metadata(),
            "critic_update_mode": (method_spec.critic_update_mode
                                   if taes_controller.experimental_settings.history else "latest_sample"),
            "qp_decision_variables": 3,
            "number_of_local_qps": n_agents,
            "learned_actor_composition": "TAES nominal policy followed by local safety projection",
            "learned_control_gain": 1.0,
            "unified_position_gain": None, "unified_velocity_gain": None,
            "disturbance_observer_enabled": False, "disturbance_observer_rate": None,
            "disturbance_estimate_limit": None, "disturbance_estimation_rmse": None,
            "proposed_control_smoothing_weight": None,
            "local_learning_model": "executed physical second order dynamics",
            "obstacle_detection_role": "updates local safety constraints and the set of obstacles available for prediction",
            "critic_reference_initial_error": None, "critic_reference_final_error": None,
            "max_ucmg_residual_ratio": None, "fixed_local_state_dimension": 6,
            "taes_local_set_events": taes_controller.set_events,
            "taes_fe_events": taes_controller.fe_events,
            "taes_local_set_change_count": sum(e["event"] == "update" for e in taes_controller.set_events),
            "taes_activation_condition_violations": taes_controller.activation_violations,
            "taes_minimum_constraint_slack": float(np.min(arrays["taes_safety_min_slack"])),
            "critic_bound_verified": False,
            "tracking_certificate_sampled_verified": bool(np.min(arrays["taes_tracking_slack"]) >= -1e-3),
            "minimum_tracking_constraint_slack": float(np.min(arrays["taes_tracking_slack"])),
            "evaluation_scope": "sampled numerical tracking/safety checks; no certification of the unknown ideal critic bound or intersample inequalities",
        })
        scenario_metadata["local_learning_model"] = taes_controller.metadata()
    else:
        scenario_metadata["local_learning_model"] = {
            "model": "single fixed local predictor",
            "obstacle_detection_role": "updates safety constraints only",
            "retained_core_policy": "acquired once from the initial data window",
            "safety_margin_policy": "fixed positive margin independent of learning events",
        }
    return SimulationResult(
        method=method_spec,
        config=config,
        arrays=arrays,
        summary=summary,
        detection_events=detection_events,
        environment_events=environment_events,
        scenario_metadata=scenario_metadata,
    )
