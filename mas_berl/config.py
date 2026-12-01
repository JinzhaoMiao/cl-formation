from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


PAPER_LEARNING_METHODS = {
    'full': dict(history=True, projection_direction_weight=16.),
    'no_history': dict(history=False, projection_direction_weight=16.),
    'no_directional_metric': dict(history=True, projection_direction_weight=0.),
}
PAPER_PREDICTION = dict(prediction_gain=10., prediction_step_s=.04, prediction_horizon_s=1.2,
                       prediction_hold_time_s=.2, policy_period_s=.2, obstacle_motion_prediction=True,
                       difference_step=.08, collision_loss_weight=4.)


def mismatched_field(record, expected):
    for key, value in expected.items():
        actual = record.get(key)
        if actual != value or isinstance(actual, bool) != isinstance(value, bool):
            return key
        if isinstance(value, dict) and mismatched_field(actual, value) is not None:
            return key
    return None


@dataclass(frozen=True)
class Profile:
    name: str
    duration: float
    dt: float
    robustness_duration: float
    robustness_dt: float
    robustness_trials: int
    initialization_trials: int
    scalability_duration: float
    scalability_agent_counts: tuple[int, ...]
    sensitivity_duration: float
    sensitivity_dt: float
    save_stride: int
    benchmark_duration: float
    benchmark_dt: float
    benchmark_trials: int


PROFILES: dict[str, Profile] = {
    "test": Profile(
        "test", 2.0, 0.05, 2.0, 0.05, 1, 2, 0.8, (4,), 2.0, 0.05, 1,
        2.0, 0.02, 1,
    ),
    "quick": Profile(
        "quick", 60.0, 0.04, 36.0, 0.05, 4, 4, 2.5, (4, 6, 8), 36.0, 0.05, 1,
        90.0, 0.02, 3,
    ),
    "paper": Profile(
        "paper",
        60.0,
        0.02,
        45.0,
        0.05,
        100,
        20,
        5.0,
        (4, 6, 8, 10, 12),
        45.0,
        0.04,
        2,
        250.0,
        0.02,
        30,
    ),
}


@dataclass
class ExperimentConfig:
    profile: Profile
    seed: int = 20260830
    n_agents: int = 4
    dimension: int = 3
    agent_radius: float = 0.25
    input_limit: float = 6.0
    control_rate_limit: float = 60.0
    velocity_limit: float = 6.0
    disturbance_bound: float = 0.45
    disturbance_correlation_time: float = 0.35
    obstacle_acceleration_uncertainty: float = 0.08
    reference_acceleration_bound: float = 0.12
    drag: np.ndarray = field(
        default_factory=lambda: np.array([0.025, 0.030, 0.035, 0.028])
    )
    adjacency: np.ndarray = field(default_factory=lambda: np.array(
        [
            [0.0, 0.8, 0.0, 0.8],
            [0.8, 0.0, 0.8, 0.0],
            [0.0, 0.8, 0.0, 0.8],
            [0.8, 0.0, 0.8, 0.0],
        ]
    ))
    pinning: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0])
    )
    formation_offsets: np.ndarray = field(default_factory=lambda: np.array(
        [
            [-1.25, 1.25, 0.0],
            [1.25, 1.25, 0.0],
            [1.25, -1.25, 0.0],
            [-1.25, -1.25, 0.0],
        ]
    ))
    initial_position_error: np.ndarray = field(default_factory=lambda: np.array(
        [
            [-0.55, 0.30, 0.25],
            [0.45, -0.25, -0.15],
            [0.35, 0.45, 0.20],
            [-0.40, -0.35, -0.20],
        ]
    ))
    initial_velocity_error: np.ndarray = field(default_factory=lambda: np.array(
        [
            [-0.25, 0.10, 0.05],
            [0.15, -0.20, 0.00],
            [0.20, 0.15, -0.05],
            [-0.10, -0.15, 0.05],
        ]
    ))
    detection_buffer: float = 2.4
    detection_hysteresis: float = 0.35
    pair_detection_distance: float = 4.6
    hocbf_alpha1: float = 7.0
    hocbf_alpha2: float = 7.0
    base_barrier_margin: float = 0.08
    clf_a1: float = 0.85
    clf_a2: float = 0.008
    clf_slack_penalty: float = 0.05
    control_weight: float = 2.25
    # The hard component-wise slew-rate constraint enforces command regularity;
    # this additional soft term suppresses chattering and is scaled with dt.
    control_smoothing_weight: float = 90.0
    control_smoothing_reference_dt: float = 0.04
    # Constant gain of the learned control term; FE gates only critic updates.
    # Keep this configuration name for existing experiment settings.
    learned_policy_weight: float = 0.15
    proposed_control_smoothing_weight: float = 0.1
    unified_position_gain: float = 1.4
    unified_velocity_gain: float = 2.0
    unified_disturbance_observer_rate: float = 8.0
    unified_disturbance_estimate_limit: float = 0.70
    # Positive definite CLF shaping matrix obtained from
    # A=[[0,1],[-kp,-kv]] and A.T P + P A = -I.
    clf_shape_kp: float = 3.0
    clf_shape_kv: float = 3.5
    critic_q_position: float = 32.0
    critic_q_velocity: float = 24.0
    discount_rate: float = 0.08
    game_gamma: float = 4.0
    normalizer_sigma: float = 0.02
    normalizer_eta: float = 0.001
    acquisition_window: float = 6.0
    fe_threshold: float = 2.0e-5
    # Instantaneous Bellman pair gain used with the frozen finite excitation
    # core. The current only ablation uses the same gain.
    critic_current_data_gain: float = 0.10
    critic_gamma: float = 2.00
    critic_k1: float = 0.18
    critic_k2: float = 0.12
    critic_k3: float = 0.0002
    critic_weight_limit: float = 18.0
    critic_nonnegative_projection: bool = True
    critic_initialization: str = "zero"
    critic_random_initial_scale: float = 0.35
    critic_reference_tolerance: float = 0.50
    critic_residual_tolerance: float = 0.12
    tracking_residual_radius: float = 2.00
    settling_hold_time: float = 1.00
    maximum_closing_speed: float = 2.40
    sensing_computation_latency: float = 0.04
    minimum_braking_acceleration: float = 3.20
    reliable_sensing_range: float = 5.00
    physical_localization_buffer: float = 0.10
    pd_kp: float = 1.5
    pd_kv: float = 2.1
    qp_eps_abs: float = 1.0e-5
    qp_eps_rel: float = 1.0e-5
    qp_max_iter: int = 30000

    # Literature-baseline parameters.
    yan_ecbf_k0: float = 6.25
    yan_ecbf_k1: float = 5.0
    yan_clf_rate: float = 1.20
    yan_control_weight: float = 1.0
    yan_clf_slack_weight: float = 80.0
    yan_fixed_safety_buffer: float = 0.18

    ddr_mpc_horizon: int = 10
    ddr_mpc_risk_probability: float = 0.95
    ddr_mpc_position_weight: float = 8.0
    ddr_mpc_velocity_weight: float = 2.0
    ddr_mpc_formation_weight: float = 1.5
    ddr_mpc_control_weight: float = 0.18
    ddr_mpc_terminal_multiplier: float = 4.0
    ddr_mpc_position_sigma: float = 0.025
    ddr_mpc_velocity_sigma: float = 0.020

    yu_rl_online_rate: float = 0.010
    yu_rl_replay_rate: float = 0.010
    yu_rl_extrapolation_rate: float = 0.010
    yu_rl_replay_capacity: int = 5
    yu_rl_extrapolation_samples: int = 3
    yu_rl_extrapolation_radius: float = 0.50
    yu_rl_switch_offset: float = 1.50
    yu_rl_barrier_epsilon: float = 0.08
    yu_rl_barrier_power: float = 2.0
    yu_rl_barrier_gain: float = 0.035
    yu_rl_weight_limit: float = 120.0
    yu_rl_initial_weight_scale: float = 0.10
    yu_rl_position_scale: float = 2.0
    yu_rl_velocity_scale: float = 2.0

    xia_obstacle_cbf_k1: float = 4.0
    xia_obstacle_cbf_k2: float = 4.0
    xia_pair_cbf_k1: float = 8.0
    xia_pair_cbf_k2: float = 4.0
    xia_beta_gain: float = 15.0
    xia_suppression_gain: float = 1.0
    xia_leader_acceleration_bound: float = 1.0
    xia_sign_smoothing: float = 0.05
    xia_filter_rate: float = 0.015
    xia_dynamics_estimator_rate: float = 4.0
    xia_weight_learning_rate: float = 2.0
    xia_forgetting_min: float = 0.01
    xia_forgetting_max: float = 60.0
    xia_forgetting_slope: float = 0.14
    xia_rbf_nodes: int = 20
    xia_rbf_width: float = 1.5
    xia_estimate_limit: float = 1.5
    xia_fixed_safety_buffer: float = 0.30

    pcca_cbf_l0: float = 6.0
    pcca_cbf_l1: float = 5.0
    pcca_filter_time_constant: float = 0.20
    pcca_safety_buffer: float = 0.30
    pcca_position_gain: float = 1.5
    pcca_velocity_gain: float = 2.1
    pcca_virtual_control_weight: float = 1.0

    @property
    def laplacian(self) -> np.ndarray:
        return np.diag(self.adjacency.sum(axis=1)) - self.adjacency

    @property
    def graph_matrix(self) -> np.ndarray:
        return self.laplacian + np.diag(self.pinning)

    def as_serializable_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, np.ndarray):
                raw[key] = value.tolist()
        return raw

    def plant_parameters(self):
        return dict(drag=self.drag.tolist(), input_limit=self.input_limit,
                    control_rate_limit=self.control_rate_limit, disturbance_bound=self.disturbance_bound,
                    disturbance_correlation_time=self.disturbance_correlation_time)


def settings(filename):
    path = Path(__file__).resolve().parents[1] / 'config' / filename
    return json.loads(path.read_text(encoding='utf-8'))


def configured_plant(raw, n_agents):
    config = build_config('paper', raw['seed'])
    for key, value in raw.items():
        if key == 'profile':
            profile = dict(value)
            profile['scalability_agent_counts'] = tuple(profile['scalability_agent_counts'])
            config.profile = Profile(**profile)
        else:
            if not hasattr(config, key):
                raise ValueError(f'Unknown plant configuration setting: {key}')
            if isinstance(getattr(config, key), np.ndarray):
                value = np.asarray(value, dtype=float)
            setattr(config, key, value)
    return config if n_agents == 4 else resize_agent_configuration(config, n_agents)


def build_config(profile: str = "quick", seed: int = 20260830) -> ExperimentConfig:
    if profile not in PROFILES:
        choices = ", ".join(PROFILES)
        raise ValueError(f"Unknown profile {profile!r}; choose one of {choices}")
    return ExperimentConfig(profile=PROFILES[profile], seed=seed)


def resize_agent_configuration(
    config: ExperimentConfig, n_agents: int
) -> ExperimentConfig:
    """Create a deterministic ring-graph configuration for scalability tests."""
    if n_agents < 2:
        raise ValueError("At least two agents are required")
    local = copy.deepcopy(config)
    local.n_agents = int(n_agents)
    adjacency = np.zeros((n_agents, n_agents), dtype=float)
    for i in range(n_agents):
        adjacency[i, (i - 1) % n_agents] = 0.8
        adjacency[i, (i + 1) % n_agents] = 0.8
    adjacency = np.maximum(adjacency, adjacency.T)
    local.adjacency = adjacency
    local.pinning = np.zeros(n_agents, dtype=float)
    local.pinning[0] = 1.0

    angles = 2.0 * np.pi * np.arange(n_agents) / n_agents
    formation_radius = max(1.8, 0.48 * n_agents)
    local.formation_offsets = np.column_stack(
        (
            formation_radius * np.cos(angles),
            formation_radius * np.sin(angles),
            0.18 * np.sin(2.0 * angles),
        )
    )
    local.initial_position_error = np.column_stack(
        (
            0.24 * np.sin(1.7 * angles + 0.2),
            0.22 * np.cos(1.3 * angles - 0.1),
            0.12 * np.sin(0.8 * angles + 0.4),
        )
    )
    local.initial_velocity_error = np.column_stack(
        (
            0.10 * np.cos(1.2 * angles),
            -0.10 * np.sin(1.4 * angles),
            0.05 * np.cos(0.9 * angles),
        )
    )
    local.drag = 0.025 + 0.010 * (
        np.arange(n_agents, dtype=float) / max(n_agents - 1, 1)
    )
    return local
