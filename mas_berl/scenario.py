from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

import numpy as np

from .config import ExperimentConfig


@dataclass(frozen=True)
class SphereObstacle:
    name: str
    center0: np.ndarray
    radius: float
    amplitude: float = 0.0
    omega: float = 0.0
    phase: float = 0.0
    direction: np.ndarray | None = None
    active_intervals: tuple[tuple[float, float], ...] | None = None
    category: str = "generic_object"
    real_world_role: str = "generic obstacle represented by a bounding sphere"
    event_type: str = "persistent"
    display_color: str = "#7F8C8D"
    physical_shape: str = "sphere"
    physical_half_extents: tuple[float, float, float] | None = None
    physical_radius: float | None = None
    physical_height: float | None = None

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("The conservative obstacle radius must be positive")
        if self.physical_shape not in {"sphere", "box", "cylinder"}:
            raise ValueError(
                "physical_shape must be 'sphere', 'box', or 'cylinder'"
            )
        if self.physical_shape == "box":
            if self.physical_half_extents is None:
                raise ValueError("Box obstacles require physical_half_extents")
            required_radius = float(np.linalg.norm(self.physical_half_extents))
        elif self.physical_shape == "cylinder":
            if self.physical_radius is None or self.physical_height is None:
                raise ValueError(
                    "Cylinder obstacles require physical_radius and physical_height"
                )
            required_radius = float(
                np.hypot(self.physical_radius, 0.5 * self.physical_height)
            )
        else:
            required_radius = float(
                self.radius if self.physical_radius is None else self.physical_radius
            )
        if required_radius > self.radius + 1.0e-12:
            raise ValueError(
                f"Obstacle {self.name!r} has physical geometry outside its "
                "declared conservative safety sphere"
            )

    def is_present(self, t: float) -> bool:
        """Return whether the obstacle exists in the global set at time ``t``."""
        if self.active_intervals is None:
            return True
        return any(start <= t < end for start, end in self.active_intervals)

    def kinematics(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        direction = (
            np.zeros(3, dtype=float)
            if self.direction is None
            else np.asarray(self.direction, dtype=float)
        )
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm > 0.0:
            direction = direction / direction_norm
        argument = self.omega * t + self.phase
        center = self.center0 + self.amplitude * np.sin(argument) * direction
        velocity = self.amplitude * self.omega * np.cos(argument) * direction
        acceleration = -self.amplitude * self.omega**2 * np.sin(argument) * direction
        return center, velocity, acceleration

    def as_serializable_dict(self) -> dict[str, Any]:
        intervals = None
        if self.active_intervals is not None:
            intervals = [
                [float(start), None if np.isposinf(end) else float(end)]
                for start, end in self.active_intervals
            ]
        direction = np.zeros(3) if self.direction is None else np.asarray(self.direction)
        norm = float(np.linalg.norm(direction))
        normalized_direction = direction / norm if norm > 0.0 else direction
        return {
            "name": self.name,
            "center0_m": np.asarray(self.center0, dtype=float).tolist(),
            "radius_m": float(self.radius),
            "motion_amplitude_m": float(self.amplitude),
            "motion_angular_frequency_rad_s": float(self.omega),
            "motion_phase_rad": float(self.phase),
            "motion_direction_unit": normalized_direction.tolist(),
            "active_intervals_s": intervals,
            "category": self.category,
            "real_world_role": self.real_world_role,
            "event_type": self.event_type,
            "display_color": self.display_color,
            "physical_geometry": {
                "shape": self.physical_shape,
                "half_extents_m": (
                    None
                    if self.physical_half_extents is None
                    else list(self.physical_half_extents)
                ),
                "radius_m": (
                    None
                    if self.physical_radius is None
                    else float(self.physical_radius)
                ),
                "height_m": (
                    None
                    if self.physical_height is None
                    else float(self.physical_height)
                ),
            },
            "mathematical_abstraction": "closed spherical occupied set",
        }


@dataclass(frozen=True)
class MissionScenario:
    """Traceable bridge from a realistic task to the numerical experiment."""

    name: str
    real_world_task: str
    coordinate_frame: str
    agent_role: str
    reference_description: str
    obstacles: tuple[SphereObstacle, ...]
    reference_formula: tuple[str, ...] = (
        "x_r(t)=0.45t",
        "y_r(t)=1.20 sin(2 pi t/24)",
        "z_r(t)=2.50+0.80 sin(2 pi t/30)",
    )
    zones: tuple[dict[str, Any], ...] = ()

    def as_serializable_dict(
        self,
        config: ExperimentConfig,
        duration: float,
        dt: float,
        obstacles: list[SphereObstacle] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        obstacle_list = list(self.obstacles) if obstacles is None else obstacles
        return {
            "scenario_name": self.name,
            "units": {"position": "m", "time": "s", "velocity": "m/s"},
            "four_layer_structure": [
                {
                    "layer": 1,
                    "name": "real_world_task",
                    "content": self.real_world_task,
                    "agent_role": self.agent_role,
                    "coordinate_frame": self.coordinate_frame,
                },
                {
                    "layer": 2,
                    "name": "mathematical_abstraction",
                    "content": (
                        "General heterogeneous second-order nonlinear agents; "
                        "UAVs instantiate only the translational outer-loop experiment. "
                        "Physical objects are conservative spherical occupied sets."
                    ),
                },
                {
                    "layer": 3,
                    "name": "numerical_experiment",
                    "content": (
                        "Deterministic RK4 propagation, bounded temporally correlated "
                        "disturbance, dynamic obstacle sets, input and "
                        "componentwise control-rate constraints."
                    ),
                    "duration_s": float(duration),
                    "time_step_s": float(dt),
                    "random_seed": int(config.seed if seed is None else seed),
                },
                {
                    "layer": 4,
                    "name": "data_driven_scene_reconstruction",
                    "content": (
                        "Approach, critical-clearance, and recovery scenes are selected "
                        "and rendered only from saved time-series arrays."
                    ),
                },
            ],
            "traceability_mapping": [
                {
                    "real_quantity": "UAV position and translational velocity",
                    "model_quantity": "agent state x_i=[p_i,v_i]",
                    "saved_evidence": ["position", "velocity"],
                },
                {
                    "real_quantity": "formation inspection route",
                    "model_quantity": "three-dimensional reference plus formation offsets",
                    "saved_evidence": ["reference_position", "desired_position"],
                },
                {
                    "real_quantity": "static, moving, and temporary hazards",
                    "model_quantity": "time-varying union of spherical occupied sets",
                    "saved_evidence": [
                        "obstacle_center",
                        "obstacle_velocity",
                        "obstacle_present",
                        "active_obstacle_mask",
                    ],
                },
                {
                    "real_quantity": "wind and unmodelled outer-loop acceleration",
                    "model_quantity": "bounded temporally correlated disturbance",
                    "saved_evidence": ["disturbance"],
                },
                {
                    "real_quantity": "limited command slew of the flight controller",
                    "model_quantity": "componentwise bound on (u_k-u_{k-1})/dt",
                    "saved_evidence": ["control", "control_rate"],
                },
            ],
            "reference": {
                "description": self.reference_description,
                "formula": list(self.reference_formula),
            },
            "benchmark_zones": list(self.zones),
            "obstacles": [item.as_serializable_dict() for item in obstacle_list],
            "interpretation_boundary": (
                "The UAV is an experimental carrier for the general-agent method. "
                "Attitude, rotor, battery, and motor dynamics are outside this outer-loop study."
            ),
        }


def reference_kinematics(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth 3-D reference with bounded velocity and acceleration."""
    omega_y = 2.0 * np.pi / 24.0
    omega_z = 2.0 * np.pi / 30.0
    p = np.array(
        [
            0.45 * t,
            1.20 * np.sin(omega_y * t),
            2.50 + 0.80 * np.sin(omega_z * t),
        ]
    )
    v = np.array(
        [
            0.45,
            1.20 * omega_y * np.cos(omega_y * t),
            0.80 * omega_z * np.cos(omega_z * t),
        ]
    )
    a = np.array(
        [
            0.0,
            -1.20 * omega_y**2 * np.sin(omega_y * t),
            -0.80 * omega_z**2 * np.sin(omega_z * t),
        ]
    )
    return p, v, a


def build_mission_scenario() -> MissionScenario:
    obstacles = (
        SphereObstacle(
            "O1",
            np.array([5.5, 2.00, 3.05]),
            0.72,
            category="storage_vessel",
            real_world_role="static process vessel beside the inspection route",
            display_color="#8C6D31",
        ),
        SphereObstacle(
            "O2",
            np.array([10.5, -2.00, 1.90]),
            0.78,
            active_intervals=((5.0, 42.0),),
            category="temporary_exclusion_zone",
            real_world_role="temporary work-zone exclusion volume",
            event_type="temporary",
            display_color="#D95F02",
        ),
        SphereObstacle(
            "O3",
            np.array([16.0, 1.80, 3.00]),
            0.70,
            amplitude=0.85,
            omega=0.15,
            phase=4.39,
            direction=np.array([0.0, 1.0, 0.0]),
            category="maintenance_uav",
            real_world_role="moving maintenance UAV crossing the route",
            event_type="moving",
            display_color="#1B9E77",
        ),
        SphereObstacle(
            "O4",
            np.array([16.5, -2.00, 2.40]),
            0.74,
            category="support_column",
            real_world_role="fixed structural support near the route",
            display_color="#7570B3",
        ),
        SphereObstacle(
            "O5",
            np.array([13.3, 3.70, 2.40]),
            0.62,
            amplitude=0.50,
            omega=0.18,
            phase=0.30,
            direction=np.array([0.0, 0.0, 1.0]),
            active_intervals=((20.0, np.inf),),
            category="suspended_load",
            real_world_role="moving suspended load forming a near-miss event",
            event_type="moving_appearance",
            display_color="#E7298A",
        ),
    )
    return MissionScenario(
        name="industrial_facility_formation_inspection",
        real_world_task=(
            "Four UAVs fly a low-speed formation along an industrial inspection "
            "corridor while avoiding static infrastructure, a temporary work zone, "
            "a moving maintenance UAV, and a suspended load."
        ),
        coordinate_frame=(
            "local East-North-Up frame; the ground is z=0 and the route progresses "
            "mainly along +x"
        ),
        agent_role="UAV translational outer-loop used only as an experimental instantiation",
        reference_description=(
            "A bounded-speed three-dimensional inspection route with lateral and "
            "altitude variation and a final recovery interval."
        ),
        obstacles=obstacles,
    )


def build_obstacles(
    scenario: MissionScenario | None = None,
) -> list[SphereObstacle]:
    selected = build_mission_scenario() if scenario is None else scenario
    return list(selected.obstacles)


def build_scenario_metadata(
    config: ExperimentConfig,
    duration: float,
    dt: float,
    obstacles: list[SphereObstacle],
    seed: int | None = None,
    scenario: MissionScenario | None = None,
) -> dict[str, Any]:
    selected = build_mission_scenario() if scenario is None else scenario
    return selected.as_serializable_dict(
        config, duration, dt, obstacles, seed
    )


def initial_state(
    config: ExperimentConfig,
    reference_function: Callable[
        [float], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = reference_kinematics,
) -> tuple[np.ndarray, np.ndarray]:
    p0, v0, _ = reference_function(0.0)
    positions = p0 + config.formation_offsets + config.initial_position_error
    velocities = v0 + config.initial_velocity_error
    return positions.astype(float), velocities.astype(float)


def deterministic_disturbance(
    t: float,
    n_agents: int,
    level: float,
    noise_sample: np.ndarray,
    profile: str = "mission",
) -> np.ndarray:
    """Bounded smooth-plus-sampled disturbance used by every comparison."""
    values = np.empty((n_agents, 3), dtype=float)
    for i in range(n_agents):
        phase = float(i + 1)
        if profile == "mission":
            smooth = np.array(
                [
                    np.sin(0.63 * t + phase),
                    np.cos(0.47 * t + 0.7 * phase),
                    0.65 * np.sin(0.39 * t + 1.3 * phase),
                ]
            )
        elif profile == "adverse_wind":
            # A persistent headwind component is combined with gusts and
            # random samples. Scaling this profile increases an explicitly
            # adverse load instead of only changing a zero-mean excitation.
            smooth = np.array(
                [
                    -0.92 + 0.08 * np.sin(0.63 * t + phase),
                    0.28 * np.cos(0.47 * t + 0.7 * phase),
                    0.20 * np.sin(0.39 * t + 1.3 * phase),
                ]
            )
        else:
            raise ValueError(f"Unknown disturbance profile {profile!r}")
        raw = 0.82 * smooth + 0.18 * noise_sample[i]
        norm = np.linalg.norm(raw)
        if norm > 1.0:
            raw = raw / norm
        values[i] = level * raw
    return values
