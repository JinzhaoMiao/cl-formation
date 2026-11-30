from __future__ import annotations

from dataclasses import replace

import numpy as np

from .scenario import MissionScenario, SphereObstacle


COURSE_DURATION_S = 250.0
COURSE_FORWARD_SPEED_M_S = 0.82
COURSE_LENGTH_M = COURSE_DURATION_S * COURSE_FORWARD_SPEED_M_S


def long_course_reference_kinematics(
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth 3-D reference used by the long-course benchmark.

    The reference route spans 250 s and advances 205.0 m in the main direction.
    The paper experiments use its first 240 s. The route combines slow
    facility-scale bends with shorter lateral and vertical variations. All
    derivatives are analytic so every controller receives the same reference
    acceleration.
    """

    omega_y_slow = 2.0 * np.pi / 70.0
    omega_y_fast = 2.0 * np.pi / 23.0
    omega_z_slow = 2.0 * np.pi / 55.0
    omega_z_fast = 2.0 * np.pi / 19.0
    p = np.array(
        [
            COURSE_FORWARD_SPEED_M_S * t,
            2.40 * np.sin(omega_y_slow * t)
            + 0.65 * np.sin(omega_y_fast * t),
            5.20
            + 0.75 * np.sin(omega_z_slow * t)
            + 0.25 * np.sin(omega_z_fast * t),
        ],
        dtype=float,
    )
    v = np.array(
        [
            COURSE_FORWARD_SPEED_M_S,
            2.40 * omega_y_slow * np.cos(omega_y_slow * t)
            + 0.65 * omega_y_fast * np.cos(omega_y_fast * t),
            0.75 * omega_z_slow * np.cos(omega_z_slow * t)
            + 0.25 * omega_z_fast * np.cos(omega_z_fast * t),
        ],
        dtype=float,
    )
    a = np.array(
        [
            0.0,
            -2.40 * omega_y_slow**2 * np.sin(omega_y_slow * t)
            - 0.65 * omega_y_fast**2 * np.sin(omega_y_fast * t),
            -0.75 * omega_z_slow**2 * np.sin(omega_z_slow * t)
            - 0.25 * omega_z_fast**2 * np.sin(omega_z_fast * t),
        ],
        dtype=float,
    )
    return p, v, a


def _route_center_at_x(x_position: float) -> np.ndarray:
    time = float(x_position) / COURSE_FORWARD_SPEED_M_S
    return long_course_reference_kinematics(time)[0]


def _box(
    name: str,
    x_position: float,
    offset: tuple[float, float, float],
    *,
    category: str,
    role: str,
    color: str,
    half_extents: tuple[float, float, float] = (0.40, 0.40, 0.45),
    active_intervals: tuple[tuple[float, float], ...] | None = None,
) -> SphereObstacle:
    center = _route_center_at_x(x_position) + np.asarray(offset, dtype=float)
    bounding_radius = float(np.linalg.norm(half_extents) + 0.10)
    return SphereObstacle(
        name=name,
        center0=center,
        radius=bounding_radius,
        active_intervals=active_intervals,
        category=category,
        real_world_role=role,
        event_type="temporary" if active_intervals is not None else "persistent",
        display_color=color,
        physical_shape="box",
        physical_half_extents=half_extents,
    )


def _cylinder(
    name: str,
    x_position: float,
    lateral_offset: float,
    *,
    color: str = "#6C757D",
    radius: float = 0.35,
    height: float = 1.10,
) -> SphereObstacle:
    center = _route_center_at_x(x_position) + np.array(
        [0.0, lateral_offset, 0.0]
    )
    bounding_radius = float(np.hypot(radius, 0.5 * height) + 0.10)
    return SphereObstacle(
        name=name,
        center0=center,
        radius=bounding_radius,
        category="structural_column",
        real_world_role="column forming one side of a constrained flight gate",
        display_color=color,
        physical_shape="cylinder",
        physical_radius=radius,
        physical_height=height,
    )


def _moving_sphere(
    name: str,
    x_position: float,
    *,
    direction: tuple[float, float, float],
    amplitude: float,
    omega: float,
    phase: float,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.58,
    active_intervals: tuple[tuple[float, float], ...] | None = None,
    category: str = "moving_vehicle",
    role: str = "moving vehicle crossing the formation route",
    color: str = "#D55E00",
) -> SphereObstacle:
    center = _route_center_at_x(x_position) + np.asarray(offset, dtype=float)
    return SphereObstacle(
        name=name,
        center0=center,
        radius=radius + 0.06,
        amplitude=amplitude,
        omega=omega,
        phase=phase,
        direction=np.asarray(direction, dtype=float),
        active_intervals=active_intervals,
        category=category,
        real_world_role=role,
        event_type=(
            "moving_appearance" if active_intervals is not None else "moving"
        ),
        display_color=color,
        physical_shape="sphere",
        physical_radius=radius,
    )


def build_long_course_scenario() -> MissionScenario:
    """Return the fixed 33-obstacle benchmark used for headline runs."""

    obstacles: list[SphereObstacle] = []

    # Zone 1: sparse infrastructure establishes nominal tracking performance.
    sparse_specs = (
        ("S01", 12.0, (0.0, 1.55, 0.15)),
        ("S02", 20.0, (0.0, -1.50, -0.10)),
        ("S03", 27.0, (0.0, 1.35, 0.30)),
    )
    for name, x_position, offset in sparse_specs:
        obstacles.append(
            _box(
                name,
                x_position,
                offset,
                category="facility_equipment",
                role="isolated item of process equipment near the inspection lane",
                color="#8C6D31",
            )
        )

    # Zone 2: alternating equipment produces a sustained dense-clutter test.
    for index, x_position in enumerate((33.0, 38.0, 43.0, 48.0, 53.0, 58.0)):
        side = 1.0 if index % 2 == 0 else -1.0
        obstacles.append(
            _box(
                f"D{index + 1:02d}",
                x_position,
                (0.0, 1.30 * side, 0.18 * (-1.0) ** index),
                category="dense_process_equipment",
                role="alternating equipment occupying one formation lane",
                color="#A6761D",
                half_extents=(0.38, 0.38, 0.42),
            )
        )

    # Zone 3: four gates vary in width and height without overlapping physically.
    for gate_index, (x_position, half_width) in enumerate(
        ((66.0, 2.45), (74.0, 2.30), (82.0, 2.20), (90.0, 2.35)),
        start=1,
    ):
        obstacles.extend(
            (
                _cylinder(f"G{gate_index:02d}L", x_position, -half_width),
                _cylinder(f"G{gate_index:02d}R", x_position, half_width),
            )
        )

    # Zone 4: moving cross traffic.  The phase places each object at the route
    # centre when the reference reaches the same x coordinate.
    moving_specs = (
        ("M01", 98.0, (0.0, 1.0, 0.0), 3.60, 0.17, (0.0, 0.0, 0.0)),
        ("M02", 104.0, (0.0, 0.0, 1.0), 1.70, 0.19, (0.0, 0.0, 0.0)),
        ("M03", 111.0, (0.0, 1.0, 0.0), 3.20, 0.20, (0.0, 0.0, 0.0)),
        ("M04", 118.0, (0.0, 1.0, 1.0), 2.40, 0.16, (0.0, 0.0, 0.0)),
        ("M05", 124.0, (0.0, 1.0, 0.0), 3.80, 0.18, (0.0, 0.0, 0.0)),
        ("M06", 130.0, (0.0, 0.0, 1.0), 1.50, 0.21, (0.0, 0.0, 0.0)),
    )
    for name, x_position, direction, amplitude, omega, offset in moving_specs:
        crossing_time = x_position / COURSE_FORWARD_SPEED_M_S
        obstacles.append(
            _moving_sphere(
                name,
                x_position,
                direction=direction,
                amplitude=amplitude,
                omega=omega,
                phase=-omega * crossing_time,
                offset=offset,
                category="crossing_maintenance_vehicle",
                role="dynamic crossing object with known bounded kinematics",
                color="#1B9E77",
            )
        )

    # Zone 5: simultaneous lane conflicts exercise agent--agent and
    # agent--obstacle constraints together.
    conflict_specs = (
        ("C01", 136.0, (0.0, 1.25, 0.0)),
        ("C02", 141.0, (0.0, -1.25, 0.0)),
        ("C03", 146.0, (0.0, 1.25, 0.35)),
        ("C04", 151.0, (0.0, -1.25, -0.30)),
    )
    for name, x_position, offset in conflict_specs:
        obstacles.append(
            _box(
                name,
                x_position,
                offset,
                category="lane_blockage",
                role="local lane blockage requiring formation deformation",
                color="#7570B3",
                half_extents=(0.42, 0.42, 0.38),
            )
        )

    # Zone 6: compound static, temporary, and moving hazards.  Temporary
    # objects become globally present well before the formation reaches them.
    compound_specs = (
        ("X01", 160.0, (0.0, 1.30, 0.0), None),
        ("X02", 166.0, (0.0, -1.30, 0.20), ((120.0, 225.0),)),
        ("X03", 172.0, (0.0, 1.20, -0.20), None),
        ("X04", 178.0, (0.0, -1.20, 0.10), ((150.0, 235.0),)),
    )
    for name, x_position, offset, intervals in compound_specs:
        obstacles.append(
            _box(
                name,
                x_position,
                offset,
                category="compound_work_zone",
                role="work-zone object in the compound disturbance segment",
                color="#E7298A" if intervals is not None else "#CC79A7",
                active_intervals=intervals,
            )
        )
    for name, x_position, direction, amplitude, omega in (
        ("X05", 184.0, (0.0, 1.0, 0.0), 3.20, 0.18),
        ("X06", 190.0, (0.0, 1.0, 1.0), 2.20, 0.20),
    ):
        crossing_time = x_position / COURSE_FORWARD_SPEED_M_S
        obstacles.append(
            _moving_sphere(
                name,
                x_position,
                direction=direction,
                amplitude=amplitude,
                omega=omega,
                phase=-omega * crossing_time,
                category="compound_dynamic_hazard",
                role="moving object combined with wind and model mismatch",
                color="#E69F00",
            )
        )

    zones = (
        {
            "name": "sparse_static",
            "x_interval_m": [0.0, 30.0],
            "challenge": "isolated static obstacles and nominal tracking",
        },
        {
            "name": "dense_clutter",
            "x_interval_m": [30.0, 62.0],
            "challenge": "sustained alternating obstacle constraints",
        },
        {
            "name": "narrow_passages",
            "x_interval_m": [62.0, 94.0],
            "challenge": "four gates with different usable widths",
        },
        {
            "name": "dynamic_crossings",
            "x_interval_m": [94.0, 133.0],
            "challenge": "lateral, vertical, and oblique moving hazards",
        },
        {
            "name": "formation_conflicts",
            "x_interval_m": [133.0, 156.0],
            "challenge": "formation deformation and inter-agent proximity",
        },
        {
            "name": "compound_disturbance",
            "x_interval_m": [156.0, 193.0],
            "challenge": "static, temporary, moving, and wind effects",
        },
        {
            "name": "recovery",
            "x_interval_m": [193.0, COURSE_LENGTH_M],
            "challenge": (
                "mode-invariant return to the declared practical tracking "
                "tube after the final detected obstacle exits"
            ),
        },
    )
    return MissionScenario(
        name="long_course_multi_condition_benchmark",
        real_world_task=(
            "A formation of UAV experimental carriers follows a long industrial "
            "inspection corridor containing sparse infrastructure, dense clutter, "
            "narrow gates, moving cross traffic, formation conflicts, and a "
            "compound disturbance segment."
        ),
        coordinate_frame=(
            "local East-North-Up frame; ground is z=0 and the 205.0 m route "
            "progresses mainly along +x"
        ),
        agent_role="second-order agent model",
        reference_description=(
            "The analytic three-dimensional route spans 250 s and advances 205.0 m "
            "in the main direction, with seven consecutive evaluation zones and a final "
            "recovery interval. The paper experiments use the first 240 s."
        ),
        obstacles=tuple(obstacles),
        reference_formula=(
            "x_r(t)=0.82t",
            "y_r(t)=2.40 sin(2 pi t/70)+0.65 sin(2 pi t/23)",
            "z_r(t)=5.20+0.75 sin(2 pi t/55)+0.25 sin(2 pi t/19)",
        ),
        zones=zones,
    )


def randomized_long_course_scenario(
    seed: int,
    *,
    position_jitter_m: float = 0.16,
    motion_jitter_fraction: float = 0.08,
) -> MissionScenario:
    """Create a reproducible geometry perturbation for Monte Carlo trials."""

    base = build_long_course_scenario()
    rng = np.random.default_rng(int(seed))
    randomized: list[SphereObstacle] = []
    for obstacle in base.obstacles:
        center_jitter = np.array(
            [
                rng.uniform(-0.5, 0.5) * position_jitter_m,
                rng.uniform(-1.0, 1.0) * position_jitter_m,
                rng.uniform(-1.0, 1.0) * position_jitter_m,
            ]
        )
        amplitude = obstacle.amplitude
        omega = obstacle.omega
        phase = obstacle.phase
        if amplitude > 0.0:
            amplitude *= 1.0 + rng.uniform(
                -motion_jitter_fraction, motion_jitter_fraction
            )
            omega *= 1.0 + rng.uniform(
                -motion_jitter_fraction, motion_jitter_fraction
            )
            phase += rng.uniform(-0.10, 0.10)
        randomized.append(
            replace(
                obstacle,
                center0=obstacle.center0 + center_jitter,
                amplitude=float(amplitude),
                omega=float(omega),
                phase=float(phase),
            )
        )
    return replace(
        base,
        name=f"{base.name}_seed_{int(seed)}",
        obstacles=tuple(randomized),
    )
