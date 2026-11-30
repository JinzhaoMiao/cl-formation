from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .scenario import SphereObstacle


PlantDiagnostics = dict[str, np.ndarray | float | int | str]


class PlantBackend(Protocol):
    """Interface between the general outer-loop controller and a plant model."""

    name: str

    def reset(
        self,
        initial_positions: np.ndarray,
        initial_velocities: np.ndarray,
        obstacles: list[SphereObstacle],
        dt: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, PlantDiagnostics]: ...

    def step(
        self,
        acceleration_command: np.ndarray,
        disturbance_acceleration: np.ndarray,
        time: float,
        dt: float,
        obstacles: list[SphereObstacle],
    ) -> tuple[np.ndarray, np.ndarray, PlantDiagnostics]: ...

    def metadata(self) -> dict[str, Any]: ...

    def close(self) -> None: ...

