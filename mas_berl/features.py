from __future__ import annotations

import numpy as np


FEATURE_NAMES = ("position_energy", "position_velocity_coupling", "velocity_energy")


def features(z: np.ndarray) -> np.ndarray:
    """Isotropic quadratic basis for z=[z_p,z_v] in R^6."""
    z = np.asarray(z, dtype=float)
    zp, zv = z[:3], z[3:]
    return np.array(
        [0.5 * zp @ zp, zp @ zv, 0.5 * zv @ zv], dtype=float
    )


def feature_jacobian(z: np.ndarray) -> np.ndarray:
    """Return d phi / d z with shape (3, 6)."""
    z = np.asarray(z, dtype=float)
    zp, zv = z[:3], z[3:]
    jacobian = np.zeros((3, 6), dtype=float)
    jacobian[0, :3] = zp
    jacobian[1, :3] = zv
    jacobian[1, 3:] = zp
    jacobian[2, 3:] = zv
    return jacobian


def value_gradient(z: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return feature_jacobian(z).T @ np.asarray(weights, dtype=float)

