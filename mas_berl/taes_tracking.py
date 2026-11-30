"""Local robust tracking certificate for the declared second order model."""
from __future__ import annotations

import numpy as np


def tracking_matrix() -> np.ndarray:
    return np.kron(np.array([[2.0, 1.0], [1.0, 1.0]]), np.eye(3))


def tracking_constraint(z, drift, reference_acceleration, omega_bound,
                        decay_rate=1.0, residual=20.0):
    """Return row u >= rhs, L and the drift part of its robust derivative."""
    z = np.asarray(z, dtype=float)
    if z.shape != (6,) or decay_rate <= 0 or residual < 0 or omega_bound < 0:
        raise ValueError("Invalid tracking certificate state or parameters")
    matrix = tracking_matrix()
    gradient = 2.0*(matrix @ z)
    value = float(z @ matrix @ z)
    drift_bound = (float(gradient[:3] @ z[3:])
                   + float(gradient[3:] @ (drift-reference_acceleration))
                   + omega_bound*float(np.linalg.norm(gradient[3:])))
    return -gradient[3:], drift_bound+decay_rate*value-residual, value, drift_bound
