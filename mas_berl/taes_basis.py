"""TAES-only basis extensions; shared features and reference paths are unchanged."""
from __future__ import annotations

import numpy as np

from .features import features, feature_jacobian
from .scenario import reference_kinematics
from .benchmark_scenario import long_course_reference_kinematics


def analytic_reference_jerk(reference_function, time: float) -> np.ndarray:
    """Exact derivative of the existing acceleration, without changing the path."""
    if reference_function is long_course_reference_kinematics:
        wy1, wy2 = 2*np.pi/70, 2*np.pi/23
        wz1, wz2 = 2*np.pi/55, 2*np.pi/19
        return np.array([0.,
            -2.40*wy1**3*np.cos(wy1*time)-.65*wy2**3*np.cos(wy2*time),
            -.75*wz1**3*np.cos(wz1*time)-.25*wz2**3*np.cos(wz2*time)])
    if reference_function is reference_kinematics:
        wy, wz = 2*np.pi/24, 2*np.pi/30
        return np.array([0., -1.20*wy**3*np.cos(wy*time),
                         -.80*wz**3*np.cos(wz*time)])
    raise ValueError('The feedforward basis requires an explicit reference jerk function')


def reference_feedforward(config, reference_velocity, reference_acceleration,
                          reference_jerk):
    """For the declared experimental G=I and quadratic drag, return a_r, nu, dnu/dt."""
    v = np.asarray(reference_velocity, dtype=float)
    a = np.asarray(reference_acceleration, dtype=float)
    jerk = np.asarray(reference_jerk, dtype=float)
    speed = float(np.linalg.norm(v))
    drag_factor_rate = speed*a
    if speed > 0:
        drag_factor_rate += v*float(v @ a)/speed
    ar = a[None, :] + config.drag[:, None]*speed*v[None, :]
    ar_rate = jerk[None, :] + config.drag[:, None]*drag_factor_rate[None, :]
    return ar, config.control_weight*ar, config.control_weight*ar_rate


def basis_data(z, nu=None, nu_rate=None):
    """Unscaled values, dpsi/dZ, and partial time derivative at fixed Z.

    Every component is divided by the existing common scale in the controller.
    The new components are chi=-2*z_v.T*nu and 1.
    """
    values, jacobian = features(z), feature_jacobian(z)
    if nu is None:
        return values, jacobian, np.zeros(3)
    if nu_rate is None:
        raise ValueError('Time derivative of the feedforward feature is required')
    extended = np.r_[values, -2*float(z[3:] @ nu), 1.]
    gradient = np.zeros((5, 6))
    gradient[:3] = jacobian
    gradient[3, 3:] = -2*nu
    time_rate = np.zeros(5)
    time_rate[3] = -2*float(z[3:] @ nu_rate)
    return extended, gradient, time_rate


def extend_positive_initial_weights(config, weights, basis_scale,
                                    reference_velocity, reference_acceleration):
    """Keep the three old weights and initialize physical feedforward gain to one.

    A constant offset completes the square at the initial reference, plus a
    discounted reference-input cost estimate. This is not an optimal value oracle.
    """
    ar, nu, _ = reference_feedforward(config, reference_velocity,
                                     reference_acceleration, np.zeros(3))
    extended = np.zeros((config.n_agents, 5))
    extended[:, :3] = weights
    extended[:, 3] = basis_scale
    for i, (w, vector, input_reference) in enumerate(zip(weights, nu, ar)):
        matrix = np.array([[w[0], w[1]], [w[1], w[2]]])/(2*basis_scale)
        inverse_velocity = np.linalg.inv(matrix)[1, 1]
        offset = inverse_velocity*float(vector @ vector)
        offset += config.control_weight*float(input_reference @ input_reference)/config.discount_rate
        extended[i, 4] = basis_scale*offset
    return extended
