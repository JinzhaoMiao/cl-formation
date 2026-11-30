"""Compiled RK4 integration for the proposed controller and its ablations."""
import ctypes
from pathlib import Path
import sys

import numpy as np


SUFFIX = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'
LIBRARY = Path(__file__).with_name('_prediction_rk4' + SUFFIX)


def _load():
    if not LIBRARY.is_file():
        return None
    kernel = ctypes.CDLL(str(LIBRARY)).prediction_rk4
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    kernel.argtypes = [array, array, array, ctypes.c_int, array, ctypes.c_int, array,
                       ctypes.c_int, array, ctypes.c_double, ctypes.c_double]
    kernel.restype = ctypes.c_int
    return kernel


KERNEL = _load()


def require_kernel():
    if KERNEL is None:
        raise RuntimeError('Build the proposed predictor with python -m mas_berl.build_kernels before running the controller.')
    return KERNEL


def build_files():
    sources = [LIBRARY.with_name('prediction_rk4.c'), LIBRARY.with_name('build_kernels.py')]
    return [*sources, LIBRARY] if KERNEL is not None else sources


def integrate(state, weights, first, centers, velocities, radii, context, settings, reference):
    kernel = require_kernel()
    candidates = len(weights)
    if (state.shape != (candidates, 9) or not state.flags.writeable or
            weights.shape != (candidates, 3) or first.shape != weights.shape):
        raise ValueError('RK4 requires nine state and three input components per candidate')
    if centers.shape != (len(radii), 3) or velocities.shape != centers.shape or radii.ndim != 1:
        raise ValueError('Each forecast obstacle requires a 3-D center, velocity and scalar radius')
    step = settings.prediction_step
    steps = round(settings.prediction_horizon/step)
    start = np.arange(steps)*step
    times = np.column_stack((start, start+step/2, start+step)).ravel()
    unique, inverse = np.unique(times, return_inverse=True)
    # Keep the selected case's reference function and the original RK4 node times.
    nodes = np.empty((len(unique), 8))
    nodes[:, 0] = unique
    nodes[:, 7] = np.exp(-context['discount_rate']*unique)
    for j, elapsed in enumerate(unique):
        nodes[j, 1:4], nodes[j, 4:7] = reference(context, float(elapsed))
    obstacles = np.column_stack((centers, velocities, radii*radii))
    params = np.array([context['drag'], 2*context['control_weight']*context['basis_scale'],
                       context['input_limit'], context['position_weight'], context['velocity_weight'],
                       context['control_weight']], dtype=float)
    if not kernel(state, np.ascontiguousarray(weights), first, len(weights), nodes[inverse], steps,
                  obstacles, len(obstacles), params, step, settings.prediction_hold_time):
        raise FloatingPointError('Nonfinite RK4 stage')
