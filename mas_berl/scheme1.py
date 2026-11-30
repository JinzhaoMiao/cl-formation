"""Load the compiled DDR-MPC prediction and cost kernels."""
import ctypes
from pathlib import Path

import numpy as np


def ddr_controller():
    from .ddr_scheme1 import LinDDRMPCController
    from .prediction_kernel import SUFFIX
    library = Path(__file__).with_name('ddr_forecast' + SUFFIX)
    try:
        native = ctypes.CDLL(str(library))
    except OSError as exc:
        raise RuntimeError(f'Cannot load {library.name}. Build the DDR-MPC kernel with python -m mas_berl.build_kernels.') from exc
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    native.ddr_motion.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, arr, arr, arr, arr, arr]
    native.ddr_cost.argtypes = [ctypes.c_int, ctypes.c_int, arr, arr, arr, arr, arr]
    native.ddr_motion.restype = native.ddr_cost.restype = None

    class CompiledDDR(LinDDRMPCController):
        def motion(self, p, v, drift, dt, plans):
            out = np.empty((len(p), self.horizon, 6))
            native.ddr_motion(len(p), self.horizon, dt, np.ascontiguousarray(p),
                              np.ascontiguousarray(v), np.ascontiguousarray(drift),
                              np.ascontiguousarray(plans), out)
            return out

        _rollout = motion

        def agent_rollout(self, i, p, v, drift, dt, plans):
            return self.motion(p, v, drift, dt, plans)

        def add_costs(self, p_qp, q_qp, matrices, offsets, weights):
            m, b, w = np.asarray(matrices), np.asarray(offsets), np.asarray(weights)
            native.ddr_cost(len(w), len(q_qp), m, b, w, p_qp, q_qp)

    return CompiledDDR
