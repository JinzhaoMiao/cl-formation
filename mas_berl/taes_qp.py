"""Current constrained input projection used in obstacle prediction."""
import numpy as np
from scipy import sparse
from .short_qp_protocol import STOPPING, new_solver


def project_exact(raw, A, b, lower, upper, metric, config):
    if np.all(A@raw >= b) and np.all(raw >= lower) and np.all(raw <= upper):
        return raw.copy(), 0
    solver = new_solver()
    solver.setup(P=sparse.csc_matrix(metric), q=-metric@raw,
        A=sparse.csc_matrix(np.vstack((A, np.eye(3)))), l=np.r_[b, lower],
        u=np.r_[np.full(len(b), np.inf), upper], verbose=False, polishing=False,
        max_iter=config.qp_max_iter, **STOPPING)
    solved = solver.solve(raise_error=False)
    if solved.x is None or solved.info.status_val not in (1, 2):
        return None, int(solved.info.iter)
    answer = np.clip(solved.x, lower, upper)
    tolerance = 5*config.qp_eps_abs+config.qp_eps_rel*max(1., np.max(abs(b), initial=0.))
    if np.any(A@answer < b-tolerance):
        return None, int(solved.info.iter)
    return answer, int(solved.info.iter)
