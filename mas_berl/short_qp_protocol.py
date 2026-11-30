"""OSQP backend and stopping criteria used by the paper controllers."""
from functools import lru_cache

import osqp
from osqp.interface import default_algebra

STOPPING = dict(eps_abs=1e-5, eps_rel=1e-5, check_termination=10)
solver_algebra = lru_cache(maxsize=1)(default_algebra)


def new_solver():
    return osqp.OSQP(algebra=solver_algebra())
