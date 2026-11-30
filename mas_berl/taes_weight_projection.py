"""Active faces of the three-weight PSD cone intersected with a norm ball."""
from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import brentq


def boundary_projection(weights, hessian, gradient, radius):
    """Solve the same convex metric projection by enumerating its active faces.

    The PSD boundary is a rank-one matrix r*[cos(theta),sin(theta)]^2.
    Its optimal radius is explicit. Interior angular stationary points are
    the real nonnegative roots of polynomials of degree at most four.
    The remaining faces are b=0 and the Frobenius norm sphere.
    """
    norm_scale = max(float(np.linalg.norm(hessian)), float(np.linalg.norm(gradient)), 1e-300)
    h = hessian/norm_scale
    q = (gradient-hessian@weights)/norm_scale
    diagonal = np.array([1., 2., 1.])
    candidates = [np.zeros(3)]

    def feasible(w):
        return w[0] >= -1e-8 and w[1] >= -1e-8 and w[2] >= -1e-8 and w[0]*w[2]-w[1]**2 >= -1e-7*max(1., w@w)

    def ball_point(matrix, linear, metric):
        def point(multiplier):
            return -np.linalg.solve(matrix+multiplier*np.diag(metric), linear)
        unbounded = point(0.)
        if np.dot(metric*unbounded, unbounded) <= radius**2:
            return unbounded
        high = 1.
        while np.dot(metric*point(high), point(high)) > radius**2:
            high *= 2.
        multiplier = brentq(lambda x: np.dot(metric*point(x), point(x))-radius**2,
            0., high, xtol=1e-15, rtol=1e-14)
        return point(multiplier)

    full = ball_point(h, q, diagonal)
    if feasible(full):
        candidates.append(full)
    ac = ball_point(h[np.ix_([0, 2], [0, 2])], q[[0, 2]], np.ones(2))
    if np.min(ac) >= 0:
        candidates.append(np.array([ac[0], 0., ac[1]]))

    n = q.copy()
    den = np.array([h[0, 0], 2*h[0, 1], 2*h[0, 2]+h[1, 1], 2*h[1, 2], h[2, 2]])
    one_plus_t2 = np.array([1., 0., 1.])
    interior = poly.polysub(2*poly.polymul(poly.polyder(n), den), poly.polymul(n, poly.polyder(den)))
    sphere = poly.polyadd(
        .5*radius*poly.polysub(poly.polymul(poly.polyder(den), one_plus_t2), poly.polymul([0., 4.], den)),
        poly.polymul(poly.polysub(poly.polymul(poly.polyder(n), one_plus_t2), poly.polymul([0., 2.], n)), one_plus_t2))
    angles = [0., np.pi/2]
    for coefficients in (interior, sphere):
        scale = np.max(abs(coefficients))
        if scale == 0:
            continue
        coefficients = poly.polytrim(coefficients/scale, tol=1e-14)
        for value in poly.polyroots(coefficients):
            if abs(value.imag) < 1e-7*(1+abs(value.real)) and value.real >= 0:
                angles.append(float(np.arctan(value.real)))
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        ray = np.array([c*c, c*s, s*s])
        length = float(np.clip(-(q@ray)/(ray@h@ray), 0., radius))
        candidates.append(length*ray)
    return min(candidates, key=lambda w: float(.5*w@h@w+q@w)).copy()
