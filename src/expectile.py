"""Expectiles and duet expectiles (paper Sec. 2.1 and 3.1).

Balance equations (Eq. 2.2 and Definition 3.1):
    classical: alpha E[(X-t)_+] = (1-alpha) E[(t-X)_+]
    duet:      alpha E^Q[(X-t)_+] = (1-alpha) E^P[(t-X)_+]
Custom implementation (no library offers the risk-measure form); roots by scipy brentq.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.distributions import Law

XTOL = 1e-14


def beta_of(alpha: float) -> float:
    """beta = (2 alpha - 1)/(1 - alpha), in (-1, inf) for alpha in (0, 1)."""
    assert 0.0 < alpha < 1.0
    return (2.0 * alpha - 1.0) / (1.0 - alpha)


def _bracket_root(phi: Callable[[float], float], hi0: float, ess_sup: float) -> float:
    """Root of a strictly decreasing phi with phi(0) >= 0, using brentq on [0, hi]."""
    if phi(0.0) <= 0.0:
        return 0.0
    hi = ess_sup if np.isfinite(ess_sup) else max(hi0, 1.0)
    while phi(hi) > 0.0:
        assert not np.isfinite(ess_sup), "phi must be <= 0 at the essential supremum"
        hi *= 2.0
    if phi(hi) == 0.0:
        return float(hi)
    return float(brentq(phi, 0.0, hi, xtol=XTOL, rtol=4 * np.finfo(float).eps, maxiter=500))


def duet_expectile(P: Law, Q: Law, alpha: float) -> float:
    """Ex_alpha^{P,Q}(X): root of alpha E^Q[(X-x)_+] = (1-alpha) E^P[(x-X)_+] (Eq. 3.1)."""
    assert 0.0 < alpha < 1.0

    def phi(x: float) -> float:
        return alpha * float(Q.upper(x)) - (1.0 - alpha) * float(P.lower(x))

    return _bracket_root(phi, max(P.mean, Q.mean), max(P.ess_sup, Q.ess_sup))


def expectile(law: Law, alpha: float) -> float:
    """Ex_alpha(X) from the balance equation (Eq. 2.2)."""
    return duet_expectile(law, law, alpha)


def variational_objective(law: Law, alpha: float, d) -> np.ndarray:
    """V(d) of Eq. (2.3) (alpha >= 1/2) or Eq. (2.4) (alpha <= 1/2); beta = (2a-1)/(1-a)."""
    d = np.asarray(d, dtype=float)
    b = beta_of(alpha)
    if alpha >= 0.5:
        first = law.mean + b * law.upper(d)
    else:
        first = law.mean + b / (1.0 + b) * law.lower(d)
    return np.maximum(first, d)


def variational_min(law: Law, alpha: float, n_grid: int = 4001) -> tuple[float, float]:
    """(min_d V(d), argmin) over d >= 0: coarse grid on [0, M], then bounded refinement."""
    top = law.horizon()
    grid = np.linspace(0.0, top, n_grid)
    vals = variational_objective(law, alpha, grid)
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(lambda d: float(variational_objective(law, alpha, d)), bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-13})
    if res.fun <= vals[i]:
        return float(res.fun), float(res.x)
    return float(vals[i]), float(grid[i])


def loading_identity_residuals(law: Law, alpha: float) -> dict[str, float]:
    """Residuals of Eq. (2.5) (alpha > 1/2) and Eq. (A.1) (alpha < 1/2) at t = Ex_alpha(X)."""
    t = expectile(law, alpha)
    b = beta_of(alpha)
    out = {"ex": t}
    if alpha > 0.5:
        out["eq_2_5"] = t - (law.mean + b * float(law.upper(t)))
    if alpha < 0.5:
        out["eq_A_1"] = t - (law.mean + b / (1.0 + b) * float(law.lower(t)))
    return out


def duet_variational_objective(P: Law, Q: Law, alpha: float, d) -> np.ndarray:
    """V(d) of Eq. (3.2): (E^P[X] + alpha/(1-alpha) E^Q[(X-d)_+] - E^P[(X-d)_+]) v d."""
    d = np.asarray(d, dtype=float)
    first = P.mean + alpha / (1.0 - alpha) * Q.upper(d) - P.upper(d)
    return np.maximum(first, d)


def duet_variational_min(P: Law, Q: Law, alpha: float, n_grid: int = 4001) -> tuple[float, float]:
    """(min_d V(d), argmin) of Eq. (3.2) over d >= 0: grid on [0, horizon] then bounded refinement."""
    top = max(P.horizon(), Q.horizon())
    grid = np.linspace(0.0, top, n_grid)
    vals = duet_variational_objective(P, Q, alpha, grid)
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(lambda d: float(duet_variational_objective(P, Q, alpha, d)), bounds=(lo, hi),
                          method="bounded", options={"xatol": 1e-13})
    if res.fun <= vals[i]:
        return float(res.fun), float(res.x)
    return float(vals[i]), float(grid[i])
