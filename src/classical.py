"""Classical expectile insurance under the expected-value premium (Sec. 2, Theorem 2.1)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.distributions import Capped, Law
from src.expectile import beta_of, expectile
from src.layers import retained_moments


def H1_H2_U(law: Law, alpha: float, theta: float, d: float, m: float) -> tuple[float, float]:
    """H1(d;U_m) and H2(d;U_m) of Eq. (2.11)-(2.12) for U_m(x) = x ^ m, m >= d."""
    b = beta_of(alpha)
    ER = law.censored_mean(m)
    H1 = -theta * ER + b * (law.upper(d) - law.upper(m))  # E[(X^m - d)_+] = E[(X-d)_+] - E[(X-m)_+]
    H2 = d - (1.0 + theta) * ER
    return float(H1), float(H2)


def H1_H2_general(edges: np.ndarray, q: np.ndarray, law: Law, alpha: float, theta: float, d: float) -> tuple[float, float]:
    """H1(d;R) and H2(d;R) (Eq. 2.11-2.12) for any admissible R given by cell marginal retentions q."""
    b = beta_of(alpha)
    mean_r, upper_d, _ = retained_moments(edges, q, law, d)  # Prop. 2.2 representation
    return -theta * mean_r + b * upper_d, d - (1.0 + theta) * mean_r


def deductible_d_star(law: Law, alpha: float, theta: float) -> float:
    """Eq. (2.14): d* = sup{d in [0, Ex_alpha(X)]: F_X(d) <= theta(1+beta)/(beta(1+theta))}."""
    b = beta_of(alpha)
    ex = expectile(law, alpha)
    level = theta * (1.0 + b) / (b * (1.0 + theta))
    if law.cdf(ex) <= level:
        return ex
    lo, hi = 0.0, ex
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if law.cdf(mid) <= level:
            lo = mid
        else:
            hi = mid
    return lo


def retention_level_m_star(law: Law, alpha: float, d: float) -> float:
    """Eq. (2.15): (1+beta) E[X^m] = d + beta E[X^d] for m in [d, M]."""
    b = beta_of(alpha)
    rhs = d + b * law.censored_mean(d)
    top = law.horizon()

    def g(m: float) -> float:
        return (1.0 + b) * float(law.censored_mean(m)) - rhs

    if g(top) < 0.0:
        return float(law.ess_sup)
    if g(d) >= 0.0:
        return float(d)
    return float(brentq(g, d, top, xtol=1e-14, rtol=1e-14))


def stop_loss_solution(law: Law, alpha: float, theta: float) -> dict:
    """Theorem 2.1.  Returns insurance flag, d*, m*, and the optimal value Ex_alpha(T_f*(X)).

    For beta <= theta no insurance is optimal (R* = U_inf).
    """
    assert alpha > 0.5 and theta >= 0.0
    b = beta_of(alpha)
    if b <= theta * (1.0 + 1e-12):
        return {"insurance": False, "beta": b, "d_star": np.nan, "m_star": np.inf, "value": expectile(law, alpha)}
    d = deductible_d_star(law, alpha, theta)
    m = retention_level_m_star(law, alpha, d)
    if m >= law.horizon():  # layers above the horizon carry no mass: R* = U_inf
        value = expectile(law, alpha)
    else:
        value = expectile(Capped(law, m), alpha) + (1.0 + theta) * float(law.upper(m))  # T = X^m + (1+theta)E[(X-m)_+]
    return {"insurance": True, "beta": b, "d_star": d, "m_star": m, "value": value}


def reduced_value(law: Law, alpha: float, theta: float, d: float, m: float) -> float:
    """max(H1, H2)(d; U_m) + (1+theta) E[X] = Ex-type objective of Lemma 2.1 for fixed (d, m)."""
    h1, h2 = H1_H2_U(law, alpha, theta, d, m)
    return max(h1, h2) + (1.0 + theta) * law.mean


def numeric_two_dim(law: Law, alpha: float, theta: float, n_d: int = 400) -> dict:
    """Numerical minimisation of (d,m) -> H1 v H2 over d in [0, Ex_alpha(X)], m in [d, M].

    The inner problem in m is V-shaped (H1 increasing, H2 decreasing in m when beta > theta);
    d is scanned on a grid and refined with a bounded scalar minimiser.
    """
    ex = expectile(law, alpha)
    top = law.horizon()

    def inner(d: float) -> tuple[float, float]:
        res = minimize_scalar(lambda m: reduced_value(law, alpha, theta, d, m), bounds=(d, top),
                              method="bounded", options={"xatol": 1e-12})
        edge = reduced_value(law, alpha, theta, d, top)  # m = M (no insurance) as a boundary candidate
        return (float(res.fun), float(res.x)) if res.fun <= edge else (edge, top)

    grid = np.linspace(0.0, ex, n_d)
    vals = np.array([inner(d)[0] for d in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_d - 1)]
    res = minimize_scalar(lambda d: inner(d)[0], bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    d_best = float(res.x) if res.fun <= vals[i] else float(grid[i])
    v, m = inner(d_best)
    return {"d": d_best, "m": m, "value": v}
