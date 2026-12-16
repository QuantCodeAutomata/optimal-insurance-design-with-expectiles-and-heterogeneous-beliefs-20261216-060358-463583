"""Duet-expectile optimal insurance (Sec. 3): Propositions 3.4, 3.5 and 3.6.

P: policyholder's measure for the lower deviation and the premium, Q: measure for the
upper deviation.  psi(t) = -(1+theta) + alpha/(1-alpha) r(t), r = S^Q / S^P  (Eq. 3.11).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.distributions import Capped, Law
from src.expectile import duet_expectile
from src.layers import _fill_ties, cell_integrals, duet_weights, insert_edge


def ratio_psi(P: Law, Q: Law, alpha: float, theta: float, t):
    """psi(t) on {S^P(t) > 0} (Eq. 3.11)."""
    return -(1.0 + theta) + alpha / (1.0 - alpha) * np.asarray(Q.sf(t)) / np.asarray(P.sf(t))


def outer_upper_bound(P: Law, Q: Law, alpha: float) -> float:
    """Ex_alpha^{P,Q}(X ^ M_P): the largest d to be examined (Prop. 3.4)."""
    if np.isfinite(P.ess_sup):
        return duet_expectile(Capped(P, P.ess_sup), Capped(Q, P.ess_sup), alpha)
    return duet_expectile(P, Q, alpha)


def delta_U(P: Law, Q: Law, alpha: float, d: float, m: float) -> float:
    """Delta(d;U_m) = alpha/(1-alpha) (E^Q[X^m] - E^Q[X^d]) - E^P[(d-X)_+]  (Prop. 3.6)."""
    return alpha / (1.0 - alpha) * float(Q.censored_mean(m) - Q.censored_mean(d)) - float(P.lower(d))


def delta_W(P: Law, Q: Law, alpha: float, d: float, m: float) -> float:
    """Delta(d;W_{d,m}) = alpha/(1-alpha) E^Q[(X-m)_+] - E^P[(d-X)_+]  (Prop. 3.5)."""
    return alpha / (1.0 - alpha) * float(Q.upper(m)) - float(P.lower(d))


def argmin_1d(f, lo: float, hi: float, n: int = 200) -> tuple[float, float]:
    """Grid scan on [lo, hi] followed by bounded refinement."""
    if hi - lo < 1e-14:
        return lo, float(f(lo))
    grid = np.linspace(lo, hi, n)
    vals = np.array([f(x) for x in grid])
    i = int(np.argmin(vals))
    res = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, n - 1)]), method="bounded",
                          options={"xatol": 1e-12})
    return (float(res.x), float(res.fun)) if res.fun <= vals[i] else (float(grid[i]), float(vals[i]))


def prop_3_6(P: Law, Q: Law, alpha: float, theta: float) -> dict:
    """Increasing r: R* = U_{m(d*)} (standard stop-loss), Eq. (3.14)."""
    ex = outer_upper_bound(P, Q, alpha)
    top = max(P.horizon(), Q.horizon())
    if ratio_psi(P, Q, alpha, theta, top * 0.999999) < 0.0:
        return {"insurance": False, "m_hat": np.inf}
    if ratio_psi(P, Q, alpha, theta, 0.0) >= 0.0:
        m_hat = 0.0
    else:  # m_hat = inf{t: psi(t) >= 0}
        m_hat = float(brentq(lambda t: float(ratio_psi(P, Q, alpha, theta, t)), 0.0, top, xtol=1e-14))

    def d_cond(d: float) -> float:
        return delta_U(P, Q, alpha, d, max(m_hat, d))

    d_hat = 0.0 if d_cond(0.0) <= 0.0 else float(brentq(d_cond, 0.0, ex, xtol=1e-14))

    def m_of_d(d: float) -> float:
        lo = max(m_hat, d)
        if delta_U(P, Q, alpha, d, lo) >= 0.0:  # m(d) = inf{m >= m_hat v d: Delta >= 0}
            return lo
        if delta_U(P, Q, alpha, d, top) < 0.0:
            return top
        return float(brentq(lambda m: delta_U(P, Q, alpha, d, m), lo, top, xtol=1e-14, rtol=1e-14))

    def objective(d: float) -> float:
        return d - (1.0 + theta) * float(P.censored_mean(m_of_d(d)))

    d_star, v = argmin_1d(objective, d_hat, ex)
    m = m_of_d(d_star)
    return {"insurance": True, "m_hat": m_hat, "d_hat": d_hat, "d_star": d_star, "m_star": m,
            "deductible": m, "objective": v, "value": v + (1.0 + theta) * P.mean, "upper": ex}


def prop_3_5(P: Law, Q: Law, alpha: float, theta: float) -> dict:
    """Decreasing r: R* = U_inf or the limited stop-loss W_{d*,m(d*)}, Eq. (3.13)."""
    ex = outer_upper_bound(P, Q, alpha)
    top = max(P.horizon(), Q.horizon())
    if ratio_psi(P, Q, alpha, theta, 0.0) < 0.0:
        m_hat = 0.0
    elif ratio_psi(P, Q, alpha, theta, top * 0.999999) >= 0.0:
        m_hat = top  # psi never negative: W_{d,m_hat} = X ^ d up to the horizon
    else:
        m_hat = float(brentq(lambda t: float(ratio_psi(P, Q, alpha, theta, t)), 0.0, top, xtol=1e-14))
    if m_hat <= ex:
        return {"insurance": False, "m_hat": m_hat, "upper": ex}

    def d_cond(d: float) -> float:
        return delta_W(P, Q, alpha, d, m_hat)

    d_hat = 0.0 if d_cond(0.0) <= 0.0 else float(brentq(d_cond, 0.0, ex, xtol=1e-14))

    def m_of_d(d: float) -> float:
        if delta_W(P, Q, alpha, d, d) <= 0.0:
            return d
        if delta_W(P, Q, alpha, d, m_hat) > 0.0:
            return m_hat
        return float(brentq(lambda m: delta_W(P, Q, alpha, d, m), d, m_hat, xtol=1e-14, rtol=1e-14))

    def objective(d: float) -> float:
        return d - (1.0 + theta) * (float(P.censored_mean(d)) + float(P.upper(m_of_d(d))))

    d_star, v = argmin_1d(objective, d_hat, ex)
    return {"insurance": True, "m_hat": m_hat, "d_hat": d_hat, "d_star": d_star, "m_star": m_of_d(d_star),
            "objective": v, "value": v + (1.0 + theta) * P.mean, "upper": ex}


def prop_3_4_inner(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, d: float) -> dict:
    """Prop. 3.4 inner step at threshold d on a layer grid: threshold retention R_{k,c} with
    k*(d) = sup{k >= 0: Delta(d;R_{k,0}) <= 0}; V(d) = H2(d;R_{k*,c*}).

    Cells with psi < k are retained (q=1), cells with psi > k ceded, equality cells are
    retained up to the cut c chosen such that H1 = H2.
    """
    edges, j = insert_edge(edges, d)
    sp, sq = cell_integrals(P, edges), cell_integrals(Q, edges)
    c1, c2, a, b = duet_weights(edges, sp, sq, alpha, theta, j)
    sp_free = sp[j:]
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(sp_free > 0, a / np.where(sp_free > 0, sp_free, 1.0), np.inf)  # cell-average psi

    def retention(k: float) -> np.ndarray:
        return (psi < k - 1e-12 * max(1.0, abs(k))).astype(float)

    def delta(q: np.ndarray) -> float:
        return (c1 + a @ q) - (c2 + b @ q)

    q0 = retention(0.0)
    if delta(q0) >= 0.0:
        k_star, q = 0.0, q0
    else:
        lo, hi = 0.0, float(np.max(psi[np.isfinite(psi)])) + 1.0
        if delta(retention(hi)) <= 0.0:
            k_star, q = hi, retention(hi)
        else:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if delta(retention(mid)) <= 0.0:
                    lo = mid
                else:
                    hi = mid
            k_star = lo
            q = retention(k_star)
            tie = np.abs(psi - k_star) <= 1e-7 * max(1.0, abs(k_star))
            q[tie] = 0.0
            q = _fill_ties(q, tie, c1, c2, a, b)
    return {"k_star": k_star, "V": float(max(c1 + a @ q, c2 + b @ q)), "H1": float(c1 + a @ q), "H2": float(c2 + b @ q),
            "q": np.concatenate([np.ones(j), q]), "edges": edges}


def prop_3_4(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray) -> dict:
    """Full two-step solution of Prop. 3.4: minimise V(d) over d in [0, Ex^{P,Q}(X ^ M_P)]."""
    ex = outer_upper_bound(P, Q, alpha)
    d_star, v = argmin_1d(lambda d: prop_3_4_inner(P, Q, alpha, theta, edges, d)["V"], 0.0, ex, n=60)
    inner = prop_3_4_inner(P, Q, alpha, theta, edges, d_star)
    return dict(inner, d_star=d_star, objective=v, value=v + (1.0 + theta) * P.mean, upper=ex)
