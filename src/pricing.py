"""Heterogeneous beliefs in premium pricing (Sec. 4.1): Theorem 4.1 and Proposition 4.1.

Policyholder: classical expectile under P; premium (1+theta) E^Q[f(X)].
Layer weights (Eq. C.1-C.2) for fixed d0:
    w1 = S^P - (1+theta) S^Q + beta S^P 1{t >= d0},   w2 = 1{t < d0} - (1+theta) S^Q,
    G1 = int w1 q dt,  G2 = int w2 q dt,   objective  (1+theta) E^Q[X] + min_{d0} min_q G1 v G2.
"""
from __future__ import annotations

import numpy as np

from src.distributions import Law
from src.duet import argmin_1d
from src.expectile import beta_of
from src.layers import cell_integrals, insert_edge, pricing_weights

TIE_RTOL = 1e-9


def marginal_indices(P: Law, Q: Law, alpha: float, theta: float, t) -> tuple[np.ndarray, np.ndarray]:
    """xi_1(t), xi_2(t) of Eq. (4.6); xi_1 is nan where its denominator is not positive."""
    b = beta_of(alpha)
    sp, sq = np.asarray(P.sf(t), dtype=float), np.asarray(Q.sf(t), dtype=float)
    den1 = (1.0 + theta) * sq - sp
    with np.errstate(divide="ignore", invalid="ignore"):
        xi1 = np.where(den1 > 0, (1.0 - (1.0 + theta) * sq) / np.where(den1 > 0, den1, 1.0), np.nan)
        xi2 = np.where(sq > 0, ((1.0 + b) * sp - (1.0 + theta) * sq) / ((1.0 + theta) * sq), np.nan)
    return xi1, xi2


class PricingCell:
    """Cell weights of Eq. (C.1)-(C.2) at a fixed d0 (an edge is inserted at d0)."""

    def __init__(self, P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, d0: float):
        self.edges, self.j = insert_edge(np.asarray(edges, dtype=float), d0)
        self.sp = cell_integrals(P, self.edges)
        self.sq = cell_integrals(Q, self.edges)
        _, _, self.w1, self.w2 = pricing_weights(self.edges, self.sp, self.sq, alpha, theta, self.j)
        self.n = len(self.w1)
        self.lo = np.arange(self.n) < self.j

    def G(self, q: np.ndarray) -> tuple[float, float]:
        return float(self.w1 @ q), float(self.w2 @ q)

    def retention(self, k1: float, c1: float, k2: float, c2: float) -> np.ndarray:
        """R_{k1,c1,k2,c2} of Theorem 4.1 on cells (ties are retained up to the cut c)."""
        w1, w2 = self.w1, self.w2
        s_lo = w1 if np.isinf(k1) else w2 + k1 * w1  # 1-(1+th)S^Q < k1((1+th)S^Q - S^P)
        s_hi = w2 if np.isinf(k2) else w1 + k2 * w2  # (1+b)S^P-(1+th)S^Q < k2 (1+th) S^Q
        score = np.where(self.lo, s_lo, s_hi)
        scale = np.where(self.lo, np.abs(w2) + (0.0 if np.isinf(k1) else abs(k1)) * np.abs(w1),
                         np.abs(w1) + (0.0 if np.isinf(k2) else abs(k2)) * np.abs(w2))
        tie = np.abs(score) <= TIE_RTOL * np.maximum(scale, 1e-300)
        q = (score < 0.0).astype(float)
        cut = np.where(self.lo, c1, c2)
        left, h = self.edges[:-1], np.diff(self.edges)
        q[tie] = np.clip((cut[tie] - left[tie]) / h[tie], 0.0, 1.0)
        return q


def _family(cell: PricingCell, lam: float) -> np.ndarray:
    """R_{k,0,1/k,0} with k = lam/(1-lam) (ties excluded); lam=1: R_{inf,0,0,0}, lam=0: R_{0,0,inf,0}."""
    if lam >= 1.0:
        return cell.retention(np.inf, 0.0, 0.0, 0.0)
    if lam <= 0.0:
        return cell.retention(0.0, 0.0, np.inf, 0.0)
    k = lam / (1.0 - lam)
    return cell.retention(k, 0.0, 1.0 / k, 0.0)


def _diff(cell: PricingCell, lam: float) -> float:
    g1, g2 = cell.G(_family(cell, lam))
    return g1 - g2


def inner_solution(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, d0: float) -> dict:
    """Inner step of Prop. 4.1 at fixed d0: k*(d0), c1*, c2* and v(d0) = G1(d0; R*).

    k*(d0) = inf{k >= 0: G1(R_{k,0,1/k,0}) <= G2(R_{k,0,1/k,0})}; for d0 <= d1 the minimiser of G1 alone
    (R_{inf,0,0,0}) is optimal, for d0 >= d2 the minimiser of G2 alone (R_{0,0,inf,0}).
    """
    cell = PricingCell(P, Q, alpha, theta, edges, d0)
    if _diff(cell, 1.0) >= 0.0:  # G1 > G2 even at the G1-minimiser
        q = _family(cell, 1.0)
        return _pack(cell, q, np.inf, 1.0)
    if _diff(cell, 0.0) <= 0.0:  # G1 < G2 already at the G2-minimiser
        q = _family(cell, 0.0)
        return _pack(cell, q, 0.0, 0.0)
    lo, hi = 0.0, 1.0  # diff(lo) > 0 >= diff(hi); lam = k/(1+k)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _diff(cell, mid) > 0.0:
            lo = mid
        else:
            hi = mid
    lam = hi
    q = _family(cell, lam)
    k = lam / (1.0 - lam)
    q = _fill_cuts(cell, q, lam)
    return _pack(cell, q, k, lam)


def _fill_cuts(cell: PricingCell, q: np.ndarray, lam: float) -> np.ndarray:
    """Choose c2* (hi-region equality layers, moved from 0 upwards) then c1* so that G1 = G2.

    Equality layers are those with xi_i = k_i, i.e. zero Lagrangian score.
    """
    score = lam * cell.w1 + (1 - lam) * cell.w2
    scale = lam * np.abs(cell.w1) + (1 - lam) * np.abs(cell.w2)
    tie = np.abs(score) <= TIE_RTOL * np.maximum(scale, 1e-300)
    q = q.copy()
    q[tie] = 0.0
    step = cell.w1 - cell.w2
    s = float(cell.w1 @ q - cell.w2 @ q)
    if s == 0.0 or not tie.any():
        return q
    for region in (~cell.lo, cell.lo):  # hi-region cut c2 first, then lo-region cut c1
        idx = np.flatnonzero(tie & region & (step * s < 0.0))
        if idx.size == 0:
            continue
        cum = s + np.cumsum(step[idx])
        if cum[-1] * s > 0.0:
            q[idx] = 1.0
            s = float(cum[-1])
            continue
        kk = int(np.argmax(np.sign(cum) != np.sign(s)))
        q[idx[:kk]] = 1.0
        prev = s if kk == 0 else cum[kk - 1]
        q[idx[kk]] = float(np.clip(-prev / step[idx[kk]], 0.0, 1.0))
        break
    return q


def _pack(cell: PricingCell, q: np.ndarray, k: float, lam: float) -> dict:
    g1, g2 = cell.G(q)
    return {"q": q, "edges": cell.edges, "j": cell.j, "k_star": k, "lam": lam, "G1": g1, "G2": g2,
            "v": max(g1, g2), "d0": float(cell.edges[cell.j])}


def d1_d2(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, top: float) -> tuple[float, float]:
    """d1 = sup{d0: G1(R_{inf,0,0,0}) > G2(R_{inf,0,0,0})},  d2 = inf{d0: G1(R_{0,0,inf,0}) < G2(R_{0,0,inf,0})}."""
    def g1_gt_g2(d0: float) -> bool:
        return _diff(PricingCell(P, Q, alpha, theta, edges, d0), 1.0) > 0.0

    def g1_lt_g2(d0: float) -> bool:
        return _diff(PricingCell(P, Q, alpha, theta, edges, d0), 0.0) < 0.0

    if not g1_gt_g2(0.0):
        d1 = 0.0
    elif g1_gt_g2(top):
        d1 = top
    else:
        lo, hi = 0.0, top
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if g1_gt_g2(mid) else (lo, mid)
        d1 = lo
    if g1_lt_g2(0.0):
        d2 = 0.0
    elif not g1_lt_g2(top):
        d2 = top
    else:
        lo, hi = 0.0, top
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if g1_lt_g2(mid) else (mid, hi)
        d2 = hi
    return d1, d2


def prop_4_1(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, top: float) -> dict:
    """Full Prop. 4.1: d0* = argmin_{d0 in [d1, d2]} v(d0); returns the optimal retention on cells."""
    d1, d2 = d1_d2(P, Q, alpha, theta, edges, top)
    d0, v = argmin_1d(lambda d: inner_solution(P, Q, alpha, theta, edges, d)["v"], d1, d2, n=120)
    sol = inner_solution(P, Q, alpha, theta, edges, d0)
    value = (1.0 + theta) * Q.mean + sol["v"]
    return dict(sol, d1=d1, d2=d2, d0_star=d0, objective=sol["v"], value=value)
