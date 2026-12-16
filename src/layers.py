"""Layerwise (marginal-retention) optimisation engine shared by Sections 2-4.

A retention R is described by its marginal retention q(t) = R'(t) in [0, 1] on a grid of
layers (cells).  For a fixed threshold d the problem  min_q max(G1, G2)  is linear in q
(Eq. 2.11-2.12, 3.5-3.6, 4.2-4.3):

    G1 = c1 + a . q,     G2 = c2 + b . q,     0 <= q <= 1.

Two independent solvers are provided:
  * solve_threshold : Lagrangian dual, i.e. the threshold rule of Thm. 3.1 / 4.1
                      (q = 1 where lam*a + (1-lam)*b < 0, ties filled up to a cut c).
  * solve_lp        : brute-force epigraph LP (scipy.optimize.linprog, HiGHS).
Cell integrals of survival functions are exact (from the partial moments of the laws), so
only q (and d, restricted to edges or inserted edges) is discretised.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy.optimize import brentq, linprog

from src.distributions import Law

TIE_RTOL = 1e-9  # relative tolerance defining "equality layers" xi_i = k_i


def make_edges(fine_top: float, n_fine: int, top: float, n_tail: int = 200,
               extra: Sequence[float] = ()) -> np.ndarray:
    """Cell edges: uniform on [0, fine_top], geometric on [fine_top, top], plus extra points."""
    parts = [np.linspace(0.0, fine_top, n_fine + 1)]
    if top > fine_top:
        parts.append(np.geomspace(fine_top, top, n_tail + 1))
    pts = [e for e in extra if 0.0 < e < top]
    edges = np.unique(np.concatenate(parts + [np.asarray(pts, dtype=float)]))
    return edges


def insert_edge(edges: np.ndarray, d: float) -> tuple[np.ndarray, int]:
    """Edges with d inserted (if absent); returns the new edges and the index of d."""
    j = int(np.searchsorted(edges, d))
    if j < len(edges) and abs(edges[j] - d) < 1e-14:
        return edges, j
    return np.insert(edges, j, d), j


def cell_integrals(law: Law, edges: np.ndarray) -> np.ndarray:
    """int over each cell of S(t) dt, exact from E[(X-t)_+]."""
    u = np.asarray(law.upper(edges), dtype=float)
    return u[:-1] - u[1:]


# ----------------------------------------------------------------------------- weights
def duet_weights(edges, sp, sq, alpha, theta, j):
    """Eq. (B.1) for fixed d = edges[j]: cells < j are fully retained (q=1).

    Returns (c1, c2, a, b) with free cells j..n-1:
      H1 = -theta int_0^d S^P + int_d psi S^P q,  psi S^P = -(1+theta) S^P + alpha/(1-alpha) S^Q
      H2 = d - (1+theta) int S^P q.
    """
    ratio = alpha / (1.0 - alpha)
    d = edges[j]
    below = sp[:j].sum()
    c1 = -theta * below
    c2 = d - (1.0 + theta) * below
    a = -(1.0 + theta) * sp[j:] + ratio * sq[j:]
    b = -(1.0 + theta) * sp[j:]
    return c1, c2, a, b


def pricing_weights(edges, sp, sq, alpha, theta, j):
    """Eq. (C.1)-(C.2) with d0 = edges[j]: every cell is free.

    w1 = S^P - (1+theta) S^Q + beta S^P 1{t>=d0},   w2 = 1{t<d0} - (1+theta) S^Q.
    """
    beta = (2.0 * alpha - 1.0) / (1.0 - alpha)
    h = np.diff(edges)
    ind_hi = (np.arange(len(sp)) >= j).astype(float)
    a = sp - (1.0 + theta) * sq + beta * sp * ind_hi
    b = h * (1.0 - ind_hi) - (1.0 + theta) * sq
    return 0.0, 0.0, a, b


# ----------------------------------------------------------------------------- solvers
def _dual(lam: float, c1: float, c2: float, a: np.ndarray, b: np.ndarray) -> float:
    return lam * c1 + (1 - lam) * c2 + np.minimum(0.0, lam * a + (1 - lam) * b).sum()


def _slope(lam: float, c1: float, c2: float, a: np.ndarray, b: np.ndarray) -> float:
    neg = lam * a + (1 - lam) * b < 0.0
    return c1 - c2 + (a[neg] - b[neg]).sum()


def solve_threshold(c1: float, c2: float, a: np.ndarray, b: np.ndarray) -> dict:
    """min_{0<=q<=1} max(c1+a.q, c2+b.q) via the dual  max_{lam in [0,1]} L(lam).

    Returns value, lam (k = lam/(1-lam)), q (ties filled ascending up to a cut c so that
    G1 = G2 whenever the multiplier is interior), and G1, G2 of that q.
    """
    n = len(a)
    if _slope(0.0, c1, c2, a, b) <= 0.0:
        lam = 0.0
    elif _slope(1.0, c1, c2, a, b) >= 0.0:
        lam = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _slope(mid, c1, c2, a, b) > 0.0:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
    value = float(_dual(lam, c1, c2, a, b))
    score = lam * a + (1 - lam) * b
    scale = lam * np.abs(a) + (1 - lam) * np.abs(b)
    tie = np.abs(score) <= TIE_RTOL * np.maximum(scale, 1e-300)
    q = (score < 0.0).astype(float)
    q[tie] = 0.0
    if 0.0 < lam < 1.0 and tie.any():
        q = _fill_ties(q, tie, c1, c2, a, b)
    g1, g2 = c1 + a @ q, c2 + b @ q
    return {"value": value, "lam": lam, "q": q, "G1": float(g1), "G2": float(g2), "n_ties": int(tie.sum())}


def _fill_ties(q, tie, c1, c2, a, b):
    """Set q to 1 on tie cells (ascending) until G1 = G2, the last cell fractional (cut c).

    Only tie cells whose inclusion moves G1-G2 towards zero are used.
    """
    s0 = (c1 + a @ q) - (c2 + b @ q)
    if s0 == 0.0:
        return q
    step = a - b
    idx = np.flatnonzero(tie & (step * s0 < 0.0))
    if idx.size == 0 or (s0 + step[idx].sum()) * s0 > 0.0:
        return q  # equality not reachable inside the tie set
    cum = s0 + np.cumsum(step[idx])
    k = int(np.argmax(np.sign(cum) != np.sign(s0)))
    out = q.copy()
    out[idx[:k]] = 1.0
    prev = s0 if k == 0 else cum[k - 1]
    out[idx[k]] = float(np.clip(-prev / step[idx[k]], 0.0, 1.0))
    return out


def solve_lp(c1: float, c2: float, a: np.ndarray, b: np.ndarray) -> dict:
    """Brute force epigraph LP: min z s.t. c1+a.q <= z, c2+b.q <= z, 0 <= q <= 1."""
    n = len(a)
    cost = np.zeros(n + 1)
    cost[-1] = 1.0
    A = np.vstack([np.append(a, -1.0), np.append(b, -1.0)])
    res = linprog(cost, A_ub=A, b_ub=[-c1, -c2], bounds=[(0, 1)] * n + [(None, None)], method="highs")
    assert res.status == 0, res.message
    q = res.x[:n]
    return {"value": float(res.x[-1]), "q": q, "G1": float(c1 + a @ q), "G2": float(c2 + b @ q)}


# ----------------------------------------------------------------------------- d-scan
class Problem:
    """A layer problem: laws P (policyholder) and Q (insurer / duet upper-deviation measure)."""

    def __init__(self, P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, kind: str):
        assert kind in ("duet", "pricing")
        self.P, self.Q, self.alpha, self.theta, self.kind = P, Q, alpha, theta, kind
        self.edges = np.asarray(edges, dtype=float)
        self.weights = duet_weights if kind == "duet" else pricing_weights

    def _setup(self, d: float):
        edges, j = insert_edge(self.edges, d)
        sp, sq = cell_integrals(self.P, edges), cell_integrals(self.Q, edges)
        c1, c2, a, b = self.weights(edges, sp, sq, self.alpha, self.theta, j)
        return edges, j, sp, sq, c1, c2, a, b

    def inner(self, d: float, solver=solve_threshold) -> dict:
        """min_q max(G1,G2) at threshold d; q is returned on all cells (1 below d for duet)."""
        edges, j, sp, sq, c1, c2, a, b = self._setup(d)
        out = solver(c1, c2, a, b)
        q = out["q"]
        if self.kind == "duet":
            q = np.concatenate([np.ones(j), q])
        out = dict(out, q=q, edges=edges, j=j, d=float(edges[j]))
        return out

    def value(self, d: float, solver=solve_threshold) -> float:
        return self.inner(d, solver)["value"]

    def scan(self, ds: Sequence[float], solver=solve_threshold) -> np.ndarray:
        return np.array([self.value(float(d), solver) for d in ds])


def retained_moments(edges: np.ndarray, q: np.ndarray, law: Law, t: float) -> tuple[float, float, float]:
    """(E[R(X)], E[(R(X)-t)_+], E[(t-R(X))_+]) for R'(x) = q on cells (Prop. 2.2)."""
    h = np.diff(edges)
    r_left = np.concatenate([[0.0], np.cumsum(q * h)])[:-1]
    r_right = r_left + q * h
    up = np.asarray(law.upper(edges), dtype=float)
    cell = up[:-1] - up[1:]
    mean_r = float((q * cell).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        x_star = np.where(q > 0, edges[:-1] + (t - r_left) / np.where(q > 0, q, 1.0), edges[1:])
    x_star = np.clip(x_star, edges[:-1], edges[1:])
    above = np.where(r_left >= t, edges[:-1], np.where(r_right <= t, edges[1:], x_star))
    ups = np.asarray(law.upper(above), dtype=float)
    upper_t = float((q * (ups - up[1:])).sum())
    return mean_r, upper_t, t - mean_r + upper_t


def retained_duet_expectile(edges: np.ndarray, q: np.ndarray, P: Law, Q: Law, alpha: float) -> float:
    """Ex_alpha^{P,Q}(R(X)): root of alpha E^Q[(R-t)_+] = (1-alpha) E^P[(t-R)_+] (Eq. 3.1)."""
    def phi(t: float) -> float:
        return alpha * retained_moments(edges, q, Q, t)[1] - (1 - alpha) * retained_moments(edges, q, P, t)[2]

    hi = float((np.diff(edges) * q).sum())
    if phi(0.0) <= 0.0:
        return 0.0
    if phi(hi) >= 0.0:
        return hi
    return float(brentq(phi, 0.0, hi, xtol=1e-14, rtol=1e-14))


def contract_q(edges: np.ndarray, kind: str, d: float, m: float = np.inf) -> np.ndarray:
    """Cell marginal retention of U_m (kind 'U': q=1 below m), W_{d,m} ('W') or X^d ('d')."""
    mid = 0.5 * (edges[:-1] + edges[1:])
    if kind == "U":
        return (mid < m).astype(float)
    if kind == "W":
        return ((mid < d) | (mid >= m)).astype(float)
    if kind == "d":
        return (mid < d).astype(float)
    raise ValueError(kind)
