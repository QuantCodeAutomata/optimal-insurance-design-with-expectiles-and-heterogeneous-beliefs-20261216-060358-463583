"""Distortion premium principle with heterogeneous beliefs (Sec. 4.2, Propositions 4.2-4.3).

S^Q = g(S^P); the premium of f(X) is (1+theta) int g(S_{f(X)}^P) dx (Eq. 4.7).
H1, H2 of Eq. (C.4) for W_{d,m} and U_m, written with the partial moments of P and Q:
    int_a^b S^P = E^P[X^b] - E^P[X^a],  int_a^b g(S^P) = E^Q[X^b] - E^Q[X^a].
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import quad

from src.distributions import Law
from src.duet import argmin_1d
from src.expectile import beta_of, expectile


def kappa(P: Law, Q: Law, alpha: float, theta: float, t):
    """Marginal index kappa(t) = (1+theta) g(S(t)) - (1+beta) S(t)."""
    b = beta_of(alpha)
    return (1.0 + theta) * np.asarray(Q.sf(t)) - (1.0 + b) * np.asarray(P.sf(t))


def H_W(P: Law, Q: Law, alpha: float, theta: float, d: float, m: float) -> tuple[float, float]:
    """H1, H2 of W_{d,m}(x) = x^d + (x-m)_+ (Eq. C.4)."""
    b = beta_of(alpha)
    int_k_tail = (1.0 + theta) * float(Q.upper(m)) - (1.0 + b) * float(P.upper(m))  # int_m^M kappa
    H1 = float(P.censored_mean(d) - (1.0 + theta) * Q.censored_mean(d)) - int_k_tail
    H2 = d - (1.0 + theta) * float(Q.censored_mean(d)) - (1.0 + theta) * float(Q.upper(m))
    return H1, H2


def H_U(P: Law, Q: Law, alpha: float, theta: float, d: float, m: float) -> tuple[float, float]:
    """H1, H2 of U_m(x) = x^m for m >= d (Eq. C.4)."""
    b = beta_of(alpha)
    int_k = (1.0 + theta) * float(Q.censored_mean(m) - Q.censored_mean(d)) - (1.0 + b) * float(P.censored_mean(m) - P.censored_mean(d))
    H1 = float(P.censored_mean(d) - (1.0 + theta) * Q.censored_mean(d)) - int_k
    H2 = d - (1.0 + theta) * float(Q.censored_mean(m))
    return H1, H2


def non_cheap(P: Law, Q: Law, theta: float) -> bool:
    """Non-cheapness condition (1+theta) E^Q[X] >= E^P[X]."""
    return (1.0 + theta) * Q.mean >= P.mean


def _first_true(pred: Callable[[float], bool], lo: float, hi: float) -> float:
    """inf{x in [lo, hi]: pred(x)} for a predicate that is False then True (hi if never True)."""
    if pred(lo):
        return lo
    if not pred(hi):
        return hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if pred(mid) else (mid, hi)
    return hi


def prop_4_2(P: Law, Q: Law, alpha: float, theta: float) -> dict:
    """Concave g: R* = U_inf or the limited stop-loss W_{d*,m(d*)}."""
    ex = expectile(P, alpha)
    top = P.horizon()
    if float(kappa(P, Q, alpha, theta, ex)) >= 0.0:
        return {"insurance": False, "ex": ex}
    m_hat = _first_true(lambda m: float(kappa(P, Q, alpha, theta, m)) >= 0.0, ex, top)

    def ok_hat(d: float) -> bool:
        h1, h2 = H_W(P, Q, alpha, theta, d, m_hat)
        return h1 <= h2

    d_hat = _first_true(ok_hat, 0.0, ex)

    def m_of_d(d: float) -> float:
        def ok(m: float) -> bool:
            h1, h2 = H_W(P, Q, alpha, theta, d, m)
            return h1 <= h2
        return _first_true(ok, ex, m_hat)

    def objective(d: float) -> float:
        return H_W(P, Q, alpha, theta, d, m_of_d(d))[1]

    d_star, v = argmin_1d(objective, d_hat, ex)
    return {"insurance": True, "ex": ex, "m_hat": m_hat, "d_hat": d_hat, "d_star": d_star,
            "m_star": m_of_d(d_star), "objective": v}


def prop_4_3(P: Law, Q: Law, alpha: float, theta: float) -> dict:
    """Convex g: R* = U_{m(d*)} (standard stop-loss)."""
    b = beta_of(alpha)
    ex = expectile(P, alpha)
    top = P.horizon()
    m_hat = _first_true(lambda m: float(kappa(P, Q, alpha, theta, m)) < 0.0, 0.0, top)

    def ok_hat(d: float) -> bool:
        h1, h2 = H_U(P, Q, alpha, theta, d, max(m_hat, d))
        return h1 <= h2

    d_hat = _first_true(ok_hat, 0.0, ex)

    def m_of_d(d: float) -> float:
        def ok(m: float) -> bool:
            h1, h2 = H_U(P, Q, alpha, theta, d, m)
            return h1 >= h2
        return _first_true(ok, max(m_hat, d), top)

    def right_derivative(d: float) -> float:
        """d/dd H2(d;U_{m(d)}) = 1 - (1+theta)/(1+beta) (1+beta S(d)) g(S(m))/S(m)."""
        m = m_of_d(d)
        return 1.0 - (1.0 + theta) / (1.0 + b) * (1.0 + b * float(P.sf(d))) * float(Q.sf(m)) / float(P.sf(m))

    if ex - d_hat < 1e-14 or right_derivative(d_hat) >= 0.0:
        d_star = d_hat
    elif right_derivative(ex * (1 - 1e-12)) < 0.0:
        d_star = ex
    else:
        d_star = _first_true(lambda d: right_derivative(d) >= 0.0, d_hat, ex)
    m_star = m_of_d(d_star)
    return {"insurance": True, "ex": ex, "m_hat": m_hat, "d_hat": d_hat, "d_star": d_star, "m_star": m_star,
            "objective": H_U(P, Q, alpha, theta, d_star, m_star)[1]}


def brute_force_dm(P: Law, Q: Law, alpha: float, theta: float, n: int = 400) -> dict:
    """Grid search of min max(H1,H2) over all W_{d,m} (d <= m) and U_m (m >= d), d in [0, Ex]."""
    ex = expectile(P, alpha)
    top = P.horizon()
    ds = np.linspace(0.0, ex, n)
    ms = np.unique(np.concatenate([np.linspace(0.0, 2.0 * ex + 1.0, n), np.geomspace(2.0 * ex + 1.0, top, n // 2)]))
    best = {"value": np.inf}
    for family, fn in (("W", H_W), ("U", H_U)):
        for d in ds:
            for m in ms[ms >= d]:
                h1, h2 = fn(P, Q, alpha, theta, float(d), float(m))
                v = max(h1, h2)
                if v < best["value"]:
                    best = {"value": v, "family": family, "d": float(d), "m": float(m)}
    return best


def es_distortion(eta: float) -> Callable[[np.ndarray], np.ndarray]:
    """Concave distortion g_{ES,eta}(u) = min{u/(1-eta), 1}."""
    return lambda u: np.minimum(np.asarray(u, dtype=float) / (1.0 - eta), 1.0)


def power_distortion(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    """Convex distortion g_gamma(u) = u^gamma."""
    return lambda u: np.asarray(u, dtype=float) ** gamma


def retained_loss(x, d: float, m: float = np.inf, family: str = "W") -> np.ndarray:
    """R(x) = x^d + (x-m)_+ (family 'W'), x^m (family 'U')."""
    x = np.asarray(x, dtype=float)
    if family == "U":
        return np.minimum(x, m)
    return np.minimum(x, d) + np.maximum(x - m, 0.0)
