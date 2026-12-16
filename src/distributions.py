"""Nonnegative loss laws with closed-form (or quadrature) partial moments.

Every law exposes the survival function S(t), the upper partial moment
E[(X-d)_+] = int_d^M S(t) dt, the mean and the essential supremum M. All
other partial moments used in the paper follow from these:

    E[X ^ d]     = E[X] - E[(X-d)_+]
    E[(d-X)_+]   = d - E[X ^ d]
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import integrate, special, stats


class Law:
    """Base class of a nonnegative loss distribution."""

    ess_sup: float = np.inf
    mean: float

    def sf(self, t):
        """Survival function S(t) = P(X > t)."""
        raise NotImplementedError

    def upper(self, d):
        """Upper partial moment E[(X-d)_+] (vectorised in d >= 0)."""
        raise NotImplementedError

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def cdf(self, t):
        return 1.0 - self.sf(t)

    def censored_mean(self, d):
        """E[X ^ d]."""
        return self.mean - self.upper(d)

    def lower(self, d):
        """Lower partial moment E[(d-X)_+]."""
        return np.asarray(d, dtype=float) - self.censored_mean(d)

    def horizon(self, tol: float = 1e-13) -> float:
        """Finite truncation point T with E[(X-T)_+] <= tol * E[X] (T = M if M is finite)."""
        if np.isfinite(self.ess_sup):
            return float(self.ess_sup)
        hi = max(1.0, self.mean)
        while self.upper(hi) > tol * max(self.mean, 1e-300):
            hi *= 1.5
        return float(hi)


class Exponential(Law):
    """S(t) = exp(-rate t)."""

    def __init__(self, rate: float):
        assert rate > 0
        self.rate, self.mean = rate, 1.0 / rate

    def sf(self, t):
        return np.exp(-self.rate * np.asarray(t, dtype=float))

    def upper(self, d):
        return np.exp(-self.rate * np.asarray(d, dtype=float)) / self.rate

    def sample(self, n, rng):
        return rng.exponential(self.mean, n)


class Pareto(Law):
    """Pareto type I: S(t) = (scale/t)^shape for t >= scale, shape > 1."""

    def __init__(self, shape: float, scale: float = 1.0):
        assert shape > 1 and scale > 0
        self.shape, self.scale = shape, scale
        self.mean = shape * scale / (shape - 1.0)

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        return np.where(t < self.scale, 1.0, (self.scale / np.maximum(t, self.scale)) ** self.shape)

    def upper(self, d):
        d = np.asarray(d, dtype=float)
        tail = self.scale ** self.shape * np.maximum(d, self.scale) ** (1.0 - self.shape) / (self.shape - 1.0)
        return np.where(d < self.scale, self.mean - d, tail)

    def sample(self, n, rng):
        return self.scale * (1.0 - rng.random(n)) ** (-1.0 / self.shape)


class Uniform(Law):
    """Uniform on [0, M]."""

    def __init__(self, upper_bound: float):
        assert upper_bound > 0
        self.ess_sup, self.mean = float(upper_bound), upper_bound / 2.0

    def sf(self, t):
        return np.clip(1.0 - np.asarray(t, dtype=float) / self.ess_sup, 0.0, 1.0)

    def upper(self, d):
        d = np.clip(np.asarray(d, dtype=float), 0.0, self.ess_sup)
        return (self.ess_sup - d) ** 2 / (2.0 * self.ess_sup)

    def sample(self, n, rng):
        return rng.uniform(0.0, self.ess_sup, n)


class TruncatedExponential(Law):
    """Exponential(rate) conditioned on X < M, so that M is the essential supremum."""

    def __init__(self, rate: float, upper_bound: float):
        assert rate > 0 and upper_bound > 0
        self.rate, self.ess_sup = rate, float(upper_bound)
        self._z = 1.0 - np.exp(-rate * upper_bound)
        self.mean = float(self.upper(0.0))

    def sf(self, t):
        t = np.clip(np.asarray(t, dtype=float), 0.0, self.ess_sup)
        return (np.exp(-self.rate * t) - np.exp(-self.rate * self.ess_sup)) / self._z

    def upper(self, d):
        d = np.clip(np.asarray(d, dtype=float), 0.0, self.ess_sup)
        eM = np.exp(-self.rate * self.ess_sup)
        return ((np.exp(-self.rate * d) - eM) / self.rate - (self.ess_sup - d) * eM) / self._z

    def sample(self, n, rng):
        u = rng.random(n)
        return -np.log(1.0 - u * self._z) / self.rate


class Gamma(Law):
    """Gamma(shape k, scale s)."""

    def __init__(self, shape: float, scale: float = 1.0):
        assert shape > 0 and scale > 0
        self.shape, self.scale = shape, scale
        self.mean = shape * scale

    def sf(self, t):
        return special.gammaincc(self.shape, np.asarray(t, dtype=float) / self.scale)

    def upper(self, d):
        z = np.asarray(d, dtype=float) / self.scale
        return self.mean * special.gammaincc(self.shape + 1.0, z) - np.asarray(d, dtype=float) * special.gammaincc(self.shape, z)

    def sample(self, n, rng):
        return rng.gamma(self.shape, self.scale, n)


class Lognormal(Law):
    """exp(mu + sigma Z)."""

    def __init__(self, mu: float, sigma: float):
        assert sigma > 0
        self.mu, self.sigma = mu, sigma
        self.mean = float(np.exp(mu + sigma ** 2 / 2.0))

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        return stats.norm.sf((np.log(np.maximum(t, 1e-300)) - self.mu) / self.sigma)

    def upper(self, d):
        d = np.maximum(np.asarray(d, dtype=float), 1e-300)
        ld = np.log(d)
        return self.mean * stats.norm.cdf((self.mu + self.sigma ** 2 - ld) / self.sigma) - d * stats.norm.cdf((self.mu - ld) / self.sigma)

    def sample(self, n, rng):
        return rng.lognormal(self.mu, self.sigma, n)


class Discrete(Law):
    """Finite discrete law on nonnegative atoms (two-point law, constant, ...)."""

    def __init__(self, values: Sequence[float], probs: Sequence[float]):
        v, p = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
        assert v.min() >= 0 and abs(p.sum() - 1.0) < 1e-12 and p.min() >= 0
        order = np.argsort(v)
        self.values, self.probs = v[order], p[order]
        self.ess_sup = float(self.values[self.probs > 0].max())
        self.mean = float((self.values * self.probs).sum())

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        return ((self.values[None, :] > t[..., None]) * self.probs[None, :]).sum(-1)

    def upper(self, d):
        d = np.asarray(d, dtype=float)
        return (np.maximum(self.values[None, :] - d[..., None], 0.0) * self.probs[None, :]).sum(-1)

    def sample(self, n, rng):
        return rng.choice(self.values, size=n, p=self.probs)


def Constant(c: float) -> Discrete:
    """Degenerate law X = c."""
    return Discrete([c], [1.0])


class Mixture(Law):
    """Finite mixture of laws with weights summing to one."""

    def __init__(self, laws: Sequence[Law], weights: Sequence[float]):
        w = np.asarray(weights, dtype=float)
        assert abs(w.sum() - 1.0) < 1e-12 and w.min() >= 0
        self.laws, self.weights = list(laws), w
        self.ess_sup = max(l.ess_sup for l in self.laws)
        self.mean = float(sum(wi * l.mean for wi, l in zip(w, self.laws)))

    def sf(self, t):
        return sum(wi * l.sf(t) for wi, l in zip(self.weights, self.laws))

    def upper(self, d):
        return sum(wi * l.upper(d) for wi, l in zip(self.weights, self.laws))

    def sample(self, n, rng):
        idx = rng.choice(len(self.laws), size=n, p=self.weights)
        out = np.empty(n)
        for k, law in enumerate(self.laws):
            mask = idx == k
            out[mask] = law.sample(int(mask.sum()), rng)
        return out


class Capped(Law):
    """X ^ M: the loss censored at cap M (both sf and partial moments)."""

    def __init__(self, base: Law, cap: float):
        self.base, self.ess_sup = base, float(min(cap, base.ess_sup))
        self.mean = float(base.mean - base.upper(cap))

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        return np.where(t < self.ess_sup, self.base.sf(t), 0.0)

    def upper(self, d):
        d = np.asarray(d, dtype=float)
        return np.where(d < self.ess_sup, self.base.upper(d) - self.base.upper(self.ess_sup), 0.0)

    def sample(self, n, rng):
        return np.minimum(self.base.sample(n, rng), self.ess_sup)


class ExpExpectedShortfallDistortion(Law):
    """S_Q(t) = g_{ES,eta}(exp(-rate t)) = min{exp(-rate t)/(1-eta), 1} (Sec. 5.2, closed form).

    S_Q = 1 on [0, t0] with t0 = -ln(1-eta)/rate and exp(-rate t)/(1-eta) afterwards.
    """

    def __init__(self, rate: float, eta: float):
        assert 0.0 <= eta < 1.0 and rate > 0
        self.rate, self.eta = rate, eta
        self.t0 = -np.log1p(-eta) / rate
        self.mean = self.t0 + 1.0 / rate

    def sf(self, t):
        return np.minimum(np.exp(-self.rate * np.asarray(t, dtype=float)) / (1.0 - self.eta), 1.0)

    def upper(self, d):
        d = np.asarray(d, dtype=float)
        tail = np.exp(-self.rate * d) / (self.rate * (1.0 - self.eta))
        return np.where(d < self.t0, self.t0 - d + 1.0 / self.rate, tail)

    def sample(self, n, rng):
        raise NotImplementedError("sampling is not needed")


class Distorted(Law):
    """Law with survival function S_Q(t) = g(S_P(t)) for an increasing distortion g (paper Sec. 4).

    upper(d) = int_d^M g(S_P(t)) dt is evaluated by quadrature; `breakpoints` lists the
    times at which g(S_P(t)) has a kink.
    """

    def __init__(self, base: Law, g: Callable[[np.ndarray], np.ndarray], breakpoints: Sequence[float] = ()):
        self.base, self.g, self.breakpoints = base, g, tuple(sorted(breakpoints))
        self.ess_sup = base.ess_sup
        self.mean = float(self._upper_scalar(0.0))

    def sf(self, t):
        return self.g(self.base.sf(t))

    def _upper_scalar(self, d: float) -> float:
        d = float(d)
        pts = [b for b in self.breakpoints if b > d]
        edges = [d] + pts + [self.ess_sup]
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            total += integrate.quad(lambda t: float(self.g(self.base.sf(t))), a, b, epsabs=1e-13, epsrel=1e-12, limit=200)[0]
        return total

    def upper(self, d):
        arr = np.asarray(d, dtype=float)
        return np.vectorize(self._upper_scalar, otypes=[float])(arr) if arr.ndim else np.float64(self._upper_scalar(float(arr)))

    def sample(self, n, rng):
        raise NotImplementedError("sampling from a distorted law is not needed")


class Empirical(Law):
    """Empirical law of a Monte Carlo sample (equal weights)."""

    def __init__(self, samples: np.ndarray):
        x = np.sort(np.asarray(samples, dtype=float))
        assert x.size > 0 and x[0] >= 0
        self._x = x
        n = x.size
        self._suffix = np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])  # sum of x[j:]
        self._n = n
        self.ess_sup = float(x[-1])
        self.mean = float(x.mean())

    def sf(self, t):
        t = np.asarray(t, dtype=float)
        return (self._n - np.searchsorted(self._x, t, side="right")) / self._n

    def upper(self, d):
        d = np.asarray(d, dtype=float)
        j = np.searchsorted(self._x, d, side="right")
        return (self._suffix[j] - (self._n - j) * d) / self._n

    def sample(self, n, rng):
        return rng.choice(self._x, size=n)
