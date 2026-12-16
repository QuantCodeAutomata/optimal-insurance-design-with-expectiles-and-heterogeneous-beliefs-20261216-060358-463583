"""Monte Carlo draws of the synthetic loss laws used by the experiments (no market data is used)."""
from __future__ import annotations

import numpy as np

from src.distributions import (Capped, Discrete, Exponential, Gamma, Law, Lognormal, Mixture, Pareto,
                               TruncatedExponential, Uniform)


def make_rng(seed: int) -> np.random.Generator:
    """Seeded generator for reproducible draws."""
    return np.random.default_rng(seed)


def sample_law(law: Law, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n i.i.d. samples of the loss X ~ law (numpy samplers / inverse transform)."""
    if n < 0:
        raise ValueError("n must be nonnegative")
    if isinstance(law, Exponential):
        return rng.exponential(law.mean, n)
    if isinstance(law, Pareto):
        return law.scale * (1.0 - rng.random(n)) ** (-1.0 / law.shape)
    if isinstance(law, Uniform):
        return rng.uniform(0.0, law.ess_sup, n)
    if isinstance(law, TruncatedExponential):
        return -np.log(1.0 - rng.random(n) * law._z) / law.rate
    if isinstance(law, Gamma):
        return rng.gamma(law.shape, law.scale, n)
    if isinstance(law, Lognormal):
        return rng.lognormal(law.mu, law.sigma, n)
    if isinstance(law, Discrete):
        return rng.choice(law.values, size=n, p=law.probs)
    if isinstance(law, Mixture):
        idx = rng.choice(len(law.laws), size=n, p=law.weights)
        out = np.empty(n)
        for k, component in enumerate(law.laws):
            mask = idx == k
            out[mask] = sample_law(component, int(mask.sum()), rng)
        return out
    if isinstance(law, Capped):
        return np.minimum(sample_law(law.base, n, rng), law.ess_sup)
    raise NotImplementedError(f"no sampler for {type(law).__name__}")
