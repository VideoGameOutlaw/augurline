"""Sequential Monte Carlo for state-space models, and the exact Kalman filter it is tested against.

A state-space model is given as three functions that return distributions
over a whole population of particles at once:

* ``initial()`` -> a distribution for x_0 (scalar batch, expanded to N),
* ``transition(xs, t)`` -> a distribution for x_t given x_{t-1} (batch N),
* ``observation(xs, t)`` -> a distribution for y_t given x_t (batch N).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..distributions import Distribution
from ..rng import Rng
from ..special import logsumexp
from ..tensor import Tensor


@dataclass
class FilterResult:
    log_evidence: float
    means: list[float]
    variances: list[float]
    ess: list[float]
    resamples: int


def systematic_resample(weights: Sequence[float], rng: Rng) -> list[int]:
    """One uniform offset, N evenly spaced pointers into the cumulative weights."""
    n = len(weights)
    u = rng.uniform() / n
    out, acc, j = [], weights[0], 0
    for i in range(n):
        target = u + i / n
        while target > acc and j < n - 1:
            j += 1
            acc += weights[j]
        out.append(j)
    return out


def particle_filter(initial: Callable[[], Distribution], transition: Callable[[Tensor, int], Distribution],
                    observation: Callable[[Tensor, int], Distribution], ys: Sequence[float],
                    num_particles: int = 500, seed: int = 0, resample_threshold: float = 0.5) -> FilterResult:
    """Bootstrap particle filter with adaptive systematic resampling.

    Returns an unbiased estimate of the marginal likelihood (on the log scale)
    and the filtered means and variances of x_t given y_1..y_t.
    """
    rng = Rng(f"smc:{seed}")
    n = num_particles
    xs = initial().expand((n,)).sample(rng)
    logw = [0.0] * n
    log_z = 0.0
    means, variances, ess_hist = [], [], []
    resamples = 0
    for t, y in enumerate(ys):
        if t > 0:
            xs = transition(xs, t).sample(rng)
        inc = observation(xs, t).log_prob(y).data
        old = logw
        # A nan weight (an observation density that failed) counts as zero weight.
        logw = [v if v == v else -math.inf for v in (a + b for a, b in zip(logw, inc))]
        m = max(logw)
        if not m > -math.inf:
            raise RuntimeError(f"particle filter: every particle has zero (or nan) weight at t = {t}; "
                               "use more particles or check the observation model")
        w = [math.exp(v - m) for v in logw]
        s = math.fsum(w)
        # log p(y_t | y_<t) = log sum w_t - log sum w_{t-1}, each shifted by its own maximum
        # (shifting the old weights by the new maximum overflows when every particle fits badly).
        log_z += m + math.log(s) - logsumexp(old)
        w = [v / s for v in w]
        mean = math.fsum(wi * xi for wi, xi in zip(w, xs.data))
        means.append(mean)
        variances.append(math.fsum(wi * (xi - mean) ** 2 for wi, xi in zip(w, xs.data)))
        ess = 1.0 / math.fsum(v * v for v in w)
        ess_hist.append(ess)
        if ess < resample_threshold * n:
            idx = systematic_resample(w, rng)
            xs = Tensor([xs.data[i] for i in idx], (n,))
            logw = [0.0] * n
            resamples += 1
    return FilterResult(log_z, means, variances, ess_hist, resamples)


def kalman_local_level(ys: Sequence[float], m0: float, v0: float, q: float, r: float) -> FilterResult:
    """Exact filter for x_0 ~ N(m0, v0), x_t = x_{t-1} + N(0, q), y_t = x_t + N(0, r)."""
    m, v = m0, v0
    log_z = 0.0
    means, variances = [], []
    for t, y in enumerate(ys):
        if t > 0:
            v = v + q
        s = v + r
        log_z += -0.5 * (math.log(2.0 * math.pi * s) + (y - m) ** 2 / s)
        k = v / s
        m = m + k * (y - m)
        v = (1.0 - k) * v
        means.append(m)
        variances.append(v)
    return FilterResult(log_z, means, variances, [], 0)
