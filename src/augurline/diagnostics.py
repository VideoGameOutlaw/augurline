"""Convergence diagnostics after Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021).

All functions take ``chains``: a list of equal-length lists of draws of one
scalar quantity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .special import ndtri

Chains = Sequence[Sequence[float]]


def _mean(x: Sequence[float]) -> float:
    return math.fsum(x) / len(x)


def _var(x: Sequence[float]) -> float:
    if len(x) < 2:
        return math.nan
    m = _mean(x)
    return math.fsum((v - m) ** 2 for v in x) / (len(x) - 1)


def _degenerate(chains: Chains) -> bool:
    """Too short, non-finite or constant: R-hat and ESS are undefined (nan), as in the posterior package."""
    if len(chains[0]) < 4:
        return True
    flat = [v for c in chains for v in c]
    return not all(math.isfinite(v) for v in flat) or min(flat) == max(flat)


def split_chains(chains: Chains) -> list[list[float]]:
    """Cut every chain in half (dropping the middle draw if odd), doubling the chain count."""
    out = []
    for c in chains:
        half = len(c) // 2
        out.append(list(c[:half]))
        out.append(list(c[len(c) - half:]))
    return out


def rhat_basic(chains: Chains) -> float:
    """Gelman-Rubin potential scale reduction on the chains as given."""
    m, n = len(chains), len(chains[0])
    if m < 2 or n < 2:
        return math.nan
    means = [_mean(c) for c in chains]
    w = _mean([_var(c) for c in chains])
    b = n * _var(means)
    if w == 0.0:
        return 1.0 if b == 0.0 else math.inf
    var_plus = (n - 1) / n * w + b / n
    return math.sqrt(var_plus / w)


def split_rhat(chains: Chains) -> float:
    return rhat_basic(split_chains(chains))


def rank_normalise(chains: Chains) -> list[list[float]]:
    """Pooled fractional ranks (ties averaged) mapped through the inverse normal CDF with Blom's offset."""
    flat = [(v, ci, i) for ci, c in enumerate(chains) for i, v in enumerate(c)]
    order = sorted(range(len(flat)), key=lambda k: flat[k][0])
    ranks = [0.0] * len(flat)
    j = 0
    while j < len(order):
        k = j
        while k + 1 < len(order) and flat[order[k + 1]][0] == flat[order[j]][0]:
            k += 1
        r = 0.5 * (j + k) + 1.0
        for t in range(j, k + 1):
            ranks[order[t]] = r
        j = k + 1
    s = len(flat)
    out = [[0.0] * len(c) for c in chains]
    for (_, ci, i), r in zip(flat, ranks):
        out[ci][i] = ndtri((r - 0.375) / (s + 0.25))
    return out


def _fold(chains: Chains) -> list[list[float]]:
    pooled = sorted(v for c in chains for v in c)
    n = len(pooled)
    med = pooled[n // 2] if n % 2 else 0.5 * (pooled[n // 2 - 1] + pooled[n // 2])
    return [[abs(v - med) for v in c] for c in chains]


def rhat(chains: Chains) -> float:
    """Rank-normalised split R-hat: the larger of the bulk and the folded (tail) versions.

    Chains are split before ranking, so with an odd length the dropped middle draws
    take no part in the ranks (as in ArviZ and posterior)."""
    if _degenerate(chains):
        return math.nan
    bulk = rhat_basic(rank_normalise(split_chains(chains)))
    tail = rhat_basic(rank_normalise(split_chains(_fold(chains))))
    return max(bulk, tail)


def _autocov(x: Sequence[float], lag: int, mean: float) -> float:
    n = len(x)
    return math.fsum((x[i] - mean) * (x[i + lag] - mean) for i in range(n - lag)) / n


def ess(chains: Chains) -> float:
    """Multi-chain effective sample size with Geyer's initial monotone sequence."""
    m, n = len(chains), len(chains[0])
    if n < 4:
        return math.nan
    means = [_mean(c) for c in chains]
    acov0 = [_autocov(c, 0, mu) for c, mu in zip(chains, means)]
    chain_var = [a * n / (n - 1) for a in acov0]
    mean_var = _mean(chain_var)
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += _var(means)
    if var_plus == 0.0 or mean_var == 0.0:
        return math.nan

    def rho(t: int) -> float:
        return 1.0 - (mean_var - _mean([_autocov(c, t, mu) for c, mu in zip(chains, means)])) / var_plus

    rho_hat = [0.0] * (n + 1)
    rho_hat[0] = 1.0
    rho_even, rho_odd = 1.0, rho(1)
    rho_hat[1] = rho_odd
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0.0:
        rho_even, rho_odd = rho(t + 1), rho(t + 2)
        if rho_even + rho_odd >= 0.0:
            rho_hat[t + 1], rho_hat[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0.0:
        rho_hat[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if rho_hat[t + 1] + rho_hat[t + 2] > rho_hat[t - 1] + rho_hat[t]:
            rho_hat[t + 1] = rho_hat[t + 2] = 0.5 * (rho_hat[t - 1] + rho_hat[t])
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * math.fsum(rho_hat[:max_t + 1]) + rho_hat[max_t + 1]
    tau = max(tau, 1.0 / math.log10(total))
    return total / tau


def ess_bulk(chains: Chains) -> float:
    if _degenerate(chains):
        return math.nan
    return ess(rank_normalise(split_chains(chains)))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def ess_tail(chains: Chains) -> float:
    """The smaller ESS of the 5% and 95% quantile indicators."""
    if _degenerate(chains):
        return math.nan
    pooled = sorted(v for c in chains for v in c)
    out = math.inf
    for q in (0.05, 0.95):
        cut = _quantile(pooled, q)
        ind = [[1.0 if v <= cut else 0.0 for v in c] for c in chains]
        e = ess(split_chains(ind))
        if e != e:
            return math.nan
        out = min(out, e)
    return out


def ess_mean(chains: Chains) -> float:
    return ess(split_chains(chains))


def mcse_mean(chains: Chains) -> float:
    pooled = [v for c in chains for v in c]
    return math.sqrt(_var(pooled) / ess_mean(chains))


def mcse_var(chains: Chains) -> float:
    """MCSE of the posterior variance estimate, from the ESS of the squared deviations."""
    pooled = [v for c in chains for v in c]
    mu = _mean(pooled)
    sq = [[(v - mu) ** 2 for v in c] for c in chains]
    flat = [v for c in sq for v in c]
    return math.sqrt(_var(flat) / ess_mean(sq))


def bfmi(energy: Sequence[float]) -> float:
    """Energy Bayesian fraction of missing information for one chain; below 0.3 is a warning."""
    num = math.fsum((energy[i] - energy[i - 1]) ** 2 for i in range(1, len(energy)))
    mu = _mean(energy)
    den = math.fsum((e - mu) ** 2 for e in energy)
    return num / den if den > 0.0 else math.nan


def summarise(chains: Chains) -> dict[str, float]:
    pooled = sorted(v for c in chains for v in c)
    return {
        "mean": _mean(pooled), "sd": math.sqrt(_var(pooled)),
        "q5": _quantile(pooled, 0.05), "q50": _quantile(pooled, 0.5), "q95": _quantile(pooled, 0.95),
        "mcse_mean": mcse_mean(chains), "ess_bulk": ess_bulk(chains), "ess_tail": ess_tail(chains),
        "rhat": rhat(chains),
    }
