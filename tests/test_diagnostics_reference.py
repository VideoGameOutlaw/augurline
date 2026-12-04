"""Diagnostics against an independent transcription of the reference definitions.

The reference below follows ArviZ's ``_rhat_rank``, ``_ess_bulk``, ``_ess_tail`` and
``_ess`` (Vehtari et al. 2021; the lag autocovariances are not rescaled by n/(n-1),
as in ArviZ and Stan) line by line, with ranks, the inverse normal CDF
(``statistics.NormalDist``) and quantiles written separately from the library's.
The library must agree to rounding error, including on odd chain lengths, ties and
one chain. Degenerate input (constant or too short) must give nan, as in the
posterior package, rather than raise.
"""

import math
import statistics

import pytest

from augurline import diagnostics as D
from augurline.rng import Rng

_NORMAL = statistics.NormalDist()


def ref_split(chains):
    out = []
    for c in chains:
        half = len(c) // 2
        out.append(c[:half])
    for c in chains:
        half = len(c) // 2
        out.append(c[len(c) - half:])
    return out


def ref_rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def ref_z_scale(chains):
    flat = [v for c in chains for v in c]
    r = ref_rankdata(flat)
    z = [_NORMAL.inv_cdf((v - 0.375) / (len(flat) + 0.25)) for v in r]
    n = len(chains[0])
    return [z[i * n:(i + 1) * n] for i in range(len(chains))]


def ref_rhat_basic(chains):
    n = len(chains[0])
    means = [statistics.fmean(c) for c in chains]
    between = n * statistics.variance(means)
    within = statistics.fmean([statistics.variance(c) for c in chains])
    return math.sqrt((between / within + n - 1) / n)


def ref_rhat(chains):
    flat = [v for c in chains for v in c]
    med = statistics.median(flat)
    bulk = ref_rhat_basic(ref_z_scale(ref_split(chains)))
    tail = ref_rhat_basic(ref_z_scale(ref_split([[abs(v - med) for v in c] for c in chains])))
    return max(bulk, tail)


def ref_ess(chains):
    m, n = len(chains), len(chains[0])
    acov = []
    for c in chains:
        mu = statistics.fmean(c)
        acov.append([sum((c[i] - mu) * (c[i + t] - mu) for i in range(n - t)) / n for t in range(n)])
    chain_mean = [statistics.fmean(c) for c in chains]
    mean_var = statistics.fmean([a[0] for a in acov]) * n / (n - 1)
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += statistics.variance(chain_mean)

    def rho(t):
        return 1.0 - (mean_var - statistics.fmean([a[t] for a in acov])) / var_plus

    rho_hat = [0.0] * n
    rho_even = 1.0
    rho_hat[0] = rho_even
    rho_odd = rho(1)
    rho_hat[1] = rho_odd
    t = 1
    while t < n - 3 and rho_even + rho_odd > 0.0:
        rho_even, rho_odd = rho(t + 1), rho(t + 2)
        if rho_even + rho_odd >= 0:
            rho_hat[t + 1], rho_hat[t + 2] = rho_even, rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho_hat[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:
        if rho_hat[t + 1] + rho_hat[t + 2] > rho_hat[t - 1] + rho_hat[t]:
            rho_hat[t + 1] = (rho_hat[t - 1] + rho_hat[t]) / 2.0
            rho_hat[t + 2] = rho_hat[t + 1]
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * sum(rho_hat[:max_t + 1]) + sum(rho_hat[max_t + 1:max_t + 2])
    tau = max(tau, 1 / math.log10(total))
    return total / tau


def ref_quantile(values, q):
    s = sorted(values)
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def ref_ess_bulk(chains):
    return ref_ess(ref_z_scale(ref_split(chains)))


def ref_ess_tail(chains):
    flat = [v for c in chains for v in c]
    out = []
    for q in (0.05, 0.95):
        cut = ref_quantile(flat, q)
        out.append(ref_ess(ref_split([[1.0 if v <= cut else 0.0 for v in c] for c in chains])))
    return min(out)


def ar_chains(seed, m, n, rho, offset=0.0):
    r = Rng(seed)
    out = []
    for c in range(m):
        x, chain = 0.0, []
        for _ in range(n):
            x = rho * x + r.normal()
            chain.append(x + offset * c)
        out.append(chain)
    return out


def rounded(chains):
    return [[round(v, 1) for v in c] for c in chains]


CASES = {
    "iid 4x100": ar_chains("a", 4, 100, 0.0),
    "ar 0.7, 4x101 (odd)": ar_chains("b", 4, 101, 0.7),
    "ar 0.95, 2x57 (odd)": ar_chains("c", 2, 57, 0.95),
    "shifted 3x40": ar_chains("d", 3, 40, 0.3, offset=0.8),
    "ties 4x33 (odd)": rounded(ar_chains("e", 4, 33, 0.5)),
    "one chain of 81": ar_chains("f", 1, 81, 0.6),
    "antithetic 2x60": ar_chains("g", 2, 60, -0.6),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_rhat_and_ess_match_the_reference_definitions(name):
    ch = CASES[name]
    for got, want in [(D.rhat(ch), ref_rhat(ch)), (D.ess_bulk(ch), ref_ess_bulk(ch)),
                      (D.ess_tail(ch), ref_ess_tail(ch)), (D.ess_mean(ch), ref_ess(ref_split(ch)))]:
        assert abs(got - want) <= 1e-9 * max(1.0, abs(want)), (name, got, want)


def test_degenerate_input_gives_nan_not_an_exception():
    constant = [[2.0] * 20 for _ in range(4)]
    assert math.isnan(D.rhat(constant))
    assert math.isnan(D.ess_bulk(constant)) and math.isnan(D.ess_tail(constant))
    s = D.summarise(constant)
    assert s["mean"] == 2.0 and s["sd"] == 0.0 and math.isnan(s["rhat"])
    # Chains each stuck at a different value: certainly not converged.
    assert D.rhat([[1.0] * 20, [2.0] * 20]) == math.inf
    for short in ([[0.3]], [[0.1, 0.5, 0.2]], [[0.1, 0.2], [0.3, 0.4]]):
        s = D.summarise(short)
        assert math.isnan(s["rhat"]) and math.isnan(s["ess_bulk"]) and math.isnan(s["mcse_mean"])
    assert math.isnan(D.bfmi([1.0] * 10)) and math.isnan(D.bfmi([1.0]))
