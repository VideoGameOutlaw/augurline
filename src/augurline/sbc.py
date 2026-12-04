"""Simulation-based calibration (Talts, Betancourt, Simpson, Vehtari and Gelman 2018).

Draw theta from the prior and data from the likelihood, fit the posterior to
that data, and record the rank of the true theta among L posterior draws. If
the sampler is correct the rank is uniform on {0, ..., L}; a chi-square test
on a binned histogram checks that.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .handlers import seed, trace
from .rng import Rng
from .special import chi2_sf
from .tensor import Tensor

#: fit(model, data, rng) -> {site: list of L draws of element 0}
Fitter = Callable[[Callable[..., Any], Mapping[str, Tensor], Rng], Mapping[str, Sequence[float]]]


@dataclass
class SBCResult:
    ranks: dict[str, list[int]]
    num_draws: int
    bins: int

    def histogram(self, name: str) -> list[int]:
        width = (self.num_draws + 1) / self.bins
        counts = [0] * self.bins
        for r in self.ranks[name]:
            counts[min(self.bins - 1, int(r / width))] += 1
        return counts

    def chi_square(self, name: str) -> tuple[float, float]:
        """Statistic and p-value of the uniformity test on the binned ranks."""
        counts = self.histogram(name)
        n = sum(counts)
        expected = n / self.bins
        stat = sum((c - expected) ** 2 / expected for c in counts)
        return stat, chi2_sf(stat, self.bins - 1)


def run_sbc(model: Callable[..., Any], observed: Sequence[str], params: Sequence[str], fit: Fitter,
            num_replicates: int = 100, num_draws: int = 19, bins: int = 5, seed_value: int = 0,
            args: tuple[Any, ...] = ()) -> SBCResult:
    """``observed`` names the data sites; ``params`` the scalar latent sites to rank (element 0)."""
    if (num_draws + 1) % bins:
        raise ValueError("bins must divide num_draws + 1 so that every bin has the same expected count")
    ranks: dict[str, list[int]] = {p: [] for p in params}
    for rep in range(num_replicates):
        rng = Rng(f"sbc:{seed_value}:{rep}")
        tr = trace(seed(model, rng=rng)).get_trace(*args)
        data = {name: tr[name]["value"] for name in observed}
        draws = fit(model, data, rng)
        for p in params:
            truth = tr[p]["value"].data[0]
            ds = list(draws[p])
            if len(ds) != num_draws:
                raise ValueError(f"fit returned {len(ds)} draws, expected {num_draws}")
            ranks[p].append(sum(1 for d in ds if d < truth))
    return SBCResult(ranks, num_draws, bins)
