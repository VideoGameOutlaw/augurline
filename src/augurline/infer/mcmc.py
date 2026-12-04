"""The MCMC driver, random-walk Metropolis, and the posterior container."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .. import diagnostics as D
from ..rng import Rng
from .hmc import LogDensity, Sampler, Warmup
from .potential import Potential


class _CountingDensity:
    def __init__(self, potential: Potential) -> None:
        self.potential = potential
        self.calls = 0

    def __call__(self, u: list[float]) -> tuple[float, list[float]]:
        self.calls += 1
        return self.potential.logp_and_grad(u)


class _RWMChain:
    def __init__(self, cfg: RandomWalk, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> None:
        self.cfg, self.f, self.rng = cfg, f, rng
        self.q = q0
        self.logp = f(q0)[0]
        self.num_warmup = num_warmup
        self.warmup = Warmup(num_warmup, len(q0), cfg.target_accept)
        self.log_scale = math.log(2.38 / math.sqrt(len(q0)))
        self.i = 0

    def step(self, on_point: Any = None) -> dict[str, float]:
        s = math.exp(self.log_scale)
        prop = [qi + s * math.sqrt(m) * self.rng.normal() for qi, m in zip(self.q, self.warmup.inv_m)]
        lp = self.f(prop)[0]
        log_ratio = lp - self.logp
        a = 1.0 if log_ratio > 0 else (math.exp(log_ratio) if lp > -math.inf else 0.0)
        if self.rng.uniform() < a:
            self.q, self.logp = prop, lp
        if self.i < self.num_warmup:
            # Robbins-Monro on the log proposal scale towards the target acceptance rate.
            self.log_scale += (a - self.cfg.target_accept) / (self.i + 1) ** 0.6
            self.warmup.after(self.i, self.q, a)
        self.i += 1
        return {"accept_stat": a, "n_leapfrog": 1.0, "tree_depth": 0.0, "divergent": 0.0,
                "energy": -self.logp, "step_size": s}


@dataclass
class RandomWalk(Sampler):
    """Gaussian random-walk Metropolis with an adapted scale and diagonal covariance."""

    target_accept: float = 0.234
    name = "rwm"

    def chain(self, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> _RWMChain:
        return _RWMChain(self, f, q0, num_warmup, rng)


class Posterior:
    """Draws per chain for every site, sampler statistics, and summaries."""

    def __init__(self, potential: Potential, draws: list[list[dict[str, list[float]]]],
                 stats: list[list[dict[str, float]]], unconstrained: list[list[list[float]]],
                 grad_evals: int, seconds: float) -> None:
        self.potential = potential
        self.draws = draws
        self.stats = stats
        self.unconstrained = unconstrained
        self.grad_evals = grad_evals
        self.seconds = seconds

    @property
    def num_chains(self) -> int:
        return len(self.draws)

    def chains(self, name: str, index: int = 0) -> list[list[float]]:
        """Per-chain draws of one scalar component of a site."""
        return [[d[name][index] for d in chain] for chain in self.draws]

    def flat(self, name: str, index: int = 0) -> list[float]:
        return [v for c in self.chains(name, index) for v in c]

    def components(self) -> list[tuple[str, int]]:
        first = self.draws[0][0]
        return [(name, i) for name in self.potential.names() for i in range(len(first[name]))]

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name, i in self.components():
            label = name if len(self.draws[0][0][name]) == 1 else f"{name}[{i}]"
            out[label] = D.summarise(self.chains(name, i))
        return out

    def num_divergent(self) -> int:
        return int(sum(s["divergent"] for chain in self.stats for s in chain))

    def stat(self, key: str) -> list[list[float]]:
        return [[s[key] for s in chain] for chain in self.stats]

    def bfmi(self) -> list[float]:
        return [D.bfmi(e) for e in self.stat("energy")]

    def table(self) -> str:
        rows = [f"{'':<14}{'mean':>9}{'sd':>9}{'5%':>9}{'95%':>9}{'mcse':>8}{'ess_b':>8}{'ess_t':>8}{'rhat':>7}"]
        for label, s in self.summary().items():
            rows.append(f"{label:<14}{s['mean']:>9.3f}{s['sd']:>9.3f}{s['q5']:>9.3f}{s['q95']:>9.3f}"
                        f"{s['mcse_mean']:>8.3f}{s['ess_bulk']:>8.0f}{s['ess_tail']:>8.0f}{s['rhat']:>7.3f}")
        return "\n".join(rows)


class MCMC:
    """Run several independent chains of one sampler, each with its own seeded ``random.Random``."""

    def __init__(self, sampler: Sampler, num_warmup: int = 500, num_samples: int = 500, num_chains: int = 4,
                 seed: int = 0, thin: int = 1) -> None:
        self.sampler = sampler
        self.num_warmup, self.num_samples, self.num_chains = num_warmup, num_samples, num_chains
        self.seed, self.thin = seed, thin

    def run(self, model: Callable[..., Any], *args: Any, data: Mapping[str, object] | None = None,
            init: Mapping[str, object] | None = None, potential: Potential | None = None,
            **kwargs: Any) -> Posterior:
        pot = potential or Potential(model, args, kwargs, data=data)
        counter = _CountingDensity(pot)
        draws, stats, uncon = [], [], []
        start = time.perf_counter()
        for c in range(self.num_chains):
            rng = Rng.for_chain(self.seed, c)
            if init:
                q0 = pot.unconstrain(init)
                lp0, g0 = pot.logp_and_grad(q0)
                if not (math.isfinite(lp0) and all(math.isfinite(v) for v in g0)):
                    raise ValueError("the initial values give a log density or gradient that is not finite")
            else:
                q0 = pot.initial_point(rng)
            chain = self.sampler.chain(counter, q0, self.num_warmup, rng)
            for _ in range(self.num_warmup):
                chain.step()
            cd, cs, cu = [], [], []
            for i in range(self.num_samples * self.thin):
                st = chain.step()
                if i % self.thin == 0:
                    cs.append(st)
                    cu.append(list(chain.q))
                    cd.append(pot.constrain(chain.q))
            draws.append(cd)
            stats.append(cs)
            uncon.append(cu)
        return Posterior(pot, draws, stats, uncon, counter.calls, time.perf_counter() - start)
