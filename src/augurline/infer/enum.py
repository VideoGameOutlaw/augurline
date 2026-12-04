"""Exact posterior by enumerating every joint value of the discrete latent sites.

Exponential in the number of latent elements, so only for small models; used
as an oracle for the samplers and as the inference for change-point models.
The site structure must not depend on the values (every run visits the same
sites with the same supports).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..handlers import condition, log_joint, substitute, trace
from ..infer.potential import model_trace
from ..rng import Rng
from ..special import logsumexp
from ..tensor import Tensor


@dataclass
class EnumResult:
    names: list[str]
    shapes: list[tuple[int, ...]]
    assignments: list[tuple[float, ...]]
    log_weights: list[float]
    log_evidence: float

    def probabilities(self) -> list[float]:
        return [math.exp(w - self.log_evidence) for w in self.log_weights]

    def marginal(self, name: str, index: int = 0) -> dict[float, float]:
        """Posterior probability of each value of one element of a site."""
        offset = 0
        for n, shape in zip(self.names, self.shapes):
            if n == name:
                break
            offset += max(1, math.prod(shape))
        else:
            raise KeyError(name)
        out: dict[float, float] = {}
        for a, p in zip(self.assignments, self.probabilities()):
            out[a[offset + index]] = out.get(a[offset + index], 0.0) + p
        return dict(sorted(out.items()))

    def expectation(self, name: str, index: int = 0) -> float:
        return math.fsum(v * p for v, p in self.marginal(name, index).items())


def enumerate_posterior(model: Callable[..., Any], *args: Any, data: Mapping[str, object] | None = None,
                        max_states: int = 1_000_000, **kwargs: Any) -> EnumResult:
    conditioned = condition(model, data=data) if data else model
    tr = model_trace(conditioned, *args, rng=Rng("enumerate"), **kwargs)
    names, shapes, supports = [], [], []
    for name, msg in tr.items():
        if msg["type"] != "sample" or msg["is_observed"]:
            continue
        dist = msg["fn"]
        if not dist.is_discrete:
            raise ValueError(f"site {name!r} is continuous; enumeration needs every latent site discrete")
        shape = msg["value"].shape
        names.append(name)
        shapes.append(shape)
        supports.extend([dist.enumerate_support()] * max(1, math.prod(shape)))
    total = math.prod(len(s) for s in supports)
    if total > max_states:
        raise ValueError(f"{total} joint states exceed max_states={max_states}")
    assignments, log_weights = [], []
    for combo in itertools.product(*supports):
        values, at = {}, 0
        for name, shape in zip(names, shapes):
            k = max(1, math.prod(shape))
            values[name] = Tensor(list(combo[at:at + k]), shape)
            at += k
        lp = log_joint(trace(substitute(conditioned, data=values)).get_trace(*args, **kwargs)).item()
        assignments.append(combo)
        log_weights.append(lp)
    return EnumResult(names, shapes, assignments, log_weights, logsumexp(log_weights))
