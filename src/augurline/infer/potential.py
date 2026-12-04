"""Turn a model into a log density over one flat unconstrained vector."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..handlers import Message, log_joint, seed, substitute, trace
from ..rng import Rng
from ..tensor import Shape, Tensor, _size
from ..transforms import Transform, biject_to


@dataclass
class Site:
    name: str
    shape: Shape
    transform: Transform
    start: int
    stop: int


class Potential:
    """The log joint density of a model's continuous latent sites, in unconstrained coordinates.

    ``logp(u)`` = log p(x(u), data) + log |det dx/du|. With ``jacobian=False``
    the Jacobian term is dropped, which gives the density of the wrong variable
    (useful only for MAP in constrained space, and as a planted bug).
    """

    def __init__(self, model: Callable[..., Any], args: tuple[Any, ...] = (), kwargs: Mapping[str, Any] | None = None,
                 data: Mapping[str, object] | None = None, jacobian: bool = True, init_rng: Rng | None = None) -> None:
        from ..handlers import condition

        self.model = condition(model, data=data) if data else model
        self.args = args
        self.kwargs = dict(kwargs or {})
        self.jacobian = jacobian
        tr = trace(seed(self.model, rng=init_rng or Rng("init"))).get_trace(*args, **self.kwargs)
        self.sites: list[Site] = []
        self.deterministic: list[str] = []
        at = 0
        for name, msg in tr.items():
            if msg["type"] == "deterministic":
                self.deterministic.append(name)
            if msg["type"] != "sample" or msg["is_observed"]:
                continue
            if msg["fn"].is_discrete:
                raise ValueError(f"site {name!r} is discrete; use enumerate_posterior or a particle filter")
            tf = biject_to(msg["fn"].support)
            shape = msg["value"].shape
            n = _size(tf.unconstrained_shape(shape))
            self.sites.append(Site(name, shape, tf, at, at + n))
            at += n
        self.dim = at

    def logp_tensor(self, u: Tensor) -> Tensor:
        values: dict[str, Tensor] = {}
        logdet: Tensor = Tensor(0.0)
        for s in self.sites:
            piece = u[s.start:s.stop]
            x, ld = s.transform.forward(piece.reshape(s.transform.unconstrained_shape(s.shape)))
            values[s.name] = x.reshape(s.shape) if x.shape != s.shape else x
            if self.jacobian:
                logdet = logdet + ld
        tr = trace(substitute(self.model, data=values)).get_trace(*self.args, **self.kwargs)
        return log_joint(tr) + logdet

    def logp_and_grad(self, u: list[float]) -> tuple[float, list[float]]:
        leaf = Tensor(list(u), (self.dim,), requires_grad=True)
        out = self.logp_tensor(leaf)
        value = out.item()
        if not math.isfinite(value):
            return -math.inf, [0.0] * self.dim
        out.backward()
        return value, leaf.grad if leaf.grad is not None else [0.0] * self.dim

    def logp(self, u: list[float]) -> float:
        return self.logp_tensor(Tensor(list(u), (self.dim,))).item()

    def constrain(self, u: list[float]) -> dict[str, list[float]]:
        """Constrained values of every latent and deterministic site, flattened."""
        leaf = Tensor(list(u), (self.dim,))
        values: dict[str, Tensor] = {}
        for s in self.sites:
            x, _ = s.transform.forward(leaf[s.start:s.stop].reshape(s.transform.unconstrained_shape(s.shape)))
            values[s.name] = x
        out = {k: list(v.data) for k, v in values.items()}
        if self.deterministic:
            tr = trace(substitute(self.model, data=values)).get_trace(*self.args, **self.kwargs)
            for name in self.deterministic:
                out[name] = list(tr[name]["value"].data)
        return out

    def unconstrain(self, values: Mapping[str, object]) -> list[float]:
        u = [0.0] * self.dim
        for s in self.sites:
            v = values[s.name]
            flat = list(v.data) if isinstance(v, Tensor) else list(Tensor(v).data)
            u[s.start:s.stop] = s.transform.inverse(flat)
        return u

    def initial_point(self, rng: Rng, radius: float = 2.0, tries: int = 100) -> list[float]:
        """Stan's default: uniform(-2, 2) on every unconstrained coordinate, retried until finite."""
        for _ in range(tries):
            u = [radius * (2.0 * rng.uniform() - 1.0) for _ in range(self.dim)]
            lp, g = self.logp_and_grad(u)
            if math.isfinite(lp) and all(math.isfinite(v) for v in g):
                return u
        raise RuntimeError("no finite initial point found")

    def names(self) -> list[str]:
        return [s.name for s in self.sites] + self.deterministic


def model_trace(model: Callable[..., Any], *args: Any, rng: Rng | int = 0, **kwargs: Any) -> dict[str, Message]:
    """Run a model forward from the prior and return its trace."""
    return trace(seed(model, rng=rng)).get_trace(*args, **kwargs)
