"""Effect handlers and the modelling primitives.

A model is an ordinary Python function that calls :func:`sample`,
:func:`param`, :func:`deterministic`, :func:`factor` and :class:`plate`.
Each primitive builds a message and passes it through the stack of active
handlers, innermost first; handlers can record it (``trace``), fix its value
(``condition``, ``substitute``, ``replay``), give it randomness (``seed``),
or rescale it (``scale``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from .distributions import Delta, Distribution
from .rng import Rng
from .tensor import Tensor, as_tensor

Message = dict[str, Any]
_STACK: list[Messenger] = []


class Messenger:
    """Base handler; use as a context manager or wrap a model with it."""

    def __init__(self, fn: Callable[..., Any] | None = None) -> None:
        self.fn = fn

    def __enter__(self) -> Messenger:
        _STACK.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        if _STACK and _STACK[-1] is self:
            _STACK.pop()
        else:  # pragma: no cover - only if a model leaves handlers half-closed
            _STACK.remove(self)

    def process(self, msg: Message) -> None:
        pass

    def postprocess(self, msg: Message) -> None:
        pass

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.fn is None:
            raise TypeError("this handler wraps no function")
        with self:
            return self.fn(*args, **kwargs)


def apply_stack(msg: Message) -> Message:
    pointer = 0
    for handler in reversed(_STACK):
        handler.process(msg)
        if msg.get("stop"):
            break
        pointer += 1
    pointer = min(pointer, len(_STACK) - 1)
    if msg["value"] is None:
        if msg["type"] == "sample":
            rng = msg.get("rng")
            if rng is None:
                raise RuntimeError(f"site {msg['name']!r} needs a value: run the model under seed(...)")
            msg["value"] = msg["fn"].sample(rng)
        elif msg["type"] == "param":
            msg["value"] = as_tensor(msg["args"][0])
    for handler in _STACK[len(_STACK) - pointer - 1:]:
        handler.postprocess(msg)
    return msg


def sample(name: str, dist: Distribution, obs: object = None) -> Tensor:
    """A random variable; with ``obs`` it is observed and its value is fixed."""
    if not _STACK:
        raise RuntimeError("sample() outside any handler: wrap the model in seed(...) or an inference routine")
    msg: Message = {
        "type": "sample", "name": name, "fn": dist, "value": None if obs is None else as_tensor(obs),
        "is_observed": obs is not None, "scale": 1.0, "plates": [], "rng": None,
    }
    for frame in reversed(_PLATES):
        frame.apply(msg)
    return apply_stack(msg)["value"]


def observe(name: str, dist: Distribution, value: object) -> Tensor:
    return sample(name, dist, obs=value)


def param(name: str, init: object, constraint: Any = None) -> Tensor:
    """A named parameter, for optimisation or substitution; its value defaults to ``init``."""
    msg: Message = {"type": "param", "name": name, "args": (init,), "value": None, "constraint": constraint}
    if not _STACK:
        return as_tensor(init)
    return apply_stack(msg)["value"]


def deterministic(name: str, value: object) -> Tensor:
    """Record a function of other sites so that inference reports it."""
    v = as_tensor(value)
    if not _STACK:
        return v
    msg: Message = {"type": "deterministic", "name": name, "fn": Delta(v), "value": v,
                    "is_observed": True, "scale": 1.0, "plates": []}
    return apply_stack(msg)["value"]


def factor(name: str, log_weight: object) -> None:
    """Add an arbitrary term to the log density."""
    v = as_tensor(log_weight)
    if not _STACK:
        return
    msg: Message = {"type": "factor", "name": name, "value": v, "is_observed": True, "scale": 1.0, "plates": []}
    apply_stack(msg)


_PLATES: list[plate] = []


class plate:
    """Conditionally independent replication along a batch dimension.

    Inside ``with plate("data", N):`` a scalar-batch distribution is expanded
    to ``N`` copies. Nested plates take dims -1, -2, ... from the outside in.
    """

    def __init__(self, name: str, size: int, dim: int | None = None) -> None:
        self.name, self.size = name, int(size)
        self.dim = dim

    def __enter__(self) -> plate:
        if self.dim is None:
            self.dim = -1 - len(_PLATES)
        _PLATES.append(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _PLATES.remove(self)

    def apply(self, msg: Message) -> None:
        msg["plates"].append(self.name)
        dist: Distribution = msg["fn"]
        batch = list(dist.batch_shape)
        need = -self.dim  # type: ignore[operator]
        while len(batch) < need:
            batch.insert(0, 1)
        if batch[self.dim] == 1:  # type: ignore[index]
            batch[self.dim] = self.size  # type: ignore[index]
            msg["fn"] = dist.expand(tuple(batch))
        elif batch[self.dim] != self.size:  # type: ignore[index]
            got = batch[self.dim]  # type: ignore[index]
            raise ValueError(f"site {msg['name']!r}: batch dim {self.dim} is {got}, plate {self.name!r} is {self.size}")


class trace(Messenger):
    """Record every site in order: ``tr = trace(model).get_trace(*args)``."""

    def __enter__(self) -> trace:
        super().__enter__()
        self.trace: dict[str, Message] = {}
        return self

    def postprocess(self, msg: Message) -> None:
        if msg["name"] in self.trace:
            raise ValueError(f"site name {msg['name']!r} used twice")
        self.trace[msg["name"]] = dict(msg)

    def get_trace(self, *args: Any, **kwargs: Any) -> dict[str, Message]:
        self(*args, **kwargs)
        return self.trace


class seed(Messenger):
    """Give unvalued sample sites draws from ``rng``."""

    def __init__(self, fn: Callable[..., Any] | None = None, rng: Rng | int = 0) -> None:
        super().__init__(fn)
        self.rng = rng if isinstance(rng, Rng) else Rng(rng)

    def process(self, msg: Message) -> None:
        if msg["type"] == "sample" and msg["value"] is None and msg.get("rng") is None:
            msg["rng"] = self.rng


class condition(Messenger):
    """Treat the named sample sites as observed with the given values."""

    def __init__(self, fn: Callable[..., Any] | None = None, data: Mapping[str, object] | None = None) -> None:
        super().__init__(fn)
        self.data = dict(data or {})

    def process(self, msg: Message) -> None:
        if msg["type"] == "sample" and msg["name"] in self.data:
            msg["value"] = as_tensor(self.data[msg["name"]])
            msg["is_observed"] = True


class substitute(Messenger):
    """Fix the values of latent sites or params without marking them observed."""

    def __init__(self, fn: Callable[..., Any] | None = None, data: Mapping[str, object] | None = None) -> None:
        super().__init__(fn)
        self.data = dict(data or {})

    def process(self, msg: Message) -> None:
        if msg["type"] in ("sample", "param") and msg["name"] in self.data:
            msg["value"] = as_tensor(self.data[msg["name"]])


class replay(Messenger):
    """Re-use the values of unobserved sites from an earlier trace."""

    def __init__(self, fn: Callable[..., Any] | None = None, guide_trace: Mapping[str, Message] | None = None) -> None:
        super().__init__(fn)
        self.guide_trace = dict(guide_trace or {})

    def process(self, msg: Message) -> None:
        site = self.guide_trace.get(msg["name"])
        if msg["type"] == "sample" and site is not None and not msg["is_observed"]:
            msg["value"] = site["value"]


class block(Messenger):
    """Hide sites from handlers outside this one."""

    def __init__(self, fn: Callable[..., Any] | None = None, hide: Callable[[Message], bool] | None = None) -> None:
        super().__init__(fn)
        self.hide = hide or (lambda msg: True)

    def process(self, msg: Message) -> None:
        if self.hide(msg):
            msg["stop"] = True


class scale(Messenger):
    """Multiply the log density of every site inside by ``factor`` (for tempering or subsampling)."""

    def __init__(self, fn: Callable[..., Any] | None = None, factor: float = 1.0) -> None:
        super().__init__(fn)
        self.factor = float(factor)

    def process(self, msg: Message) -> None:
        msg["scale"] = msg.get("scale", 1.0) * self.factor


def site_log_prob(msg: Message) -> Tensor:
    """The scaled log density contribution of one recorded site, summed."""
    if msg["type"] == "factor":
        return msg["value"].sum() * msg["scale"]
    if msg["type"] != "sample":
        return Tensor(0.0)
    lp = msg["fn"].log_prob(msg["value"]).sum()
    return lp * msg["scale"] if msg["scale"] != 1.0 else lp


def log_joint(tr: Mapping[str, Message]) -> Tensor:
    total: Tensor = Tensor(0.0)
    for msg in tr.values():
        if msg["type"] in ("sample", "factor"):
            total = total + site_log_prob(msg)
    return total
