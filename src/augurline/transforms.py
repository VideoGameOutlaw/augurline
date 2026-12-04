"""Supports and the bijections that map them to unconstrained space.

Each transform maps an unconstrained tensor ``u`` to a constrained ``x`` and
returns ``log |det dx/du|`` summed over the site, which the sampler adds to
the log density so that the density over ``u`` is correct.
"""

from __future__ import annotations

import math

from .tensor import Shape, Tensor, stack


class Constraint:
    name = "constraint"
    event_dim = 0

    def check(self, x: float) -> bool:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


class _Real(Constraint):
    name = "real"

    def check(self, x: float) -> bool:
        return x == x and abs(x) != math.inf


class GreaterThan(Constraint):
    def __init__(self, lower: float) -> None:
        self.lower = float(lower)
        self.name = "positive" if lower == 0.0 else f"greater_than({lower})"

    def check(self, x: float) -> bool:
        return x > self.lower


class Interval(Constraint):
    def __init__(self, lower: float, upper: float) -> None:
        self.lower, self.upper = float(lower), float(upper)
        self.name = "unit_interval" if (lower, upper) == (0.0, 1.0) else f"interval({lower}, {upper})"

    def check(self, x: float) -> bool:
        return self.lower < x < self.upper


class _Simplex(Constraint):
    name = "simplex"
    event_dim = 1

    def check(self, x: float) -> bool:
        return 0.0 <= x <= 1.0


class _CorrCholesky(Constraint):
    name = "corr_cholesky"
    event_dim = 2

    def check(self, x: float) -> bool:
        return -1.0 <= x <= 1.0


class IntegerInterval(Constraint):
    def __init__(self, lower: int, upper: int | None) -> None:
        self.lower, self.upper = lower, upper
        self.name = f"integer_interval({lower}, {upper})"

    def check(self, x: float) -> bool:
        return x == int(x) and x >= self.lower and (self.upper is None or x <= self.upper)


real = _Real()
positive = GreaterThan(0.0)
unit_interval = Interval(0.0, 1.0)
simplex = _Simplex()
corr_cholesky = _CorrCholesky()
boolean = IntegerInterval(0, 1)
nonnegative_integer = IntegerInterval(0, None)


class Transform:
    """A bijection from unconstrained reals to a support."""

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        """Return the constrained value and the summed log |Jacobian determinant|."""
        raise NotImplementedError

    def inverse(self, x: list[float]) -> list[float]:
        raise NotImplementedError

    def unconstrained_shape(self, shape: Shape) -> Shape:
        return shape


class Identity(Transform):
    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        return u, Tensor(0.0)

    def inverse(self, x: list[float]) -> list[float]:
        return list(x)


class ExpTransform(Transform):
    """x = lower + exp(u); log J = sum(u)."""

    def __init__(self, lower: float = 0.0) -> None:
        self.lower = lower

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        x = u.exp()
        if self.lower:
            x = x + self.lower
        return x, u.sum()

    def inverse(self, x: list[float]) -> list[float]:
        return [math.log(v - self.lower) for v in x]


class SigmoidTransform(Transform):
    """x = a + (b - a) sigmoid(u); log J = sum(log(b - a) + log s(u) + log s(-u))."""

    def __init__(self, lower: float = 0.0, upper: float = 1.0) -> None:
        self.lower, self.upper = lower, upper

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        width = self.upper - self.lower
        x = u.sigmoid()
        if (self.lower, self.upper) != (0.0, 1.0):
            x = x * width + self.lower
        logdet = (u.log_sigmoid() + (-u).log_sigmoid()).sum() + u.size * math.log(width)
        return x, logdet

    def inverse(self, x: list[float]) -> list[float]:
        out = []
        for v in x:
            p = (v - self.lower) / (self.upper - self.lower)
            out.append(math.log(p) - math.log1p(-p))
        return out


class StickBreaking(Transform):
    """R^(K-1) -> K-simplex, as in Stan: z_k = sigmoid(u_k - log(K - k)),
    x_k = z_k * (1 - x_1 - ... - x_{k-1}), the last component takes the rest."""

    def unconstrained_shape(self, shape: Shape) -> Shape:
        return (shape[-1] - 1,)

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        k1 = u.shape[0]
        shift = Tensor([-math.log(k1 - i) for i in range(k1)], (k1,))
        y = u + shift
        z = y.sigmoid()
        log_z, log_1mz = y.log_sigmoid(), (-y).log_sigmoid()
        parts: list[Tensor] = []
        remaining = Tensor(1.0)
        log_terms: list[Tensor] = []
        for i in range(k1):
            parts.append(z[i] * remaining)
            log_terms.append(log_z[i] + log_1mz[i] + remaining.log())
            remaining = remaining - parts[-1]
        parts.append(remaining)
        return stack(parts), stack(log_terms).sum()

    def inverse(self, x: list[float]) -> list[float]:
        k1 = len(x) - 1
        out, remaining = [], 1.0
        for i in range(k1):
            z = x[i] / remaining
            out.append(math.log(z) - math.log1p(-z) + math.log(k1 - i))
            remaining -= x[i]
        return out


class CorrCholeskyTransform(Transform):
    """R^(K(K-1)/2) -> Cholesky factors of K x K correlation matrices.

    Canonical partial correlations z = tanh(u) fill the strict lower triangle
    row by row; row i is scaled so that it has unit length. The log-Jacobian is
    sum log(1 - z^2) (from tanh) + sum_{j < i} 0.5 log(1 - sum_{k<j} L[i,k]^2).
    """

    def unconstrained_shape(self, shape: Shape) -> Shape:
        k = shape[-1]
        return (k * (k - 1) // 2,)

    def forward(self, u: Tensor) -> tuple[Tensor, Tensor]:
        m = u.shape[0]
        k = int(round((1 + math.sqrt(1 + 8 * m)) / 2))
        z = u.tanh()
        logdet_terms: list[Tensor] = [(1.0 - z * z).log().sum()]
        rows: list[Tensor] = []
        zero = Tensor(0.0)
        at = 0
        for i in range(k):
            entries: list[Tensor] = []
            left = Tensor(1.0)  # 1 - sum of squares so far in this row
            for _ in range(i):
                logdet_terms.append(0.5 * left.log())
                v = z[at] * left.sqrt()
                at += 1
                entries.append(v)
                left = left - v * v
            entries.append(left.sqrt() if i else Tensor(1.0))
            entries.extend([zero] * (k - i - 1))
            rows.append(stack(entries))
        return stack(rows), stack(logdet_terms).sum()

    def inverse(self, x: list[float]) -> list[float]:
        k = int(round(math.sqrt(len(x))))
        out = []
        for i in range(1, k):
            left = 1.0
            for j in range(i):
                v = x[i * k + j]
                z = v / math.sqrt(left)
                out.append(math.atanh(z))
                left -= v * v
        return out


def biject_to(c: Constraint) -> Transform:
    if isinstance(c, _Real):
        return Identity()
    if isinstance(c, GreaterThan):
        return ExpTransform(c.lower)
    if isinstance(c, Interval):
        return SigmoidTransform(c.lower, c.upper)
    if isinstance(c, _Simplex):
        return StickBreaking()
    if isinstance(c, _CorrCholesky):
        return CorrCholeskyTransform()
    raise ValueError(f"no transform to unconstrained space for {c!r}; discrete sites need enumeration or SMC")


__all__ = [
    "Constraint", "GreaterThan", "Interval", "IntegerInterval", "Transform", "Identity", "ExpTransform",
    "SigmoidTransform", "StickBreaking", "CorrCholeskyTransform", "biject_to", "real", "positive",
    "unit_interval", "simplex", "corr_cholesky", "boolean", "nonnegative_integer"
]
