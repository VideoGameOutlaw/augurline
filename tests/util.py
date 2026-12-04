"""Shared helpers for the tests: finite differences and small linear algebra."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from augurline.tensor import Tensor


def numeric_grad(f: Callable[[list[float]], float], x: Sequence[float], h: float = 1e-6) -> list[float]:
    g = []
    for i in range(len(x)):
        up, dn = list(x), list(x)
        up[i] += h
        dn[i] -= h
        g.append((f(up) - f(dn)) / (2 * h))
    return g


def gradcheck(fn: Callable[[Tensor], Tensor], x: Sequence[float], shape: tuple[int, ...] | None = None,
              tol: float = 1e-6) -> None:
    """Compare reverse-mode gradients of sum(fn(x)) with central differences."""
    shape = shape or (len(x),)

    def scalar(v: list[float]) -> float:
        return fn(Tensor(v, shape)).sum().item()

    leaf = Tensor(list(x), shape, requires_grad=True)
    fn(leaf).sum().backward()
    assert leaf.grad is not None
    num = numeric_grad(scalar, list(x))
    for a, b in zip(leaf.grad, num):
        assert abs(a - b) <= tol * max(1.0, abs(b)), (leaf.grad, num)


def jacobian(f: Callable[[list[float]], list[float]], x: Sequence[float], h: float = 1e-6) -> list[list[float]]:
    cols = []
    for i in range(len(x)):
        up, dn = list(x), list(x)
        up[i] += h
        dn[i] -= h
        fu, fd = f(up), f(dn)
        cols.append([(a - b) / (2 * h) for a, b in zip(fu, fd)])
    return [[cols[j][i] for j in range(len(x))] for i in range(len(cols[0]))]


def log_abs_det(a: list[list[float]]) -> float:
    """Gaussian elimination with partial pivoting."""
    m = [list(r) for r in a]
    n = len(m)
    total = 0.0
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        total += math.log(abs(piv))
        for r in range(c + 1, n):
            f = m[r][c] / piv
            for k in range(c, n):
                m[r][k] -= f * m[c][k]
    return total
