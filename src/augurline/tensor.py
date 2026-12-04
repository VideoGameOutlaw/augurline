"""A small dense ndarray with reverse-mode automatic differentiation.

Data is a flat row-major ``list[float]`` with a shape tuple. Every operation
records its parents and a vector-Jacobian product, and :meth:`Tensor.backward`
walks the graph once in reverse topological order. Broadcasting follows the
NumPy rules.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache

from . import special

Shape = tuple[int, ...]
Vjp = Callable[[list[float]], Sequence[list[float] | None]]


def _size(shape: Shape) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _flatten(obj: object) -> tuple[list[float], Shape]:
    if isinstance(obj, (int, float)):
        return [float(obj)], ()
    if isinstance(obj, (list, tuple)):
        if not obj:
            return [], (0,)
        parts = [_flatten(o) for o in obj]
        inner = parts[0][1]
        if any(p[1] != inner for p in parts):
            raise ValueError("ragged nested list")
        data: list[float] = []
        for p in parts:
            data.extend(p[0])
        return data, (len(obj), *inner)
    raise TypeError(f"cannot make a tensor from {type(obj).__name__}")


def broadcast_shapes(*shapes: Shape) -> Shape:
    ndim = max(len(s) for s in shapes)
    out = []
    for i in range(ndim):
        size = 1
        for s in shapes:
            j = i - (ndim - len(s))
            if j < 0:
                continue
            d = s[j]
            if d != 1:
                if size not in (1, d):
                    raise ValueError(f"shapes {shapes} do not broadcast")
                size = d
        out.append(size)
    return tuple(out)


@lru_cache(maxsize=4096)
def _bcast_index(src: Shape, dst: Shape) -> tuple[int, ...] | None:
    """For each flat index of ``dst``, the flat index of ``src`` it reads."""
    if src == dst:
        return None
    n = _size(dst)
    if _size(src) == 1:
        return (0,) * n
    pad = len(dst) - len(src)
    sshape = (1,) * pad + src
    strides = [0] * len(dst)
    acc = 1
    for i in range(len(dst) - 1, -1, -1):
        strides[i] = 0 if sshape[i] == 1 else acc
        acc *= sshape[i]
    idx = []
    for flat in range(n):
        rem, off = flat, 0
        for i in range(len(dst) - 1, -1, -1):
            d = dst[i]
            off += (rem % d) * strides[i]
            rem //= d
        idx.append(off)
    return tuple(idx)


def _expand(data: list[float], src: Shape, dst: Shape) -> list[float]:
    idx = _bcast_index(src, dst)
    return data if idx is None else [data[i] for i in idx]


def _reduce_to(g: list[float], src: Shape, dst: Shape) -> list[float]:
    """Sum a gradient of shape ``dst`` back down to the broadcast source shape."""
    idx = _bcast_index(src, dst)
    if idx is None:
        return g
    out = [0.0] * _size(src)
    for gi, i in zip(g, idx):
        out[i] += gi
    return out


class Tensor:
    """An n-dimensional array of floats that can carry gradients."""

    __slots__ = ("data", "shape", "grad", "requires_grad", "_parents", "_vjp")

    def __init__(self, data: object, shape: Shape | None = None, requires_grad: bool = False):
        if shape is None:
            if isinstance(data, Tensor):
                flat, shape = list(data.data), data.shape
            else:
                flat, shape = _flatten(data)
        else:
            flat = data if isinstance(data, list) else [float(v) for v in data]  # type: ignore[attr-defined]
            if len(flat) != _size(shape):
                raise ValueError(f"{len(flat)} values do not fill shape {shape}")
        self.data: list[float] = flat
        self.shape: Shape = tuple(shape)
        self.grad: list[float] | None = None
        self.requires_grad = requires_grad
        self._parents: tuple[Tensor, ...] = ()
        self._vjp: Vjp | None = None

    # ------------------------------------------------------------------ basics
    @staticmethod
    def _make(data: list[float], shape: Shape, parents: tuple[Tensor, ...], vjp: Vjp) -> Tensor:
        t = Tensor(data, shape)
        if any(p.requires_grad for p in parents):
            t.requires_grad = True
            t._parents = parents
            t._vjp = vjp
        return t

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self.data)

    def item(self) -> float:
        if len(self.data) != 1:
            raise ValueError(f"item() on a tensor of shape {self.shape}")
        return self.data[0]

    def tolist(self) -> object:
        def build(off: int, dims: Shape) -> object:
            if not dims:
                return self.data[off]
            step = _size(dims[1:])
            return [build(off + i * step, dims[1:]) for i in range(dims[0])]

        return build(0, self.shape)

    def detach(self) -> Tensor:
        return Tensor(list(self.data), self.shape)

    def __repr__(self) -> str:
        return f"Tensor({self.tolist()!r})"

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError("len() of a scalar tensor")
        return self.shape[0]

    def __float__(self) -> float:
        return self.item()

    # ------------------------------------------------------------- backward
    def backward(self) -> None:
        """Accumulate d(self)/d(leaf) into ``leaf.grad`` for every leaf that requires it."""
        if self.size != 1:
            raise ValueError("backward() needs a scalar output")
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if p.requires_grad and id(p) not in seen:
                    stack.append((p, False))
        grads: dict[int, list[float]] = {id(self): [1.0]}
        for node in reversed(order):
            g = grads.pop(id(node), None)
            if g is None:
                continue
            if node._vjp is None:
                if node.grad is None:
                    node.grad = list(g)
                else:
                    node.grad = [a + b for a, b in zip(node.grad, g)]
                continue
            for parent, pg in zip(node._parents, node._vjp(g)):
                if pg is None or not parent.requires_grad:
                    continue
                prev = grads.get(id(parent))
                grads[id(parent)] = list(pg) if prev is None else [a + b for a, b in zip(prev, pg)]

    # ------------------------------------------------------- elementwise ops
    def _binary(self, other: object, f: Callable[[float, float], float],
                dfa: Callable[[float, float, float], float] | None,
                dfb: Callable[[float, float, float], float] | None) -> Tensor:
        o = as_tensor(other)
        shape = broadcast_shapes(self.shape, o.shape)
        a = _expand(self.data, self.shape, shape)
        b = _expand(o.data, o.shape, shape)
        out = [f(x, y) for x, y in zip(a, b)]

        def vjp(g: list[float]) -> tuple[list[float] | None, list[float] | None]:
            ga = gb = None
            if dfa is not None and self.requires_grad:
                ga = _reduce_to([gi * dfa(x, y, z) for gi, x, y, z in zip(g, a, b, out)], self.shape, shape)
            if dfb is not None and o.requires_grad:
                gb = _reduce_to([gi * dfb(x, y, z) for gi, x, y, z in zip(g, a, b, out)], o.shape, shape)
            return ga, gb

        return Tensor._make(out, shape, (self, o), vjp)

    def __add__(self, other: object) -> Tensor:
        return self._binary(other, lambda x, y: x + y, lambda x, y, z: 1.0, lambda x, y, z: 1.0)

    __radd__ = __add__

    def __sub__(self, other: object) -> Tensor:
        return self._binary(other, lambda x, y: x - y, lambda x, y, z: 1.0, lambda x, y, z: -1.0)

    def __rsub__(self, other: object) -> Tensor:
        return as_tensor(other) - self

    def __mul__(self, other: object) -> Tensor:
        return self._binary(other, lambda x, y: x * y, lambda x, y, z: y, lambda x, y, z: x)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> Tensor:
        return self._binary(other, _safe_div, lambda x, y, z: _safe_div(1.0, y), lambda x, y, z: _safe_div(-z, y))

    def __rtruediv__(self, other: object) -> Tensor:
        return as_tensor(other) / self

    def __neg__(self) -> Tensor:
        return self._unary(lambda x: -x, lambda x, y: -1.0)

    def __pow__(self, k: float) -> Tensor:
        if isinstance(k, Tensor):
            raise TypeError("only constant exponents are supported; use exp(b * log(a))")
        k = float(k)
        if k == 2.0:
            return self._unary(lambda x: x * x, lambda x, y: 2.0 * x)
        return self._unary(lambda x: x ** k, lambda x, y: k * x ** (k - 1.0))

    def _unary(self, f: Callable[[float], float], df: Callable[[float, float], float]) -> Tensor:
        a = self.data
        out = [f(x) for x in a]

        def vjp(g: list[float]) -> tuple[list[float]]:
            return ([gi * df(x, y) for gi, x, y in zip(g, a, out)],)

        return Tensor._make(out, self.shape, (self,), vjp)

    def exp(self) -> Tensor:
        return self._unary(_safe_exp, lambda x, y: y)

    def log(self) -> Tensor:
        return self._unary(_safe_log, lambda x, y: 1.0 / x)

    def log1p(self) -> Tensor:
        return self._unary(lambda x: math.log1p(x) if x > -1.0 else -math.inf, lambda x, y: 1.0 / (1.0 + x))

    def sqrt(self) -> Tensor:
        return self._unary(math.sqrt, lambda x, y: 0.5 / y)

    def square(self) -> Tensor:
        return self ** 2

    def abs(self) -> Tensor:
        return self._unary(abs, lambda x, y: 1.0 if x > 0 else (-1.0 if x < 0 else 0.0))

    def tanh(self) -> Tensor:
        return self._unary(math.tanh, lambda x, y: 1.0 - y * y)

    def sigmoid(self) -> Tensor:
        return self._unary(special.sigmoid, lambda x, y: y * (1.0 - y))

    def softplus(self) -> Tensor:
        return self._unary(special.softplus, lambda x, y: special.sigmoid(x))

    def log_sigmoid(self) -> Tensor:
        return self._unary(lambda x: -special.softplus(-x), lambda x, y: special.sigmoid(-x))

    def lgamma(self) -> Tensor:
        return self._unary(special.lgamma, lambda x, y: special.digamma(x))

    # ------------------------------------------------------------- shapes
    def reshape(self, *shape: int | Shape) -> Tensor:
        dims: Shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], tuple) else tuple(shape)  # type: ignore[arg-type]
        if -1 in dims:
            known = _size(tuple(d for d in dims if d != -1))
            dims = tuple(len(self.data) // known if d == -1 else d for d in dims)
        if _size(dims) != len(self.data):
            raise ValueError(f"cannot reshape {self.shape} to {dims}")
        return Tensor._make(self.data, dims, (self,), lambda g: (g,))

    def broadcast_to(self, shape: Shape) -> Tensor:
        shape = tuple(shape)
        if broadcast_shapes(self.shape, shape) != shape:
            raise ValueError(f"cannot broadcast {self.shape} to {shape}")
        src = self.shape
        return Tensor._make(_expand(self.data, src, shape), shape, (self,),
                            lambda g: (_reduce_to(g, src, shape),))

    def gather(self, index: Sequence[int], shape: Shape) -> Tensor:
        """Pick flat elements by index into a new shape; index -1 gives a constant 0."""
        src = self.data
        out = [src[i] if i >= 0 else 0.0 for i in index]
        n = len(src)

        def vjp(g: list[float]) -> tuple[list[float]]:
            acc = [0.0] * n
            for gi, i in zip(g, index):
                if i >= 0:
                    acc[i] += gi
            return (acc,)

        return Tensor._make(out, tuple(shape), (self,), vjp)

    def __getitem__(self, key: int | slice) -> Tensor:
        if not self.shape:
            raise IndexError("cannot index a scalar tensor")
        n0 = self.shape[0]
        inner = _size(self.shape[1:])
        if isinstance(key, int):
            k = key + n0 if key < 0 else key
            if not 0 <= k < n0:
                raise IndexError(key)
            return self.gather(range(k * inner, (k + 1) * inner), self.shape[1:])
        rows = range(*key.indices(n0))
        idx = [r * inner + j for r in rows for j in range(inner)]
        return self.gather(idx, (len(rows), *self.shape[1:]))

    @property
    def T(self) -> Tensor:
        if self.ndim != 2:
            raise ValueError("T needs a 2-D tensor")
        r, c = self.shape
        return self.gather([i * c + j for j in range(c) for i in range(r)], (c, r))

    # ---------------------------------------------------------- reductions
    def sum(self, axis: int | None = None) -> Tensor:
        if axis is None:
            n = len(self.data)
            return Tensor._make([math.fsum(self.data)], (), (self,), lambda g: ([g[0]] * n,))
        axis = axis % self.ndim
        outer = _size(self.shape[:axis])
        k = self.shape[axis]
        inner = _size(self.shape[axis + 1:])
        src = self.data
        out = [0.0] * (outer * inner)
        for o in range(outer):
            for j in range(k):
                base = (o * k + j) * inner
                for i in range(inner):
                    out[o * inner + i] += src[base + i]
        shape = self.shape[:axis] + self.shape[axis + 1:]

        def vjp(g: list[float]) -> tuple[list[float]]:
            res = [0.0] * len(src)
            for o in range(outer):
                for j in range(k):
                    base = (o * k + j) * inner
                    for i in range(inner):
                        res[base + i] = g[o * inner + i]
            return (res,)

        return Tensor._make(out, shape, (self,), vjp)

    def mean(self, axis: int | None = None) -> Tensor:
        n = len(self.data) if axis is None else self.shape[axis]
        return self.sum(axis) / float(n)

    def logsumexp(self, axis: int = -1) -> Tensor:
        axis = axis % self.ndim
        moved = self if axis == self.ndim - 1 else _move_axis_last(self, axis)
        k = moved.shape[-1]
        rows = len(moved.data) // k
        src = moved.data
        out, soft = [], []
        for r in range(rows):
            seg = src[r * k:(r + 1) * k]
            m = max(seg)
            if m == -math.inf:
                out.append(-math.inf)
                soft.extend([0.0] * k)
                continue
            w = [math.exp(v - m) for v in seg]
            s = math.fsum(w)
            out.append(m + math.log(s))
            soft.extend(x / s for x in w)

        def vjp(g: list[float]) -> tuple[list[float]]:
            return ([g[i // k] * soft[i] for i in range(len(src))],)

        return Tensor._make(out, moved.shape[:-1], (moved,), vjp)

    # -------------------------------------------------------------- linalg
    def __matmul__(self, other: Tensor) -> Tensor:
        return matmul(self, other)


def _move_axis_last(t: Tensor, axis: int) -> Tensor:
    shape = t.shape
    perm = [d for d in range(len(shape)) if d != axis] + [axis]
    new_shape = tuple(shape[d] for d in perm)
    strides = [_size(shape[d + 1:]) for d in range(len(shape))]
    idx = []
    for flat in range(len(t.data)):
        rem, off = flat, 0
        for pos in range(len(perm) - 1, -1, -1):
            d = new_shape[pos]
            off += (rem % d) * strides[perm[pos]]
            rem //= d
        idx.append(off)
    return t.gather(idx, new_shape)


def _safe_exp(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _safe_div(x: float, y: float) -> float:
    """IEEE division: x / 0 is +-inf (nan for 0 / 0) instead of an exception, so a log density
    that underflows a scale to zero becomes -inf and the sampler rejects the point."""
    if y == 0.0:
        return math.nan if x == 0.0 or x != x else math.copysign(math.inf, x) * math.copysign(1.0, y)
    return x / y


def _safe_log(x: float) -> float:
    if x > 0.0:
        return math.log(x)
    return -math.inf if x == 0.0 else math.nan


def as_tensor(x: object) -> Tensor:
    return x if isinstance(x, Tensor) else Tensor(x)


def tensor(x: object, requires_grad: bool = False) -> Tensor:
    t = Tensor(x)
    t.requires_grad = requires_grad
    return t


def zeros(shape: Shape) -> Tensor:
    return Tensor([0.0] * _size(shape), tuple(shape))


def stack(items: Iterable[object]) -> Tensor:
    """Stack equal-shaped tensors along a new leading axis."""
    ts = [as_tensor(i) for i in items]
    if not ts:
        raise ValueError("stack of nothing")
    inner = ts[0].shape
    if any(t.shape != inner for t in ts):
        raise ValueError("stack needs equal shapes")
    n = _size(inner)
    data = [v for t in ts for v in t.data]

    def vjp(g: list[float]) -> list[list[float]]:
        return [g[i * n:(i + 1) * n] for i in range(len(ts))]

    return Tensor._make(data, (len(ts), *inner), tuple(ts), vjp)


def concat(items: Iterable[object]) -> Tensor:
    """Join 1-D tensors end to end."""
    ts = [as_tensor(i).reshape(-1) for i in items]
    sizes = [t.size for t in ts]
    data = [v for t in ts for v in t.data]

    def vjp(g: list[float]) -> list[list[float]]:
        out, at = [], 0
        for s in sizes:
            out.append(g[at:at + s])
            at += s
        return out

    return Tensor._make(data, (len(data),), tuple(ts), vjp)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """Matrix product for 2-D @ 2-D, 2-D @ 1-D and 1-D @ 2-D (no batching)."""
    a_vec, b_vec = a.ndim == 1, b.ndim == 1
    A = a.reshape(1, a.shape[0]) if a_vec else a
    B = b.reshape(b.shape[0], 1) if b_vec else b
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"matmul shapes {a.shape} and {b.shape}")
    n, k = A.shape
    m = B.shape[1]
    ad, bd = A.data, B.data
    out = [0.0] * (n * m)
    for i in range(n):
        row = ad[i * k:(i + 1) * k]
        for j in range(m):
            out[i * m + j] = math.fsum(row[t] * bd[t * m + j] for t in range(k))

    def vjp(g: list[float]) -> tuple[list[float], list[float]]:
        ga = [math.fsum(g[i * m + j] * bd[t * m + j] for j in range(m)) for i in range(n) for t in range(k)]
        gb = [math.fsum(ad[i * k + t] * g[i * m + j] for i in range(n)) for t in range(k) for j in range(m)]
        return ga, gb

    res = Tensor._make(out, (n, m), (A, B), vjp)
    if a_vec and b_vec:
        return res.reshape(())
    if a_vec:
        return res.reshape(m)
    if b_vec:
        return res.reshape(n)
    return res


def solve_tril(L: Tensor, b: Tensor) -> Tensor:
    """Solve ``L z = b`` for lower-triangular ``L`` (n, n) and vector ``b`` (n,)."""
    n = L.shape[0]
    if L.shape != (n, n) or b.shape != (n,):
        raise ValueError(f"solve_tril shapes {L.shape} and {b.shape}")
    ld = L.data
    z = _forward_sub(ld, b.data, n)

    def vjp(g: list[float]) -> tuple[list[float], list[float]]:
        gb = _backward_sub(ld, g, n)  # L^T gb = g
        gl = [0.0] * (n * n)
        for i in range(n):
            for j in range(i + 1):
                gl[i * n + j] = -gb[i] * z[j]
        return gl, gb

    return Tensor._make(z, (n,), (L, b), vjp)


def _forward_sub(ld: list[float], b: list[float], n: int) -> list[float]:
    z = [0.0] * n
    for i in range(n):
        s = b[i] - math.fsum(ld[i * n + j] * z[j] for j in range(i))
        z[i] = s / ld[i * n + i]
    return z


def _backward_sub(ld: list[float], g: list[float], n: int) -> list[float]:
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = g[i] - math.fsum(ld[j * n + i] * x[j] for j in range(i + 1, n))
        x[i] = s / ld[i * n + i]
    return x


def diagonal(L: Tensor) -> Tensor:
    n = L.shape[0]
    return L.gather([i * n + i for i in range(n)], (n,))


def where(mask: Sequence[bool], a: object, b: object) -> Tensor:
    """Elementwise choice with a constant boolean mask."""
    ta, tb = as_tensor(a), as_tensor(b)
    shape = broadcast_shapes(ta.shape, tb.shape)
    m = list(mask)
    if len(m) != _size(shape):
        raise ValueError("mask size does not match")
    av, bv = _expand(ta.data, ta.shape, shape), _expand(tb.data, tb.shape, shape)
    out = [x if c else y for c, x, y in zip(m, av, bv)]

    def vjp(g: list[float]) -> tuple[list[float], list[float]]:
        return (_reduce_to([gi if c else 0.0 for gi, c in zip(g, m)], ta.shape, shape),
                _reduce_to([0.0 if c else gi for gi, c in zip(g, m)], tb.shape, shape))

    return Tensor._make(out, shape, (ta, tb), vjp)


def cholesky(a: Sequence[Sequence[float]]) -> list[list[float]]:
    """Plain-float Cholesky factor of a symmetric positive-definite matrix."""
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("matrix is not positive definite")
                L[i][i] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    return L


def value_and_grad(fn: Callable[[Tensor], Tensor], x: Sequence[float]) -> tuple[float, list[float]]:
    """Evaluate a scalar function of a vector and its gradient."""
    leaf = Tensor(list(map(float, x)), (len(x),), requires_grad=True)
    out = fn(leaf)
    out.backward()
    g = leaf.grad if leaf.grad is not None else [0.0] * len(x)
    return out.item(), g
