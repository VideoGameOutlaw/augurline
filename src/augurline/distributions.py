"""Probability distributions: log densities as differentiable tensors, exact samplers, supports."""

from __future__ import annotations

import math

from . import special
from . import transforms as T
from .rng import Rng
from .special import lgamma
from .tensor import Shape, Tensor, _expand, _size, as_tensor, broadcast_shapes, diagonal, solve_tril, stack

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_PI = math.log(math.pi)


class Distribution:
    support: T.Constraint = T.real
    event_shape: Shape = ()
    is_discrete = False

    def __init__(self, *params: object) -> None:
        self.params: tuple[Tensor, ...] = tuple(as_tensor(p) for p in params)
        self.batch_shape: Shape = broadcast_shapes(*(p.shape for p in self.params)) if self.params else ()

    @property
    def shape(self) -> Shape:
        return self.batch_shape + self.event_shape

    def log_prob(self, value: object) -> Tensor:
        raise NotImplementedError

    def _draw(self, rng: Rng, *args: float) -> float:
        raise NotImplementedError

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        """Draw independent values of shape ``sample_shape + batch_shape``."""
        shape = tuple(sample_shape) + self.batch_shape
        cols = [_expand(p.data, p.shape, self.batch_shape) for p in self.params]
        nb = _size(self.batch_shape)
        out = []
        for _ in range(_size(tuple(sample_shape))):
            for i in range(nb):
                out.append(self._draw(rng, *(c[i] for c in cols)))
        return Tensor(out, shape)

    def expand(self, batch_shape: Shape) -> Distribution:
        if tuple(batch_shape) == self.batch_shape:
            return self
        return Expanded(self, tuple(batch_shape))

    def enumerate_support(self) -> list[float]:
        raise NotImplementedError(f"{type(self).__name__} has no finite support")


class Expanded(Distribution):
    """A distribution repeated over a larger batch shape (what ``plate`` produces)."""

    def __init__(self, base: Distribution, batch_shape: Shape) -> None:
        self.base = base
        self.params = ()
        self.batch_shape = broadcast_shapes(base.batch_shape, batch_shape)
        self.event_shape = base.event_shape
        self.support = base.support
        self.is_discrete = base.is_discrete

    def log_prob(self, value: object) -> Tensor:
        lp = self.base.log_prob(value)
        shape = broadcast_shapes(lp.shape, self.batch_shape)
        return lp if lp.shape == shape else lp.broadcast_to(shape)

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        extra = _size(self.batch_shape) // max(1, _size(self.base.batch_shape))
        if self.base.batch_shape and self.batch_shape[-len(self.base.batch_shape):] != self.base.batch_shape:
            raise ValueError("can only expand on the left of the batch shape")
        draw = self.base.sample(rng, (*sample_shape, extra))
        return Tensor(draw.data, tuple(sample_shape) + self.batch_shape + self.event_shape)

    def expand(self, batch_shape: Shape) -> Distribution:
        return Expanded(self.base, tuple(batch_shape))

    def enumerate_support(self) -> list[float]:
        return self.base.enumerate_support()


class _Elementwise(Distribution):
    """A family whose log density is a formula applied elementwise."""

    def _lp(self, x: Tensor, *p: Tensor) -> Tensor:
        raise NotImplementedError

    def log_prob(self, value: object) -> Tensor:
        return self._lp(as_tensor(value), *self.params)


class Normal(_Elementwise):
    def __init__(self, loc: object = 0.0, scale: object = 1.0) -> None:
        super().__init__(loc, scale)

    def _lp(self, x: Tensor, mu: Tensor, s: Tensor) -> Tensor:
        z = (x - mu) / s
        return -0.5 * z * z - s.log() - 0.5 * _LOG_2PI

    def _draw(self, rng: Rng, mu: float, s: float) -> float:
        return mu + s * rng.normal()


class HalfNormal(_Elementwise):
    support = T.positive

    def __init__(self, scale: object = 1.0) -> None:
        super().__init__(scale)

    def _lp(self, x: Tensor, s: Tensor) -> Tensor:
        z = x / s
        return -0.5 * z * z - s.log() + (math.log(2.0) - 0.5 * _LOG_2PI)

    def _draw(self, rng: Rng, s: float) -> float:
        return abs(s * rng.normal())


class LogNormal(_Elementwise):
    support = T.positive

    def __init__(self, loc: object = 0.0, scale: object = 1.0) -> None:
        super().__init__(loc, scale)

    def _lp(self, x: Tensor, mu: Tensor, s: Tensor) -> Tensor:
        lx = x.log()
        z = (lx - mu) / s
        return -0.5 * z * z - s.log() - 0.5 * _LOG_2PI - lx

    def _draw(self, rng: Rng, mu: float, s: float) -> float:
        return math.exp(mu + s * rng.normal())


class Exponential(_Elementwise):
    support = T.positive

    def __init__(self, rate: object = 1.0) -> None:
        super().__init__(rate)

    def _lp(self, x: Tensor, rate: Tensor) -> Tensor:
        return rate.log() - rate * x

    def _draw(self, rng: Rng, rate: float) -> float:
        return rng.exponential() / rate


class Gamma(_Elementwise):
    """Gamma(concentration, rate) with mean concentration / rate."""

    support = T.positive

    def __init__(self, concentration: object, rate: object = 1.0) -> None:
        super().__init__(concentration, rate)

    def _lp(self, x: Tensor, a: Tensor, b: Tensor) -> Tensor:
        return a * b.log() + (a - 1.0) * x.log() - b * x - a.lgamma()

    def _draw(self, rng: Rng, a: float, b: float) -> float:
        return rng.gamma(a) / b


class Beta(_Elementwise):
    support = T.unit_interval

    def __init__(self, a: object, b: object) -> None:
        super().__init__(a, b)

    def _lp(self, x: Tensor, a: Tensor, b: Tensor) -> Tensor:
        return ((a - 1.0) * x.log() + (b - 1.0) * (-x).log1p()
                - a.lgamma() - b.lgamma() + (a + b).lgamma())

    def _draw(self, rng: Rng, a: float, b: float) -> float:
        return rng.beta(a, b)


class StudentT(_Elementwise):
    def __init__(self, df: object, loc: object = 0.0, scale: object = 1.0) -> None:
        super().__init__(df, loc, scale)

    def _lp(self, x: Tensor, v: Tensor, mu: Tensor, s: Tensor) -> Tensor:
        z = (x - mu) / s
        # lgamma((v + 1) / 2) - lgamma(v / 2), computed so that a large df does not cancel.
        half = (v * 0.5)._unary(special.lgamma_half_shift, lambda x, y: special.lgamma_half_shift_grad(x))
        return (half - 0.5 * (v.log() + _LOG_PI) - s.log()
                - (v + 1.0) * 0.5 * (z * z / v).log1p())

    def _draw(self, rng: Rng, v: float, mu: float, s: float) -> float:
        z = rng.normal()
        chi2 = 2.0 * rng.gamma(0.5 * v)
        return mu + s * z / math.sqrt(chi2 / v)


class Cauchy(_Elementwise):
    def __init__(self, loc: object = 0.0, scale: object = 1.0) -> None:
        super().__init__(loc, scale)

    def _lp(self, x: Tensor, mu: Tensor, s: Tensor) -> Tensor:
        z = (x - mu) / s
        return -_LOG_PI - s.log() - (z * z).log1p()

    def _draw(self, rng: Rng, mu: float, s: float) -> float:
        return mu + s * math.tan(math.pi * (rng.uniform_open() - 0.5))


class Bernoulli(_Elementwise):
    """Bernoulli on {0, 1}, parameterised by ``probs`` or ``logits``."""

    support = T.boolean
    is_discrete = True

    def __init__(self, probs: object = None, logits: object = None) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("give exactly one of probs and logits")
        self.uses_logits = logits is not None
        super().__init__(logits if self.uses_logits else probs)

    def _lp(self, x: Tensor, p: Tensor) -> Tensor:
        if self.uses_logits:
            return x * p - p.softplus()
        # xlogy keeps 0 * log(0) = 0, so probs of exactly 0 or 1 give log mass 0, not nan.
        return _xlogy(x, p) + _xlogy(1.0 - x, 1.0 - p)

    def _draw(self, rng: Rng, p: float) -> float:
        prob = 1.0 / (1.0 + math.exp(-p)) if self.uses_logits else p
        return 1.0 if rng.uniform() < prob else 0.0

    def enumerate_support(self) -> list[float]:
        return [0.0, 1.0]


class Binomial(_Elementwise):
    is_discrete = True

    def __init__(self, total_count: int, probs: object) -> None:
        self.total_count = int(total_count)
        self.support = T.IntegerInterval(0, self.total_count)
        super().__init__(probs)

    def _lp(self, k: Tensor, p: Tensor) -> Tensor:
        n = float(self.total_count)
        log_choose = Tensor([lgamma(n + 1.0) - lgamma(v + 1.0) - lgamma(n - v + 1.0) for v in k.data], k.shape)
        lp = log_choose + _xlogy(k, p) + _xlogy(n - k, 1.0 - p)
        if all(v == math.floor(v) and 0.0 <= v <= n for v in k.data):
            return lp
        # Outside {0..n} the mass is 0; without this a probs of 0 or 1 gives -inf + inf = nan.
        from .tensor import where

        kv = _expand(k.data, k.shape, lp.shape)
        return where([v == math.floor(v) and 0.0 <= v <= n for v in kv], lp, -math.inf)

    def _draw(self, rng: Rng, p: float) -> float:
        return float(rng.binomial(self.total_count, p))

    def enumerate_support(self) -> list[float]:
        return [float(i) for i in range(self.total_count + 1)]


def _xlogy(x: object, y: object) -> Tensor:
    """x * log(y) with 0 * log(0) = 0 (the zero terms carry no gradient)."""
    tx, ty = as_tensor(x), as_tensor(y)
    shape = broadcast_shapes(tx.shape, ty.shape)
    xs = _expand(tx.data, tx.shape, shape)
    if all(v != 0.0 for v in xs):
        return tx * ty.log()
    safe = ty.broadcast_to(shape) if ty.shape != shape else ty
    from .tensor import where

    mask = [v != 0.0 for v in xs]
    return where(mask, tx * where(mask, safe, 1.0).log(), 0.0)


class Poisson(_Elementwise):
    support = T.nonnegative_integer
    is_discrete = True

    def __init__(self, rate: object) -> None:
        super().__init__(rate)

    def _lp(self, k: Tensor, rate: Tensor) -> Tensor:
        log_fact = Tensor([lgamma(v + 1.0) for v in k.data], k.shape)
        return _xlogy(k, rate) - rate - log_fact

    def _draw(self, rng: Rng, rate: float) -> float:
        return float(rng.poisson(rate))


class Categorical(Distribution):
    """Categorical over {0, ..., K-1}; ``probs`` (K,) or a batch (B, K). Probabilities are normalised."""

    is_discrete = True

    def __init__(self, probs: object = None, logits: object = None) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("give exactly one of probs and logits")
        if logits is not None:
            lg = as_tensor(logits)
            self.log_p = lg - _keep_last(lg.logsumexp(-1), lg.shape)
        else:
            pr = as_tensor(probs)
            self.log_p = pr.log() - _keep_last(pr.sum(-1) if pr.ndim > 1 else pr.sum(), pr.shape).log()
        self.k = self.log_p.shape[-1]
        self.params = ()
        self.batch_shape = self.log_p.shape[:-1]
        self.support = T.IntegerInterval(0, self.k - 1)

    def log_prob(self, value: object) -> Tensor:
        v = as_tensor(value)
        shape = broadcast_shapes(v.shape, self.batch_shape)
        vals = _expand(v.data, v.shape, shape)
        rows = _expand(list(range(_size(self.batch_shape))), self.batch_shape, shape)
        idx = []
        for r, x in zip(rows, vals):
            k = int(x)
            if not (x == k and 0 <= k < self.k):
                raise ValueError(f"categorical value {x} out of range")
            idx.append(int(r) * self.k + k)
        return self.log_p.gather(idx, shape)

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        probs = [math.exp(v) for v in self.log_p.data]
        nb = _size(self.batch_shape)
        out = [float(rng.categorical(probs[i * self.k:(i + 1) * self.k]))
               for _ in range(_size(tuple(sample_shape))) for i in range(nb)]
        return Tensor(out, tuple(sample_shape) + self.batch_shape)

    def enumerate_support(self) -> list[float]:
        return [float(i) for i in range(self.k)]


def _keep_last(t: Tensor, shape: Shape) -> Tensor:
    return t.reshape(*shape[:-1], 1) if len(shape) > 1 else t


class Dirichlet(Distribution):
    support = T.simplex

    def __init__(self, concentration: object) -> None:
        self.alpha = as_tensor(concentration)
        if self.alpha.ndim != 1:
            raise ValueError("Dirichlet takes a 1-D concentration (no batches)")
        self.params = ()
        self.batch_shape = ()
        self.event_shape = self.alpha.shape

    def log_prob(self, value: object) -> Tensor:
        x = as_tensor(value)
        a = self.alpha
        return ((a - 1.0) * x.log()).sum() + a.sum().lgamma() - a.lgamma().sum()

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        out: list[float] = []
        for _ in range(_size(tuple(sample_shape))):
            out.extend(rng.dirichlet(self.alpha.data))
        return Tensor(out, tuple(sample_shape) + self.event_shape)


class MultivariateNormal(Distribution):
    """Multivariate normal with ``scale_tril`` (Cholesky factor) or ``covariance``."""

    def __init__(self, loc: object, covariance: object = None, scale_tril: object = None) -> None:
        if (covariance is None) == (scale_tril is None):
            raise ValueError("give exactly one of covariance and scale_tril")
        self.loc = as_tensor(loc)
        if scale_tril is None:
            from .tensor import cholesky

            cov = as_tensor(covariance).tolist()
            self.scale_tril = Tensor(cholesky(cov))  # type: ignore[arg-type]
        else:
            self.scale_tril = as_tensor(scale_tril)
        self.params = ()
        self.batch_shape = ()
        self.event_shape = self.loc.shape

    def log_prob(self, value: object) -> Tensor:
        x = as_tensor(value)
        if x.ndim == 2:
            return stack([self.log_prob(x[i]) for i in range(x.shape[0])])
        z = solve_tril(self.scale_tril, x - self.loc)
        n = self.loc.shape[0]
        return -0.5 * (z * z).sum() - diagonal(self.scale_tril).log().sum() - 0.5 * n * _LOG_2PI

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        n = self.loc.shape[0]
        L, mu = self.scale_tril.data, self.loc.data
        out: list[float] = []
        for _ in range(_size(tuple(sample_shape))):
            z = [rng.normal() for _ in range(n)]
            out.extend(mu[i] + math.fsum(L[i * n + j] * z[j] for j in range(i + 1)) for i in range(n))
        return Tensor(out, tuple(sample_shape) + self.event_shape)


class LKJCholesky(Distribution):
    """Cholesky factor of an LKJ(eta) correlation matrix (log density up to a constant in eta)."""

    support = T.corr_cholesky

    def __init__(self, dim: int, concentration: float = 1.0) -> None:
        self.dim, self.eta = dim, float(concentration)
        self.params = ()
        self.batch_shape = ()
        self.event_shape = (dim, dim)

    def log_prob(self, value: object) -> Tensor:
        L = as_tensor(value)
        k = self.dim
        d = diagonal(L)
        w = Tensor([k - i - 1 + 2.0 * (self.eta - 1.0) for i in range(k)], (k,))
        return (w * d.log()).sum()

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        """Vine method: the partial correlation at level j is 2 Beta(b, b) - 1 with b = eta + (K - 2 - j) / 2."""
        k = self.dim
        out: list[float] = []
        for _ in range(_size(tuple(sample_shape))):
            rows = [[0.0] * k for _ in range(k)]
            rows[0][0] = 1.0
            for i in range(1, k):
                left = 1.0
                for j in range(i):
                    b = self.eta + 0.5 * (k - 2 - j)
                    z = 2.0 * rng.beta(b, b) - 1.0
                    rows[i][j] = z * math.sqrt(left)
                    left -= rows[i][j] ** 2
                rows[i][i] = math.sqrt(left)
            for r in rows:
                out.extend(r)
        return Tensor(out, tuple(sample_shape) + self.event_shape)


class Delta(Distribution):
    """A point mass, used for ``deterministic`` sites."""

    def __init__(self, value: object) -> None:
        self.value = as_tensor(value)
        self.params = ()
        self.batch_shape = ()
        self.event_shape = self.value.shape

    def log_prob(self, value: object) -> Tensor:
        return Tensor(0.0)

    def sample(self, rng: Rng, sample_shape: Shape = ()) -> Tensor:
        return self.value

