"""Automatic differentiation variational inference (Kucukelbir et al. 2017).

The approximation is Gaussian in unconstrained space: mean-field
N(mu, diag(exp(omega))^2) or full-rank N(mu, L L^T) with L lower triangular
and a positive (exponentiated) diagonal. The ELBO gradient uses the
reparameterisation u = mu + L eps with eps ~ N(0, I); the entropy term is
analytic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..rng import Rng
from ..tensor import Tensor, matmul
from .potential import Potential


@dataclass
class ADVIResult:
    potential: Potential
    mean: list[float]
    scale_tril: list[list[float]]
    elbo_trace: list[float]
    full_rank: bool

    def covariance(self) -> list[list[float]]:
        L = self.scale_tril
        n = len(L)
        return [[math.fsum(L[i][k] * L[j][k] for k in range(n)) for j in range(n)] for i in range(n)]

    def sample(self, rng: Rng, n: int) -> list[dict[str, list[float]]]:
        """Draws pushed through the constraining transforms."""
        out = []
        d = len(self.mean)
        for _ in range(n):
            eps = [rng.normal() for _ in range(d)]
            u = [self.mean[i] + math.fsum(self.scale_tril[i][k] * eps[k] for k in range(i + 1)) for i in range(d)]
            out.append(self.potential.constrain(u))
        return out


class _Adam:
    def __init__(self, n: int, lr: float, b1: float = 0.9, b2: float = 0.999) -> None:
        self.m = [0.0] * n
        self.v = [0.0] * n
        self.t = 0
        self.lr, self.b1, self.b2 = lr, b1, b2

    def step(self, x: list[float], g: list[float], lr: float) -> list[float]:
        """Ascend: x + lr * m_hat / (sqrt(v_hat) + 1e-8)."""
        self.t += 1
        out = []
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for i, (xi, gi) in enumerate(zip(x, g)):
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * gi
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * gi * gi
            out.append(xi + lr * (self.m[i] / c1) / (math.sqrt(self.v[i] / c2) + 1e-8))
        return out


def advi(model: Callable[..., Any], *args: Any, data: Mapping[str, object] | None = None, full_rank: bool = False,
         num_steps: int = 3000, num_particles: int = 4, lr: float = 0.05, seed: int = 0,
         **kwargs: Any) -> ADVIResult:
    """Maximise the ELBO by Adam with a decaying step size and iterate averaging; returns the fitted Gaussian."""
    pot = Potential(model, args, kwargs, data=data)
    d = pot.dim
    rng = Rng(f"advi:{seed}")
    tril = [(i, j) for i in range(d) for j in range(i)] if full_rank else []
    n_params = 2 * d + len(tril)
    theta = [0.0] * n_params  # [mu (d), log diag (d), strict lower triangle]
    opt = _Adam(n_params, lr)
    idx = [-1] * (d * d)
    for k, (i, j) in enumerate(tril):
        idx[i * d + j] = 2 * d + k
    elbo_trace = []
    tail_start = int(0.8 * num_steps)
    avg = [0.0] * n_params
    n_avg = 0

    def objective(t: Tensor, eps_list: list[list[float]]) -> Tensor:
        mu = t[0:d]
        log_diag = t[d:2 * d]
        entropy = log_diag.sum()
        total: Tensor = Tensor(0.0)
        if full_rank:
            lower = t.gather(idx, (d, d))
            diag_full = log_diag.exp().gather([k // d if k % d == k // d else -1 for k in range(d * d)], (d, d))
            L = lower + diag_full
        for eps in eps_list:
            e = Tensor(eps, (d,))
            u = mu + (matmul(L, e) if full_rank else log_diag.exp() * e)
            total = total + pot.logp_tensor(u)
        return total / float(len(eps_list)) + entropy

    for step in range(num_steps):
        eps_list = [[rng.normal() for _ in range(d)] for _ in range(num_particles)]
        leaf = Tensor(list(theta), (n_params,), requires_grad=True)
        out = objective(leaf, eps_list)
        out.backward()
        g = leaf.grad or [0.0] * n_params
        if not all(math.isfinite(v) for v in g):
            continue
        elbo_trace.append(out.item() + 0.5 * d * (1.0 + math.log(2.0 * math.pi)))
        theta = opt.step(theta, g, lr / math.sqrt(1.0 + step / 100.0))
        if step >= tail_start:
            # Polyak averaging of the last 20% of iterates removes most of the SGD noise.
            n_avg += 1
            avg = [a + (v - a) / n_avg for a, v in zip(avg, theta)]
    if not elbo_trace:
        raise RuntimeError("ADVI: the ELBO gradient was never finite; the log density is -inf or nan "
                           "everywhere it was evaluated (check the model)")
    if n_avg:
        theta = avg
    mean = theta[:d]
    L = [[0.0] * d for _ in range(d)]
    for i in range(d):
        L[i][i] = math.exp(theta[d + i])
    for k, (i, j) in enumerate(tril):
        L[i][j] = theta[2 * d + k]
    return ADVIResult(pot, mean, L, elbo_trace, full_rank)
