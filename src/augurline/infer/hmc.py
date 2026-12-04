"""Hamiltonian Monte Carlo: the multinomial No-U-Turn sampler, static HMC, and
Stan's warm-up (dual-averaging step size, windowed diagonal metric)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..rng import Rng
from ..special import log_add

LogDensity = Callable[[list[float]], tuple[float, list[float]]]
MAX_DELTA_H = 1000.0


@dataclass
class Point:
    q: list[float]
    p: list[float]
    logp: float
    grad: list[float]


def kinetic(p: list[float], inv_m: list[float]) -> float:
    return 0.5 * math.fsum(pi * pi * mi for pi, mi in zip(p, inv_m))


def hamiltonian(z: Point, inv_m: list[float]) -> float:
    h = -z.logp + kinetic(z.p, inv_m)
    return math.inf if h != h else h


def leapfrog(z: Point, eps: float, inv_m: list[float], f: LogDensity) -> Point:
    """One velocity-Verlet step: half kick, full drift, half kick."""
    half = 0.5 * eps
    p = [pi + half * gi for pi, gi in zip(z.p, z.grad)]
    q = [qi + eps * mi * pi for qi, mi, pi in zip(z.q, inv_m, p)]
    logp, grad = f(q)
    p = [pi + half * gi for pi, gi in zip(p, grad)]
    return Point(q, p, logp, grad)


def draw_momentum(rng: Rng, inv_m: list[float]) -> list[float]:
    return [rng.normal() / math.sqrt(m) for m in inv_m]


class DualAveraging:
    """Nesterov dual averaging of log step size towards a target acceptance statistic (Hoffman and Gelman 2014)."""

    def __init__(self, eps: float, target: float = 0.8, gamma: float = 0.05, t0: float = 10.0, kappa: float = 0.75):
        self.target, self.gamma, self.t0, self.kappa = target, gamma, t0, kappa
        self.restart(eps)

    def restart(self, eps: float) -> None:
        self.mu = math.log(10.0 * eps)
        self.counter = 0
        self.s_bar = 0.0
        self.x_bar = 0.0

    def update(self, accept_stat: float) -> float:
        self.counter += 1
        a = min(1.0, accept_stat)
        eta = 1.0 / (self.counter + self.t0)
        self.s_bar = (1.0 - eta) * self.s_bar + eta * (self.target - a)
        x = self.mu - self.s_bar * math.sqrt(self.counter) / self.gamma
        x_eta = self.counter ** (-self.kappa)
        self.x_bar = (1.0 - x_eta) * self.x_bar + x_eta * x
        return math.exp(x)

    def final(self) -> float:
        return math.exp(self.x_bar)


def metric_windows(num_warmup: int, init_buffer: int = 75, term_buffer: int = 50,
                   base_window: int = 25) -> list[tuple[int, int]]:
    """Stan's slow-adaptation windows [start, end): sizes double, the last one stretches to the terminal buffer."""
    if num_warmup < 20:
        return []
    if init_buffer + term_buffer + base_window > num_warmup:
        init_buffer = int(0.15 * num_warmup)
        term_buffer = int(0.1 * num_warmup)
        base_window = num_warmup - (init_buffer + term_buffer)
    windows, start, size = [], init_buffer, base_window
    stop = num_warmup - term_buffer
    while start < stop:
        end = start + size
        if end + 2 * size > stop:
            end = stop
        windows.append((start, end))
        start, size = end, 2 * size
    return windows


class Welford:
    def __init__(self, dim: int) -> None:
        self.n = 0
        self.mean = [0.0] * dim
        self.m2 = [0.0] * dim

    def add(self, x: list[float]) -> None:
        self.n += 1
        for i, v in enumerate(x):
            d = v - self.mean[i]
            self.mean[i] += d / self.n
            self.m2[i] += d * (v - self.mean[i])

    def regularised_variance(self) -> list[float]:
        n = self.n
        return [(n / (n + 5.0)) * (m / (n - 1)) + 1e-3 * (5.0 / (n + 5.0)) for m in self.m2]


@dataclass
class Warmup:
    """Step size and metric adaptation shared by NUTS, HMC and random-walk Metropolis."""

    num_warmup: int
    dim: int
    target_accept: float
    eps: float = 1.0
    adapt_metric: bool = True
    inv_m: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.inv_m = [1.0] * self.dim
        self.da = DualAveraging(self.eps, self.target_accept)
        self.windows = metric_windows(self.num_warmup) if self.adapt_metric else []
        self.window_ends = {end: start for start, end in self.windows}
        self.starts = {start for start, _ in self.windows}
        self.welford: Welford | None = None

    def after(self, i: int, q: list[float], accept_stat: float) -> bool:
        """Update after warm-up iteration ``i`` (0-based). Returns True when the metric changed."""
        self.eps = self.da.update(accept_stat)
        if i in self.starts:
            self.welford = Welford(self.dim)
        if self.welford is not None:
            self.welford.add(q)
        changed = False
        if (i + 1) in self.window_ends and self.welford is not None:
            self.inv_m = self.welford.regularised_variance()
            self.welford = None
            changed = True
        if i + 1 == self.num_warmup:
            self.eps = self.da.final()
        return changed


def find_reasonable_step(z: Point, eps: float, inv_m: list[float], f: LogDensity, rng: Rng) -> float:
    """Stan's heuristic: double or halve until one leapfrog step crosses acceptance 0.8."""
    z = Point(z.q, draw_momentum(rng, inv_m), z.logp, z.grad)
    h0 = hamiltonian(z, inv_m)
    dh = h0 - hamiltonian(leapfrog(z, eps, inv_m, f), inv_m)
    direction = 1 if dh > math.log(0.8) else -1
    for _ in range(100):
        z = Point(z.q, draw_momentum(rng, inv_m), z.logp, z.grad)
        h0 = hamiltonian(z, inv_m)
        dh = h0 - hamiltonian(leapfrog(z, eps, inv_m, f), inv_m)
        if direction == 1 and not dh > math.log(0.8):
            break
        if direction == -1 and not dh < math.log(0.8):
            break
        eps = eps * 2.0 if direction == 1 else eps * 0.5
        if eps > 1e7 or eps < 1e-12:
            break
    return eps


def _crit(ps_minus: list[float], ps_plus: list[float], rho: list[float]) -> bool:
    """The generalised no-U-turn criterion of Betancourt (2017)."""
    return (math.fsum(a * b for a, b in zip(ps_plus, rho)) > 0.0
            and math.fsum(a * b for a, b in zip(ps_minus, rho)) > 0.0)


def _add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b)]


Subtree = tuple[bool, Point, list[float], list[float], list[float], list[float], list[float], float]


class _Tree:
    """Builds one NUTS trajectory. ``z`` is the end of the trajectory being extended."""

    def __init__(self, f: LogDensity, eps: float, inv_m: list[float], rng: Rng, h0: float,
                 on_point: Callable[[Point, bool], None] | None) -> None:
        self.f, self.eps, self.inv_m, self.rng, self.h0 = f, eps, inv_m, rng, h0
        self.n_leapfrog = 0
        self.sum_metro = 0.0
        self.divergent = False
        self.on_point = on_point
        self.z: Point

    def sharp(self, p: list[float]) -> list[float]:
        return [m * v for m, v in zip(self.inv_m, p)]

    def build(self, depth: int, sign: int) -> Subtree:
        if depth == 0:
            z = leapfrog(self.z, sign * self.eps, self.inv_m, self.f)
            self.z = z
            self.n_leapfrog += 1
            h = hamiltonian(z, self.inv_m)
            divergent = h - self.h0 > MAX_DELTA_H
            if divergent:
                self.divergent = True
            lw = self.h0 - h
            self.sum_metro += 1.0 if lw > 0.0 else math.exp(lw)
            if self.on_point is not None:
                self.on_point(z, divergent)
            ps = self.sharp(z.p)
            return not divergent, z, ps, ps, list(z.p), z.p, z.p, lw
        ok1, z1, ps_beg, ps_iend, rho1, p_beg, p_iend, lw1 = self.build(depth - 1, sign)
        if not ok1:
            return ok1, z1, ps_beg, ps_iend, rho1, p_beg, p_iend, lw1
        ok2, z2, ps_fbeg, ps_end, rho2, p_fbeg, p_end, lw2 = self.build(depth - 1, sign)
        if not ok2:
            return ok2, z2, ps_fbeg, ps_end, rho2, p_fbeg, p_end, lw2
        lw = log_add(lw1, lw2)
        # Uniform (multinomial) choice inside the subtree, weighted by exp(-H).
        z = z2 if self.rng.uniform() < math.exp(lw2 - lw) else z1
        rho = _add(rho1, rho2)
        ok = (_crit(ps_beg, ps_end, rho)
              and _crit(ps_beg, ps_fbeg, _add(rho1, p_fbeg))
              and _crit(ps_iend, ps_end, _add(rho2, p_iend)))
        return ok, z, ps_beg, ps_end, rho, p_beg, p_end, lw


@dataclass
class Transition:
    q: list[float]
    logp: float
    grad: list[float]
    stats: dict[str, float]


def nuts_transition(q: list[float], logp: float, grad: list[float], f: LogDensity, eps: float,
                    inv_m: list[float], rng: Rng, max_depth: int = 10,
                    on_point: Callable[[Point, bool], None] | None = None) -> Transition:
    """One multinomial NUTS transition (Stan's algorithm, Betancourt 2017 appendix A)."""
    p0 = draw_momentum(rng, inv_m)
    z0 = Point(q, p0, logp, grad)
    h0 = hamiltonian(z0, inv_m)
    tree = _Tree(f, eps, inv_m, rng, h0, on_point)
    z_fwd = z_bck = z_sample = z0
    ps0 = tree.sharp(p0)
    ps_fwd_bck = ps_fwd_fwd = ps_bck_fwd = ps_bck_bck = ps0
    p_fwd_bck = p_fwd_fwd = p_bck_fwd = p_bck_bck = p0
    rho = list(p0)
    log_sum_weight = 0.0
    depth = 0
    while depth < max_depth:
        if rng.uniform() > 0.5:
            tree.z = z_fwd
            rho_bck = rho
            p_bck_fwd, ps_bck_fwd = p_fwd_fwd, ps_fwd_fwd  # the old tree's forward end
            ok, z_prop, ps_fwd_bck, ps_fwd_fwd, rho_fwd, p_fwd_bck, p_fwd_fwd, lw_sub = tree.build(depth, 1)
            z_fwd = tree.z
        else:
            tree.z = z_bck
            rho_fwd = rho
            p_fwd_bck, ps_fwd_bck = p_bck_bck, ps_bck_bck  # the old tree's backward end
            ok, z_prop, ps_bck_fwd, ps_bck_bck, rho_bck, p_bck_fwd, p_bck_bck, lw_sub = tree.build(depth, -1)
            z_bck = tree.z
        if not ok:
            break
        depth += 1
        # Biased progressive sampling between the old tree and the new subtree.
        if lw_sub > log_sum_weight or rng.uniform() < math.exp(lw_sub - log_sum_weight):
            z_sample = z_prop
        log_sum_weight = log_add(log_sum_weight, lw_sub)
        rho = _add(rho_bck, rho_fwd)
        persist = (_crit(ps_bck_bck, ps_fwd_fwd, rho)
                   and _crit(ps_bck_bck, ps_fwd_bck, _add(rho_bck, p_fwd_bck))
                   and _crit(ps_bck_fwd, ps_fwd_fwd, _add(rho_fwd, p_bck_fwd)))
        if not persist:
            break
    n = max(1, tree.n_leapfrog)
    stats = {
        "accept_stat": tree.sum_metro / n, "n_leapfrog": float(tree.n_leapfrog), "tree_depth": float(depth),
        "divergent": float(tree.divergent), "energy": hamiltonian(z_sample, inv_m), "step_size": eps,
    }
    return Transition(z_sample.q, z_sample.logp, z_sample.grad, stats)


def hmc_transition(q: list[float], logp: float, grad: list[float], f: LogDensity, eps: float,
                   inv_m: list[float], rng: Rng, num_steps: int) -> Transition:
    """Static HMC: ``num_steps`` leapfrog steps and a Metropolis correction."""
    z0 = Point(q, draw_momentum(rng, inv_m), logp, grad)
    h0 = hamiltonian(z0, inv_m)
    z = z0
    for _ in range(num_steps):
        z = leapfrog(z, eps, inv_m, f)
    h = hamiltonian(z, inv_m)
    log_ratio = h0 - h
    accept_stat = 1.0 if log_ratio > 0 else math.exp(log_ratio)
    accept = rng.uniform() < accept_stat
    stats = {"accept_stat": accept_stat, "n_leapfrog": float(num_steps), "tree_depth": 0.0,
             "divergent": float(h - h0 > MAX_DELTA_H), "energy": h if accept else h0, "step_size": eps}
    if accept:
        return Transition(z.q, z.logp, z.grad, stats)
    return Transition(q, logp, grad, stats)


class Sampler:
    """Configuration for one MCMC algorithm; ``chain()`` makes the per-chain state."""

    name = "sampler"

    def chain(self, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> Any:
        raise NotImplementedError


class _HMCChain:
    def __init__(self, cfg: NUTS | HMC, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> None:
        self.cfg, self.f, self.rng = cfg, f, rng
        self.q = q0
        self.logp, self.grad = f(q0)
        self.num_warmup = num_warmup
        self.warmup = Warmup(num_warmup, len(q0), cfg.target_accept, adapt_metric=cfg.adapt_metric)
        self.eps = cfg.step_size if cfg.step_size else find_reasonable_step(self._point(), 1.0, self.warmup.inv_m, f, rng)
        self.warmup.da.restart(self.eps)
        self.i = 0

    def _point(self) -> Point:
        return Point(self.q, [0.0] * len(self.q), self.logp, self.grad)

    def step(self, on_point: Callable[[Point, bool], None] | None = None) -> dict[str, float]:
        inv_m = self.warmup.inv_m
        if isinstance(self.cfg, NUTS):
            t = nuts_transition(self.q, self.logp, self.grad, self.f, self.eps, inv_m, self.rng,
                                self.cfg.max_tree_depth, on_point)
        else:
            length = self.cfg.trajectory_length
            # Compare before dividing: an adapted step size can underflow to 0.
            steps = self.cfg.num_steps or (1000 if length >= 1000 * self.eps else max(1, round(length / self.eps)))
            t = hmc_transition(self.q, self.logp, self.grad, self.f, self.eps, inv_m, self.rng, steps)
        self.q, self.logp, self.grad = t.q, t.logp, t.grad
        if self.i < self.num_warmup and self.cfg.adapt_step_size:
            changed = self.warmup.after(self.i, self.q, t.stats["accept_stat"])
            self.eps = self.warmup.eps
            if changed:
                self.eps = find_reasonable_step(self._point(), self.eps, self.warmup.inv_m, self.f, self.rng)
                self.warmup.da.restart(self.eps)
        self.i += 1
        return t.stats


@dataclass
class NUTS(Sampler):
    """The No-U-Turn sampler with multinomial sampling and Stan's warm-up."""

    target_accept: float = 0.8
    max_tree_depth: int = 10
    step_size: float | None = None
    adapt_step_size: bool = True
    adapt_metric: bool = True
    name = "nuts"

    def chain(self, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> _HMCChain:
        return _HMCChain(self, f, q0, num_warmup, rng)


@dataclass
class HMC(Sampler):
    """Static-trajectory HMC with the same warm-up as NUTS."""

    trajectory_length: float = 2.0
    num_steps: int | None = None
    target_accept: float = 0.8
    step_size: float | None = None
    adapt_step_size: bool = True
    adapt_metric: bool = True
    name = "hmc"

    def chain(self, f: LogDensity, q0: list[float], num_warmup: int, rng: Rng) -> _HMCChain:
        return _HMCChain(self, f, q0, num_warmup, rng)
