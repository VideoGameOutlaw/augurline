"""Particle filters: a local-level model checked against the exact Kalman filter, then stochastic volatility."""

import math

import augurline as al
from augurline.rng import Rng


def local_level(T=100, q=0.2, r=1.0):
    rng = Rng("local-level")
    x, ys = 0.0, []
    for _ in range(T):
        x += math.sqrt(q) * rng.normal()
        ys.append(x + math.sqrt(r) * rng.normal())
    return ys


def stochastic_volatility(T=150, mu=-1.0, phi=0.95, sigma=0.25):
    rng = Rng("sv")
    h, ys = mu, []
    for _ in range(T):
        h = mu + phi * (h - mu) + sigma * rng.normal()
        ys.append(math.exp(h / 2) * rng.normal())
    return ys


if __name__ == "__main__":
    q, r = 0.2, 1.0
    ys = local_level(q=q, r=r)
    kf = al.kalman_local_level(ys, 0.0, 1.0, q, r)
    print(f"local level, T={len(ys)}: Kalman log evidence {kf.log_evidence:.3f}")
    for n in (100, 1000, 4000):
        pf = al.particle_filter(lambda: al.Normal(0.0, 1.0), lambda xs, t: al.Normal(xs, math.sqrt(q)),
                                lambda xs, t: al.Normal(xs, math.sqrt(r)), ys, num_particles=n, seed=1)
        err = max(abs(a - b) for a, b in zip(pf.means, kf.means))
        print(f"  {n:5d} particles: log evidence {pf.log_evidence:.3f}, max |filtered mean error| {err:.3f},"
              f" resampled {pf.resamples} times")
    ys = stochastic_volatility()
    mu, phi, sigma = -1.0, 0.95, 0.25
    pf = al.particle_filter(lambda: al.Normal(mu, sigma / math.sqrt(1 - phi * phi)),
                            lambda hs, t: al.Normal(mu + phi * (hs - mu), sigma),
                            lambda hs, t: al.Normal(0.0, (hs / 2.0).exp()), ys, num_particles=1000, seed=2)
    print(f"stochastic volatility, T={len(ys)}: log evidence {pf.log_evidence:.3f};"
          f" filtered log-variance at the end {pf.means[-1]:.2f} +- {math.sqrt(pf.variances[-1]):.2f}")
