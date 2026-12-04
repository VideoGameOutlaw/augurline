"""A two-component Gaussian mixture, assignments summed out with logsumexp.

The likelihood is symmetric under swapping the labels, so the posterior has
two mirror-image modes. Independent chains settle in different modes and
R-hat for the component means is large even though each chain is fine: that
is label switching, not a sampler bug. Ordering the means (mu2 = mu1 + gap
with gap > 0) removes the symmetry and the chains agree.
"""

import math

import augurline as al
from augurline.rng import Rng
from augurline.tensor import Tensor, stack


def simulate(n=60):
    rng = Rng("mixture")
    return [(-1.5 if rng.uniform() < 0.4 else 1.5) + 0.7 * rng.normal() for _ in range(n)]


def mixture_loglik(y, w, mu1, mu2, s):
    ys = Tensor(y).reshape(len(y), 1)
    locs = stack([mu1, mu2]).reshape(1, 2)
    comp = al.Normal(locs, s).log_prob(ys) + stack([w, 1.0 - w]).log().reshape(1, 2)
    return comp.logsumexp(-1).sum()


def exchangeable(y):
    w = al.sample("w", al.Beta(2.0, 2.0))
    mu1 = al.sample("mu1", al.Normal(0.0, 3.0))
    mu2 = al.sample("mu2", al.Normal(0.0, 3.0))
    s = al.sample("s", al.HalfNormal(2.0))
    al.factor("y", mixture_loglik(y, w, mu1, mu2, s))


def ordered(y):
    w = al.sample("w", al.Beta(2.0, 2.0))
    mu1 = al.sample("mu1", al.Normal(0.0, 3.0))
    gap = al.sample("gap", al.HalfNormal(3.0))
    mu2 = al.deterministic("mu2", mu1 + gap)
    s = al.sample("s", al.HalfNormal(2.0))
    al.factor("y", mixture_loglik(y, w, mu1, mu2, s))


if __name__ == "__main__":
    y = simulate()
    for name, model in [("exchangeable labels", exchangeable), ("ordered means", ordered)]:
        post = al.MCMC(al.NUTS(), 300, 300, 4, seed=21).run(model, y)
        means = [round(math.fsum(c) / len(c), 2) for c in post.chains("mu1")]
        print(f"{name}: per-chain mean of mu1 {means}, R-hat(mu1) {post.summary()['mu1']['rhat']:.2f}")
