"""Hierarchical logistic regression: group intercepts share a population, one slope; NUTS and ADVI compared."""

import math

import augurline as al
from augurline.rng import Rng
from augurline.tensor import Tensor

GROUPS, PER_GROUP = 5, 12


def simulate(seed=3):
    rng = Rng(f"logistic:{seed}")
    alpha = [0.5 + 1.0 * rng.normal() for _ in range(GROUPS)]
    beta = 1.2
    g, x, y = [], [], []
    for j in range(GROUPS):
        for _ in range(PER_GROUP):
            xi = rng.normal()
            p = 1 / (1 + math.exp(-(alpha[j] + beta * xi)))
            g.append(j)
            x.append(xi)
            y.append(1.0 if rng.uniform() < p else 0.0)
    return g, x, y


def model(g, x, y):
    mu = al.sample("mu", al.Normal(0.0, 2.0))
    sd = al.sample("sd", al.HalfNormal(1.0))
    beta = al.sample("beta", al.Normal(0.0, 2.0))
    with al.plate("groups", GROUPS):
        z = al.sample("z", al.Normal(0.0, 1.0))
    alpha = al.deterministic("alpha", mu + sd * z)
    onehot = Tensor([[1.0 if gi == j else 0.0 for j in range(GROUPS)] for gi in g])
    logits = al.matmul(onehot, alpha) + beta * Tensor(x)
    with al.plate("data", len(y)):
        al.sample("y", al.Bernoulli(logits=logits), obs=y)


if __name__ == "__main__":
    data = simulate()
    post = al.MCMC(al.NUTS(), 400, 400, 4, seed=2).run(model, *data)
    print(post.table())
    print(f"divergences {post.num_divergent()}, {post.grad_evals / post.seconds:.0f} gradient evaluations/s")
    vi = al.advi(model, *data, num_steps=1500, seed=1)
    means = {s.name: [round(v, 2) for v in vi.mean[s.start:s.stop]] for s in vi.potential.sites}
    print("mean-field ADVI, means in unconstrained space (sd is on the log scale):", means)
