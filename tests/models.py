"""Conjugate models with closed-form posteriors, shared by tests, benchmarks and the page recorder."""

from __future__ import annotations

import augurline as al
from augurline.tensor import Tensor

NORMAL_Y = [1.8, 0.4, 2.9, 1.1, 0.2, 1.6, 2.4, 0.9, 1.3, 2.0]


def normal_normal(y=NORMAL_Y):
    mu = al.sample("mu", al.Normal(0.0, 2.0))
    with al.plate("data", len(y)):
        al.sample("y", al.Normal(mu, 1.0), obs=y)


def normal_normal_truth(y=NORMAL_Y):
    prec = 1 / 4 + len(y)
    return sum(y) / prec, 1 / prec


def beta_binomial():
    p = al.sample("p", al.Beta(2.0, 3.0))
    al.sample("k", al.Binomial(20, p), obs=7.0)


def beta_binomial_truth():
    a, b = 9.0, 16.0
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


COUNTS = [3.0, 5.0, 2.0, 4.0, 6.0, 3.0, 1.0, 4.0]


def gamma_poisson():
    lam = al.sample("lam", al.Gamma(3.0, 1.0))
    with al.plate("data", len(COUNTS)):
        al.sample("y", al.Poisson(lam), obs=COUNTS)


def gamma_poisson_truth():
    a, b = 3.0 + sum(COUNTS), 1.0 + len(COUNTS)
    return a / b, a / b ** 2


CATS = [0.0, 1.0, 1.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 1.0, 0.0, 1.0]
ALPHA = [1.0, 2.0, 1.0]


def dirichlet_categorical():
    theta = al.sample("theta", al.Dirichlet(ALPHA))
    with al.plate("data", len(CATS)):
        al.sample("c", al.Categorical(theta), obs=CATS)


def dirichlet_categorical_truth(k):
    a = [ALPHA[i] + sum(1 for c in CATS if c == i) for i in range(3)]
    a0 = sum(a)
    return a[k] / a0, a[k] * (a0 - a[k]) / (a0 ** 2 * (a0 + 1))


X = [[1.0, 0.5], [1.0, 1.0], [1.0, 1.5], [1.0, 1.9], [1.0, 2.6], [1.0, 3.1]]
YREG = [-1.9, -1.2, 0.3, 0.6, 2.4, 3.1]
NOISE, PRIOR_SD = 0.5, 2.0


def regression():
    w = al.sample("w", al.Normal(Tensor([0.0, 0.0]), PRIOR_SD))
    mean = al.matmul(Tensor(X), w)
    with al.plate("data", len(YREG)):
        al.sample("y", al.Normal(mean, NOISE), obs=YREG)


def regression_truth():
    """Posterior N(m, S) with S = (I / s0^2 + X^T X / s^2)^-1, m = S X^T y / s^2."""
    P = [[(1 / PRIOR_SD ** 2 if i == j else 0.0) + sum(r[i] * r[j] for r in X) / NOISE ** 2 for j in range(2)]
         for i in range(2)]
    det = P[0][0] * P[1][1] - P[0][1] * P[1][0]
    S = [[P[1][1] / det, -P[0][1] / det], [-P[1][0] / det, P[0][0] / det]]
    b = [sum(r[i] * y for r, y in zip(X, YREG)) / NOISE ** 2 for i in range(2)]
    m = [S[i][0] * b[0] + S[i][1] * b[1] for i in range(2)]
    return m, S, P
