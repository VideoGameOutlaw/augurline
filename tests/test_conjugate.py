"""Posterior means and variances against closed forms, with tolerances from the Monte Carlo standard error."""

import math

import models as M
import pytest

import augurline as al
from augurline import diagnostics as D

K = 4.5  # standard errors; a correct sampler fails one check with probability about 7e-6


def check(post, name, index, mean, var):
    chains = post.chains(name, index)
    flat = [v for c in chains for v in c]
    m = math.fsum(flat) / len(flat)
    v = math.fsum((x - m) ** 2 for x in flat) / (len(flat) - 1)
    assert abs(m - mean) < K * D.mcse_mean(chains), (name, m, mean, D.mcse_mean(chains))
    assert abs(v - var) < K * D.mcse_var(chains), (name, v, var, D.mcse_var(chains))
    assert D.rhat(chains) < 1.02
    assert D.ess_bulk(chains) > 100


def run(sampler, model, seed=1, warmup=300, samples=500):
    return al.MCMC(sampler, warmup, samples, 4, seed=seed).run(model)


@pytest.mark.parametrize("sampler", [al.NUTS(), al.HMC(trajectory_length=1.5)], ids=["nuts", "hmc"])
def test_normal_normal(sampler):
    post = run(sampler, M.normal_normal)
    check(post, "mu", 0, *M.normal_normal_truth())
    assert post.num_divergent() == 0


@pytest.mark.parametrize("sampler", [al.NUTS(), al.RandomWalk()], ids=["nuts", "rwm"])
def test_beta_binomial(sampler):
    post = run(sampler, M.beta_binomial, samples=500 if isinstance(sampler, al.NUTS) else 1500)
    check(post, "p", 0, *M.beta_binomial_truth())


@pytest.mark.parametrize("sampler", [al.NUTS(), al.HMC(trajectory_length=1.5)], ids=["nuts", "hmc"])
def test_gamma_poisson(sampler):
    post = run(sampler, M.gamma_poisson)
    check(post, "lam", 0, *M.gamma_poisson_truth())


def test_dirichlet_categorical():
    post = run(al.NUTS(), M.dirichlet_categorical)
    for k in range(3):
        check(post, "theta", k, *M.dirichlet_categorical_truth(k))


def test_regression_with_known_noise():
    post = run(al.NUTS(), M.regression)
    m, S, _ = M.regression_truth()
    for i in range(2):
        check(post, "w", i, m[i], S[i][i])
    w0, w1 = post.flat("w", 0), post.flat("w", 1)
    n = len(w0)
    a, b = math.fsum(w0) / n, math.fsum(w1) / n
    cov = math.fsum((x - a) * (y - b) for x, y in zip(w0, w1)) / (n - 1)
    corr = S[0][1] / math.sqrt(S[0][0] * S[1][1])
    assert abs(cov / math.sqrt(S[0][0] * S[1][1]) - corr) < 0.1
