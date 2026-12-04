"""Properties of the integrator and the warm-up that hold exactly or nearly so."""

import math

import models as M

import augurline as al
from augurline.infer.hmc import Point, hamiltonian, leapfrog, metric_windows


def gauss(q):
    return -0.5 * (q[0] ** 2 + 4.0 * q[1] ** 2), [-q[0], -4.0 * q[1]]


def energy_error(eps, steps):
    lp, g = gauss([1.0, 0.5])
    z = Point([1.0, 0.5], [0.3, -0.8], lp, g)
    inv_m = [1.0, 1.0]
    h0 = hamiltonian(z, inv_m)
    for _ in range(steps):
        z = leapfrog(z, eps, inv_m, gauss)
    return abs(hamiltonian(z, inv_m) - h0)


def test_leapfrog_energy_error_is_second_order():
    e1 = energy_error(0.1, 10)
    e2 = energy_error(0.05, 20)
    assert 3.6 < e1 / e2 < 4.4


def test_leapfrog_is_reversible():
    lp, g = gauss([1.0, 0.5])
    z = Point([1.0, 0.5], [0.3, -0.8], lp, g)
    for _ in range(7):
        z = leapfrog(z, 0.2, [1.0, 1.0], gauss)
    z = Point(z.q, [-p for p in z.p], z.logp, z.grad)
    for _ in range(7):
        z = leapfrog(z, 0.2, [1.0, 1.0], gauss)
    assert max(abs(a - b) for a, b in zip(z.q, [1.0, 0.5])) < 1e-12


def test_windows_follow_stan():
    assert metric_windows(1000) == [(75, 100), (100, 150), (150, 250), (250, 450), (450, 950)]
    assert metric_windows(150) == [(75, 100)]
    assert metric_windows(100) == [(15, 90)]
    assert metric_windows(10) == []


def mean_accept(target=None):
    sampler = al.NUTS() if target is None else al.NUTS(target_accept=target)
    post = al.MCMC(sampler, 400, 400, 2, seed=3).run(M.normal_normal)
    acc = [a for c in post.stat("accept_stat") for a in c]
    return math.fsum(acc) / len(acc)


def test_step_size_adaptation_reaches_the_target():
    # Dual averaging aims the warm-up average at the target; with the final averaged
    # step size the realised mean lands at or somewhat above it, as in Stan.
    default = mean_accept()
    assert 0.8 <= default < 0.98, default
    low = mean_accept(0.6)
    assert 0.55 < low < 0.75 and low < default - 0.15


def test_metric_adapts_to_posterior_scale():
    pot = al.Potential(M.regression)
    rng = al.Rng(7)
    chain = al.NUTS().chain(pot.logp_and_grad, pot.initial_point(rng), 500, rng)
    for _ in range(500):
        chain.step()
    _, S, _ = M.regression_truth()
    for i in range(2):
        assert 0.6 < chain.warmup.inv_m[i] / S[i][i] < 1.6


def test_funnel_centred_parameterisation_diverges():
    def funnel():
        v = al.sample("v", al.Normal(0.0, 3.0))
        al.sample("x", al.Normal(0.0, (v / 2.0).exp()))

    post = al.MCMC(al.NUTS(), 300, 300, 2, seed=5).run(funnel)
    assert post.num_divergent() > 0
