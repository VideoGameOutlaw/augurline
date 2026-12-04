"""Simulation-based calibration: correct samplers give uniform ranks, broken ones do not."""

import math

import pytest

import augurline as al


def nn_model():
    mu = al.sample("mu", al.Normal(0.0, 1.0))
    with al.plate("data", 4):
        al.sample("y", al.Normal(mu, 1.0))


def exact_fit(scale=1.0, L=19):
    def fit(model, data, rng):
        y = data["y"].data
        prec = 1.0 + len(y)
        m, s = sum(y) / prec, math.sqrt(1 / prec) * scale
        return {"mu": [m + s * rng.normal() for _ in range(L)]}
    return fit


def test_exact_posterior_draws_are_uniform():
    res = al.run_sbc(nn_model, ["y"], ["mu"], exact_fit(), num_replicates=400, num_draws=19, bins=10)
    assert res.chi_square("mu")[1] > 0.001
    assert len(res.ranks["mu"]) == 400 and max(res.ranks["mu"]) <= 19


def test_overconfident_posterior_is_caught():
    res = al.run_sbc(nn_model, ["y"], ["mu"], exact_fit(scale=0.7), num_replicates=400, num_draws=19, bins=10)
    assert res.chi_square("mu")[1] < 0.001


def scale_model():
    s = al.sample("s", al.HalfNormal(1.0))
    with al.plate("data", 3):
        al.sample("y", al.Normal(0.0, s))


def nuts_fit(jacobian=True, L=9, thin=4):
    def fit(model, data, rng):
        pot = al.Potential(model, data=data, jacobian=jacobian)
        post = al.MCMC(al.NUTS(), 100, L, 1, seed=rng.randbelow(2**31), thin=thin).run(model, potential=pot)
        return {"s": post.flat("s")}
    return fit


def test_nuts_is_calibrated_and_a_missing_jacobian_is_caught():
    good = al.run_sbc(scale_model, ["y"], ["s"], nuts_fit(), num_replicates=80, num_draws=9, bins=5)
    bad = al.run_sbc(scale_model, ["y"], ["s"], nuts_fit(jacobian=False), num_replicates=80, num_draws=9, bins=5)
    assert good.chi_square("s")[1] > 0.001
    assert bad.chi_square("s")[1] < 0.001


@pytest.mark.slow
@pytest.mark.parametrize("sampler", ["nuts", "hmc", "rwm"])
def test_sbc_many_models_and_samplers(sampler):
    import models as M  # noqa: F401  (keeps the import path symmetrical with other tests)

    def hier():
        # Non-centred: the centred version fails SBC for tau (the funnel's neck is never
        # reached with this short warm-up), which is the model's fault, not the sampler's.
        mu = al.sample("mu", al.Normal(0.0, 1.0))
        tau = al.sample("tau", al.HalfNormal(1.0))
        with al.plate("groups", 3):
            z = al.sample("z", al.Normal(0.0, 1.0))
            al.sample("y", al.Normal(mu + tau * z, 1.0))

    def beta_bern():
        p = al.sample("p", al.Beta(2.0, 2.0))
        with al.plate("data", 6):
            al.sample("y", al.Bernoulli(p))

    make = {"nuts": al.NUTS, "hmc": lambda: al.HMC(trajectory_length=1.5), "rwm": al.RandomWalk}[sampler]
    thin = 20 if sampler == "rwm" else 5

    def fit_for(names):
        def fit(model, data, rng):
            post = al.MCMC(make(), 200, 19, 1, seed=rng.randbelow(2**31), thin=thin).run(model, data=data)
            return {n: post.flat(n) for n in names}
        return fit

    for model, obs, names in [(hier, ["y"], ["mu", "tau"]), (beta_bern, ["y"], ["p"])]:
        res = al.run_sbc(model, obs, names, fit_for(names), num_replicates=200, num_draws=19, bins=10)
        for n in names:
            assert res.chi_square(n)[1] > 1e-4, (sampler, n, res.histogram(n))
