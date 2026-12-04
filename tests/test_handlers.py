import math

import pytest

import augurline as al
from augurline.handlers import log_joint


def model(n=3):
    a = al.sample("a", al.Normal(0.0, 1.0))
    s = al.sample("s", al.HalfNormal(1.0))
    al.deterministic("a2", a * 2.0)
    w = al.param("w", 0.5)
    with al.plate("data", n):
        al.sample("y", al.Normal(a * w, s), obs=[0.1, -0.2, 0.3][:n])
    al.factor("bonus", -1.5)


def test_trace_records_every_site_in_order():
    tr = al.trace(al.seed(model, rng=1)).get_trace()
    assert list(tr) == ["a", "s", "a2", "w", "y", "bonus"]
    assert tr["y"]["is_observed"] and not tr["a"]["is_observed"]
    assert tr["y"]["fn"].batch_shape == (3,)
    assert tr["a2"]["value"].item() == 2.0 * tr["a"]["value"].item()


def test_log_joint_is_the_sum_of_site_terms():
    tr = al.trace(al.substitute(model, data={"a": 0.5, "s": 2.0})).get_trace()
    want = (al.Normal(0, 1).log_prob(0.5).item() + al.HalfNormal(1.0).log_prob(2.0).item()
            + sum(al.Normal(0.25, 2.0).log_prob(y).item() for y in [0.1, -0.2, 0.3]) - 1.5)
    assert abs(log_joint(tr).item() - want) < 1e-12


def test_condition_marks_sites_observed():
    tr = al.trace(al.seed(al.condition(model, data={"a": 1.0}), rng=0)).get_trace()
    assert tr["a"]["is_observed"] and tr["a"]["value"].item() == 1.0


def test_scale_and_block():
    base = al.trace(al.substitute(model, data={"a": 0.5, "s": 2.0})).get_trace()
    scaled = al.trace(al.scale(al.substitute(model, data={"a": 0.5, "s": 2.0}), factor=2.0)).get_trace()
    assert abs(log_joint(scaled).item() - 2 * log_joint(base).item()) < 1e-12
    hidden = al.trace(al.block(al.seed(model, rng=0), hide=lambda m: m["name"] == "a")).get_trace()
    assert "a" not in hidden and "s" in hidden


def test_replay_reuses_latent_values():
    tr = al.trace(al.seed(model, rng=3)).get_trace()
    again = al.trace(al.seed(al.replay(model, guide_trace=tr), rng=99)).get_trace()
    assert again["a"]["value"].item() == tr["a"]["value"].item()


def test_nested_plates_take_separate_dims():
    def m():
        with al.plate("rows", 2), al.plate("cols", 3):
            return al.sample("z", al.Normal(0.0, 1.0))

    tr = al.trace(al.seed(m, rng=0)).get_trace()
    assert tr["z"]["value"].shape == (3, 2)


def test_seeded_runs_are_reproducible_and_errors_are_clear():
    a = al.trace(al.seed(model, rng=5)).get_trace()["a"]["value"].item()
    b = al.trace(al.seed(model, rng=5)).get_trace()["a"]["value"].item()
    assert a == b
    with pytest.raises(RuntimeError):
        al.trace(model).get_trace()
    with pytest.raises(ValueError):
        al.Potential(lambda: al.sample("k", al.Bernoulli(0.5)))


def test_potential_includes_the_jacobian():
    def m():
        al.sample("s", al.Exponential(1.0))

    pot = al.Potential(m)
    for u in [-1.0, 0.0, 2.0]:
        # density of u = log s is exp(-e^u) e^u
        assert abs(pot.logp([u]) - (-math.exp(u) + u)) < 1e-14
    assert abs(al.Potential(m, jacobian=False).logp([1.0]) + math.e) < 1e-14
