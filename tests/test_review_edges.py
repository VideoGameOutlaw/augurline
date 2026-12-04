"""Edge cases found in review: boundary parameters, degenerate input, and the
checks that only a sampler run on the prior can make."""

import math

import pytest
from util import gradcheck, jacobian, log_abs_det

import augurline as al
from augurline import diagnostics as D
from augurline import special
from augurline import transforms as T
from augurline.infer.hmc import nuts_transition
from augurline.infer.smc import particle_filter
from augurline.rng import Rng
from augurline.tensor import Tensor, cholesky

# ---------------------------------------------------------------- distributions


def test_bernoulli_and_binomial_at_probability_zero_and_one():
    for p, x, want in [(0.0, 0.0, 0.0), (0.0, 1.0, -math.inf), (1.0, 1.0, 0.0), (1.0, 0.0, -math.inf)]:
        assert al.Bernoulli(p).log_prob(x).item() == want, (p, x)
    assert al.Binomial(5, 1.0).log_prob(5.0).item() == pytest.approx(0.0, abs=1e-14)
    assert al.Binomial(0, 1.0).log_prob(1.0).item() == -math.inf
    assert al.Binomial(3, 0.0).log_prob(4.0).item() == -math.inf
    assert al.Binomial(0, 0.3).log_prob(0.0).item() == pytest.approx(0.0, abs=1e-14)
    # Enumeration over a model with a deterministic branch must not produce nan weights.

    def model():
        z = al.sample("z", al.Bernoulli(0.5))
        al.sample("y", al.Bernoulli(z * 1.0), obs=1.0)

    assert al.enumerate_posterior(model).marginal("z") == {0.0: 0.0, 1.0: 1.0}


def test_bernoulli_gradient_is_unchanged_inside_the_interval():
    p = Tensor([0.3], (1,), requires_grad=True)
    al.Bernoulli(p).log_prob(Tensor([1.0], (1,))).sum().backward()
    assert p.grad == pytest.approx([1 / 0.3])


def test_beta_and_dirichlet_samplers_survive_tiny_concentrations():
    r = Rng("tiny")
    xs = al.Beta(1e-3, 1e-3).sample(r, (2000,)).data
    assert all(0.0 <= x <= 1.0 for x in xs)
    assert 0.45 < sum(x > 0.5 for x in xs) / len(xs) < 0.55  # symmetric, mass at both ends
    rows = al.Dirichlet([1e-3, 1e-3, 1e-3]).sample(r, (500,)).tolist()
    assert all(abs(math.fsum(row) - 1.0) < 1e-12 and min(row) >= 0.0 for row in rows)


@pytest.mark.parametrize("a, b", [(0.3, 0.6), (0.5, 2.0)])
def test_small_shape_beta_moments(a, b):
    xs = al.Beta(a, b).sample(Rng(f"beta{a}"), (20000,)).data
    m = math.fsum(xs) / len(xs)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    assert abs(m - a / (a + b)) < 5 * math.sqrt(var / len(xs))


@pytest.mark.parametrize("df", [0.5, 30.0, 1e6, 1e12])
def test_student_t_with_extreme_degrees_of_freedom(df):
    lp = al.StudentT(df).log_prob(1.0).item()
    want = (math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi)
            - (df + 1) / 2 * math.log1p(1.0 / df))
    if df > 1e5:
        # math.lgamma cancels catastrophically here too; the limit is the normal density.
        want = -0.5 - 0.5 * math.log(2 * math.pi) - 0.5 / df
    assert lp == pytest.approx(want, abs=1e-11)


def test_student_t_gradient_in_df_on_both_sides_of_the_series_switch():
    x = Tensor([0.7, -2.0], (2,))
    gradcheck(lambda v: al.StudentT(v, 0.3, 1.2).log_prob(x), [3.0, 50.0])
    # The series branch joins the direct difference continuously, in value and slope.
    for xx in (1e3, 1e3 * (1 + 1e-12)):
        assert abs(special.lgamma_half_shift(xx) - (math.lgamma(xx + 0.5) - math.lgamma(xx))) < 5e-12
        assert special.lgamma_half_shift_grad(xx) == pytest.approx(
            special.digamma(xx + 0.5) - special.digamma(xx), rel=1e-9)


def test_lgamma_and_digamma_near_negative_poles():
    for x in [-5.998, -2.0000001, -10.5, -0.999999, -30.25]:
        assert special.lgamma(x) == pytest.approx(math.lgamma(x), rel=2e-14, abs=1e-14)
        # Reference without reflection: recur up to a positive argument.
        k = math.ceil(-x) + 1
        want = special.digamma(x + k) - math.fsum(1.0 / (x + j) for j in range(k))
        assert special.digamma(x) == pytest.approx(want, rel=1e-12)

# ---------------------------------------------------------------- transforms


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_stick_breaking_jacobian_for_every_small_k(k):
    tf = T.StickBreaking()
    r = Rng(f"sb{k}")
    u = [2.0 * r.normal() for _ in range(k - 1)]
    x, ld = tf.forward(Tensor(u, (k - 1,)))
    assert abs(math.fsum(x.data) - 1.0) < 1e-14 and min(x.data) > 0.0
    J = jacobian(lambda v: tf.forward(Tensor(v, (k - 1,)))[0].data[:-1], u)
    assert abs(ld.item() - log_abs_det(J)) < 1e-6


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_corr_cholesky_gives_positive_definite_unit_diagonal_correlations(k):
    tf = T.CorrCholeskyTransform()
    r = Rng(f"cc{k}")
    m = k * (k - 1) // 2
    for _ in range(5):
        u = [1.5 * r.normal() for _ in range(m)]
        L, ld = tf.forward(Tensor(u, (m,)))
        rows = L.tolist()
        C = [[math.fsum(rows[i][t] * rows[j][t] for t in range(k)) for j in range(k)] for i in range(k)]
        for i in range(k):
            assert abs(C[i][i] - 1.0) < 1e-12 and rows[i][i] > 0.0
        cholesky(C)  # raises unless positive definite
        free = [(i, j) for i in range(1, k) for j in range(i)]
        J = jacobian(lambda v: [tf.forward(Tensor(v, (m,)))[0].data[i * k + j] for i, j in free], u)
        assert abs(ld.item() - log_abs_det(J)) < 1e-6


def constrained_prior():
    al.sample("hn", al.HalfNormal(1.5))
    al.sample("ln", al.LogNormal(0.3, 0.5))
    al.sample("ex", al.Exponential(2.0))
    al.sample("ga", al.Gamma(0.7, 2.0))
    al.sample("be", al.Beta(0.5, 0.8))
    al.sample("di", al.Dirichlet([0.7, 1.5, 2.0, 3.0]))
    al.sample("lkj", al.LKJCholesky(3, 2.0))


def test_nuts_on_the_unconstrained_prior_recovers_every_constrained_prior():
    """A wrong log-Jacobian anywhere shows up as wrong prior moments."""
    post = al.MCMC(al.NUTS(), 200, 600, 2, seed=4).run(constrained_prior)
    a = [0.7, 1.5, 2.0, 3.0]
    a0 = sum(a)
    want = {
        ("hn", 0): (1.5 * math.sqrt(2 / math.pi), 2.25 * (1 - 2 / math.pi)),
        ("ln", 0): (math.exp(0.425), (math.exp(0.25) - 1) * math.exp(0.85)),
        ("ex", 0): (0.5, 0.25),
        ("ga", 0): (0.35, 0.175),
        ("be", 0): (0.5 / 1.3, 0.4 / (1.3 ** 2 * 2.3)),
        # Off-diagonal LKJ(2) correlations in 3-D: mean 0, variance 1 / (2 eta + K - 1).
        ("lkj", 3): (0.0, 1 / 6),
        ("lkj", 6): (0.0, 1 / 6),
    }
    for i in range(4):
        want[("di", i)] = (a[i] / a0, a[i] * (a0 - a[i]) / (a0 * a0 * (a0 + 1)))
    for (name, i), (mean, var) in want.items():
        ch = post.chains(name, i)
        flat = [v for c in ch for v in c]
        m = math.fsum(flat) / len(flat)
        v = math.fsum((x - m) ** 2 for x in flat) / (len(flat) - 1)
        assert abs(m - mean) < 4.5 * D.mcse_mean(ch), (name, i, m, mean)
        assert abs(v - var) < 4.5 * D.mcse_var(ch), (name, i, v, var)

# ---------------------------------------------------------------- samplers


def test_one_nuts_transition_leaves_the_target_invariant():
    """Start from exact draws of a correlated Gaussian, take one NUTS transition each with a
    mismatched metric and a large step: the output must still be exact draws (detailed balance
    of the tree building, the multinomial choice and all the U-turn checks)."""
    rho, s2 = 0.9, 4.0
    c = rho * math.sqrt(s2)
    det = s2 - c * c
    p11, p12, p22 = s2 / det, -c / det, 1.0 / det  # the precision matrix

    def logp(q):
        x, y = q
        gx, gy = -(p11 * x + p12 * y), -(p12 * x + p22 * y)
        return 0.5 * (x * gx + y * gy), [gx, gy]

    r = Rng("invariance")
    xs, ys, depths = [], [], []
    for _ in range(6000):
        z1, z2 = r.normal(), r.normal()
        q = [z1, math.sqrt(s2) * (rho * z1 + math.sqrt(1 - rho * rho) * z2)]
        lp, g = logp(q)
        t = nuts_transition(q, lp, g, logp, 0.9, [1.0, 0.5], r, max_depth=6)
        xs.append(t.q[0])
        ys.append(t.q[1])
        depths.append(t.stats["tree_depth"])
    n = len(xs)
    assert max(depths) >= 3  # the U-turn checks did real work
    for vals, var in [(xs, 1.0), (ys, s2)]:
        m = math.fsum(vals) / n
        v = math.fsum(x * x for x in vals) / n
        assert abs(m) < 4.5 * math.sqrt(var / n)
        assert abs(v - var) < 4.5 * var * math.sqrt(2.0 / n)
    cov = math.fsum(x * y for x, y in zip(xs, ys)) / n
    assert abs(cov - c) < 4.5 * math.sqrt((s2 + c * c) / n)


def test_initial_values_with_zero_density_are_rejected():
    def model():
        mu = al.sample("mu", al.Normal(0.0, 1.0))
        al.factor("cut", -math.inf if mu.item() > 5.0 else 0.0)

    for sampler in (al.NUTS(), al.HMC(), al.RandomWalk()):
        with pytest.raises(ValueError, match="initial values"):
            al.MCMC(sampler, 5, 5, 1).run(model, init={"mu": 6.0})


def test_advi_refuses_a_model_whose_density_is_never_finite():
    def broken():
        mu = al.sample("mu", al.Normal(0.0, 1.0))
        al.sample("y", al.Normal(mu, 0.0), obs=1.0)  # zero scale: log density nan or -inf

    with pytest.raises(RuntimeError, match="never finite"):
        al.advi(broken, num_steps=20)


def test_hmc_survives_a_step_size_that_underflows():
    from augurline.infer.hmc import HMC

    pot = al.Potential(lambda: al.sample("x", al.Normal(0.0, 1.0)))
    rng = Rng("tiny-eps")
    chain = HMC(step_size=1e-3).chain(pot.logp_and_grad, [0.1], 0, rng)
    chain.eps = 0.0
    assert chain.step()["n_leapfrog"] == 1000.0


def test_particle_filter_handles_an_outlier_and_reports_total_collapse():
    ys = [0.0, 1e4, 0.5]
    res = particle_filter(lambda: al.Normal(0.0, 1.0), lambda xs, t: al.Normal(xs, 1.0),
                          lambda xs, t: al.Normal(xs, 0.5), ys, num_particles=50)
    assert math.isfinite(res.log_evidence) and res.log_evidence < -1e7
    with pytest.raises(RuntimeError, match="zero"):
        particle_filter(lambda: al.Normal(0.0, 1.0), lambda xs, t: al.Normal(xs, 1.0),
                        lambda xs, t: al.Normal(xs, 0.0),
                        [7.0], num_particles=20)

# ---------------------------------------------------------------- diagnostics


def test_ess_tail_is_nan_when_an_indicator_is_degenerate():
    assert math.isnan(D.ess_tail([[1.0] * 10, [2.0] * 10]))
