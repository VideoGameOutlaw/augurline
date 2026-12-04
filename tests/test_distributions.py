import math

import pytest

import augurline as al
from augurline.rng import Rng
from augurline.tensor import Tensor


def integrate(f, lo, hi, n=20000):
    """Composite Simpson's rule."""
    h = (hi - lo) / n
    s = f(lo) + f(hi)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * f(lo + i * h)
    return s * h / 3


def density(dist):
    return lambda x: math.exp(dist.log_prob(x).item())


@pytest.mark.parametrize("dist, lo, hi", [
    (al.Normal(0.3, 1.7), -15, 15),
    (al.HalfNormal(2.0), 0, 20),
    (al.LogNormal(0.2, 0.5), 1e-9, 30),
    (al.Exponential(1.5), 0, 40),
    (al.Gamma(2.5, 1.5), 0, 40),
    (al.Gamma(0.8, 2.0), 0, 40),
    (al.Beta(2.0, 3.5), 0, 1),
    (al.StudentT(5.0, 1.0, 2.0), -400, 400),
])
def test_continuous_densities_integrate_to_one(dist, lo, hi):
    f = density(dist)
    if isinstance(dist, al.Gamma) and dist.params[0].item() < 1:
        # Integrable singularity at 0: substitute x = e^s so the integrand is smooth.
        assert abs(integrate(lambda s: f(math.exp(s)) * math.exp(s), -60.0, math.log(hi)) - 1.0) < 1e-6
        return
    assert abs(integrate(f, lo, hi) - 1.0) < 1e-6


def test_cauchy_density_and_cdf():
    d = al.Cauchy(1.0, 2.0)
    # P(|x - 1| < 2) = 1/2 for a Cauchy with scale 2.
    assert abs(integrate(density(d), -1.0, 3.0) - 0.5) < 1e-9


@pytest.mark.parametrize("dist, support", [
    (al.Bernoulli(0.3), [0, 1]),
    (al.Bernoulli(logits=-0.7), [0, 1]),
    (al.Binomial(12, 0.35), range(13)),
    (al.Poisson(3.7), range(60)),
    (al.Categorical([0.2, 0.5, 0.3]), range(3)),
    (al.Categorical(logits=[0.1, -2.0, 1.3, 0.0]), range(4)),
])
def test_discrete_masses_sum_to_one(dist, support):
    total = math.fsum(math.exp(dist.log_prob(float(k)).item()) for k in support)
    assert abs(total - 1.0) < 1e-12


def test_closed_form_log_densities():
    assert abs(al.Normal(1.0, 2.0).log_prob(0.0).item() - (-0.125 - math.log(2.0) - 0.5 * math.log(2 * math.pi))) < 1e-14
    assert abs(al.Gamma(2.0, 3.0).log_prob(0.5).item() - math.log(9 * 0.5 * math.exp(-1.5))) < 1e-14
    assert abs(al.Beta(2.0, 3.0).log_prob(0.25).item() - math.log(12 * 0.25 * 0.75 ** 2)) < 1e-14
    assert abs(al.Poisson(2.0).log_prob(3.0).item() - math.log(math.exp(-2.0) * 8 / 6)) < 1e-14
    assert abs(al.Binomial(5, 0.4).log_prob(2.0).item() - math.log(10 * 0.16 * 0.216)) < 1e-14
    assert abs(al.Binomial(5, 0.0).log_prob(0.0).item()) < 1e-14
    d = al.Dirichlet([2.0, 3.0, 4.0])
    x = [0.2, 0.3, 0.5]
    want = math.log(math.gamma(9.0) / (math.gamma(2) * math.gamma(3) * math.gamma(4))) + math.log(0.2 * 0.09 * 0.125)
    assert abs(d.log_prob(x).item() - want) < 1e-12
    cov = [[2.0, 0.6], [0.6, 1.0]]
    mvn = al.MultivariateNormal([1.0, -1.0], covariance=cov)
    det = 2.0 - 0.36
    inv = [[1.0 / det, -0.6 / det], [-0.6 / det, 2.0 / det]]
    v = [0.5, 0.2]
    dv = [v[0] - 1.0, v[1] + 1.0]
    quad = sum(dv[i] * inv[i][j] * dv[j] for i in range(2) for j in range(2))
    assert abs(mvn.log_prob(v).item() - (-0.5 * quad - 0.5 * math.log(det) - math.log(2 * math.pi))) < 1e-12


def test_dirichlet_density_integrates_on_the_2_simplex():
    d = al.Dirichlet([1.5, 2.0, 3.0])
    n = 300
    h = 1.0 / n
    total = 0.0
    for i in range(n):
        for j in range(n - i):
            a, b = (i + 1 / 3) * h, (j + 1 / 3) * h
            if a + b < 1:
                total += math.exp(d.log_prob([a, b, 1 - a - b]).item()) * h * h / 2
            a, b = (i + 2 / 3) * h, (j + 2 / 3) * h
            if a + b < 1:
                total += math.exp(d.log_prob([a, b, 1 - a - b]).item()) * h * h / 2
    assert abs(total - 1.0) < 5e-3


def moments(xs):
    m = math.fsum(xs) / len(xs)
    v = math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)
    return m, v


@pytest.mark.parametrize("dist, mean, var", [
    (al.Normal(1.0, 2.0), 1.0, 4.0),
    (al.HalfNormal(1.5), 1.5 * math.sqrt(2 / math.pi), 2.25 * (1 - 2 / math.pi)),
    (al.Exponential(2.0), 0.5, 0.25),
    (al.Gamma(3.0, 2.0), 1.5, 0.75),
    (al.Gamma(0.3, 1.0), 0.3, 0.3),
    (al.Gamma(0.05, 2.0), 0.025, 0.0125),
    (al.Beta(0.5, 2.0), 0.2, 0.2 * 0.8 / 3.5),
    (al.LogNormal(0.0, 0.5), math.exp(0.125), (math.exp(0.25) - 1) * math.exp(0.25)),
    (al.StudentT(7.0, 0.0, 1.0), 0.0, 7.0 / 5.0),
    (al.Bernoulli(0.3), 0.3, 0.21),
    (al.Binomial(10, 0.25), 2.5, 1.875),
    (al.Poisson(4.0), 4.0, 4.0),
    (al.Poisson(37.5), 37.5, 37.5),
    (al.Categorical([0.1, 0.6, 0.3]), 1.2, 0.36),
])
def test_sampler_moments(dist, mean, var):
    n = 20000
    xs = dist.sample(Rng(f"moments:{type(dist).__name__}:{mean}"), (n,)).data
    m, v = moments(xs)
    # Five standard errors for the mean; for the variance use the sample fourth moment.
    m4 = math.fsum((x - m) ** 4 for x in xs) / n
    assert abs(m - mean) < 5 * math.sqrt(var / n)
    assert abs(v - var) < 5 * math.sqrt(max(m4 - v * v, 1e-300) / n)


def test_small_shape_gamma_has_the_right_distribution():
    """Shape < 1 needs the U^(1/a) boost; check the whole CDF, not just moments."""
    a = 0.4
    xs = sorted(al.Gamma(a, 1.0).sample(Rng("gamma-ks"), (4000,)).data)
    n = len(xs)
    # P(X <= x) for small x is about x^a / Gamma(a + 1); compare at a few quantiles via the incomplete gamma.
    from augurline.special import gammainc_upper
    d = max(abs((i + 1) / n - (1 - gammainc_upper(a, x))) for i, x in enumerate(xs))
    assert d < 1.63 / math.sqrt(n)  # Kolmogorov-Smirnov at the 1% level


def test_dirichlet_and_mvn_sample_moments():
    alpha = [1.0, 2.0, 5.0]
    xs = al.Dirichlet(alpha).sample(Rng("dir"), (6000,))
    rows = xs.tolist()
    for k in range(3):
        m, v = moments([r[k] for r in rows])
        a0 = sum(alpha)
        assert abs(m - alpha[k] / a0) < 5 * math.sqrt(v / len(rows))
    mvn = al.MultivariateNormal([0.0, 1.0], covariance=[[1.0, 0.8], [0.8, 2.0]])
    rows = mvn.sample(Rng("mvn"), (8000,)).tolist()
    c = math.fsum(r[0] * (r[1] - 1.0) for r in rows) / len(rows)
    assert abs(c - 0.8) < 0.06


def test_lkj_cholesky_sampler_matches_the_known_marginal():
    """An off-diagonal LKJ(eta) correlation in dimension K is 2 Beta(b, b) - 1 with b = eta - 1 + K / 2."""
    for K, eta in [(3, 1.0), (4, 2.0)]:
        Ls = al.LKJCholesky(K, eta).sample(Rng(f"lkj{K}"), (6000,)).tolist()
        r = [sum(L[K - 1][k] * L[1][k] for k in range(K)) for L in Ls]
        b = eta - 1 + K / 2
        want_var = 1.0 / (2 * b + 1)
        m, v = moments(r)
        assert abs(m) < 5 * math.sqrt(want_var / len(r))
        assert abs(v - want_var) < 0.1 * want_var
        for L in Ls[:50]:
            for i in range(K):
                assert abs(sum(x * x for x in L[i]) - 1.0) < 1e-12


def test_batches_broadcast():
    d = al.Normal(Tensor([0.0, 1.0, 2.0]), 1.0)
    assert d.batch_shape == (3,)
    assert d.sample(Rng(1), (4,)).shape == (4, 3)
    lp = d.log_prob(Tensor([[0.0], [1.0]]))
    assert lp.shape == (2, 3)
    assert abs(lp.data[0] - al.Normal(0.0, 1.0).log_prob(0.0).item()) < 1e-15
    assert al.Categorical([[0.5, 0.5], [0.9, 0.1]]).log_prob(Tensor([1.0, 0.0])).shape == (2,)
