import math

import models as M

import augurline as al
from augurline.rng import Rng
from augurline.tensor import Tensor


def test_mean_field_advi_on_a_gaussian_posterior_is_exact():
    res = al.advi(M.normal_normal, num_steps=2000, seed=1)
    mean, var = M.normal_normal_truth()
    assert abs(res.mean[0] - mean) < 0.02 * math.sqrt(var)
    assert abs(res.scale_tril[0][0] ** 2 / var - 1) < 0.05


def test_full_rank_advi_recovers_the_covariance_and_mean_field_underestimates_it():
    m, S, P = M.regression_truth()
    fr = al.advi(M.regression, full_rank=True, num_steps=3000, seed=2)
    C = fr.covariance()
    for i in range(2):
        assert abs(fr.mean[i] - m[i]) < 0.05 * math.sqrt(S[i][i])
        for j in range(2):
            assert abs(C[i][j] - S[i][j]) < 0.08 * math.sqrt(S[i][i] * S[j][j])
    mf = al.advi(M.regression, num_steps=3000, seed=2)
    for i in range(2):
        # KL(q || p) for a Gaussian p gives q variances 1 / P_ii, smaller than S_ii when correlated.
        assert abs(mf.scale_tril[i][i] ** 2 * P[i][i] - 1) < 0.08
        assert mf.scale_tril[i][i] ** 2 < 0.8 * S[i][i]


def local_level_data(T=60, q=0.3, r=0.8):
    rng = Rng("ll")
    x, ys = 0.0, []
    for _ in range(T):
        x += math.sqrt(q) * rng.normal()
        ys.append(x + math.sqrt(r) * rng.normal())
    return ys


def test_particle_filter_matches_the_kalman_filter():
    q, r = 0.3, 0.8
    ys = local_level_data(q=q, r=r)
    kf = al.kalman_local_level(ys, 0.0, 1.0, q, r)
    pf = al.particle_filter(lambda: al.Normal(0.0, 1.0), lambda xs, t: al.Normal(xs, math.sqrt(q)),
                            lambda xs, t: al.Normal(xs, math.sqrt(r)), ys, num_particles=2000, seed=1)
    assert abs(pf.log_evidence - kf.log_evidence) < 0.5
    err = [abs(a - b) / math.sqrt(v) for a, b, v in zip(pf.means, kf.means, kf.variances)]
    assert max(err) < 0.5
    assert sum(err) / len(err) < 0.06
    assert 0 < pf.resamples < len(ys)
    # Unbiasedness on the natural scale: average Z over seeds.
    zs = [al.particle_filter(lambda: al.Normal(0.0, 1.0), lambda xs, t: al.Normal(xs, math.sqrt(q)),
                             lambda xs, t: al.Normal(xs, math.sqrt(r)), ys[:20], num_particles=200, seed=s).log_evidence
          for s in range(20)]
    kz = al.kalman_local_level(ys[:20], 0.0, 1.0, q, r).log_evidence
    ratio = sum(math.exp(z - kz) for z in zs) / len(zs)
    assert 0.9 < ratio < 1.1


def test_enumeration_on_a_two_node_network():
    def m():
        z = al.sample("z", al.Bernoulli(0.3))
        al.sample("y", al.Bernoulli(0.2 + 0.7 * z), obs=1.0)

    res = al.enumerate_posterior(m)
    assert abs(res.marginal("z")[1.0] - 0.27 / 0.41) < 1e-14
    assert abs(res.log_evidence - math.log(0.41)) < 1e-14


def test_enumeration_over_vector_sites():
    def m():
        c = al.sample("c", al.Categorical([0.2, 0.3, 0.5]))
        with al.plate("flips", 2):
            f = al.sample("f", al.Bernoulli(0.5))
        al.factor("tie", Tensor(0.0) if c.item() == f.sum().item() else Tensor(-math.inf))

    res = al.enumerate_posterior(m)
    # Allowed states: (c=0,f=00) 0.2*.25, (c=1, f=01 or 10) 0.3*.5, (c=2, f=11) 0.5*.25
    z = 0.05 + 0.15 + 0.125
    assert abs(res.marginal("c")[1.0] - 0.15 / z) < 1e-12
    assert abs(res.expectation("f", 1) - (0.075 + 0.125) / z) < 1e-12
