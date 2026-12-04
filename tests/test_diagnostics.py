import math

from augurline import diagnostics as D
from augurline.rng import Rng


def iid(seed, m=4, n=500):
    r = Rng(seed)
    return [[r.normal() for _ in range(n)] for _ in range(m)]


def ar1(seed, rho, m=4, n=2000):
    r = Rng(seed)
    out = []
    for _ in range(m):
        x, c = r.normal() / math.sqrt(1 - rho * rho), []
        for _ in range(n):
            x = rho * x + r.normal()
            c.append(x)
        out.append(c)
    return out


def test_iid_draws_look_converged():
    ch = iid("iid")
    assert D.rhat(ch) < 1.01 and D.split_rhat(ch) < 1.01
    assert 0.8 * 2000 < D.ess_bulk(ch) < 1.25 * 2000
    assert 0.6 * 2000 < D.ess_tail(ch) < 1.4 * 2000


def test_ess_of_an_ar1_process():
    rho = 0.9
    ch = ar1("ar1", rho)
    want = 8000 * (1 - rho) / (1 + rho)
    assert 0.75 * want < D.ess_mean(ch) < 1.33 * want
    assert 0.75 * want < D.ess_bulk(ch) < 1.33 * want
    # MCSE of the mean: sd / sqrt(ess), with sd = 1 / sqrt(1 - rho^2).
    assert 0.8 < D.mcse_mean(ch) / (math.sqrt(1 / (1 - rho * rho)) / math.sqrt(want)) < 1.25


def test_split_rhat_catches_trends_that_unsplit_rhat_misses():
    r = Rng("trend")
    n = 400
    up = [i / n + 0.05 * r.normal() for i in range(n)]
    down = [1 - i / n + 0.05 * r.normal() for i in range(n)]
    assert D.rhat_basic([up, down]) < 1.01
    assert D.split_rhat([up, down]) > 1.5
    assert D.rhat([up, down]) > 1.5


def test_rhat_catches_chains_in_different_places():
    ch = iid("shift")
    ch[0] = [v + 1.0 for v in ch[0]]
    assert D.rhat(ch) > 1.1


def test_rank_rhat_catches_scale_differences_that_split_rhat_misses():
    ch = iid("scale")
    ch[0] = [3.0 * v for v in ch[0]]
    assert D.split_rhat(ch) < 1.05
    assert D.rhat(ch) > 1.05


def test_rank_normalisation_handles_ties_and_heavy_tails():
    r = Rng("cauchy")
    ch = [[math.tan(math.pi * (r.uniform_open() - 0.5)) for _ in range(500)] for _ in range(4)]
    assert D.rhat(ch) < 1.02
    assert D.ess_bulk(ch) > 1500
    z = D.rank_normalise([[1.0, 1.0, 2.0], [2.0, 3.0, 3.0]])
    assert z[0][0] == z[0][1] and z[0][2] == z[1][0] and z[1][1] == z[1][2]
    assert abs(sum(v for c in z for v in c)) < 1e-12


def test_bfmi():
    r = Rng("bfmi")
    iid_e = [r.normal() for _ in range(2000)]
    assert 1.8 < D.bfmi(iid_e) < 2.2
    walk, x = [], 0.0
    for _ in range(2000):
        x += 0.05 * r.normal()
        walk.append(x)
    assert D.bfmi(walk) < 0.3
