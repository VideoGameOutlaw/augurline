"""What is and is not bit-reproducible."""

import models as M

import augurline as al
from augurline.rng import Rng


def test_uniform_stream_is_bit_exact():
    # Mersenne Twister seeded from a string through SHA-512: identical on every platform.
    r = Rng(0)
    assert [r.uniform() for _ in range(3)] == GOLDEN_UNIFORMS
    r = Rng.for_chain(42, 3)
    assert r.randbelow(1 << 30) == GOLDEN_RANDBELOW


def test_normals_agree_to_the_last_few_ulps():
    r = Rng(0)
    got = [r.normal() for _ in range(4)]
    for a, b in zip(got, GOLDEN_NORMALS):
        assert abs(a - b) <= 1e-14 * max(1.0, abs(b))


def test_same_seed_same_draws():
    a = al.MCMC(al.NUTS(), 50, 30, 2, seed=11).run(M.regression)
    b = al.MCMC(al.NUTS(), 50, 30, 2, seed=11).run(M.regression)
    c = al.MCMC(al.NUTS(), 50, 30, 2, seed=12).run(M.regression)
    assert a.draws == b.draws and a.stats == b.stats
    assert a.draws != c.draws


GOLDEN_UNIFORMS = [0.410198303618327, 0.2555039831118501, 0.6758189102083514]
GOLDEN_RANDBELOW = 961495159
GOLDEN_NORMALS = [-0.556841870950273, -1.516069572953768, 0.7322865480153193, 1.115460780541617]
