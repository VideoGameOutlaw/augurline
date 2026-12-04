import math

import pytest
from util import numeric_grad

from augurline import special


def test_lgamma_matches_math_lgamma_everywhere():
    xs = [1e-8, 1e-3, 0.1, 0.5, 0.9, 1.0, 1.5, 2.0, 3.7, 10.0, 31.4, 171.2, 1e4, 1e8, -0.5, -1.5, -2.3]
    for x in xs:
        want = math.lgamma(x)
        assert abs(special.lgamma(x) - want) <= 1e-13 * max(1.0, abs(want)) + 2e-15, x
    assert special.lgamma(0.0) == math.inf and special.lgamma(-3.0) == math.inf


def test_lgamma_known_values():
    assert abs(special.lgamma(0.5) - 0.5 * math.log(math.pi)) < 1e-14
    assert abs(special.lgamma(1.0)) < 1e-14 and abs(special.lgamma(2.0)) < 1e-14
    assert abs(special.lgamma(11.0) - math.log(3628800.0)) < 1e-12


def test_digamma_known_values_and_derivative():
    g = special.EULER_GAMMA
    assert abs(special.digamma(1.0) + g) < 1e-14
    assert abs(special.digamma(0.5) + g + 2 * math.log(2.0)) < 1e-14
    assert abs(special.digamma(2.0) - (1.0 - g)) < 1e-14
    assert abs(special.digamma(1 / 3) - (-math.pi / (2 * math.sqrt(3)) - 1.5 * math.log(3) - g)) < 1e-13
    assert abs(special.digamma(-0.5) - (2.0 - g - 2 * math.log(2.0))) < 1e-12
    for x in [0.05, 0.7, 2.5, 9.0, 80.0]:
        num = numeric_grad(lambda v: math.lgamma(v[0]), [x], h=1e-5)[0]
        assert abs(special.digamma(x) - num) < 1e-6 * max(1.0, abs(num))


def test_ndtri_inverts_the_normal_cdf():
    for p in [1e-10, 1e-4, 0.01, 0.0249, 0.3, 0.5, 0.77, 0.99, 1 - 1e-9]:
        x = special.ndtri(p)
        assert abs(special.normal_cdf(x) - p) < 1e-13 * max(1.0, p / (1 - p)) + 1e-15
    assert special.ndtri(0.5) == 0.0
    assert abs(special.ndtri(0.975) - 1.959963984540054) < 1e-12


def test_chi_square_survival_known_values():
    # Tabulated critical values.
    assert abs(special.chi2_sf(3.841458820694124, 1) - 0.05) < 1e-12
    assert abs(special.chi2_sf(16.918977604620448, 9) - 0.05) < 1e-12
    assert abs(special.chi2_sf(21.665994333461924, 9) - 0.01) < 1e-12
    assert abs(special.chi2_sf(2.0, 2) - math.exp(-1.0)) < 1e-14
    assert special.chi2_sf(0.0, 4) == 1.0


@pytest.mark.parametrize("x", [-800.0, -30.0, -1.0, 0.0, 2.0, 40.0, 800.0])
def test_stable_logistic_helpers(x):
    assert 0.0 <= special.sigmoid(x) <= 1.0
    sp = special.softplus(x)
    assert math.isfinite(sp) and sp >= 0.0
    if abs(x) < 30:
        assert abs(sp - math.log1p(math.exp(x))) < 1e-14 * max(1.0, sp)
    assert special.log_add(-math.inf, 1.0) == 1.0
    assert abs(special.logsumexp([x, x]) - (x + math.log(2.0))) < 1e-12 * max(1.0, abs(x))
