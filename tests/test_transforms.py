import math

import pytest
from util import gradcheck, jacobian, log_abs_det

from augurline import transforms as T
from augurline.tensor import Tensor

U = [0.4, -1.3, 2.1, 0.05, -0.6, 1.0]


def fwd(tf, u):
    x, ld = tf.forward(Tensor(list(u), (len(u),)))
    return x, ld.item()


@pytest.mark.parametrize("tf", [T.ExpTransform(), T.ExpTransform(2.0), T.SigmoidTransform(), T.SigmoidTransform(-3.0, 5.0)])
def test_elementwise_log_jacobians(tf):
    x, ld = fwd(tf, U)
    J = jacobian(lambda u: fwd(tf, u)[0].data, U)
    assert abs(ld - log_abs_det(J)) < 1e-7
    assert max(abs(a - b) for a, b in zip(tf.inverse(x.data), U)) < 1e-12


@pytest.mark.parametrize("u", [[0.0, 0.0, 0.0], [0.7, -1.2, 2.0], [3.0, -4.0, 0.5, 1.1]])
def test_stick_breaking_lands_on_the_simplex_with_the_right_jacobian(u):
    tf = T.StickBreaking()
    x, ld = fwd(tf, u)
    assert abs(math.fsum(x.data) - 1.0) < 1e-14 and min(x.data) > 0
    # The free coordinates are the first K-1 components.
    J = jacobian(lambda v: fwd(tf, v)[0].data[:-1], u)
    assert abs(ld - log_abs_det(J)) < 1e-7
    assert max(abs(a - b) for a, b in zip(tf.inverse(x.data), u)) < 1e-10
    if not any(u):
        assert max(abs(v - 1 / len(x.data)) for v in x.data) < 1e-14  # zero maps to the centre
    gradcheck(lambda t: tf.forward(t)[0] * Tensor(list(range(1, len(u) + 2)), (len(u) + 1,)), u)


@pytest.mark.parametrize("u", [[0.3, -0.8, 1.2], [0.1, 0.2, -0.3, 0.9, -1.4, 0.5]])
def test_corr_cholesky_log_jacobian(u):
    tf = T.CorrCholeskyTransform()
    x, ld = fwd(tf, u)
    k = int(round(math.sqrt(x.size)))
    L = x.tolist()
    for i in range(k):
        assert abs(sum(v * v for v in L[i]) - 1.0) < 1e-12
        assert all(L[i][j] == 0.0 for j in range(i + 1, k))
    free = [(i, j) for i in range(1, k) for j in range(i)]
    J = jacobian(lambda v: [fwd(tf, v)[0].data[i * k + j] for i, j in free], u)
    assert abs(ld - log_abs_det(J)) < 1e-7
    assert max(abs(a - b) for a, b in zip(tf.inverse(x.data), u)) < 1e-10


def test_biject_to_picks_the_right_transform():
    assert isinstance(T.biject_to(T.real), T.Identity)
    assert isinstance(T.biject_to(T.positive), T.ExpTransform)
    assert isinstance(T.biject_to(T.unit_interval), T.SigmoidTransform)
    assert isinstance(T.biject_to(T.simplex), T.StickBreaking)
    with pytest.raises(ValueError):
        T.biject_to(T.boolean)
