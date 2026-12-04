import math

import pytest
from util import gradcheck

from augurline.tensor import Tensor, broadcast_shapes, concat, matmul, solve_tril, stack, value_and_grad

X = [0.3, -1.2, 2.0, 0.7, -0.4, 1.5]
POS = [0.3, 1.2, 2.0, 0.7, 0.4, 1.5]


@pytest.mark.parametrize("name, fn, data", [
    ("exp", lambda t: t.exp(), X),
    ("log", lambda t: t.log(), POS),
    ("log1p", lambda t: t.log1p(), POS),
    ("sqrt", lambda t: t.sqrt(), POS),
    ("tanh", lambda t: t.tanh(), X),
    ("sigmoid", lambda t: t.sigmoid(), X),
    ("softplus", lambda t: t.softplus(), X),
    ("log_sigmoid", lambda t: t.log_sigmoid(), X),
    ("lgamma", lambda t: t.lgamma(), POS),
    ("pow", lambda t: t ** 3, X),
    ("square", lambda t: t.square(), X),
    ("div", lambda t: 1.0 / (t * t + 1.0), X),
    ("mixed", lambda t: (t * t.exp() - t / (t.abs() + 1.0)) * 2.0, X),
])
def test_unary_gradients_match_finite_differences(name, fn, data):
    gradcheck(fn, data)


def test_broadcasting_gradients_reduce_correctly():
    # (2, 3) * (3,) + (2, 1): every operand's gradient must sum over its broadcast axes.
    b = Tensor([0.5, -1.0, 2.0], (3,))
    c = Tensor([[1.0], [-2.0]])
    gradcheck(lambda t: (t * b + c) * t, X, (2, 3))
    gradcheck(lambda t: Tensor(X, (2, 3)) * t, [0.5, -1.0, 2.0], (3,))
    gradcheck(lambda t: Tensor(X, (2, 3)) / t, [1.0, 2.0], (2, 1))
    assert broadcast_shapes((2, 1), (3,)) == (2, 3)
    with pytest.raises(ValueError):
        broadcast_shapes((2,), (3,))


def test_reductions_and_shapes():
    gradcheck(lambda t: t.sum(0) * Tensor([1.0, 2.0, 3.0]), X, (2, 3))
    gradcheck(lambda t: t.sum(1) * Tensor([1.0, -2.0]), X, (2, 3))
    gradcheck(lambda t: t.logsumexp(-1), X, (2, 3))
    gradcheck(lambda t: t.logsumexp(0) * Tensor([1.0, 2.0, 3.0]), X, (2, 3))
    gradcheck(lambda t: t.T.reshape(6) * Tensor(POS), X, (2, 3))
    gradcheck(lambda t: t[1] * t[0], X, (2, 3))
    gradcheck(lambda t: stack([t[0], t[1].exp(), t[0] * t[1]]), X, (2, 3))
    gradcheck(lambda t: concat([t[1:3], t[0:2] * 2.0]), X)
    gradcheck(lambda t: t.broadcast_to((4, 6)) * 0.5, X)
    t = Tensor([[1.0, 2.0], [3.0, 4.0]])
    assert t.sum(0).data == [4.0, 6.0] and t.sum(1).data == [3.0, 7.0]
    assert abs(Tensor([1000.0, 1000.0]).logsumexp().item() - (1000.0 + math.log(2.0))) < 1e-9
    assert t.T.tolist() == [[1.0, 3.0], [2.0, 4.0]]


def test_matmul_values_and_gradients():
    A = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert matmul(A, B).tolist() == [[4.0, 5.0], [10.0, 11.0]]
    assert matmul(A, Tensor([1.0, 1.0, 1.0])).tolist() == [6.0, 15.0]
    gradcheck(lambda t: matmul(t, B), X, (2, 3))
    gradcheck(lambda t: matmul(A, t), X, (3, 2))
    gradcheck(lambda t: matmul(Tensor([1.0, -1.0]), t), X, (2, 3))


def test_triangular_solve():
    L = [[2.0, 0.0, 0.0], [0.5, 1.5, 0.0], [-0.3, 0.2, 1.1]]
    b = [1.0, -2.0, 0.5]
    z = solve_tril(Tensor(L), Tensor(b))
    for i in range(3):
        assert abs(sum(L[i][j] * z.data[j] for j in range(3)) - b[i]) < 1e-12
    gradcheck(lambda t: solve_tril(Tensor(L), t) ** 2, b)
    flat = [v for row in L for v in row]
    mask = Tensor([1.0 if j <= i else 0.0 for i in range(3) for j in range(3)], (3, 3))
    eye = Tensor([1.0 if i == j else 0.0 for i in range(3) for j in range(3)], (3, 3))
    gradcheck(lambda t: solve_tril(t * mask + eye * 0.0, Tensor(b)) ** 2, flat, (3, 3))


def test_shared_subexpressions_accumulate():
    value, grad = value_and_grad(lambda t: (t * t).sum() + (t * t).sum() * t.sum(), [1.0, 2.0])
    # f = s2 + s2 * s1 with s2 = 5, s1 = 3: df/dx_i = 2 x_i (1 + s1) + s2
    assert value == 20.0
    assert grad == [2.0 * 4 + 5, 4.0 * 4 + 5]


def test_division_by_zero_follows_ieee():
    out = (Tensor([1.0, -1.0, 0.0]) / 0.0).data
    assert out[0] == float("inf") and out[1] == float("-inf") and out[2] != out[2]


def test_errors_are_raised_for_bad_shapes():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0, 3.0], (2, 2))
    with pytest.raises(ValueError):
        Tensor([[1.0], [2.0, 3.0]])
    with pytest.raises(ValueError):
        matmul(Tensor([[1.0, 2.0]]), Tensor([[1.0, 2.0]]))
