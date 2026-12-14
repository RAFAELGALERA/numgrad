"""Local derivatives of Tensor.

Each test names the change that would make it fail: a wrong chain rule, a
forgotten broadcast axis, or an overflow in log-softmax. Expected values are
closed forms, not the library under test. Where the account only closes in
PyTorch, PyTorch is the independent oracle.
"""

import numpy as np
import torch

from numgrad import Tensor
from tests.close import close


def test_integer_storage_is_float64_so_division_is_not_truncated():
    quotient = Tensor([1, 3]) / 2
    close(quotient.data, [0.5, 1.5])
    assert quotient.data.dtype == np.float64


def test_add_broadcast_sums_the_repeated_variable():
    # a (2, 1) + b (1, 2). Cada entrada de a entra em duas somas.
    left = Tensor([[1.0], [2.0]], requires_grad=True)
    right = Tensor([[10.0, 20.0]], requires_grad=True)
    (left + right).sum().backward()
    close(left.grad, [[2.0], [2.0]])
    close(right.grad, [[2.0, 2.0]])


def test_left_scalar_mul_gradient_is_the_scalar():
    value = Tensor([1.0, 2.0], requires_grad=True)
    (3 * value).sum().backward()
    close(value.grad, [3.0, 3.0])


def test_square_gradient_is_two_x_and_accumulates_on_a_second_backward():
    value = Tensor([2.0], requires_grad=True)
    loss = (value * value).sum()
    loss.backward()
    close(value.grad, [4.0])
    loss.backward()
    close(value.grad, [8.0])


def test_mul_broadcast_gradient_sums_the_other_factor():
    left = Tensor([[2.0], [3.0]], requires_grad=True)
    right = Tensor([[4.0, 5.0]], requires_grad=True)
    (left * right).sum().backward()
    close(left.grad, [[9.0], [9.0]])
    close(right.grad, [[5.0, 5.0]])


def test_sub_and_div_follow_the_quotient_rule():
    numerator_left = Tensor([[6.0]], requires_grad=True)
    numerator_right = Tensor([[2.0]], requires_grad=True)
    denominator = Tensor([[4.0]], requires_grad=True)
    ((numerator_left - numerator_right) / denominator).sum().backward()
    close(numerator_left.grad, [[0.25]])
    close(numerator_right.grad, [[-0.25]])
    close(denominator.grad, [[-0.25]])


def test_left_subtraction_negates_the_gradient():
    value = Tensor([0.25], requires_grad=True)
    (1 - value).sum().backward()
    close(value.grad, [-1.0])


def test_power_three_gradient_is_three_x_squared():
    value = Tensor([2.0, 3.0], requires_grad=True)
    (value ** 3).sum().backward()
    close(value.grad, [12.0, 27.0])


def test_exp_and_log_gradients_match_their_derivatives():
    exp_input = Tensor([0.0, 1.0], requires_grad=True)
    exp_input.exp().sum().backward()
    close(exp_input.grad, [1.0, np.e])

    log_input = Tensor([1.0, np.e], requires_grad=True)
    log_input.log().sum().backward()
    close(log_input.grad, [1.0, 1 / np.e])


def test_sum_over_axis_broadcasts_the_upstream_weight():
    value = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    weights = Tensor([2.0, -1.0])
    (value.sum(axis=1) * weights).sum().backward()
    close(value.grad, [[2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])


def test_mean_divides_the_upstream_gradient_by_the_reduced_length():
    value = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    value.mean(axis=1).sum().backward()
    close(value.grad, np.full((2, 3), 1.0 / 3.0))


def test_relu_is_zero_at_the_kink_and_blocks_negative_inputs():
    value = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    activated = value.relu()
    close(activated.data, [0.0, 0.0, 2.0])
    activated.sum().backward()
    close(value.grad, [0.0, 0.0, 1.0])


def test_matmul_2d_gradients_match_the_hand_product():
    left = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    right = Tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    product = left @ right
    close(product.data, [[19.0, 22.0], [43.0, 50.0]])
    product.sum().backward()
    # dA = 1 @ B.T = [[11, 15], [11, 15]]; dB = A.T @ 1 = [[4, 4], [6, 6]]
    close(left.grad, [[11.0, 15.0], [11.0, 15.0]])
    close(right.grad, [[4.0, 4.0], [6.0, 6.0]])


def test_matmul_matrix_vector_gradient_matches_the_hand_product():
    matrix = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    vector = Tensor([5.0, 6.0], requires_grad=True)
    product = matrix @ vector
    close(product.data, [17.0, 39.0])
    product.sum().backward()
    close(matrix.grad, [[5.0, 6.0], [5.0, 6.0]])
    close(vector.grad, [4.0, 6.0])


def test_matmul_batches_and_vectors_match_pytorch():
    rng = np.random.default_rng(1)
    shapes = [
        ((4, 3), (3, 5)),
        ((4, 3), (3,)),
        ((3,), (3, 5)),
        ((3,), (3,)),
        ((2, 4, 3), (3, 5)),
        ((2, 4, 3), (2, 3, 5)),
        ((4, 3), (2, 3, 5)),
        ((1, 4, 3), (2, 3, 5)),
    ]
    for left_shape, right_shape in shapes:
        left_np = rng.normal(size=left_shape)
        right_np = rng.normal(size=right_shape)
        left = Tensor(left_np, requires_grad=True)
        right = Tensor(right_np, requires_grad=True)
        (left @ right).sum().backward()

        left_t = torch.tensor(left_np, dtype=torch.float64, requires_grad=True)
        right_t = torch.tensor(right_np, dtype=torch.float64, requires_grad=True)
        (left_t @ right_t).sum().backward()
        close(left.grad, left_t.grad.numpy(), rtol=1e-10, atol=1e-10)
        close(right.grad, right_t.grad.numpy(), rtol=1e-10, atol=1e-10)


def test_transpose_backward_puts_the_gradient_back():
    value = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    mask = Tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    (value.T * mask).sum().backward()
    close(value.grad, [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])


def test_reshape_backward_restores_the_original_layout():
    value = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    mask = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    (value.reshape(3, 2) * mask).sum().backward()
    close(value.grad, [[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])


def test_log_softmax_of_a_large_tie_is_negative_log_n():
    # Sem subtrair o máximo, exp(1000) estoura e o resultado vira nan.
    log_probs = Tensor([[1000.0, 1000.0, 1000.0]]).log_softmax(axis=-1)
    close(log_probs.data, [[-np.log(3.0), -np.log(3.0), -np.log(3.0)]])


def test_log_softmax_values_and_sum_gradient_match_the_closed_form():
    # softmax([1, 2, 3]) e d/dz sum_i log s_i = 1 - C s.
    value = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    log_probs = value.log_softmax()
    close(
        log_probs.data,
        [-2.4076059644443804, -1.4076059644443804, -0.4076059644443804],
        rtol=1e-6,
        atol=1e-8,
    )
    log_probs.sum().backward()
    close(
        value.grad,
        [0.7299082804888586, 0.265814586835607, -0.9957228673244656],
        rtol=1e-6,
        atol=1e-8,
    )


def test_softmax_of_a_shift_is_the_known_row_and_sums_to_one():
    probs = Tensor([[1.0, 2.0, 3.0]]).softmax(axis=-1)
    close(
        probs.data,
        [[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]],
        rtol=1e-6,
        atol=1e-8,
    )
    close(probs.data.sum(axis=-1), [1.0])


def test_sum_of_softmax_has_zero_gradient():
    # The probabilities sum to 1 identically, so the derivative is 0.
    value = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    value.softmax().sum().backward()
    close(value.grad, [0.0, 0.0, 0.0], atol=1e-10)


def test_softmax_gradient_matches_pytorch():
    raw = np.array([[0.2, -1.0, 0.5, 1.5]])
    value = Tensor(raw, requires_grad=True)
    value.softmax(axis=-1).sum().backward()
    torch_value = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    torch_value.softmax(dim=-1).sum().backward()
    close(value.grad, torch_value.grad.numpy(), atol=1e-10)


def test_backward_of_a_vector_without_an_upstream_gradient_raises():
    value = Tensor([1.0, 2.0], requires_grad=True)
    try:
        (value * 2).backward()
    except RuntimeError as exc:
        assert "scalar" in str(exc)
    else:
        raise AssertionError("vector backward should refuse to run without a gradient")


def test_broadcast_add_and_mul_match_pytorch():
    rng = np.random.default_rng(2)
    left_np = rng.normal(size=(5, 1, 4))
    right_np = rng.normal(size=(3, 4))
    left = Tensor(left_np, requires_grad=True)
    right = Tensor(right_np, requires_grad=True)
    (left + right).sum().backward()
    left_t = torch.tensor(left_np, dtype=torch.float64, requires_grad=True)
    right_t = torch.tensor(right_np, dtype=torch.float64, requires_grad=True)
    (left_t + right_t).sum().backward()
    close(left.grad, left_t.grad.numpy())
    close(right.grad, right_t.grad.numpy())

    left.grad = None
    right.grad = None
    (left * right).sum().backward()
    left_t.grad = None
    right_t.grad = None
    (left_t * right_t).sum().backward()
    close(left.grad, left_t.grad.numpy())
    close(right.grad, right_t.grad.numpy())
