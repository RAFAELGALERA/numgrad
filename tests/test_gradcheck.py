"""Central finite differences against the analytical gradient.

(f(θ+ε) - f(θ-ε)) / 2ε = f'(θ) + O(ε²). ReLU is not differentiable at 0,
so the test that includes it keeps the pre-activations off the kink.
"""

import numpy as np
import pytest

from numgrad import Linear, ReLU, Sequential, Tensor, cross_entropy, gradcheck
from tests.close import close


def test_gradcheck_accepts_the_square_and_the_gradient_is_two_x():
    value = Tensor([1.5, -2.0], requires_grad=True)
    gradcheck(lambda: (value * value).sum(), [value])
    close(value.grad, [3.0, -4.0])


def test_gradcheck_accepts_relu_away_from_the_kink():
    value = Tensor([-1.5, 0.4, 2.0], requires_grad=True)
    gradcheck(lambda: value.relu().sum(), [value])
    close(value.grad, [0.0, 1.0, 1.0])


def test_gradcheck_rejects_a_halved_upstream_gradient():
    value = Tensor(np.array([1.5, -2.0]), requires_grad=True)

    def fn():
        loss = (value * value).sum()
        original = loss._backward

        def wrong():
            loss.grad = loss.grad * 0.5
            original()

        loss._backward = wrong
        return loss

    with pytest.raises(AssertionError):
        gradcheck(fn, [value])


def test_gradcheck_accepts_every_parameter_of_a_small_mlp():
    net = Sequential(Linear(3, 4), ReLU(), Linear(4, 2))
    weight_1, bias_1, weight_2, bias_2 = net.parameters()
    weight_1.data[:] = 0.1
    bias_1.data[:] = 1.0
    weight_2.data[:] = 0.2
    bias_2.data[:] = -0.3
    inputs = Tensor([[0.2, -0.1, 0.4], [0.0, 0.3, -0.2]])
    labels = np.array([0, 1])

    def fn():
        return cross_entropy(net(inputs), labels)

    gradcheck(fn, net.parameters(), eps=1e-5, rtol=1e-5, atol=1e-7)
