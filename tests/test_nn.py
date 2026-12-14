"""Layers and cross-entropy.

The closed form of the loss is -log softmax at the right index, and the
analytical gradient with respect to the logits is (softmax - one_hot) / N.
PyTorch checks the whole network, not just one operation.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

from numgrad import Linear, ReLU, Sequential, Softmax, Tensor, cross_entropy
from tests.close import close

SOFTMAX_123 = np.array([0.09003057317038046, 0.24472847105479767, 0.6652409557748219])


def test_core_modules_do_not_import_torch():
    import numgrad.gradcheck as gradcheck
    import numgrad.nn as nn
    import numgrad.optim as optim
    import numgrad.tensor as tensor

    for module in (tensor, nn, optim, gradcheck):
        assert "torch" not in vars(module)


def test_linear_he_init_draws_weight_with_std_sqrt_two_over_fan_in():
    expected = np.random.default_rng(0).normal(0.0, np.sqrt(2.0 / 8.0), size=(4, 8))
    layer = Linear(8, 4, rng=np.random.default_rng(0))
    close(layer.weight.data, expected)
    close(layer.bias.data, np.zeros(4))


def test_linear_gradients_match_the_hand_product():
    layer = Linear(3, 2)
    layer.weight.data[:] = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    layer.bias.data[:] = np.array([0.5, -0.5])
    inputs = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    output = layer(inputs)
    close(output.data, [[1.5, 1.5], [4.5, 4.5]])
    output.sum().backward()
    close(layer.weight.grad, [[5.0, 7.0, 9.0], [5.0, 7.0, 9.0]])
    close(layer.bias.grad, [2.0, 2.0])
    close(inputs.grad, [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])


def test_linear_without_bias_is_only_the_product():
    layer = Linear(2, 1, bias=False)
    layer.weight.data[:] = np.array([[2.0, -1.0]])
    output = layer(Tensor([[3.0, 4.0]]))
    close(output.data, [[2.0]])
    assert layer.parameters() == [layer.weight]


def test_relu_module_matches_the_tensor_rule():
    output = ReLU()(Tensor([-1.5, 0.0, 0.5]))
    close(output.data, [0.0, 0.0, 0.5])


def test_softmax_module_matches_the_known_row():
    output = Softmax()(Tensor([[1.0, 2.0, 3.0]]))
    close(output.data, SOFTMAX_123.reshape(1, 3), rtol=1e-6, atol=1e-8)


def test_cross_entropy_of_a_tie_is_log_two_and_mean_reduces_the_batch():
    logits = Tensor([[0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    loss = cross_entropy(logits, np.array([0, 0]))
    close(loss.data, np.log(2.0))
    loss.backward()
    close(logits.grad, [[-0.25, 0.25], [-0.25, 0.25]])


def test_cross_entropy_gradient_of_one_row_is_softmax_minus_one_hot():
    logits = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    loss = cross_entropy(logits, np.array([2]))
    close(loss.data, 0.4076059644443804, rtol=1e-6, atol=1e-8)
    loss.backward()
    close(
        logits.grad, (SOFTMAX_123 - np.array([0.0, 0.0, 1.0])).reshape(1, 3), rtol=1e-6, atol=1e-8
    )


def test_cross_entropy_of_huge_ties_stays_log_n():
    logits = Tensor([[1000.0, 1000.0, 1000.0]], requires_grad=True)
    loss = cross_entropy(logits, np.array([1]))
    close(loss.data, np.log(3.0))
    loss.backward()
    close(logits.grad, [[1.0 / 3.0, -2.0 / 3.0, 1.0 / 3.0]])


def test_cross_entropy_matches_pytorch():
    raw = np.array([[0.2, -0.4, 1.1, 0.3], [1.5, 0.1, -2.0, 0.7], [0.0, 0.0, 0.0, 0.2]])
    labels = np.array([1, 0, 3])
    logits = Tensor(raw, requires_grad=True)
    loss = cross_entropy(logits, labels)
    loss.backward()

    torch_logits = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    torch_loss = F.cross_entropy(torch_logits, torch.tensor(labels))
    torch_loss.backward()
    close(loss.data, torch_loss.detach().numpy())
    close(logits.grad, torch_logits.grad.numpy())


def test_mlp_gradients_match_pytorch():
    rng = np.random.default_rng(0)
    inputs_np = rng.normal(size=(5, 4))
    labels = np.array([0, 1, 1, 0, 1])
    weights = [
        rng.normal(scale=0.5, size=(3, 4)),
        rng.normal(scale=0.5, size=(3,)),
        rng.normal(scale=0.5, size=(2, 3)),
        rng.normal(scale=0.5, size=(2,)),
    ]
    net = Sequential(Linear(4, 3), ReLU(), Linear(3, 2))
    for param, value in zip(net.parameters(), weights):
        param.data[:] = value

    inputs = Tensor(inputs_np, requires_grad=True)
    loss = cross_entropy(net(inputs), labels)
    loss.backward()

    linear_1 = torch.nn.Linear(4, 3, dtype=torch.float64)
    linear_2 = torch.nn.Linear(3, 2, dtype=torch.float64)
    with torch.no_grad():
        linear_1.weight.copy_(torch.tensor(weights[0], dtype=torch.float64))
        linear_1.bias.copy_(torch.tensor(weights[1], dtype=torch.float64))
        linear_2.weight.copy_(torch.tensor(weights[2], dtype=torch.float64))
        linear_2.bias.copy_(torch.tensor(weights[3], dtype=torch.float64))
    torch_net = torch.nn.Sequential(linear_1, torch.nn.ReLU(), linear_2)
    torch_inputs = torch.tensor(inputs_np, dtype=torch.float64, requires_grad=True)
    torch_loss = F.cross_entropy(torch_net(torch_inputs), torch.tensor(labels))
    torch_loss.backward()

    close(loss.data, torch_loss.detach().numpy())
    close(inputs.grad, torch_inputs.grad.numpy())
    torch_params = [linear_1.weight, linear_1.bias, linear_2.weight, linear_2.bias]
    for param, torch_param in zip(net.parameters(), torch_params):
        close(param.grad, torch_param.grad.numpy())


def test_module_zero_grad_clears_parameter_grads_so_the_next_step_does_not_double():
    layer = Linear(2, 1)
    layer.weight.data[:] = np.array([[1.0, -1.0]])
    layer.bias.data[:] = np.array([0.0])
    inputs = Tensor([[1.0, 2.0]])
    layer(inputs).sum().backward()
    assert layer.weight.grad is not None
    layer.zero_grad()
    assert layer.weight.grad is None
    assert layer.bias.grad is None
    layer(inputs).sum().backward()
    close(layer.weight.grad, [[1.0, 2.0]])
    close(layer.bias.grad, [1.0])


def test_torch_was_not_pulled_into_the_core_by_the_suite():
    # Importing the core again must not have left torch as one of its globals.
    assert "torch" not in sys.modules["numgrad.nn"].__dict__
    assert "torch" not in sys.modules["numgrad.tensor"].__dict__
