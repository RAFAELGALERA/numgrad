"""SGD with momentum and Adam, in PyTorch's formulation.

The first tests use closed forms. Adam step 1 with bias correction moves by
almost exactly `lr` in the direction of the sign: without the correction,
that number does not close. Cases with dampening or weight decay are
compared with PyTorch, which is the contract the tests fix.
"""

import numpy as np
import torch

from numgrad import SGD, Adam, Tensor
from tests.close import close


def _filled(value, grad):
    param = Tensor([value], requires_grad=True)
    param.grad = np.array([grad], dtype=np.float64)
    return param


def test_sgd_steps_by_lr_times_grad():
    param = _filled(1.0, 0.5)
    SGD([param], lr=0.1).step()
    close(param.data, [0.95])


def test_sgd_momentum_matches_the_two_step_recurrence():
    # v_1 = g, v_2 = 0.9 v_1 + g. The buffer lives on the optimizer.
    param = _filled(1.0, 0.5)
    grad = param.grad.copy()
    opt = SGD([param], lr=0.1, momentum=0.9)
    opt.step()
    close(param.data, [0.95])
    param.grad = grad.copy()
    opt.step()
    close(param.data, [0.855])
    close(grad, [0.5])


def test_sgd_nesterov_matches_the_two_step_recurrence():
    param = _filled(1.0, 0.5)
    grad = param.grad.copy()
    opt = SGD([param], lr=0.1, momentum=0.9, nesterov=True)
    opt.step()
    close(param.data, [0.905])
    param.grad = grad.copy()
    opt.step()
    close(param.data, [0.7695])


def test_sgd_weight_decay_adds_l2_before_the_step():
    param = _filled(1.0, 0.5)
    SGD([param], lr=0.1, weight_decay=0.1).step()
    close(param.data, [0.94])


def test_sgd_dampening_matches_pytorch_including_the_first_step():
    grads = [np.array([0.4, -0.2]), np.array([0.1, 0.7])]
    param = Tensor(np.array([1.0, -1.0]), requires_grad=True)
    opt = SGD([param], lr=0.2, momentum=0.9, dampening=0.5, weight_decay=0.01)
    torch_param = torch.tensor([1.0, -1.0], dtype=torch.float64, requires_grad=True)
    torch_opt = torch.optim.SGD(
        [torch_param], lr=0.2, momentum=0.9, dampening=0.5, weight_decay=0.01
    )
    for grad in grads:
        param.grad = grad.copy()
        opt.step()
        torch_param.grad = torch.tensor(grad, dtype=torch.float64)
        torch_opt.step()
    close(param.data, torch_param.detach().numpy())


def test_adam_first_step_with_bias_correction_moves_by_the_learning_rate():
    param = _filled(1.0, 0.5)
    Adam([param], lr=0.1).step()
    close(param.data, [0.9])


def test_adam_second_step_keeps_the_bias_correction():
    param = _filled(1.0, 0.5)
    grad = param.grad.copy()
    opt = Adam([param], lr=0.1)
    opt.step()
    param.grad = grad
    opt.step()
    close(param.data, [0.8], atol=1e-7)


def test_adam_with_weight_decay_matches_pytorch_for_several_steps():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(4,))
    grads = [rng.normal(size=(4,)) for _ in range(4)]
    param = Tensor(data, requires_grad=True)
    opt = Adam([param], lr=0.05, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.2)
    torch_param = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    torch_opt = torch.optim.Adam(
        [torch_param], lr=0.05, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.2
    )
    for grad in grads:
        param.grad = grad.copy()
        opt.step()
        torch_param.grad = torch.tensor(grad, dtype=torch.float64)
        torch_opt.step()
        close(param.data, torch_param.detach().numpy(), rtol=1e-10, atol=1e-10)


def test_sgd_with_momentum_and_weight_decay_matches_pytorch():
    rng = np.random.default_rng(4)
    data = rng.normal(size=(3, 2))
    grads = [rng.normal(size=(3, 2)) for _ in range(3)]
    param = Tensor(data, requires_grad=True)
    opt = SGD([param], lr=0.15, momentum=0.8, weight_decay=0.05, nesterov=True)
    torch_param = torch.tensor(data, dtype=torch.float64, requires_grad=True)
    torch_opt = torch.optim.SGD(
        [torch_param], lr=0.15, momentum=0.8, weight_decay=0.05, nesterov=True
    )
    for grad in grads:
        param.grad = grad.copy()
        opt.step()
        torch_param.grad = torch.tensor(grad, dtype=torch.float64)
        torch_opt.step()
    close(param.data, torch_param.detach().numpy(), rtol=1e-10, atol=1e-10)
