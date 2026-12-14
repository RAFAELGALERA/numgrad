"""SGD with momentum and Adam, on the same recurrence as PyTorch.

A step with the same gradients then produces the same parameters, and the
suite can compare number to number. There is no graph here: the optimizer
reads `.grad` and writes `.data`.
"""

from collections.abc import Iterable

import numpy as np

from numgrad.tensor import Tensor


class SGD:
    """Gradient descent with momentum.

    With dampening 0, the default:

        v ← μ v + g
        θ ← θ - α v

    On the first step the buffer is born equal to g, not to zero. With
    Nesterov, the step uses g + μ v instead of v. `weight_decay` adds λ θ
    to g before the momentum: an L2 penalty, not AdamW.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        if lr < 0:
            raise ValueError("lr must not be negative")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov requires momentum > 0 and dampening = 0")
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.dampening = float(dampening)
        self.nesterov = bool(nesterov)
        self._velocity = [None] * len(self.params)

    def zero_grad(self) -> None:
        for param in self.params:
            param.zero_grad()

    def step(self) -> None:
        for index, param in enumerate(self.params):
            if param.grad is None:
                continue
            grad = param.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * param.data
            if self.momentum != 0.0:
                velocity = self._velocity[index]
                if velocity is None:
                    velocity = np.array(grad, copy=True)
                else:
                    velocity = self.momentum * velocity + (1.0 - self.dampening) * grad
                self._velocity[index] = velocity
                if self.nesterov:
                    grad = grad + self.momentum * velocity
                else:
                    grad = velocity
            param.data = param.data - self.lr * grad


class Adam:
    """Adam with bias correction, as in Kingma & Ba and in `torch.optim.Adam`.

        m ← β1 m + (1-β1) g
        v ← β2 v + (1-β2) g²
        θ ← θ - α (m / (1-β1^t)) / (sqrt(v / (1-β2^t)) + ε)

    Without the division by (1-β^t), the first step treats m as if it already
    had the scale of g, when in fact it was born at zero and has seen only
    one gradient. `weight_decay` is L2 coupled into the gradient, not AdamW.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if lr < 0:
            raise ValueError("lr must not be negative")
        beta1, beta2 = float(betas[0]), float(betas[1])
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("betas must lie in [0, 1)")
        self.params = list(params)
        self.lr = float(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._moment = [np.zeros_like(param.data) for param in self.params]
        self._second = [np.zeros_like(param.data) for param in self.params]
        self._step = [0 for _ in self.params]

    def zero_grad(self) -> None:
        for param in self.params:
            param.zero_grad()

    def step(self) -> None:
        for index, param in enumerate(self.params):
            if param.grad is None:
                continue
            self._step[index] += 1
            grad = param.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * param.data
            moment = self.beta1 * self._moment[index] + (1.0 - self.beta1) * grad
            second = self.beta2 * self._second[index] + (1.0 - self.beta2) * np.square(grad)
            self._moment[index] = moment
            self._second[index] = second
            step = self._step[index]
            corrected_moment = moment / (1.0 - self.beta1**step)
            corrected_second = second / (1.0 - self.beta2**step)
            param.data = param.data - self.lr * corrected_moment / (
                np.sqrt(corrected_second) + self.eps
            )
