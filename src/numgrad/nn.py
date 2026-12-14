"""Modules in the sense of a network: parameters, forward, and the loss.

`Module` is the contract. `Linear` is the affine map y = x Wᵀ + b, with W
initialized by He for the ReLU that usually follows. Cross-entropy does not
take softmax and then log: it goes through the stable log-softmax and the
one-hot, and the chain rule produces (softmax - one_hot) / N.
"""

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from numgrad.tensor import Parameter, Tensor


def _collect(value: object) -> list[Parameter]:
    if isinstance(value, Parameter):
        return [value]
    if isinstance(value, Module):
        return value.parameters()
    if isinstance(value, (list, tuple)):
        found = []
        for item in value:
            found.extend(_collect(item))
        return found
    return []


class Module:
    """A unit that holds parameters. `__call__` delegates to `forward`."""

    def parameters(self) -> list[Parameter]:
        found = []
        for value in self.__dict__.values():
            found.extend(_collect(value))
        return found

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.zero_grad()

    def __call__(self, *args: object, **kwargs: object) -> Tensor:
        return self.forward(*args, **kwargs)

    def forward(self, *args: object, **kwargs: object) -> Tensor:
        raise NotImplementedError


class Linear(Module):
    """Dense layer. `weight` has shape (outputs, inputs), as in PyTorch.

    He normal: each row of W has variance 2 / inputs. ReLU drops about half
    of the signal, and without the factor 2 the activation variance would
    shrink from layer to layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: Generator | None = None,
    ) -> None:
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features and out_features must be positive")
        generator = np.random.default_rng() if rng is None else rng
        scale = np.sqrt(2.0 / in_features)
        self.weight = Parameter(generator.normal(0.0, scale, size=(out_features, in_features)))
        self.bias = Parameter(np.zeros((out_features,))) if bias else None

    def forward(self, inputs: Tensor | ArrayLike) -> Tensor:
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)
        output = inputs @ self.weight.T
        if self.bias is not None:
            output = output + self.bias
        return output


class ReLU(Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return inputs.relu()


class Softmax(Module):
    """Softmax along `axis` (the last dimension by default)."""

    def __init__(self, axis: int = -1) -> None:
        self.axis = axis

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs.softmax(axis=self.axis)


class Sequential(Module):
    """Applies each layer to the output of the previous one."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, inputs: Tensor) -> Tensor:
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs


def cross_entropy(logits: Tensor | ArrayLike, targets: ArrayLike) -> Tensor:
    """Mean cross-entropy between logits and class indices.

    For one example, L = -log softmax(z)_y. On a batch, that is the mean.
    The gradient with respect to z is (softmax(z) - one_hot(y)) / N.
    Implemented by the chain rule through log-softmax, not by pasting that
    formula: the formula is what the tests observe.
    """

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)
    labels = np.asarray(targets)
    if labels.dtype.kind not in "iu":
        raise TypeError("targets are class indices, not probabilities or logits")
    labels = labels.astype(np.int64, copy=False)
    if labels.shape != logits.shape[:-1]:
        raise ValueError(f"targets shape {labels.shape} does not match logits shape {logits.shape}")
    if labels.size == 0:
        raise ValueError("the batch is empty")
    if np.any(labels < 0) or np.any(labels >= logits.shape[-1]):
        raise ValueError("a class index is out of range")

    log_probs = logits.log_softmax(axis=-1)
    one_hot = np.zeros_like(log_probs.data)
    flat = one_hot.reshape(-1, one_hot.shape[-1])
    flat[np.arange(labels.size), labels.reshape(-1)] = 1.0
    return -(log_probs * Tensor(one_hot)).sum() / float(labels.size)
