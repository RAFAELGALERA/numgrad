"""Define-by-run automatic differentiation.

Each operation returns a new Tensor and, if any input requires a gradient,
stores the parents and a local `_backward`. That function applies only the
local derivative to the gradient that has already arrived from the consumer.
`Tensor.backward` walks the graph in reverse topological order: the chain
rule, written as code. The derivative of each operation is in the method
docstring.

The walk with numbers, written for study and not as a framework manual, is
`how-it-works.ipynb` at the repository root. The derivations are in
`docs/mathematics.md`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _unbroadcast(grad, shape):
    """Sum `grad` over the axes broadcasting had repeated.

    If y = a + b and a was stretched from (3, 1) to (3, 4), each entry of a
    is the same variable in four sums. The derivative of that variable is the
    sum of the four contributions. Without this step the gradient would have
    the shape of the result, not the shape of the parameter.
    """

    grad = np.asarray(grad, dtype=np.float64)
    shape = tuple(shape)
    if grad.shape == shape:
        return np.array(grad, copy=True)
    if shape == ():
        return np.sum(grad)
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    reduced = [index for index, size in enumerate(shape) if size == 1 and grad.shape[index] != 1]
    if reduced:
        grad = grad.sum(axis=tuple(reduced), keepdims=True)
    return np.reshape(grad, shape)


def _accumulate(current, incoming):
    if current is None:
        return incoming
    return current + incoming


class Tensor:
    """Array with an optional gradient and an edge to its parents in the graph."""

    def __init__(self, data: ArrayLike, requires_grad: bool = False) -> None:
        self.data = np.array(data, dtype=np.float64, copy=True)
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self._prev = ()
        self._backward = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def zero_grad(self) -> None:
        self.grad = None

    def item(self) -> float:
        return self.data.item()

    def numpy(self) -> NDArray[np.float64]:
        """A copy of the values, without the gradient."""

        return self.data.copy()

    def backward(self, grad: ArrayLike | None = None) -> None:
        """Push `grad` (1 if omitted) to the leaves that require a gradient.

        A second call accumulates on the leaves and recomputes the intermediate
        nodes. A non-scalar result requires `grad`, because there is a Jacobian
        rather than a single number.
        """

        if grad is None:
            if self.data.shape != ():
                raise RuntimeError(
                    "backward of a non-scalar Tensor requires an upstream grad; "
                    "reduce with .sum() or pass the upstream gradient."
                )
            upstream = np.ones_like(self.data)
        else:
            upstream = np.array(grad, dtype=np.float64, copy=True)
            if upstream.shape != self.data.shape:
                raise ValueError(
                    f"grad shape {upstream.shape} does not match Tensor shape {self.data.shape}"
                )

        if not self._prev:
            self.grad = _accumulate(self.grad, upstream)
            return

        order = []
        seen = set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent in node._prev:
                visit(parent)
            order.append(node)

        visit(self)
        for node in order:
            if node is not self and node._prev:
                node.grad = None
        self.grad = upstream
        for node in reversed(order):
            node._backward()

    def __repr__(self):
        return f"Tensor({self.data!r}, requires_grad={self.requires_grad})"

    def _bind(self, data, parents, backward):
        requires = any(parent.requires_grad for parent in parents)
        out = Tensor(data, requires_grad=requires)
        if requires:
            out._prev = tuple(parents)
            out._backward = backward
        return out

    def __add__(self, other):
        other = _wrap(other)
        out_box = {}

        def backward():
            upstream = out_box["out"].grad
            if self.requires_grad:
                self.grad = _accumulate(self.grad, _unbroadcast(upstream, self.data.shape))
            if other.requires_grad:
                other.grad = _accumulate(other.grad, _unbroadcast(upstream, other.data.shape))

        out = self._bind(self.data + other.data, (self, other), backward)
        out_box["out"] = out
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        """Elementwise product. d(a*b)/da = b, and the symmetric term."""

        other = _wrap(other)
        out_box = {}

        def backward():
            upstream = out_box["out"].grad
            if self.requires_grad:
                self.grad = _accumulate(
                    self.grad, _unbroadcast(upstream * other.data, self.data.shape)
                )
            if other.requires_grad:
                other.grad = _accumulate(
                    other.grad, _unbroadcast(upstream * self.data, other.data.shape)
                )

        out = self._bind(self.data * other.data, (self, other), backward)
        out_box["out"] = out
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * (-1.0)

    def __sub__(self, other):
        return self + (-_wrap(other))

    def __rsub__(self, other):
        return _wrap(other) - self

    def __truediv__(self, other):
        return self * (_wrap(other) ** -1.0)

    def __rtruediv__(self, other):
        return _wrap(other) / self

    def __pow__(self, exponent):
        """Power with a scalar exponent. d(x^n)/dx = n x^(n-1)."""

        if isinstance(exponent, Tensor):
            raise TypeError("the exponent must be a scalar")
        power = float(exponent)
        out_box = {}

        def backward():
            if self.requires_grad:
                local = power * (self.data ** (power - 1.0))
                self.grad = _accumulate(self.grad, out_box["out"].grad * local)

        out = self._bind(self.data**power, (self,), backward)
        out_box["out"] = out
        return out

    def __matmul__(self, other: Tensor | ArrayLike) -> Tensor:
        """Matrix product. dA = G @ Bᵀ and dB = Aᵀ @ G, with batches and vectors."""

        other = _wrap(other)
        out_box = {}

        def backward():
            upstream = out_box["out"].grad
            if self.requires_grad:
                self.grad = _accumulate(
                    self.grad, _matmul_grad_left(upstream, other.data, self.data.shape)
                )
            if other.requires_grad:
                right_grad = _matmul_grad_right(self.data, upstream, other.data.shape)
                other.grad = _accumulate(other.grad, right_grad)

        out = self._bind(self.data @ other.data, (self, other), backward)
        out_box["out"] = out
        return out

    def __rmatmul__(self, other):
        return _wrap(other) @ self

    def exp(self) -> Tensor:
        """d(e^x)/dx = e^x, reusing the value already computed."""

        data = np.exp(self.data)
        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad * data)

        out = self._bind(data, (self,), backward)
        out_box["out"] = out
        return out

    def log(self) -> Tensor:
        """d(log x)/dx = 1/x. Natural logarithm."""

        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad / self.data)

        out = self._bind(np.log(self.data), (self,), backward)
        out_box["out"] = out
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """Each reduced element contributes 1 to the gradient."""

        out_box = {}

        def backward():
            if self.requires_grad:
                restored = _restore_reduced_axes(
                    out_box["out"].grad, self.data.shape, axis, keepdims
                )
                self.grad = _accumulate(self.grad, restored)

        out = self._bind(np.sum(self.data, axis=axis, keepdims=keepdims), (self,), backward)
        out_box["out"] = out
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """Mean = sum / n. The upstream gradient is divided by n."""

        if axis is None:
            count = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            count = 1
            for axis_item in axes:
                count *= self.data.shape[axis_item]
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def relu(self) -> Tensor:
        """max(x, 0). The subgradient at 0 is 0, as in PyTorch."""

        mask = self.data > 0.0
        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad * mask)

        out = self._bind(self.data * mask, (self,), backward)
        out_box["out"] = out
        return out

    def log_softmax(self, axis: int = -1) -> Tensor:
        """Stable log-softmax: z - max(z) - log Σ exp(z - max(z)).

        The derivative with respect to z is g - softmax(z) * Σg, along the
        class axis. Subtracting the max does not change the result; it only
        keeps exp(1000) from becoming inf.
        """

        maximum = np.max(self.data, axis=axis, keepdims=True)
        shifted = self.data - maximum
        log_normalizer = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        data = shifted - log_normalizer
        out_box = {}

        def backward():
            if not self.requires_grad:
                return
            upstream = out_box["out"].grad
            probs = np.exp(data)
            summed = np.sum(upstream, axis=axis, keepdims=True)
            self.grad = _accumulate(self.grad, upstream - probs * summed)

        out = self._bind(data, (self,), backward)
        out_box["out"] = out
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        """softmax = exp(log_softmax). The sum of the probabilities has derivative 0."""

        return self.log_softmax(axis=axis).exp()

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, np.reshape(out_box["out"].grad, self.data.shape))

        out = self._bind(np.reshape(self.data, shape), (self,), backward)
        out_box["out"] = out
        return out

    def transpose(self, axes=None):
        out_box = {}

        def backward():
            if not self.requires_grad:
                return
            if axes is None:
                restored = np.transpose(out_box["out"].grad)
            else:
                restored = np.transpose(out_box["out"].grad, np.argsort(axes))
            self.grad = _accumulate(self.grad, restored)

        out = self._bind(np.transpose(self.data, axes), (self,), backward)
        out_box["out"] = out
        return out


class Parameter(Tensor):
    """A leaf Tensor an optimizer may update. Created with gradient enabled."""

    def __init__(self, data: ArrayLike) -> None:
        super().__init__(data, requires_grad=True)


def _wrap(value):
    if isinstance(value, Tensor):
        return value
    return Tensor(value)


def _restore_reduced_axes(grad, shape, axis, keepdims):
    grad = np.asarray(grad, dtype=np.float64)
    if axis is None:
        return np.broadcast_to(grad, shape).copy()
    if not isinstance(axis, tuple):
        axis = (axis,)
    if not keepdims:
        normalized = []
        for axis_item in axis:
            normalized.append(axis_item if axis_item >= 0 else axis_item + len(shape))
        for axis_item in sorted(normalized):
            grad = np.expand_dims(grad, axis_item)
    return np.broadcast_to(grad, shape).copy()


def _promote_matmul_grad(grad, left_was_vector, right_was_vector):
    """Put back the dimensions a vector product had squeezed out.

    A vector on the left enters as a row (axis -2) and a vector on the right
    as a column (axis -1). The product of two vectors is a scalar: both
    dimensions come back at once, because `expand_dims` does not accept
    axis -2 on a 0-d array.
    """

    grad = np.asarray(grad, dtype=np.float64)
    if grad.ndim == 0:
        return grad.reshape(1, 1)
    if left_was_vector:
        grad = np.expand_dims(grad, axis=-2)
    if right_was_vector:
        grad = np.expand_dims(grad, axis=-1)
    return grad


def _matmul_grad_left(grad, right, left_shape):
    """Gradient of A in A @ B, already shaped like A."""

    right = np.asarray(right, dtype=np.float64)
    left_was_vector = len(left_shape) == 1
    right_was_vector = right.ndim == 1
    grad = _promote_matmul_grad(grad, left_was_vector, right_was_vector)
    if right_was_vector:
        right = right.reshape(-1, 1)
    product = grad @ np.swapaxes(right, -1, -2)
    if left_was_vector:
        product = np.squeeze(product, axis=-2)
    return _unbroadcast(product, left_shape)


def _matmul_grad_right(left, grad, right_shape):
    """Gradient of B in A @ B, already shaped like B."""

    left = np.asarray(left, dtype=np.float64)
    left_was_vector = left.ndim == 1
    right_was_vector = len(right_shape) == 1
    grad = _promote_matmul_grad(grad, left_was_vector, right_was_vector)
    if left_was_vector:
        left = left.reshape(1, -1)
    product = np.swapaxes(left, -1, -2) @ grad
    if right_was_vector:
        product = np.squeeze(product, axis=-1)
    return _unbroadcast(product, right_shape)
