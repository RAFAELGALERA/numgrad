"""Gradient checking by central finite differences.

For a scalar loss f,

    (f(θ + ε e_i) - f(θ - ε e_i)) / (2ε) = ∂f/∂θ_i + O(ε²).

The error term is quadratic: with ε = 10⁻⁵ and a smooth f of scale 1, the
gap to the analytical gradient sits well below 10⁻⁴. It does not catch a
gradient that is consistently wrong in a way PyTorch would share (PyTorch
does not): it catches a local derivative of ours that is not the derivative
of the function the forward computed. ReLU is not differentiable at 0; do
not put coordinates on the kink.
"""

from collections.abc import Callable, Iterable

import numpy as np

from numgrad.tensor import Tensor


def gradcheck(
    fn: Callable[[], Tensor],
    inputs: Iterable[Tensor],
    *,
    eps: float = 1e-6,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> None:
    """Compare `backward` with the central difference. Raises AssertionError on failure.

    `fn` takes no arguments: it reads the tensors in `inputs` from its closure
    and returns a scalar loss. Each call rebuilds the graph, which is what
    makes it possible to perturb `.data` and evaluate f again.
    """

    tensors = list(inputs)
    if not tensors:
        raise ValueError("gradcheck needs at least one Tensor")
    for tensor in tensors:
        if not isinstance(tensor, Tensor) or not tensor.requires_grad:
            raise ValueError("each input must be a Tensor with requires_grad=True")
        tensor.grad = None

    loss = fn()
    if not isinstance(loss, Tensor) or loss.data.shape != ():
        raise RuntimeError("gradcheck requires fn to return a scalar Tensor")
    loss.backward()

    analytical = []
    for tensor in tensors:
        if tensor.grad is None:
            raise RuntimeError(
                "an input received no analytical gradient; is it disconnected from the loss?"
            )
        analytical.append(np.array(tensor.grad, copy=True))

    numerical = []
    for tensor in tensors:
        estimate = np.empty_like(tensor.data)
        iterator = np.nditer(tensor.data, flags=["multi_index"], op_flags=["readwrite"])
        while not iterator.finished:
            index = iterator.multi_index
            original = tensor.data[index].copy()
            try:
                tensor.data[index] = original + eps
                plus = np.array(fn().data, copy=True)
                tensor.data[index] = original - eps
                minus = np.array(fn().data, copy=True)
            finally:
                tensor.data[index] = original
            estimate[index] = (plus - minus) / (2.0 * eps)
            iterator.iternext()
        numerical.append(estimate)

    for index, (got, expected) in enumerate(zip(analytical, numerical)):
        difference = np.abs(got - expected)
        tolerance = atol + rtol * np.maximum(np.abs(got), np.abs(expected))
        if np.any(difference > tolerance):
            worst = int(np.argmax(difference - tolerance))
            raise AssertionError(
                f"gradcheck failed on input {index}: "
                f"|analytical-numerical|={difference.flat[worst]:.3e} "
                f"(analytical={got.flat[worst]:.6e}, numerical={expected.flat[worst]:.6e}, "
                f"tolerance={tolerance.flat[worst]:.3e})"
            )
