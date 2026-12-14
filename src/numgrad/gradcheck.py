"""Verificação de gradiente por diferenças finitas centrais.

Para uma perda escalar f,

    (f(θ + ε e_i) - f(θ - ε e_i)) / (2ε) = ∂f/∂θ_i + O(ε²).

O termo de erro é quadrático: com ε = 10⁻⁵ e f suave de escala 1, a
diferença para o gradiente analítico fica muito abaixo de 10⁻⁴. Não
apanha um gradiente consistentemente errado que o PyTorch também tivesse
(não tem): apanha uma derivada local nossa que não é a da função que o
forward calcula. A ReLU não é diferenciável em 0; não ponha coordenadas
em cima do vértice.
"""

import numpy as np

from numgrad.tensor import Tensor


def gradcheck(fn, inputs, *, eps=1e-6, rtol=1e-4, atol=1e-6):
    """Compara `backward` com a diferença central. Levanta AssertionError se falhar.

    `fn` não recebe argumentos: lê os tensors de `inputs` pelo fecho e
    devolve uma perda escalar. Cada chamada reconstrói o grafo, que é o
    que permite perturbar `.data` e voltar a avaliar f.
    """

    tensors = list(inputs)
    if not tensors:
        raise ValueError("gradcheck precisa de pelo menos um Tensor")
    for tensor in tensors:
        if not isinstance(tensor, Tensor) or not tensor.requires_grad:
            raise ValueError("cada input tem de ser um Tensor com requires_grad=True")
        tensor.grad = None

    loss = fn()
    if not isinstance(loss, Tensor) or loss.data.shape != ():
        raise RuntimeError("gradcheck exige que fn devolva um Tensor escalar")
    loss.backward()

    analytical = []
    for tensor in tensors:
        if tensor.grad is None:
            raise RuntimeError("um input não recebeu gradiente analítico; não entra na perda?")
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
                f"gradcheck falhou no input {index}: "
                f"|analítico-numérico|={difference.flat[worst]:.3e} "
                f"(analítico={got.flat[worst]:.6e}, numérico={expected.flat[worst]:.6e}, "
                f"tolerância={tolerance.flat[worst]:.3e})"
            )
