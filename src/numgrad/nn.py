"""Módulos no sentido de uma rede: parâmetros, forward, e a perda.

`Module` é o contrato. `Linear` é a aplicação afim y = x Wᵀ + b, com W
inicializado por He para a ReLU que costuma vir a seguir. A entropia
cruzada não faz softmax e depois log: passa pelo log-softmax estável e
pelo one-hot, e a regra da cadeia produz (softmax - one_hot) / N.
"""

import numpy as np

from numgrad.tensor import Parameter, Tensor


def _collect(value):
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
    """Unidade com parâmetros. `__call__` delega em `forward`."""

    def parameters(self):
        found = []
        for value in self.__dict__.values():
            found.extend(_collect(value))
        return found

    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    """Camada densa. `weight` tem forma (saídas, entradas), como no PyTorch.

    He normal: cada linha de W tem variância 2 / entradas. A ReLU deita
    fora metade do sinal em média e, sem o fator 2, a variância das
    activações cairia de camada para camada.
    """

    def __init__(self, in_features, out_features, bias=True, rng=None):
        if in_features < 1 or out_features < 1:
            raise ValueError("in_features e out_features têm de ser positivos")
        generator = np.random.default_rng() if rng is None else rng
        scale = np.sqrt(2.0 / in_features)
        self.weight = Parameter(generator.normal(0.0, scale, size=(out_features, in_features)))
        self.bias = Parameter(np.zeros((out_features,))) if bias else None

    def forward(self, inputs):
        if not isinstance(inputs, Tensor):
            inputs = Tensor(inputs)
        output = inputs @ self.weight.T
        if self.bias is not None:
            output = output + self.bias
        return output


class ReLU(Module):
    def forward(self, inputs):
        return inputs.relu()


class Softmax(Module):
    """Softmax ao longo de `axis` (por omissão, a última dimensão)."""

    def __init__(self, axis=-1):
        self.axis = axis

    def forward(self, inputs):
        return inputs.softmax(axis=self.axis)


class Sequential(Module):
    """Aplica cada camada à saída da anterior."""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs


def cross_entropy(logits, targets):
    """Entropia cruzada média entre logits e índices de classe.

    Para um exemplo, L = -log softmax(z)_y. No lote, é a média. O
    gradiente em z é (softmax(z) - one_hot(y)) / N. Implementado pela
    regra da cadeia em log_softmax, não por essa fórmula colada: a fórmula
    é o que os testes observam.
    """

    if not isinstance(logits, Tensor):
        logits = Tensor(logits)
    labels = np.asarray(targets)
    if labels.dtype.kind not in "iu":
        raise TypeError("targets são índices de classe, não probabilidades nem logits")
    labels = labels.astype(np.int64, copy=False)
    if labels.shape != logits.shape[:-1]:
        raise ValueError(f"targets {labels.shape} não casa com logits {logits.shape}")
    if labels.size == 0:
        raise ValueError("o lote está vazio")
    if np.any(labels < 0) or np.any(labels >= logits.shape[-1]):
        raise ValueError("há um índice de classe fora do intervalo")

    log_probs = logits.log_softmax(axis=-1)
    one_hot = np.zeros_like(log_probs.data)
    flat = one_hot.reshape(-1, one_hot.shape[-1])
    flat[np.arange(labels.size), labels.reshape(-1)] = 1.0
    return -(log_probs * Tensor(one_hot)).sum() / float(labels.size)
