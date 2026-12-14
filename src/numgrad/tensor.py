"""Tensor com diferenciação automática em modo define-by-run.

Cada operação devolve um Tensor novo e, se algum input pede gradiente,
guarda os pais e uma função `_backward`. Essa função aplica só a derivada
local ao gradiente que já chegou do consumidor. `Tensor.backward` percorre
o grafo em ordem topológica inversa: é a regra da cadeia, escrita como
código. A derivada de cada operação está na docstring do método.

A visita com os números, feita para estudar e não como manual de
framework, está em `como-funciona.ipynb` na raiz do repositório. As
derivações estão em `docs/matematica.md`.
"""

import numpy as np


def _unbroadcast(grad, shape):
    """Soma `grad` nos eixos que o broadcasting tinha repetido.

    Se y = a + b e a foi esticado de (3, 1) para (3, 4), cada entrada de a
    é a mesma variável em quatro somas. A derivada dessa variável é a soma
    das quatro contribuições. Sem este passo, o gradiente teria a forma do
    resultado e não a do parâmetro.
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
    """Array com um gradiente opcional e uma aresta para os pais no grafo."""

    def __init__(self, data, requires_grad=False):
        self.data = np.array(data, dtype=np.float64, copy=True)
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self._prev = ()
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def T(self):
        return self.transpose()

    def zero_grad(self):
        self.grad = None

    def item(self):
        return self.data.item()

    def numpy(self):
        """Cópia dos valores, sem gradiente."""

        return self.data.copy()

    def backward(self, grad=None):
        """Propaga `grad` (por omissão, 1) até às folhas que pedem gradiente.

        Chamar duas vezes acumula nas folhas e recalcula os nós intermédios.
        Um resultado não escalar exige `grad`, porque há um Jacobiano e não
        um único número.
        """

        if grad is None:
            if self.data.shape != ():
                raise RuntimeError(
                    "backward em Tensor não escalar exige grad de saída; "
                    "reduza com .sum() ou passe o gradiente upstream."
                )
            upstream = np.ones_like(self.data)
        else:
            upstream = np.array(grad, dtype=np.float64, copy=True)
            if upstream.shape != self.data.shape:
                raise ValueError(f"grad {upstream.shape} não casa com o Tensor {self.data.shape}")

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
        """Produto elemento a elemento. d(a*b)/da = b, e o simétrico."""

        other = _wrap(other)
        out_box = {}

        def backward():
            upstream = out_box["out"].grad
            if self.requires_grad:
                self.grad = _accumulate(self.grad, _unbroadcast(upstream * other.data, self.data.shape))
            if other.requires_grad:
                other.grad = _accumulate(other.grad, _unbroadcast(upstream * self.data, other.data.shape))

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
        """Potência com expoente escalar. d(x^n)/dx = n x^(n-1)."""

        if isinstance(exponent, Tensor):
            raise TypeError("o expoente tem de ser escalar")
        power = float(exponent)
        out_box = {}

        def backward():
            if self.requires_grad:
                local = power * (self.data ** (power - 1.0))
                self.grad = _accumulate(self.grad, out_box["out"].grad * local)

        out = self._bind(self.data ** power, (self,), backward)
        out_box["out"] = out
        return out

    def __matmul__(self, other):
        """Produto matricial. dA = G @ Bᵀ e dB = Aᵀ @ G, com batch e vetores."""

        other = _wrap(other)
        out_box = {}

        def backward():
            upstream = out_box["out"].grad
            if self.requires_grad:
                self.grad = _accumulate(self.grad, _matmul_grad_left(upstream, other.data, self.data.shape))
            if other.requires_grad:
                right_grad = _matmul_grad_right(self.data, upstream, other.data.shape)
                other.grad = _accumulate(other.grad, right_grad)

        out = self._bind(self.data @ other.data, (self, other), backward)
        out_box["out"] = out
        return out

    def __rmatmul__(self, other):
        return _wrap(other) @ self

    def exp(self):
        """d(e^x)/dx = e^x, reutilizando o valor já calculado."""

        data = np.exp(self.data)
        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad * data)

        out = self._bind(data, (self,), backward)
        out_box["out"] = out
        return out

    def log(self):
        """d(log x)/dx = 1/x. Logaritmo natural."""

        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad / self.data)

        out = self._bind(np.log(self.data), (self,), backward)
        out_box["out"] = out
        return out

    def sum(self, axis=None, keepdims=False):
        """Cada elemento reduzido contribui com 1 para o gradiente."""

        out_box = {}

        def backward():
            if self.requires_grad:
                restored = _restore_reduced_axes(out_box["out"].grad, self.data.shape, axis, keepdims)
                self.grad = _accumulate(self.grad, restored)

        out = self._bind(np.sum(self.data, axis=axis, keepdims=keepdims), (self,), backward)
        out_box["out"] = out
        return out

    def mean(self, axis=None, keepdims=False):
        """Média = soma / n. O gradiente upstream é dividido por n."""

        if axis is None:
            count = self.data.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            count = 1
            for axis_item in axes:
                count *= self.data.shape[axis_item]
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def relu(self):
        """Máx(x, 0). O subgradiente em 0 é 0, como no PyTorch."""

        mask = self.data > 0.0
        out_box = {}

        def backward():
            if self.requires_grad:
                self.grad = _accumulate(self.grad, out_box["out"].grad * mask)

        out = self._bind(self.data * mask, (self,), backward)
        out_box["out"] = out
        return out

    def log_softmax(self, axis=-1):
        """log softmax estável: z - max(z) - log Σ exp(z - max(z)).

        A derivada em relação a z é g - softmax(z) · Σg, no eixo das classes.
        Subtrair o máximo não muda o resultado, só evita exp(1000) = inf.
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

    def softmax(self, axis=-1):
        """softmax = exp(log_softmax). A soma das probabilidades tem derivada 0."""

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
    """Tensor folha que um optimizador pode actualizar. Nasce com gradiente ligado."""

    def __init__(self, data):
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
    """Repõe as dimensões que o produto de vectores tinha espremido.

    Um vector à esquerda entra como linha (eixo -2) e um vector à direita
    como coluna (eixo -1). O produto de dois vectores é escalar: aí as duas
    dimensões voltam de uma vez, porque `expand_dims` não aceita eixo -2
    num array de dimensão 0.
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
    """Gradiente de A em A @ B, já com a forma de A."""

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
    """Gradiente de B em A @ B, já com a forma de B."""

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
