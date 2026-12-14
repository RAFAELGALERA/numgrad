"""SGD com momentum e Adam, na mesma recorrência que o PyTorch.

Assim um passo com os mesmos gradientes produz os mesmos parâmetros, e a
suíte pode comparar número a número. Não há grafo aqui: o optimizador lê
`.grad` e escreve `.data`.
"""

import numpy as np


class SGD:
    """Gradiente descendente com momentum.

    Com dampening 0, que é o valor por omissão:

        v ← μ v + g
        θ ← θ - α v

    No primeiro passo o buffer nasce igual a g, não a zero. Com Nesterov,
    o passo usa g + μ v em vez de v. `weight_decay` soma λ θ a g antes
    do momentum: é penalização L2, não o AdamW.
    """

    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0, dampening=0.0, nesterov=False):
        if lr < 0:
            raise ValueError("lr não pode ser negativo")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov exige momentum > 0 e dampening = 0")
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.dampening = float(dampening)
        self.nesterov = bool(nesterov)
        self._velocity = [None] * len(self.params)

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()

    def step(self):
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
    """Adam com correção de viés, como em Kingma & Ba e no `torch.optim.Adam`.

        m ← β1 m + (1-β1) g
        v ← β2 v + (1-β2) g²
        θ ← θ - α (m / (1-β1^t)) / (sqrt(v / (1-β2^t)) + ε)

    Sem a divisão por (1-β^t), o primeiro passo trata m como se já tivesse
    a escala de g, quando na verdade nasceu em zero e só viu um gradiente.
    `weight_decay` é L2 acoplado ao gradiente, não AdamW.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        if lr < 0:
            raise ValueError("lr não pode ser negativo")
        beta1, beta2 = float(betas[0]), float(betas[1])
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("betas têm de estar em [0, 1)")
        self.params = list(params)
        self.lr = float(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self._moment = [np.zeros_like(param.data) for param in self.params]
        self._second = [np.zeros_like(param.data) for param in self.params]
        self._step = [0 for _ in self.params]

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()

    def step(self):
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
            param.data = param.data - self.lr * corrected_moment / (np.sqrt(corrected_second) + self.eps)
