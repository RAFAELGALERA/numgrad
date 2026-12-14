"""Três conjuntos pequenos para ver se a rede aprende.

XOR e as luas são gerados aqui. Os dígitos 8×8 vêm de `data/digits.npz`,
com a fonte no ficheiro ao lado. Nenhum destes módulos importa o PyTorch.
"""

from importlib.resources import files

import numpy as np

def xor():
    """Quatro pontos. As classes 0 e 1 não são separáveis por uma recta."""

    inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    return inputs, labels


def moons(n=200, noise=0.08, seed=0):
    """Duas meias-luas intercaladas, no mesmo desenho do `sklearn.datasets.make_moons`."""

    outer = n // 2
    inner = n - outer
    theta_outer = np.linspace(0.0, np.pi, outer)
    theta_inner = np.linspace(0.0, np.pi, inner)
    outer_xy = np.stack((np.cos(theta_outer), np.sin(theta_outer)), axis=1)
    inner_xy = np.stack((1.0 - np.cos(theta_inner), 1.0 - np.sin(theta_inner) - 0.5), axis=1)
    inputs = np.concatenate((outer_xy, inner_xy), axis=0)
    labels = np.concatenate((np.zeros(outer, dtype=np.int64), np.ones(inner, dtype=np.int64)))
    inputs = inputs + noise * np.random.default_rng(seed).normal(size=inputs.shape)
    return inputs.astype(np.float64), labels


def digits():
    """1797 imagens 8×8, achatadas para 64 valores em [0, 1], e o dígito 0–9.

    Os pixels originais vão de 0 a 16. Dividir por 16 põe a entrada na escala
    em que a inicialização de He espera variáveis de ordem 1.
    """

    archive = np.load(files("numgrad.data").joinpath("digits.npz"))
    images = archive["images"].astype(np.float64) / 16.0
    labels = archive["labels"].astype(np.int64)
    return images, labels
