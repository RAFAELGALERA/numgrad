"""Three small sets, to see whether the net learns.

XOR and the moons are generated here. The 8×8 digits come from
`data/digits.npz`; the citation is in the file next to it. None of these
modules imports PyTorch.
"""

from importlib.resources import files

import numpy as np


def xor() -> tuple[np.ndarray, np.ndarray]:
    """Four points. Classes 0 and 1 are not separable by a straight line."""

    inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    labels = np.array([0, 1, 1, 0], dtype=np.int64)
    return inputs, labels


def moons(n: int = 200, noise: float = 0.08, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved half-moons, in the same drawing as `sklearn.datasets.make_moons`."""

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


def digits() -> tuple[np.ndarray, np.ndarray]:
    """1797 images of 8×8, flattened to 64 values in [0, 1], and the digit 0–9.

    The original pixels run from 0 to 16. Dividing by 16 puts the input on
    the scale where He initialization expects values of order 1.
    """

    archive = np.load(files("numgrad.data").joinpath("digits.npz"))
    images = archive["images"].astype(np.float64) / 16.0
    labels = archive["labels"].astype(np.int64)
    return images, labels
