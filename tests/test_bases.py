"""The nets have to learn problems a linear layer cannot separate."""

import numpy as np

from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy


def _xor():
    inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = np.array([0, 1, 1, 0])
    return inputs, labels


def _moons(n=200, noise=0.08, seed=0):
    outer = n // 2
    inner = n - outer
    theta_outer = np.linspace(0.0, np.pi, outer)
    theta_inner = np.linspace(0.0, np.pi, inner)
    outer_xy = np.stack((np.cos(theta_outer), np.sin(theta_outer)), axis=1)
    inner_xy = np.stack((1.0 - np.cos(theta_inner), 1.0 - np.sin(theta_inner) - 0.5), axis=1)
    inputs = np.concatenate((outer_xy, inner_xy), axis=0)
    labels = np.concatenate((np.zeros(outer, dtype=int), np.ones(inner, dtype=int)))
    inputs = inputs + noise * np.random.default_rng(seed).normal(size=inputs.shape)
    return inputs, labels


def _fit(net, inputs, labels, steps, lr):
    params = net.parameters()
    opt = Adam(params, lr=lr)
    batch = Tensor(inputs)
    for _ in range(steps):
        opt.zero_grad()
        loss = cross_entropy(net(batch), labels)
        loss.backward()
        opt.step()
    predictions = np.argmax(net(batch).data, axis=1)
    return float(np.mean(predictions == labels))


def test_a_small_mlp_learns_xor():
    net = Sequential(
        Linear(2, 16, rng=np.random.default_rng(0)),
        ReLU(),
        Linear(16, 2, rng=np.random.default_rng(1)),
    )
    inputs, labels = _xor()
    accuracy = _fit(net, inputs, labels, steps=400, lr=0.1)
    assert accuracy == 1.0


def test_a_small_mlp_learns_two_moons():
    net = Sequential(
        Linear(2, 32, rng=np.random.default_rng(0)),
        ReLU(),
        Linear(32, 2, rng=np.random.default_rng(1)),
    )
    inputs, labels = _moons()
    accuracy = _fit(net, inputs, labels, steps=400, lr=0.05)
    assert accuracy >= 0.95
