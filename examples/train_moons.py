"""Duas meias-luas. A fronteira é curva; a ReLU é o que a deixa dobrar."""

import numpy as np

from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy
from numgrad.datasets import moons


def fit_moons(steps=400, lr=0.05):
    inputs, labels = moons()
    net = Sequential(
        Linear(2, 32, rng=np.random.default_rng(0)),
        ReLU(),
        Linear(32, 2, rng=np.random.default_rng(1)),
    )
    opt = Adam(net.parameters(), lr=lr)
    batch = Tensor(inputs)
    loss = None
    for _ in range(steps):
        opt.zero_grad()
        loss = cross_entropy(net(batch), labels)
        loss.backward()
        opt.step()
    predictions = np.argmax(net(batch).data, axis=1)
    accuracy = float(np.mean(predictions == labels))
    return {"loss": float(loss.item()), "accuracy": accuracy, "n": int(labels.size)}


def main():
    result = fit_moons()
    print(f"perda {result['loss']:.6f}")
    print(
        f"acurácia {result['accuracy']:.1%} nos {result['n']} pontos gerados, "
        "400 passos de Adam (lr 0.05)"
    )


if __name__ == "__main__":
    main()
