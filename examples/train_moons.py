"""Two half-moons. The boundary is curved; ReLU is what lets it bend."""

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
    print(f"loss {result['loss']:.6f}")
    print(
        f"accuracy {result['accuracy']:.1%} on the {result['n']} generated points, "
        "400 steps of Adam (lr 0.05)"
    )


if __name__ == "__main__":
    main()
