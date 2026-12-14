"""XOR: quatro pontos que uma camada linear não separa."""

import numpy as np

from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy
from numgrad.datasets import xor


def fit_xor(steps=400, lr=0.1):
    inputs, labels = xor()
    net = Sequential(
        Linear(2, 16, rng=np.random.default_rng(0)),
        ReLU(),
        Linear(16, 2, rng=np.random.default_rng(1)),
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
    return {"loss": float(loss.item()), "accuracy": accuracy, "predictions": predictions, "labels": labels}


def main():
    result = fit_xor()
    print(f"perda {result['loss']:.6f}")
    print(f"acurácia {result['accuracy']:.0%} em 400 passos de Adam (lr 0.1)")
    print(f"previsto {result['predictions'].tolist()}  rótulo {result['labels'].tolist()}")


if __name__ == "__main__":
    main()
