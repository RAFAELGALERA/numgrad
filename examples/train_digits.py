"""Dígitos 8×8 com um holdout. Aqui a acurácia de teste quer dizer alguma coisa."""

import numpy as np

from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy
from numgrad.datasets import digits


def fit_digits(epochs=25, lr=1e-2, batch_size=64, test_ratio=0.2):
    images, labels = digits()
    order = np.random.default_rng(0).permutation(labels.size)
    cut = int(labels.size * (1.0 - test_ratio))
    train_index, test_index = order[:cut], order[cut:]
    x_train, y_train = images[train_index], labels[train_index]
    x_test, y_test = images[test_index], labels[test_index]

    net = Sequential(
        Linear(64, 64, rng=np.random.default_rng(0)),
        ReLU(),
        Linear(64, 10, rng=np.random.default_rng(1)),
    )
    opt = Adam(net.parameters(), lr=lr)
    shuffle = np.random.default_rng(1)
    for _ in range(epochs):
        permutation = shuffle.permutation(y_train.size)
        for start in range(0, y_train.size, batch_size):
            index = permutation[start : start + batch_size]
            opt.zero_grad()
            loss = cross_entropy(net(Tensor(x_train[index])), y_train[index])
            loss.backward()
            opt.step()

    def accuracy(features, target):
        predicted = np.argmax(net(Tensor(features)).data, axis=1)
        return float(np.mean(predicted == target))

    return {
        "train_accuracy": accuracy(x_train, y_train),
        "test_accuracy": accuracy(x_test, y_test),
        "n_train": int(y_train.size),
        "n_test": int(y_test.size),
        "epochs": epochs,
    }


def main():
    result = fit_digits()
    print(
        f"treino {result['train_accuracy']:.1%} ({result['n_train']} imagens), "
        f"teste {result['test_accuracy']:.1%} ({result['n_test']} imagens), "
        f"{result['epochs']} épocas, Adam lr 0.01, lote 64, rede 64-64-10"
    )


if __name__ == "__main__":
    main()
