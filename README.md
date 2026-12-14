# numgrad

Autograd and a small neural network in pure NumPy. Gradients are checked against PyTorch in `float64` and against central finite differences. This is a study exercise: not a research result, and not a replacement for PyTorch.

It shows the chain rule on a graph, the matrix calculus of a dense layer, a stable cross-entropy, and SGD with momentum and Adam. The guided reading, with outputs already saved, is [how-it-works.ipynb](how-it-works.ipynb). Derivations are in [docs/mathematics.md](docs/mathematics.md).

## What the three exercises show

Not a leaderboard. XOR and the moons are scored on the data they trained on. Only the digits have a holdout. The numbers come from one seeded run; the scripts repeat it.

| Exercise | What it checks | Result |
| --- | --- | --- |
| XOR, 4 points | a straight boundary cannot separate the classes; ReLU has to bend it | 100% in 400 steps, loss 0.000447 |
| Two moons, 200 points | a curved boundary, on the generated set, not a holdout | 100%, loss 0.000258 |
| 8×8 digits, 10 classes | softmax on 360 images the training loop never saw | train 99.9% (1437), test 98.6% (360) |

The 98.6% is one split only: 80/20, seed 0, a 64–64–10 net, 25 epochs, Adam at learning rate 0.01, batches of 64. The images are the 8×8 digits of E. Alpaydin and C. Kaynak (UCI, 1998), as shipped with scikit-learn. The citation is in `src/numgrad/data/__init__.py`.

```bash
python examples/train_xor.py
python examples/train_moons.py
python examples/train_digits.py
```

## Decisions

- Define-by-run. Each operation stores its parents and a local derivative. There is no static graph.
- `float64` only. In `float32` the finite-difference subtraction loses digits, and the tolerances would have to be wide enough to hide a wrong gradient.
- The same layouts and recurrences as PyTorch: `weight` is `(out, in)`, the SGD buffer is born equal to `g`, and Adam corrects its bias. A mismatch is a bug, not a second design.
- Cross-entropy goes through a stable log-softmax. The closed form \((s - y) / N\) is what the tests observe. The code does not paste it.
- He normal, bias at zero, because the layer that usually follows is a ReLU.

\[
\frac{\partial L}{\partial A} = G B^{\mathsf T}, \qquad \frac{\partial L}{\partial B} = A^{\mathsf T} G
\]

\[
\frac{\partial L}{\partial z} = \frac{s - y}{N}
\]

\[
v_t = \mu v_{t-1} + g_t, \qquad \hat m_t = \frac{m_t}{1 - \beta_1^t}
\]

## Known limitations

No convolution, sequences, GPU, dropout, batch normalization, or AdamW. The backward pass is Python over NumPy kernels: it shows the calculation, not the speed. Nothing here is a claim about generalization beyond that one digit split.

## How a gradient is accepted

Three checks, and they do not stand in for each other.

1. Closed forms, written in the test rather than computed by the library: broadcast add, \(x^2\), ReLU, log-softmax of a tie, one row of cross-entropy, two SGD steps, two Adam steps.
2. PyTorch, in `float64`, on the same shapes: batched and vector matmul, a whole network (values and gradients of the weights, the bias, and the input), and several steps of SGD and Adam.
3. `gradcheck`: the central difference \((f(\theta+\varepsilon)-f(\theta-\varepsilon))/2\varepsilon\) against `backward`, on a net whose ReLU inputs sit off the kink. Another test halves the analytical gradient and requires `gradcheck` to fail.

```bash
python -m pytest -q
```

## Layout

The package is the implementation. The notebook is the reading, not the source of truth.

| Path | Role |
| --- | --- |
| `src/numgrad/tensor.py` | the graph and the local derivatives |
| `src/numgrad/nn.py` | `Module`, layers, cross-entropy |
| `src/numgrad/optim.py` | SGD and Adam: they read `.grad` and write `.data`, and build no graph |
| `src/numgrad/gradcheck.py` | finite differences |
| `src/numgrad/datasets.py` | XOR, moons, and digits |
| `tests/` | pytest |
| `examples/` | the three exercises as scripts |
| `how-it-works.ipynb` | the guided reading, outputs already saved |
| `docs/mathematics.md` | the derivations |

`Module` is the contract: `__call__` delegates to `forward`, and `parameters` collects `Parameter`s in construction order.

## Install

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[test]"   # Windows
# .venv/bin/python -m pip install -e ".[test]"     # Linux or macOS
```

The core needs only NumPy. The `test` extra installs pytest and PyTorch, used only by the suite.

## The loop

```python
import numpy as np
from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy

x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])
net = Sequential(
    Linear(2, 16, rng=np.random.default_rng(0)),
    ReLU(),
    Linear(16, 2, rng=np.random.default_rng(1)),
)
opt = Adam(net.parameters(), lr=0.1)
for _ in range(400):
    opt.zero_grad()
    loss = cross_entropy(net(x), y)
    loss.backward()
    opt.step()
```

`Linear` stores `Parameter`s. `cross_entropy` builds the graph. `backward` fills `.grad`. `Adam.step` writes `.data`. With this seed the loop reaches loss 0.000447 and the prediction `[0, 1, 1, 0]`.

## License

MIT. See [LICENSE](LICENSE).
