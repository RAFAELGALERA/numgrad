# numgrad

A study project. It does not replace PyTorch, and it is not a model to ship. It exists so you can open, slowly, concepts a framework runs without showing:

1. **Multivariable calculus.** The chain rule on a graph. A gradient with the same shape as the parameter. The sum you owe when one variable enters several terms, which is what broadcasting hides. The derivative of softmax with cross-entropy, derived rather than pasted in.
2. **Linear algebra.** The matrix product and the two transposes in its gradient. The dense layer \(Y = X W^{\mathsf T} + b\). He initialization as variance control through a ReLU.
3. **Objects with one job each.** `Tensor` holds the value and the graph edge. `Parameter` is the leaf an optimizer may change. `Module` collects parameters and defines `forward`. The optimizer builds no graph: it reads `.grad` and writes `.data`.
4. **How the study stays honest.** Every formula has a closed-form number, the same number from PyTorch in `float64`, or a finite difference. The three checks do not stand in for each other.

Start with [how-it-works.ipynb](how-it-works.ipynb). Each section states the account, and the next cell prints the number the code produces. Derivations without that walk are in [docs/mathematics.md](docs/mathematics.md).

The core is NumPy, in `float64`. It does not import PyTorch or TensorFlow. PyTorch is only a test oracle.

## Layout

The implementation is the package. The notebook is the reading, not the source of truth.

| Path | Role |
| --- | --- |
| `src/numgrad/` | the library |
| `tests/` | pytest |
| `examples/` | the three exercises, as scripts |
| `how-it-works.ipynb` | the guided reading, outputs already saved |
| `docs/mathematics.md` | the derivations |

## Decisions

- Define-by-run. Each operation stores its parents and a local derivative. There is no static graph.
- `float64` only, so finite differences and the PyTorch comparison stay tight.
- The same layouts and recurrences as PyTorch (`weight` is `(out, in)`, the SGD buffer is born equal to `g`, Adam corrects its bias). A mismatch is a bug, not a second design.
- Cross-entropy goes through a stable log-softmax. The closed form \((s - y) / N\) is what the tests observe. The code does not paste it.
- He normal, bias at zero, because the layer that usually follows is a ReLU.

Three equations, before the code. The rest of the derivations are in the math note.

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

No convolution, sequences, GPU, dropout, batch normalization, or AdamW. Backward is Python over NumPy kernels: this teaches the account, not the speed. XOR and the moons are scored on the data they trained on. Only the digit split is a holdout, and only for that seed and that net.

## What is here

- `Tensor`: add, multiply, divide, power, exp, log, reductions, transpose, reshape, ReLU, softmax, and a stable log-softmax.
- `Linear`, `ReLU`, `Softmax`, `Sequential`, and mean cross-entropy.
- SGD with momentum (and Nesterov) and Adam with bias correction, on the same recurrence as PyTorch.
- Gradient checking by central finite differences.
- Three exercises: XOR, two moons, and 8×8 digits.

Left out on purpose: convolution, GPU, dropout, batch normalization, and AdamW. None of those formulas changes the argument.

`float32` would throw away digits in the finite-difference subtraction, and the tolerances would have to be wide enough to hide a wrong gradient.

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

## Three exercises

Not a leaderboard. Each one stops matching if a specific concept is wrong. The numbers are from one seeded run; the scripts repeat it.

| Exercise | What has to happen | Result |
| --- | --- | --- |
| XOR, 4 points | a linear net cannot separate the classes; ReLU has to bend the boundary | 100% in 400 steps, loss 0.000447 |
| Two moons, 200 points | the boundary is curved; the score is on the generated set, not a holdout | 100%, loss 0.000258 |
| 8×8 digits, 10 classes | a real softmax, on 360 test images the training loop never saw | train 99.9% (1437), test 98.6% (360) |

```bash
python examples/train_xor.py
python examples/train_moons.py
python examples/train_digits.py
```

The digits are E. Alpaydin and C. Kaynak's set (UCI, 1998) in the 8×8 version shipped with scikit-learn. Pixels run from 0 to 16 and are divided by 16 in the loader. The citation is in `src/numgrad/data/__init__.py`.

XOR and the moons only show that the graph can learn. Only the digit holdout says anything about generalization, and only for that split (80/20, seed 0), that 64–64–10 net, 25 epochs, Adam at lr 0.01, and batches of 64.

## How a gradient is accepted

Three oracles, and they do not replace each other.

1. Closed forms. Broadcast add, \(x^2\), ReLU, log-softmax of a tie, one row of cross-entropy, two SGD steps, two Adam steps. The numbers are written in the test, not computed by the library.
2. PyTorch, in `float64`, on the same shapes: batched and vector matmul, a whole network (values and gradients of the weights, the bias, and the input), and several steps of SGD and Adam.
3. `gradcheck`: the central difference \((f(\theta+\varepsilon)-f(\theta-\varepsilon))/2\varepsilon\) against `backward`, on a net whose ReLU inputs sit off the kink. Another test halves the analytical gradient and requires `gradcheck` to fail.

```bash
python -m pytest -q
```

## Map

| File | Job |
| --- | --- |
| `src/numgrad/tensor.py` | the graph and the local derivatives |
| `src/numgrad/nn.py` | `Module`, layers, cross-entropy |
| `src/numgrad/optim.py` | SGD and Adam, outside the graph: they read `.grad` and write `.data` |
| `src/numgrad/gradcheck.py` | finite differences |
| `src/numgrad/datasets.py` | XOR, moons, and digits |
| `docs/mathematics.md` | the derivations |

`Module` is the contract: `__call__` delegates to `forward`, and `parameters` collects `Parameter`s in construction order. `Sequential` is a list of modules. The optimizer is not a module and builds no graph.

## License

MIT. See [LICENSE](LICENSE).
