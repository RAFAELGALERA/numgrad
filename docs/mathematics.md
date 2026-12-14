# The mathematics the code implements

A study note, not a framework manual. The project exists to make the chain rule, the matrix product, and the contract between tensor, layer, and optimizer visible. The walk with the numbers the code prints is [how-it-works.ipynb](../how-it-works.ipynb), at the repository root. The derivations are here. The code in `src/numgrad` is the same calculation, written for an array instead of a symbol. When the two disagree, the suite fails: against a closed form, against PyTorch, or against a finite difference.

Notation: a Tensor holds an array \(x\) and, if gradient was requested, the derivative of the scalar loss \(L\) with respect to that array. Write \(\partial L / \partial x\), with the same shape as \(x\).

## 1. The graph is the chain rule

Each operation returns a new Tensor. If any parent requires gradient, the child stores those parents and a local function. The local function does not know the whole loss. It only knows the derivative of its own operation, applied to the gradient that has already arrived from above.

If \(y = f(u)\) and \(u = g(x)\),

\[
\frac{\partial L}{\partial x}
  = \frac{\partial L}{\partial y} \frac{\partial y}{\partial u} \frac{\partial u}{\partial x}.
\]

`Tensor.backward` runs the chain rule in this order, which is the order in the method:

1. If the loss is scalar and no gradient was passed, the upstream gradient is \(1\).
2. If the tensor has no parents, it is a leaf: add that gradient to whatever was already there, and return.
3. Visit parents before the child, and record the child last. The list runs from the leaves to the root. A node is entered after what it depends on, not after the nodes that depend on it.
4. Clear the gradient of intermediate nodes. Leaves are left alone.
5. Write the upstream gradient onto the root. Do not accumulate on the root: this call brings a fresh gradient.
6. Walk the list in reverse, root first. The local function of \(y\) reads `y.grad`, already written by whoever consumes \(y\), and adds into each parent the product with the local derivative.

At the end, the leaves — the `Parameter`s and any Tensor created with `requires_grad=True` — hold \(\partial L / \partial \theta\).

Calling `backward` again on the same graph accumulates on the leaves. Intermediate nodes are recomputed, not added to themselves: if an intermediate gradient is not cleared at the start of the second pass, the message going down the graph is already inflated and the leaf receives twice the double. A test pins this on \(x^2\): the gradient is \(2x\), and the second call takes it to \(4x\), not to \(6x\).

A non-scalar result does not have one gradient. It has a Jacobian. `backward()` with no argument refuses unless the Tensor is scalar, in which case the upstream gradient is \(1\).

## 2. Broadcasting is the same variable, repeated

Adding an array of shape \((3, 1)\) to one of shape \((1, 4)\) produces \((3, 4)\). The entry \(a_i\) was used in four sums. If \(L\) depends on all of them,

\[
\frac{\partial L}{\partial a_i} = \sum_j \frac{\partial L}{\partial y_{ij}}.
\]

That is the chain rule for a variable that appears more than once, not a new rule. `_unbroadcast` sums the gradient over axes that had size 1 on the operand and a larger size on the result, and also over axes broadcasting added on the left. Without it, the gradient of a bias of shape `(10,)` on a batch `(32, 10)` would have shape `(32, 10)`, and the optimizer would have nothing of the right shape to add to \(b\).

The same thing happens for the elementwise product. If \(y_{ij} = a_i b_j\),

\[
\frac{\partial L}{\partial a_i} = \sum_j \frac{\partial L}{\partial y_{ij}} b_j.
\]

## 3. Matrix product

For matrices, \(Y = AB\) with \(A\) of shape \((n, k)\) and \(B\) of shape \((k, m)\). The differential is \(dY = dA\, B + A\, dB\). The gradient coming down, \(G = \partial L / \partial Y\), contracts with it:

\[
\frac{\partial L}{\partial A} = G B^{\mathsf T}, \qquad
\frac{\partial L}{\partial B} = A^{\mathsf T} G.
\]

A vector is a matrix with one dimension removed: on the left it enters as a row, on the right as a column, and that dimension is removed from the result. The gradient walks the same path backwards and squeezes again. Batches are axes to the left of the last two dimensions. If one side did not have that axis, it was repeated, and the matching gradient is summed over the batch. That is the same `_unbroadcast` as in section 2.

The dense layer uses this rule with PyTorch's layout. The weight \(W\) has shape `(outputs, inputs)` and

\[
Y = X W^{\mathsf T} + b.
\]

The bias is broadcast across the batch, so \(\partial L / \partial b\) is \(G\) summed over the batch rows.

## 4. ReLU

\[
\operatorname{ReLU}(x) = \max(x, 0), \qquad
\frac{\partial}{\partial x}\operatorname{ReLU}(x) =
\begin{cases}
1 & x > 0 \\
0 & x \le 0.
\end{cases}
\]

At zero the function is not differentiable. The subgradient is the interval \([0, 1]\). The value chosen is 0, which is what PyTorch uses. A finite difference sitting exactly on zero is not reliable: the step \(\varepsilon\) lands on both sides of a kink. Gradient checking for ReLU uses inputs kept away from zero.

## 5. Log-softmax and cross-entropy

The softmax of a logit vector \(z\) is

\[
s_i = \frac{e^{z_i}}{\sum_k e^{z_k}}.
\]

Taken directly, \(e^{1000}\) overflows. Subtracting the max does not change \(s\), because \(e^{z_i - c} / \sum_k e^{z_k - c} = s_i\). The stable log-softmax is

\[
\log s_i = z_i - \max_k z_k - \log \sum_k \exp(z_k - \max_k z_k).
\]

The cross-entropy of one example with class \(y\), in one-hot form, is

\[
L = - \sum_i y_i \log s_i = - \log s_y.
\]

On a batch, the library's loss is the mean, not the sum. Forgetting the \(1/N\) multiplies every gradient by \(N\), and the closed-form test catches it.

The derivative, the long way. First,

\[
\frac{\partial \log s_i}{\partial z_j} = \delta_{ij} - s_j.
\]

Then, with \(y\) summing to 1,

\begin{align*}
\frac{\partial L}{\partial z_j}
  &= - \sum_i y_i (\delta_{ij} - s_j) \\
  &= - y_j + s_j \sum_i y_i \\
  &= s_j - y_j.
\end{align*}

The batch mean divides by \(N\). The code does not paste this formula. It multiplies log-softmax by the one-hot, sums, divides by \(N\), and flips the sign. The log-softmax chain rule, \(g - s \sum g\), produces \(s - y\) on its own. The test with one row of logits \((1, 2, 3)\) and class 2 compares the number with this closed form, and another test compares a batch with `torch.nn.functional.cross_entropy`.

Two consequences worth seeing once:

- The probabilities sum to 1 identically, so the gradient of \(\sum_i s_i\) is zero. There is a test for that.
- On a tie of huge logits, \(s_i = 1/C\) and \(L = \log C\). The naive version, `log(softmax(z))` without subtracting the max, returns `nan`.

## 6. He initialization

A linear layer with independent zero-mean weights of variance \(\sigma^2\), and independent inputs of variance \(v\), produces a pre-activation of variance \(n_{\mathrm{in}} \sigma^2 v\). ReLU zeros about half of the values, and the output variance drops by about half. To keep the variance from shrinking layer by layer,

\[
\sigma = \sqrt{\frac{2}{n_{\mathrm{in}}}}.
\]

The bias starts at zero. The generator can be injected so a test can repeat the same draw; without it, each `Linear` draws again.

## 7. SGD with momentum

The recurrence, with dampening 0, the default, is PyTorch's:

\begin{align*}
v_t &= \mu v_{t-1} + g_t, \\
\theta_t &= \theta_{t-1} - \alpha v_t.
\end{align*}

On the first step there is no \(v_0\): the buffer is born equal to \(g_1\), not to zero. With Nesterov the step uses \(g_t + \mu v_t\) instead of \(v_t\).

`weight_decay` is not a second optimizer. It adds \(\lambda \theta\) to the gradient before the momentum. That is an L2 penalty. It is not AdamW, where the decay is subtracted from the parameter outside the moment.

Two steps with \(\theta = 1\), \(g = 0.5\), \(\alpha = 0.1\), and \(\mu = 0.9\) give \(\theta = 0.95\) and then \(0.855\). The test has those numbers written down, and another test walks several steps next to `torch.optim.SGD`, including dampening, where the first step does not carry the factor \((1 - \tau)\).

## 8. Adam and the bias correction

With \(m_0 = v_0 = 0\),

\begin{align*}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, \qquad
\hat v_t = \frac{v_t}{1-\beta_2^t}, \\
\theta_t &= \theta_{t-1} - \alpha \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}.
\end{align*}

If \(g_t\) were constant and equal to \(g\), the expectation of \(m_t\) would be \(g (1-\beta_1^t)\), not \(g\). Dividing by \(1-\beta_1^t\) undoes that factor. Without it, the first step is too timid: \(m_1 = (1-\beta_1) g\) instead of \(g\).

With the correction, at step 1, \(\hat m_1 = g\) and \(\hat v_1 = g^2\), so the step moves by almost exactly \(\alpha\) in the direction of the sign of \(g\), as long as \(|g|\) is much larger than \(\varepsilon\). The test sets \(\theta = 1\), \(g = 0.5\), \(\alpha = 0.1\) and requires \(\theta = 0.9\). Step 2 still closes at \(0.8\). An Adam without bias correction hits neither.

The `weight_decay` on this Adam is the one in `torch.optim.Adam`: \(\lambda \theta\) enters the gradient before the moments. AdamW would apply it outside. It is not implemented, on purpose.

Each parameter has its own step counter. A parameter with no gradient on a step does not advance its counter, as in PyTorch.

## 9. Finite differences

For one coordinate,

\[
\frac{f(\theta + \varepsilon e_i) - f(\theta - \varepsilon e_i)}{2\varepsilon}
  = f'(\theta_i) + O(\varepsilon^2).
\]

The central difference cancels the order-\(\varepsilon\) term. With \(\varepsilon = 10^{-5}\) and a smooth loss of scale 1, the truncation error sits well below \(10^{-4}\). `gradcheck` compares this estimate with `backward` and fails if the gap exceeds \(\mathrm{atol} + \mathrm{rtol} \max(|a|, |n|)\).

This catches a local derivative that is not the derivative of the function the forward computed. It does not use PyTorch. PyTorch catches something else: a gradient of ours that is not the convention we claimed to implement (the weight transpose, the \(1/N\) in the loss, the first momentum step). The two oracles do not replace each other.

The library works in `float64`. In `float32` the finite difference loses digits when subtracting \(f(\theta+\varepsilon)\) and \(f(\theta-\varepsilon)\), and a PyTorch comparison would have to widen tolerances that hide real errors.

## 10. What this does not show

It does not show that the net generalizes beyond that digit holdout, and even there only for that split and that seed. It does not show convolution or sequences, and it does not show that the same graph would be fast: each operation is a NumPy kernel and the backward pass is Python. There is no GPU. Dropout, batch normalization, and AdamW were left out because they do not change the argument — they add formulas, not an idea that is not already here.
