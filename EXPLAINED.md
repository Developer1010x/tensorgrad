# tensorgrad, explained

This guide explains the ideas behind every file in this repo. Read it from top to bottom
the first time. Each section ends with the code that implements it. All numeric examples
were run with this library, so you can reproduce them in `uv run python`.

---

## 1. What a computational graph is

Any formula can be written as a chain of small steps. Take

```
L = (a * b + c) * f
```

and give each intermediate result a name:

```
a ──┐
    ├─► [mul] ─► e ──┐
b ──┘                ├─► [add] ─► d ──┐
c ───────────────────┘                ├─► [mul] ─► L
f ────────────────────────────────────┘
```

That picture is the **computational graph**. Nodes are values (tensors), and edges show
which value was computed from which. In tensorgrad you never draw the graph yourself.
Every operation records it as a side effect:

```python
e = a * b      # e._parents == (a, b), e._op == "mul"
```

Each node also stores a `_backward` closure that knows the local derivative of its own
operation and nothing else. The graph holds the overall structure, and each closure holds
the calculus for one step.

## 2. The chain rule and reverse-mode autodiff, with numbers

We want `dL/da`, `dL/db`, `dL/dc` and `dL/df`. Use `a = 2, b = -3, c = 10, f = -2`.

**Forward pass** (compute values left to right):

| node | formula | value |
|------|---------|-------|
| e | a·b | 2·(−3) = **−6** |
| d | e + c | −6 + 10 = **4** |
| L | d·f | 4·(−2) = **−8** |

**Backward pass** (compute gradients right to left). Start with `dL/dL = 1`.

The chain rule says: *gradient at a parent = gradient at the child × local derivative of the
child with respect to that parent.*

| step | local rule | result |
|------|-----------|--------|
| L = d·f | ∂L/∂d = f, ∂L/∂f = d | dL/dd = 1·(−2) = **−2**, dL/df = 1·4 = **4** |
| d = e + c | addition passes the gradient through unchanged | dL/de = **−2**, dL/dc = **−2** |
| e = a·b | ∂e/∂a = b, ∂e/∂b = a | dL/da = −2·(−3) = **6**, dL/db = −2·2 = **−4** |

Running it in tensorgrad:

```python
a, b, c, f = [Tensor(v, requires_grad=True) for v in (2.0, -3.0, 10.0, -2.0)]
L = (a * b + c) * f
L.backward()
# L = -8.0;  a.grad = 6.0, b.grad = -4.0, c.grad = -2.0, f.grad = 4.0
```

**Why "reverse mode"?** One backward pass gives the gradient of a single output (the scalar
loss) with respect to *every* input at once. A neural net has millions of inputs (its
weights) and one loss, so reverse mode costs about one extra forward pass. Forward mode does the
opposite. It needs one pass per input, which works well for few inputs and many outputs but
badly for training. This is what "backpropagation" means.

**Gradients accumulate.** If a value is used twice (for example `y * y + y`), it gets
gradient from each use, and those contributions **add**. That is why every backward rule
calls `_accumulate` (`grad += ...`) instead of assigning. `test_diamond_graph_counts_both_paths`
checks this.

## 3. Why topological order

A node's `_backward` passes on `node.grad`, so `node.grad` must be **complete** first.
That means every node that consumed `node` has already sent its contribution back. If `d` is
used by both `L1` and `L2`, then both must run their backward before `d` does.

A **topological order** lists every node after all of its parents. Reversing it puts every
node after all of its consumers. That is exactly the order we need, and with it each
`_backward` runs exactly once.

`Tensor.backward()` builds the order with an iterative depth-first search. A node is appended
only after all of its parents have been appended. The search is iterative rather than
recursive so that a graph 5,000 ops deep does not hit Python's recursion limit
(`test_deep_chain_does_not_hit_recursion_limit`). Then:

```python
self.grad = ones                 # dL/dL = 1
for node in reversed(order):
    node._backward()
```

## 4. Broadcasting and gradient "unbroadcasting"

NumPy lets you add a `(4, 3)` matrix and a `(3,)` vector. The vector is reused for each of the
4 rows. This is **broadcasting**. In a neural net it happens on every `x @ W + b`: the bias has
shape `(1, out)` and the batch has shape `(N, out)`.

For gradients, the rule is: **if one input value was used in k output positions, its
gradient is the sum of the k upstream gradients.** So the incoming gradient (shape of
the output) must be reduced back to the input's shape. `unbroadcast(grad, shape)` does that
in two steps:

1. Broadcasting adds dimensions on the **left**, so sum over leading axes until `grad.ndim == len(shape)`.
2. Wherever the input had size 1 but the gradient doesn't, sum over that axis with `keepdims=True`.

Example run in tensorgrad: `x` is `(1, 3)`, `W` is `(1, 3)` and `B` is `(2, 1)`, so
`x * W + B` is `(2, 3)`. After `.sum().backward()`:

- `B.grad == [[3], [3]]`, because each `B` value was added to the 3 columns of its row.
- `x.grad == [[2, 2, 2]]`, because each `x` value (times `W = 1`) appeared in both rows.

Without unbroadcasting, the bias gradient would have shape `(N, out)` and the optimiser update
would fail or, worse, broadcast silently. When `unbroadcast` was deliberately broken in a mutation
test, 17 tests failed.

Code: `unbroadcast()` at the top of `tensor.py`. It is called by `add`, `mul` and `matmul` (the
batch dimensions of a batched matmul broadcast too).

## 5. Softmax and cross-entropy: the stability trick and the gradient

**Softmax** turns logits `z` into probabilities: `s_i = exp(z_i) / Σ_j exp(z_j)`.

**The problem:** `exp(1000)` overflows to `inf`, and `inf / inf = nan`. Run in this repo:

```
naive  exp(z)/sum(exp(z))  for z = [1000, 0, -1000]  ->  [nan, 0, 0]
z.softmax()                                          ->  [1, 0, 0]
```

**The trick:** softmax doesn't change if you subtract the same constant from every logit,
because the factor `exp(-c)` cancels between numerator and denominator. Choose `c = max(z)`.
Then the largest exponent is `exp(0) = 1`, so nothing overflows, and the denominator is at
least 1, so there is no division by zero.

**log_softmax** has a second trap. `log(softmax)` of a tiny probability is `log(0) = -inf`.
The fix is to never form the probability:

```
log_softmax(z) = (z - max) - log(Σ exp(z - max))      # the "log-sum-exp" trick
```

**Cross-entropy** for one example with true class `y` is `-log_softmax(z)[y]`. We take the
mean over the batch.

**Its gradient is remarkably simple:**

```
dL/dz = (softmax(z) - one_hot(y)) / N
```

Derivation for one example: `L = -z_y + log Σ_j exp(z_j)`. Differentiating with respect to `z_i`
gives `-[i = y] + exp(z_i)/Σ exp(z_j) = s_i - [i = y]`. In words: push the correct class's
probability up and all the others down, in proportion to how confident the model was.
`cross_entropy` implements this fused rule directly instead of chaining `log_softmax` and
indexing. That is faster and more stable.

For a standalone `softmax` the backward is the Jacobian-vector product
`s * (g - Σ g·s)`. For `log_softmax` it is `g - s * Σ g`. Both avoid building the full
C×C Jacobian.

## 6. How the optimisers work

All optimisers read `p.grad` and change `p.data` in place. Call `zero_grad()` before each
`backward()`, because leaf gradients accumulate.

**SGD:** `p ← p − lr · g`. Take a step downhill, scaled by the learning rate.

**SGD with momentum:**
```
v ← μ·v + g
p ← p − lr·v
```
`v` is a running sum of past gradients that decays by μ (usually 0.9). Directions that
point the same way every step build up speed, roughly `1/(1−μ)` = 10× for μ = 0.9. Directions
that flip back and forth cancel out. This damps zig-zagging in narrow valleys.

**Adam:**
```
m ← β1·m + (1−β1)·g          # mean of gradients (momentum)
v ← β2·v + (1−β2)·g²         # mean of squared gradients (scale)
m̂ = m / (1−β1^t),  v̂ = v / (1−β2^t)   # bias correction
p ← p − lr · m̂ / (√v̂ + ε)
```
Dividing by `√v̂` gives each parameter its own step size. Parameters with large, noisy
gradients take smaller steps, and those with small, consistent gradients take larger ones. **Bias correction**
is needed because `m` and `v` start at 0. Early on they are too small, and dividing by
`1 − β^t` (which is small when `t` is small) scales them back up. `test_optimizer_trajectory_matches_torch`
checks that all three optimisers follow `torch.optim` step for step.

On the digits demo, Adam (lr 1e-3) reached 96.61% test accuracy and SGD with momentum
(lr 0.05) reached 96.33% (see the README table).

## 7. Guided tour of the files

**`src/tensorgrad/tensor.py`** is the core.
- `no_grad()`: a context manager that turns off graph building, used for evaluation.
- `unbroadcast()`: section 4.
- `Tensor.__init__`: stores `data` (always float64), `grad`, `_parents`, `_backward` and `_op`.
- `_result()`: creates an output node and links it into the graph only if some parent
  requires grad. Constants and `no_grad` blocks therefore build no graph.
- `_accumulate()`: `grad += g`, creating zeros on first use.
- Ops: each one is a forward line plus a `_backward` closure. Read `__mul__` first, then
  `__matmul__` (`dA = dC·Bᵀ`, `dB = Aᵀ·dC`), then `sum` (re-insert reduced axes, then
  broadcast), then the softmax family.
- `sub`, `neg` and `div` are built from `add`, `mul` and `pow`, so they need no backward rules of their own.
- `backward()`: topological sort, seeds the gradient, then runs closures in reverse.

**`src/tensorgrad/nn.py`**
- `Module.parameters()` walks the module's attributes recursively (including lists of
  layers) and returns every `requires_grad` tensor once.
- `Linear` computes `x @ W + b`, with W drawn from `U(±√(6/fan_in))` (He/Kaiming uniform). This
  keeps activation variance roughly constant through ReLU layers. The bias is `(1, out)` and
  broadcasts over the batch.
- `MLP([64, 128, 64, 10])` builds Linear-ReLU-Linear-ReLU-Linear and outputs raw logits,
  because the loss applies softmax itself.

**`src/tensorgrad/optim.py`**: section 6.

**`src/tensorgrad/data.py`**
- `DataLoader` shuffles indices each epoch (so x and y stay paired) and yields mini-batches.
  The last batch may be smaller.
- `load_optdigits` parses the 65-column CSV, scales pixels from 0–16 to 0–1, and checks shape and
  ranges so a corrupted file fails loudly.

**`scripts/download_digits.py`** downloads the two UCI files over HTTPS, compares their
SHA-256 against pinned values, and deletes the file and exits non-zero on a mismatch.
**`scripts/train_digits.py`** runs the training loop: forward → `cross_entropy` →
`zero_grad` → `backward` → `step`. It then evaluates under `no_grad`.

**`tests/`**
- `ops.py` holds one table of 34 cases. Each case has a name, input shapes, an op and an input
  domain (for example positive inputs for `log`, and values away from 0 for `relu` because its kink breaks finite differences).
- `test_gradcheck.py` compares against central finite differences. Multiplying the output by a random `R`
  before summing tests the full Jacobian, not just one direction.
- `test_vs_torch.py` uses the same cases in PyTorch float64 and requires a match to about 1e-10.
- `test_core.py` covers behaviour: stability with ±50,000 logits, gradient accumulation,
  diamond graphs, deep graphs, `no_grad`, the nn layers, optimisers compared with `torch.optim`, and the DataLoader.

## 8. Ten likely interview questions

**1. What is the difference between forward-mode and reverse-mode autodiff, and why do frameworks
use reverse mode for training?**
Forward mode carries derivatives along with values and needs one pass per *input*. Reverse
mode records the graph, then makes one backward pass per *output*. Training has one scalar loss and
millions of parameters, so reverse mode gets every gradient for about 2–3× the cost of the
forward pass. The price is memory, because intermediate activations must be kept until the backward pass.

**2. Why must backpropagation follow a topological order?**
A node may only pass its gradient on after the gradient is complete, meaning every consumer has
contributed. Reverse topological order guarantees this, and each node's backward runs exactly once.

**3. Why do gradients accumulate (`+=`) and not assign?**
A value used in several places affects the loss through each path. By the multivariable
chain rule, the total derivative is the sum over paths. For the same reason, you must call
`zero_grad()` between steps, or the gradients from earlier batches are added in.

**4. What goes wrong with broadcasting in backward and how do you fix it?**
The upstream gradient has the output's (broadcast) shape. You must sum over the axes that
were broadcast, both the prepended axes and the size-1 axes, to get back to the input's shape. Otherwise shapes don't
match, or a bias gets a per-example gradient.

**5. Why subtract the max in softmax? Does it change the result?**
It does not change the result, because `exp(-c)` cancels. It prevents `exp` overflow to `inf` and the resulting
`nan`. For log-softmax, use log-sum-exp so you never take `log(0)`.

**6. What is the gradient of softmax + cross-entropy with respect to the logits?**
`softmax(z) − one_hot(y)`, divided by the batch size for a mean loss. That is why frameworks
fuse them: the rule is simple, cheap and numerically safe.

**7. Explain momentum and Adam. When might you pick SGD + momentum over Adam?**
Momentum keeps a decaying sum of gradients, which speeds up consistent directions and damps oscillation.
Adam adds a per-parameter scale (the running RMS of the gradients) plus bias correction. Adam
usually needs less tuning. Well-tuned SGD + momentum often generalises slightly better on
vision tasks and uses less optimiser memory (one buffer per parameter, versus two for Adam).

**8. Why does weight initialisation matter? What did you use?**
With poor scaling, activations and gradients shrink or blow up layer by layer
(vanishing or exploding gradients). He/Kaiming init, `Var(W) = 2/fan_in`, keeps the variance roughly
constant through ReLU layers. Here it is the uniform form `U(±√(6/fan_in))`.

**9. How do you know your gradients are correct?**
Use a finite-difference gradient check, `(f(x+ε) − f(x−ε)) / 2ε`, in float64 with ε ≈ 1e-6, on
inputs away from non-differentiable points. Also compare against a trusted framework. To show the
checks have teeth, inject bugs on purpose and confirm the tests fail.

**10. What costs memory in training, and how do real systems reduce it?**
Activations saved for the backward pass, gradients and optimiser state (Adam keeps 2 extra
copies of the weights). Real systems use mixed precision (fp16/bf16), activation
checkpointing (recompute activations instead of storing them), gradient accumulation for large
effective batches, and sharding optimiser state across devices (ZeRO/FSDP). This is where
ML fundamentals meet AI infrastructure: GPU memory, not compute, is often the
limiting factor.
