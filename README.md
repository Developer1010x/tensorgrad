# tensorgrad

A small reverse-mode automatic-differentiation engine and neural-network library written
in plain NumPy (about 560 lines of library code, comments included). It trains a multi-layer perceptron on the UCI
8x8 handwritten digits to **96.6% test accuracy in a few seconds on a laptop CPU**, and every
gradient is checked against both finite differences and PyTorch.

The aim is understanding rather than speed: each operation is a short, readable
forward computation plus a hand-written backward rule.

## What's inside

| Area | Contents |
|------|----------|
| `Tensor` | n-dimensional, float64, reverse-mode autodiff over a topologically sorted graph |
| Ops | `+ - * /`, `**` (constant exponent), `@` (2-D and batched), `exp`, `log`, `relu`, `tanh`, `sum`/`mean` (with `axis`, `keepdims`), `reshape`, `transpose`, `softmax`, `log_softmax`, `cross_entropy` |
| Broadcasting | NumPy broadcasting in the forward pass; gradients are *unbroadcast* (summed back) to each input's shape |
| Stability | `softmax`, `log_softmax` and `cross_entropy` use the max-subtraction / log-sum-exp trick |
| `nn` | `Module` (recursive parameter collection), `Linear`, `ReLU`, `Tanh`, `Sequential`, `MLP` |
| `optim` | `SGD` (with momentum), `Adam` (with bias correction) |
| `data` | a small shuffling `DataLoader`, a validated loader for the UCI optdigits files |

Runtime dependency: **numpy only**. Dev dependencies: `pytest`, and `torch`, used only
as a reference implementation in tests. `ruff` runs through `uvx` and is not a project dependency.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you).

```bash
make setup   # uv sync: creates .venv with numpy, pytest, torch
make test    # 150 gradient and behavior tests
make train   # downloads the dataset (SHA-256 checked) and trains the MLP
make lint    # ruff via uvx
```

```python
from tensorgrad import Tensor

a = Tensor(2.0, requires_grad=True)
b = Tensor(-3.0, requires_grad=True)
loss = (a * b + 10.0) * -2.0
loss.backward()
print(a.grad, b.grad)   # 6.0 -4.0
```

## Design

```
            forward: build the graph                     backward: walk it in reverse
  x ──┐                                          
      ├─► [matmul] ─► h ─► [add] ─► z ─► [relu] ─► ... ─► logits ─► [cross_entropy] ─► loss
  W ──┘                    ▲                                              │
  b ───────────────────────┘                                              │ loss.backward()
                                                                          ▼
   1. topological sort (iterative DFS)   2. loss.grad = 1   3. for node in reversed(order):
                                                                  node._backward()
   each _backward() applies the local derivative and ADDS into parent.grad,
   calling unbroadcast() so that grad.shape == parent.shape
```

Each `Tensor` stores `data` (a NumPy array), `grad`, its `_parents`, and a `_backward`
closure. Every op is one method: compute the forward result, then define a closure that
turns `out.grad` into gradients for its inputs. `backward()` orders the graph so a node's
gradient is complete before it is passed further back.

```
src/tensorgrad/
  tensor.py   Tensor, every op and its backward rule, unbroadcast, no_grad, backward()
  nn.py       Module, Linear, ReLU, Tanh, Sequential, MLP
  optim.py    SGD (momentum), Adam
  data.py     DataLoader, load_optdigits
scripts/
  download_digits.py   fetches the UCI files and checks SHA-256
  train_digits.py      the training demo
tests/
  ops.py               one table of 34 op cases, shared by both gradient suites
  test_gradcheck.py    central finite differences vs analytic gradients
  test_vs_torch.py     forward values and gradients vs PyTorch float64, 3 random seeds
  test_core.py         unbroadcast, stability, graph mechanics, nn, optimizers vs torch.optim, data
```

## Results

Dataset: [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits),
8x8 images with pixel values 0–16 (scaled to [0, 1]). It ships as a fixed split:
3,823 training images and 1,797 test images. The test set is used only for the final number.

Model: MLP 64 → 128 → 64 → 10 with ReLU (17,226 parameters), batch size 64, 30 epochs.
Measured on an Apple M4, CPU only, with `scripts/train_digits.py`:

| Optimiser | Seed | Final train loss | Test accuracy | Training time |
|-----------|------|------------------|---------------|---------------|
| Adam, lr 1e-3 | 0 | 0.0078 | **96.61%** (1736/1797) | 2.26 s |
| Adam, lr 1e-3 | 1 | — | 96.72% (1738/1797) | 2.07 s |
| Adam, lr 1e-3 | 2 | — | 96.38% (1732/1797) | 2.95 s |
| SGD, lr 0.05, momentum 0.9 | 0 | 0.0023 | 96.33% (1731/1797) | 5.05 s |

Wall-clock time depends on machine load: the same seed-0 Adam run took 0.71 s on an
idle machine and 2.26 s under `make train`. Accuracy is deterministic for a given seed.

Output of `make train`:

```
train (3823, 64)  test (1797, 64)
model MLP[64, 128, 64, 10]  params=17226  optim=adam  seed=0
epoch   1  loss 1.4871  train_acc 0.8896
epoch   5  loss 0.1236  train_acc 0.9728
epoch  10  loss 0.0631  train_acc 0.9861
epoch  15  loss 0.0351  train_acc 0.9942
epoch  20  loss 0.0205  train_acc 0.9948
epoch  25  loss 0.0130  train_acc 0.9992
epoch  30  loss 0.0078  train_acc 0.9995
training time 2.26s  (30 epochs)
TEST ACCURACY 0.9661  (1736/1797)
```

Train accuracy reaches 99.95% while test accuracy stays around 96.5%. The model overfits a little,
and the code has no regularisation (see limitations).

### How the gradients are tested

- **Finite differences:** for each of the 34 op cases, `L = sum(op(inputs) * R)` with
  random `R` is perturbed by ±1e-6 for every input element, and the central difference must
  match the analytic gradient (rtol 1e-5).
- **PyTorch oracle:** the same 34 cases run in float64 with 3 seeds. Forward outputs and
  gradients must match `torch` to rtol 1e-10.
- **Optimisers:** 10 steps of `SGD`, `SGD(momentum)` and `Adam` must follow the same
  parameter trajectory as `torch.optim` (rtol 1e-9).
- **Do the tests catch bugs?** Five deliberate bugs were injected one at a time into a copy of `tensor.py`
  (unbroadcast that skips size-1 axes, a wrong softmax backward, a wrong tanh derivative, matmul
  gradient off by 0.1%, cross-entropy without the one-hot subtraction). Every one made the
  suite fail: 17, 8, 8, 15 and 7 failing tests respectively.

## Limitations

- **CPU and float64 only.** No GPU, no float32/float16, no kernel fusion. The aim is to make the
  maths visible, not to be fast.
- **No higher-order gradients.** Backward rules work on raw NumPy arrays, so you cannot
  differentiate a gradient.
- **Small op set.** `pow` takes only a constant exponent. `matmul` needs ≥2-D inputs. No
  indexing/slicing, concatenation, `max` as a differentiable op, convolution or dropout.
- **No regularisation or learning-rate schedule** (no weight decay, dropout or early stopping).
- **Small dataset.** 8x8 digits is much easier than 28x28 MNIST, so 96–97% is not a
  state-of-the-art claim. It shows that the engine trains a real classifier end to end.
- **Checksums are trust-on-first-use.** The pinned SHA-256 values in `download_digits.py` were
  recorded from the first download from the UCI archive. They catch later corruption or changes,
  but they do not prove the original file was authentic.
- `backward()` keeps the whole graph in memory until the output is garbage collected, and leaf
  gradients accumulate until `zero_grad()` is called (the same as PyTorch).

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)

See [EXPLAINED.md](EXPLAINED.md) for a walkthrough of how the engine works.
