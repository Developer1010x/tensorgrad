# Requirements

This document describes what tensorgrad does in version 0.1.0.

## Purpose

Show how reverse-mode automatic differentiation works, with an engine small enough to read that can still train a real classifier.

## Users

Students and developers learning how deep learning libraries compute gradients.

## Functional requirements

| ID | Requirement |
|---|---|
| F1 | Provide an n-dimensional `Tensor` that records the operations applied to it. |
| F2 | Compute gradients of a scalar output with `backward()`. |
| F3 | Support `+ - * /`, constant powers, matrix multiplication, `exp`, `log`, `relu`, `tanh`, `sum`, `mean`, `reshape`, `transpose`, `softmax`, `log_softmax` and `cross_entropy`. |
| F4 | Handle NumPy broadcasting, with gradients summed back to each input's shape. |
| F5 | Allow gradient tracking to be turned off with `no_grad()`. |
| F6 | Provide `Linear`, `ReLU`, `Tanh`, `Sequential` and `MLP` modules. |
| F7 | Provide SGD with momentum and Adam. |
| F8 | Provide a shuffling data loader and a loader for the UCI optical digits files. |
| F9 | Download the dataset and verify it against pinned SHA-256 checksums. |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Python 3.12 or later | `pyproject.toml` |
| N2 | NumPy is the only runtime dependency | `pyproject.toml` |
| N3 | Gradients agree with finite differences | `tests/test_gradcheck.py` |
| N4 | Values and gradients agree with PyTorch | `tests/test_vs_torch.py` |
| N5 | Optimiser updates follow `torch.optim` | `tests/test_core.py` |

## Out of scope

- GPU execution and precision other than `float64`
- Higher-order gradients
- Convolution, dropout, slicing and concatenation
- Weight decay and learning-rate schedules
