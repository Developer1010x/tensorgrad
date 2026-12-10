# Design

## Overview

```mermaid
flowchart LR
    D[data.py: batches] --> M[nn.py: layers]
    M --> T[tensor.py: operations and graph]
    T --> L[cross_entropy loss]
    L --> B[backward: reverse topological order]
    B --> O[optim.py: update parameters]
    O --> M
```

## Modules

| Module | Responsibility |
|---|---|
| `tensor.py` | `Tensor`, every operation and its backward rule, `unbroadcast`, `no_grad` |
| `nn.py` | `Module` and the layers |
| `optim.py` | `SGD` and `Adam` |
| `data.py` | `DataLoader` and `load_optdigits` |

## The graph

Each operation returns a new `Tensor` holding its parents and a `_backward` closure. A graph is only recorded if gradient tracking is on and at least one input requires a gradient.

`backward()` sorts the graph with an iterative depth-first search, so deep graphs do not reach Python's recursion limit. It then runs each closure from the output towards the inputs.

Gradients of intermediate nodes are reset on each call. Gradients of leaf tensors accumulate until `zero_grad()` is called.

## Broadcasting

`unbroadcast` sums a gradient over the dimensions that broadcasting added or stretched, so each gradient has the shape of its input.

## Numerical stability

`softmax`, `log_softmax` and `cross_entropy` subtract the row maximum before taking exponentials. `cross_entropy` uses the combined gradient, softmax minus one-hot, divided by the batch size.

## Initialisation

`Linear` draws weights uniformly from ±√(6 / inputs), suited to ReLU. Biases start at zero.

## Decisions and trade-offs

- **Closures rather than a table of operations**, so each rule sits next to its forward code.
- **NumPy and `float64` only**, which favours clear code and tight gradient checks over speed.
- **PyTorch is a test dependency only**, used as an independent reference.

See [EXPLAINED.md](../EXPLAINED.md) for a longer walkthrough.
