"""Neural-network building blocks on top of Tensor."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor


class Module:
    """Base class: anything holding Tensors (or sub-Modules) as attributes."""

    def parameters(self) -> list[Tensor]:
        """Collect every trainable Tensor reachable from this module, once each."""
        params: list[Tensor] = []
        seen: set[int] = set()

        def visit(value):
            if isinstance(value, Tensor):
                if value.requires_grad and id(value) not in seen:
                    seen.add(id(value))
                    params.append(value)
            elif isinstance(value, Module):
                for child in vars(value).values():
                    visit(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    visit(child)

        visit(self)
        return params

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Linear(Module):
    """y = x @ W + b, with He (Kaiming) uniform-style init suited to ReLU."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        bound = np.sqrt(6.0 / in_features)
        self.weight = Tensor(rng.uniform(-bound, bound, (in_features, out_features)), requires_grad=True)
        self.bias = Tensor(np.zeros((1, out_features)), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(Sequential):
    """Linear -> ReLU -> ... -> Linear. Outputs raw logits."""

    def __init__(self, sizes: list[int], rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        layers: list[Module] = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            layers.append(Linear(n_in, n_out, rng))
            if i < len(sizes) - 2:
                layers.append(ReLU())
        super().__init__(*layers)
