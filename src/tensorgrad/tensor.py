"""A minimal n-dimensional Tensor with reverse-mode automatic differentiation.

Every operation returns a new Tensor that remembers:
  * its parents (the Tensors it was computed from), and
  * a `_backward` closure that, given the gradient of the final loss with
    respect to this Tensor (`self.grad`), adds the correct gradient into each
    parent's `.grad` (the chain rule, one local step at a time).

Calling `loss.backward()` sorts the graph topologically and runs every
`_backward` closure from the output back to the leaves.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import numpy as np

_grad_enabled = True


@contextlib.contextmanager
def no_grad() -> Iterator[None]:
    """Disable graph construction inside the block (for evaluation)."""
    global _grad_enabled
    previous = _grad_enabled
    _grad_enabled = False
    try:
        yield
    finally:
        _grad_enabled = previous


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce `grad` back to `shape` by summing over broadcast dimensions.

    If an input of shape (3,) was broadcast against (4, 3), every one of the
    4 rows used the same 3 numbers, so their gradients add up.
    """
    # 1. Sum away leading dimensions that broadcasting prepended.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2. Sum (keeping the dim) where the input had size 1 but the output did not.
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _as_array(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _log_softmax(x: np.ndarray, axis: int) -> np.ndarray:
    """log(softmax(x)) computed as (x - max) - log(sum(exp(x - max)))."""
    shifted = x - x.max(axis=axis, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))


class Tensor:
    def __init__(self, data, requires_grad: bool = False, _parents=(), _op: str = ""):
        self.data = _as_array(data)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = _parents
        self._backward = lambda: None
        self._op = _op

    # ------------------------------------------------------------------ basics
    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op={self._op or 'leaf'}, requires_grad={self.requires_grad})"

    def item(self) -> float:
        return float(self.data.item())

    def numpy(self) -> np.ndarray:
        return self.data

    def zero_grad(self) -> None:
        self.grad = None

    def _accumulate(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += grad

    @staticmethod
    def _lift(other) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other)

    def _result(self, data: np.ndarray, parents: tuple[Tensor, ...], op: str) -> Tensor:
        """Create an output Tensor, wiring it into the graph only if needed."""
        track = _grad_enabled and any(p.requires_grad for p in parents)
        return Tensor(data, requires_grad=track, _parents=parents if track else (), _op=op)

    # ------------------------------------------------------- elementwise binary
    def __add__(self, other) -> Tensor:
        other = self._lift(other)
        out = self._result(self.data + other.data, (self, other), "add")

        def _backward():
            self._accumulate(unbroadcast(out.grad, self.shape))
            other._accumulate(unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other) -> Tensor:
        other = self._lift(other)
        out = self._result(self.data * other.data, (self, other), "mul")

        def _backward():
            self._accumulate(unbroadcast(out.grad * other.data, self.shape))
            other._accumulate(unbroadcast(out.grad * self.data, other.shape))

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Tensor:
        if isinstance(exponent, Tensor):
            raise TypeError("only constant (non-Tensor) exponents are supported")
        out = self._result(self.data**exponent, (self,), "pow")

        def _backward():
            self._accumulate(out.grad * exponent * self.data ** (exponent - 1))

        out._backward = _backward
        return out

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-self._lift(other))

    def __truediv__(self, other) -> Tensor:
        return self * self._lift(other) ** -1.0

    def __radd__(self, other) -> Tensor:
        return self + other

    def __rmul__(self, other) -> Tensor:
        return self * other

    def __rsub__(self, other) -> Tensor:
        return self._lift(other) - self

    def __rtruediv__(self, other) -> Tensor:
        return self._lift(other) / self

    # ------------------------------------------------------------------ matmul
    def __matmul__(self, other) -> Tensor:
        other = self._lift(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError("matmul expects tensors with at least 2 dimensions")
        out = self._result(self.data @ other.data, (self, other), "matmul")

        def _backward():
            # C = A @ B  =>  dA = dC @ B^T,  dB = A^T @ dC
            grad_a = out.grad @ np.swapaxes(other.data, -1, -2)
            grad_b = np.swapaxes(self.data, -1, -2) @ out.grad
            self._accumulate(unbroadcast(grad_a, self.shape))
            other._accumulate(unbroadcast(grad_b, other.shape))

        out._backward = _backward
        return out

    # ------------------------------------------------------- elementwise unary
    def exp(self) -> Tensor:
        out = self._result(np.exp(self.data), (self,), "exp")

        def _backward():
            self._accumulate(out.grad * out.data)  # d/dx e^x = e^x

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = self._result(np.log(self.data), (self,), "log")

        def _backward():
            self._accumulate(out.grad / self.data)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        out = self._result(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward():
            self._accumulate(out.grad * (self.data > 0))

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        out = self._result(np.tanh(self.data), (self,), "tanh")

        def _backward():
            self._accumulate(out.grad * (1.0 - out.data**2))

        out._backward = _backward
        return out

    # -------------------------------------------------------------- reductions
    def sum(self, axis=None, keepdims: bool = False) -> Tensor:
        out = self._result(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                # Re-insert the reduced axes so the gradient broadcasts correctly.
                axes = (axis,) if isinstance(axis, int) else axis
                axes = sorted(a % self.ndim for a in axes)
                grad = np.expand_dims(grad, axes)
            # Every input element contributed with weight 1 to its sum.
            self._accumulate(np.broadcast_to(grad, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False) -> Tensor:
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            count = int(np.prod([self.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    # ------------------------------------------------------------ shape ops
    def reshape(self, *shape) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = self._result(self.data.reshape(shape), (self,), "reshape")

        def _backward():
            self._accumulate(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def transpose(self, *axes) -> Tensor:
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        axes = axes or tuple(reversed(range(self.ndim)))
        out = self._result(self.data.transpose(axes), (self,), "transpose")

        def _backward():
            # Undo the permutation with its inverse.
            self._accumulate(out.grad.transpose(np.argsort(axes)))

        out._backward = _backward
        return out

    @property
    def T(self) -> Tensor:
        return self.transpose()

    # ------------------------------------------------------ softmax family
    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - self.data.max(axis=axis, keepdims=True)  # stability
        e = np.exp(shifted)
        s = e / e.sum(axis=axis, keepdims=True)
        out = self._result(s, (self,), "softmax")

        def _backward():
            # Jacobian-vector product of softmax: s * (g - sum(g * s))
            g = out.grad
            self._accumulate(s * (g - (g * s).sum(axis=axis, keepdims=True)))

        out._backward = _backward
        return out

    def log_softmax(self, axis: int = -1) -> Tensor:
        out = self._result(_log_softmax(self.data, axis), (self,), "log_softmax")

        def _backward():
            g = out.grad
            s = np.exp(out.data)
            self._accumulate(g - s * g.sum(axis=axis, keepdims=True))

        out._backward = _backward
        return out

    def cross_entropy(self, targets) -> Tensor:
        """Mean cross-entropy between logits `self` (N, C) and integer class ids (N,)."""
        targets = np.asarray(targets, dtype=np.int64)
        if self.ndim != 2 or targets.shape != (self.shape[0],):
            raise ValueError("cross_entropy expects logits (N, C) and targets (N,)")
        n = self.shape[0]
        log_probs = _log_softmax(self.data, axis=-1)
        loss = -log_probs[np.arange(n), targets].mean()
        out = self._result(loss, (self,), "cross_entropy")

        def _backward():
            # d(loss)/d(logits) = (softmax - one_hot) / N
            grad = np.exp(log_probs)
            grad[np.arange(n), targets] -= 1.0
            self._accumulate(out.grad * grad / n)

        out._backward = _backward
        return out

    # ---------------------------------------------------------------- backward
    def backward(self, grad=None) -> None:
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be given for non-scalar outputs")
            grad = np.ones_like(self.data)

        # Topological order (iterative DFS, so deep graphs don't hit the recursion limit).
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._parents:
                if id(parent) not in visited:
                    stack.append((parent, False))

        # Reset intermediate grads so repeated backward calls on fresh graphs are clean;
        # leaves keep accumulating (like PyTorch) until zero_grad() is called.
        for node in order:
            if node._parents:
                node.grad = None
        self.grad = _as_array(grad).copy()
        for node in reversed(order):
            if node.grad is not None:
                node._backward()
