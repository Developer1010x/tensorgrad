"""Finite-difference gradient checks for every differentiable op."""

import numpy as np
import pytest
from ops import CASES, make_inputs

from tensorgrad import Tensor

EPS = 1e-6


def _loss(fn, arrays, upstream, i, idx, delta):
    """L = sum(fn(inputs) * upstream) with element `idx` of input `i` nudged by `delta`."""
    perturbed = [a.copy() for a in arrays]
    perturbed[i][idx] += delta
    return float((fn(*[Tensor(a) for a in perturbed]).data * upstream).sum())


def numerical_grads(fn, arrays, upstream):
    """Central differences of L = sum(fn(inputs) * upstream) w.r.t. every input element."""
    grads = []
    for i, base in enumerate(arrays):
        grad = np.zeros_like(base)
        for idx in np.ndindex(base.shape):
            grad[idx] = (_loss(fn, arrays, upstream, i, idx, EPS)
                         - _loss(fn, arrays, upstream, i, idx, -EPS)) / (2 * EPS)
        grads.append(grad)
    return grads


@pytest.mark.parametrize("name,shapes,fn,_torch_fn,domain", CASES, ids=[c[0] for c in CASES])
def test_gradient_matches_finite_differences(name, shapes, fn, _torch_fn, domain):
    rng = np.random.default_rng(42)
    arrays = make_inputs(shapes, domain, rng)
    inputs = [Tensor(a, requires_grad=True) for a in arrays]
    out = fn(*inputs)
    upstream = rng.standard_normal(out.shape)  # random upstream gradient exercises every output
    out.backward(upstream)

    expected = numerical_grads(fn, arrays, upstream)
    for t, num in zip(inputs, expected, strict=True):
        assert t.grad is not None, f"{name}: no gradient reached the input"
        np.testing.assert_allclose(t.grad, num, rtol=1e-5, atol=1e-7)
