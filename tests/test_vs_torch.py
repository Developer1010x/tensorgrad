"""Compare forward values and gradients against PyTorch (float64) on random inputs."""

import numpy as np
import pytest
import torch
from ops import CASES, make_inputs

from tensorgrad import Tensor


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("name,shapes,fn,torch_fn,domain", CASES, ids=[c[0] for c in CASES])
def test_matches_torch(name, shapes, fn, torch_fn, domain, seed):
    torch_fn = torch_fn or fn
    rng = np.random.default_rng(seed)
    arrays = make_inputs(shapes, domain, rng)

    ours = [Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in arrays]
    out_ours, out_theirs = fn(*ours), torch_fn(*theirs)
    np.testing.assert_allclose(out_ours.data, out_theirs.detach().numpy(), rtol=1e-10, atol=1e-12)

    upstream = rng.standard_normal(out_ours.shape)
    out_ours.backward(upstream)
    out_theirs.backward(torch.tensor(upstream).reshape(out_theirs.shape))
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(a.grad, b.grad.numpy(), rtol=1e-10, atol=1e-12)
