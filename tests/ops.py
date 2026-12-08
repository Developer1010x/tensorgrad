"""Shared op table used by both the finite-difference and the torch tests.

Each case: (name, list of input shapes, tensorgrad fn, torch fn, input kind).
Both functions receive tensors of their own library and use the same API names,
so a single lambda often works for both.
"""

import numpy as np

TARGETS = np.array([1, 0, 3, 2, 3])


def _ce_tg(x):
    return x.cross_entropy(TARGETS)


def _ce_torch(x):
    import torch
    return torch.nn.functional.cross_entropy(x, torch.as_tensor(TARGETS))


CASES = [
    # name, shapes, tensorgrad fn, torch fn, input domain
    ("add", [(4, 3), (4, 3)], lambda a, b: a + b, None, "any"),
    ("add_broadcast_row", [(4, 3), (3,)], lambda a, b: a + b, None, "any"),
    ("add_broadcast_col", [(4, 3), (4, 1)], lambda a, b: a + b, None, "any"),
    ("add_scalar", [(4, 3)], lambda a: a + 2.5, None, "any"),
    ("sub_broadcast", [(2, 4, 3), (1, 3)], lambda a, b: a - b, None, "any"),
    ("rsub", [(3, 2)], lambda a: 1.0 - a, None, "any"),
    ("neg", [(3, 2)], lambda a: -a, None, "any"),
    ("mul", [(4, 3), (4, 3)], lambda a, b: a * b, None, "any"),
    ("mul_broadcast", [(2, 1, 3), (4, 1)], lambda a, b: a * b, None, "any"),
    ("div", [(4, 3), (4, 3)], lambda a, b: a / b, None, "positive"),
    ("rdiv", [(4, 3)], lambda a: 2.0 / a, None, "positive"),
    ("pow_2", [(4, 3)], lambda a: a**2, None, "any"),
    ("pow_frac", [(4, 3)], lambda a: a**1.5, None, "positive"),
    ("matmul", [(4, 3), (3, 5)], lambda a, b: a @ b, None, "any"),
    ("matmul_batched", [(2, 4, 3), (3, 5)], lambda a, b: a @ b, None, "any"),
    ("exp", [(4, 3)], lambda a: a.exp(), None, "any"),
    ("log", [(4, 3)], lambda a: a.log(), None, "positive"),
    ("relu", [(4, 3)], lambda a: a.relu(), None, "away_from_zero"),
    ("tanh", [(4, 3)], lambda a: a.tanh(), None, "any"),
    ("sum_all", [(4, 3)], lambda a: a.sum(), None, "any"),
    ("sum_axis0", [(4, 3)], lambda a: a.sum(axis=0), lambda a: a.sum(dim=0), "any"),
    ("sum_axis_neg_keepdims", [(2, 4, 3)], lambda a: a.sum(axis=-1, keepdims=True),
     lambda a: a.sum(dim=-1, keepdim=True), "any"),
    ("sum_axis_tuple", [(2, 4, 3)], lambda a: a.sum(axis=(0, 2)), lambda a: a.sum(dim=(0, 2)), "any"),
    ("mean_all", [(4, 3)], lambda a: a.mean(), None, "any"),
    ("mean_axis1", [(4, 3)], lambda a: a.mean(axis=1), lambda a: a.mean(dim=1), "any"),
    ("reshape", [(4, 3)], lambda a: a.reshape(2, 6), None, "any"),
    ("transpose_2d", [(4, 3)], lambda a: a.T, None, "any"),
    ("transpose_axes", [(2, 4, 3)], lambda a: a.transpose(2, 0, 1), lambda a: a.permute(2, 0, 1), "any"),
    ("softmax", [(5, 4)], lambda a: a.softmax(axis=-1), lambda a: a.softmax(dim=-1), "any"),
    ("softmax_axis0", [(5, 4)], lambda a: a.softmax(axis=0), lambda a: a.softmax(dim=0), "any"),
    ("log_softmax", [(5, 4)], lambda a: a.log_softmax(axis=-1), lambda a: a.log_softmax(dim=-1), "any"),
    ("cross_entropy", [(5, 4)], _ce_tg, _ce_torch, "any"),
    ("composite_mlp", [(5, 3), (3, 4), (4,)],
     lambda x, w, b: ((x @ w + b).tanh() * x.sum(axis=1, keepdims=True)).exp().mean(), None, "any"),
    ("reuse_same_input", [(3, 3)], lambda a: a * a + a, None, "any"),
]


def make_inputs(shapes, domain, rng):
    arrays = []
    for shape in shapes:
        x = rng.standard_normal(shape)
        if domain == "positive":
            x = np.abs(x) + 0.5
        elif domain == "away_from_zero":
            x = np.sign(x) * (np.abs(x) + 0.1)  # finite differences are invalid at relu's kink
        arrays.append(x)
    return arrays
