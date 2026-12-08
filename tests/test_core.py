"""Behavioural tests: broadcasting helper, stability, graph mechanics, nn, optimizers, data."""

import numpy as np
import pytest
import torch

from tensorgrad import MLP, SGD, Adam, DataLoader, Linear, Tensor, load_optdigits, no_grad, unbroadcast


def test_unbroadcast_sums_prepended_and_size_one_axes():
    grad = np.ones((2, 4, 3))
    assert unbroadcast(grad, (3,)).tolist() == [8.0, 8.0, 8.0]
    assert unbroadcast(grad, (4, 1)).shape == (4, 1)
    assert unbroadcast(grad, (4, 1))[0, 0] == 6.0


def test_softmax_and_cross_entropy_are_stable_for_huge_logits():
    logits = Tensor([[1000.0, 0.0, -1000.0], [-5e4, 5e4, 0.0]], requires_grad=True)
    probs = logits.softmax(axis=-1).data
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0)
    loss = logits.cross_entropy([0, 1])
    loss.backward()
    assert np.isfinite(loss.item()) and loss.item() == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.isfinite(logits.grad))
    assert np.all(np.isfinite(logits.log_softmax().data))  # naive log(softmax) would give -inf


def test_leaf_gradients_accumulate_until_zeroed():
    x = Tensor([2.0], requires_grad=True)
    (x * 3).sum().backward()
    (x * 3).sum().backward()
    assert x.grad.tolist() == [6.0]
    x.zero_grad()
    assert x.grad is None


def test_diamond_graph_counts_both_paths():
    x = Tensor(3.0, requires_grad=True)
    y = x * 2
    z = y * y + y  # dz/dx = (2y + 1) * 2 = 26
    z.backward()
    assert x.grad.item() == pytest.approx(26.0)


def test_deep_chain_does_not_hit_recursion_limit():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 0.0
    y.backward()
    assert x.grad.item() == 1.0


def test_no_grad_builds_no_graph():
    w = Tensor(np.ones((2, 2)), requires_grad=True)
    with no_grad():
        out = Tensor(np.ones((1, 2))) @ w
    assert not out.requires_grad and out._parents == ()


def test_backward_on_non_scalar_requires_grad_argument():
    x = Tensor(np.ones(3), requires_grad=True)
    with pytest.raises(RuntimeError):
        (x * 2).backward()


def test_mlp_parameters_and_shapes():
    model = MLP([64, 32, 10], rng=np.random.default_rng(0))
    params = model.parameters()
    assert [p.shape for p in params] == [(64, 32), (1, 32), (32, 10), (1, 10)]
    assert model(Tensor(np.zeros((5, 64)))).shape == (5, 10)


def test_linear_matches_torch_linear():
    rng = np.random.default_rng(0)
    layer = Linear(4, 3, rng=rng)
    x = rng.standard_normal((5, 4))
    ref = torch.nn.functional.linear(torch.tensor(x), torch.tensor(layer.weight.data.T),
                                     torch.tensor(layer.bias.data[0]))
    np.testing.assert_allclose(layer(Tensor(x)).data, ref.numpy(), rtol=1e-12)


@pytest.mark.parametrize("name", ["sgd", "sgd_momentum", "adam"])
def test_optimizer_trajectory_matches_torch(name):
    rng = np.random.default_rng(0)
    w0 = rng.standard_normal((3, 2))
    x = rng.standard_normal((6, 3))
    targets = np.array([0, 1, 1, 0, 1, 0])

    w = Tensor(w0.copy(), requires_grad=True)
    wt = torch.tensor(w0.copy(), requires_grad=True)
    if name == "adam":
        ours, theirs = Adam([w], lr=0.05), torch.optim.Adam([wt], lr=0.05)
    else:
        momentum = 0.9 if name == "sgd_momentum" else 0.0
        ours, theirs = SGD([w], lr=0.1, momentum=momentum), torch.optim.SGD([wt], lr=0.1, momentum=momentum)

    for _ in range(10):
        ours.zero_grad()
        (Tensor(x) @ w).cross_entropy(targets).backward()
        ours.step()
        theirs.zero_grad()
        torch.nn.functional.cross_entropy(torch.tensor(x) @ wt, torch.tensor(targets)).backward()
        theirs.step()
    np.testing.assert_allclose(w.data, wt.detach().numpy(), rtol=1e-9, atol=1e-12)


def test_dataloader_covers_every_sample_once_per_epoch():
    x = np.arange(10).reshape(10, 1)
    y = np.arange(10)
    loader = DataLoader(x, y, batch_size=4, rng=np.random.default_rng(0))
    batches = list(loader)
    assert len(loader) == 3 and [len(b[1]) for b in batches] == [4, 4, 2]
    assert sorted(np.concatenate([b[1] for b in batches]).tolist()) == list(range(10))
    for xb, yb in batches:
        assert (xb[:, 0] == yb).all()  # rows stay paired with their labels


def test_load_optdigits_parses_and_validates(tmp_path):
    good = tmp_path / "good.csv"
    good.write_text(",".join(["16"] * 64 + ["7"]) + "\n" + ",".join(["0"] * 64 + ["3"]) + "\n")
    x, y = load_optdigits(good)
    assert x.shape == (2, 64) and x.max() == 1.0 and y.tolist() == [7, 3]
    bad = tmp_path / "bad.csv"
    bad.write_text("1,2,3\n4,5,6\n")
    with pytest.raises(ValueError):
        load_optdigits(bad)
