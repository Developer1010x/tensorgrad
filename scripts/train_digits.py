"""Train an MLP on the UCI 8x8 digits with tensorgrad and report test accuracy."""

import argparse
import time
from pathlib import Path

import numpy as np

from tensorgrad import MLP, SGD, Adam, DataLoader, Tensor, load_optdigits, no_grad

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def accuracy(model, x: np.ndarray, y: np.ndarray) -> float:
    with no_grad():
        logits = model(Tensor(x)).data
    return float((logits.argmax(axis=1) == y).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    parser.add_argument("--optim", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--lr", type=float, default=None, help="default: 1e-3 adam, 0.05 sgd")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    x_train, y_train = load_optdigits(DATA_DIR / "optdigits.tra")
    x_test, y_test = load_optdigits(DATA_DIR / "optdigits.tes")
    print(f"train {x_train.shape}  test {x_test.shape}")

    rng = np.random.default_rng(args.seed)
    model = MLP([64, *args.hidden, 10], rng=rng)
    if args.optim == "adam":
        opt = Adam(model.parameters(), lr=args.lr or 1e-3)
    else:
        opt = SGD(model.parameters(), lr=args.lr or 0.05, momentum=0.9)
    loader = DataLoader(x_train, y_train, batch_size=args.batch_size, rng=rng)
    n_params = sum(p.data.size for p in model.parameters())
    print(f"model MLP{[64, *args.hidden, 10]}  params={n_params}  optim={args.optim}  seed={args.seed}")

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for xb, yb in loader:
            loss = model(Tensor(xb)).cross_entropy(yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d}  loss {total / len(x_train):.4f}  "
                  f"train_acc {accuracy(model, x_train, y_train):.4f}")
    elapsed = time.perf_counter() - start

    test_acc = accuracy(model, x_test, y_test)
    print(f"training time {elapsed:.2f}s  ({args.epochs} epochs)")
    print(f"TEST ACCURACY {test_acc:.4f}  ({int(round(test_acc * len(y_test)))}/{len(y_test)})")


if __name__ == "__main__":
    main()
