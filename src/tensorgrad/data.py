"""A tiny DataLoader and a loader for the UCI optical-digits dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class DataLoader:
    """Iterate over (x_batch, y_batch) numpy arrays, optionally shuffled each epoch."""

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int = 32,
                 shuffle: bool = True, rng: np.random.Generator | None = None):
        if len(x) != len(y):
            raise ValueError("x and y must have the same length")
        self.x, self.y = x, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = rng or np.random.default_rng()

    def __len__(self) -> int:
        return (len(self.x) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        idx = self.rng.permutation(len(self.x)) if self.shuffle else np.arange(len(self.x))
        for start in range(0, len(idx), self.batch_size):
            batch = idx[start:start + self.batch_size]
            yield self.x[batch], self.y[batch]


def load_optdigits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse one UCI optdigits CSV file: 64 pixel counts (0..16) then the label.

    Returns features scaled to [0, 1] as float64 (N, 64) and int64 labels (N,).
    """
    raw = np.loadtxt(path, delimiter=",", dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != 65:
        raise ValueError(f"{path}: expected 65 comma-separated columns, got shape {raw.shape}")
    x = raw[:, :64].astype(np.float64) / 16.0
    y = raw[:, 64]
    if x.min() < 0 or x.max() > 1 or y.min() < 0 or y.max() > 9:
        raise ValueError(f"{path}: values out of the expected range")
    return x, y
