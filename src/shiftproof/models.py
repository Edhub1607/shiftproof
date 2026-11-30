"""Models: a gradient-boosting baseline and a small PyTorch 1D-CNN.

Gradient boosting (scikit-learn HistGradientBoostingRegressor) works on one row of
features at a time. The CNN reads a window of the last `window` cycles of
per-cycle residuals and learns its own temporal features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import RUL_CAP


def make_gbm(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False,
        random_state=seed,
    )


# --------------------------------------------------------------------------------
# PyTorch 1D-CNN
# --------------------------------------------------------------------------------
def make_windows(per_row: np.ndarray, df: pd.DataFrame, window: int = 30) -> np.ndarray:
    """For every row, the `window` most recent rows of the same engine (oldest first).

    Engines with fewer past rows are padded by repeating their first row.
    Returns shape (n_rows, n_features, window) — the layout Conv1d expects.
    """
    units = df["unit"].to_numpy()
    order = np.lexsort((df["cycle"].to_numpy(), units))
    out = np.empty((len(df), per_row.shape[1], window), dtype=np.float32)
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and units[order[end]] == units[order[start]]:
            end += 1
        idx = order[start:end]
        seq = per_row[idx]
        padded = np.vstack([np.repeat(seq[:1], window - 1, axis=0), seq])
        for k, row in enumerate(idx):
            out[row] = padded[k:k + window].T
        start = end
    return out


class CNNRegressor:
    """Two convolution layers + a small dense head, trained with MSE on RUL / RUL_CAP.

    Uses early stopping on a validation set of engines (never rows from the same
    engine on both sides).
    """

    def __init__(self, window: int = 30, epochs: int = 40, lr: float = 1e-3,
                 batch_size: int = 256, patience: int = 6, seed: int = 0):
        self.window, self.epochs, self.lr = window, epochs, lr
        self.batch_size, self.patience, self.seed = batch_size, patience, seed

    def _build(self, n_features: int):
        import torch.nn as nn
        return nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * self.window, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        import torch
        torch.manual_seed(self.seed)
        np_rng = np.random.default_rng(self.seed)
        torch.set_num_threads(2)
        self.net_ = self._build(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        Xt, yt = torch.from_numpy(X), torch.from_numpy((y / RUL_CAP).astype(np.float32))
        Xv, yv = torch.from_numpy(X_val), torch.from_numpy((y_val / RUL_CAP).astype(np.float32))
        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.epochs):
            self.net_.train()
            perm = np_rng.permutation(len(Xt))
            for i in range(0, len(perm), self.batch_size):
                b = torch.from_numpy(perm[i:i + self.batch_size])
                opt.zero_grad()
                loss = ((self.net_(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
                loss.backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val = ((self.net_(Xv).squeeze(1) - yv) ** 2).mean().item()
            self.history_.append(val)
            if val < best - 1e-6:
                best, bad = val, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        import torch
        self.net_.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 4096):
                out.append(self.net_(torch.from_numpy(X[i:i + 4096])).squeeze(1).numpy())
        return np.clip(np.concatenate(out) * RUL_CAP, 0, RUL_CAP)
