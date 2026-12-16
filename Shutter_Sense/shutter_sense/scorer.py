"""The ShutterSense scorer: a small trained layer ("head") on top of frozen features.

Input:  512 CLIP numbers for a photo (or 2048 ResNet-50 numbers in the ablation).
Output: 10 shares that add up to 1 – the predicted share of voters giving score 1, 2, ... 10.
Score:  the average of that predicted spread, e.g. 6.3.

Loss – EMD (Earth Mover's Distance, from the NIMA paper): compares the predicted vote spread
with the real one and punishes "far" mistakes more than "near" ones. Guessing most votes at 6
when people voted 7 costs less than guessing 2.
"""
import copy

from . import PROJECT_ROOT  # noqa: F401  (applies the macOS thread fix before torch loads)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

torch.set_num_threads(1)              # see shutter_sense/__init__.py
SCORES = torch.arange(1, 11, dtype=torch.float32)


class Head(nn.Module):
    """Linear (in -> hidden) -> ReLU -> Dropout -> Linear (hidden -> 10) -> Softmax."""

    def __init__(self, in_dim=512, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 10))

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)


def emd_loss(pred, true):
    """EMD between two vote spreads (NIMA, r = 2). Compares the running totals (CDFs):
    if the predicted spread is shifted away from the real one, the running totals differ more."""
    cdf_pred = torch.cumsum(pred, dim=-1)
    cdf_true = torch.cumsum(true, dim=-1)
    return torch.sqrt(torch.mean((cdf_pred - cdf_true) ** 2, dim=-1)).mean()


def mean_loss(pred, true):
    """Ablation: only compare the two average scores (squared error), ignore the spread's shape."""
    return torch.mean(((pred * SCORES).sum(-1) - (true * SCORES).sum(-1)) ** 2)


LOSSES = {"emd": emd_loss, "mean": mean_loss}


def mean_score(probs):
    """(N, 10) shares -> (N,) average score on the 1–10 scale."""
    return np.asarray(probs) @ np.arange(1, 11)


@torch.no_grad()
def predict(model, X):
    """Features -> predicted vote spreads, shape (N, 10)."""
    model.eval()
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


def train_head(X_train, P_train, X_val, P_val, hidden=256, dropout=0.2, lr=1e-3,
               batch_size=64, max_epochs=30, patience=5, loss="emd", seed=42, verbose=False):
    """Train a Head with Adam. After every epoch, check the validation loss; stop when it has not
    improved for `patience` epochs and keep the best epoch's weights (early stopping).
    Returns (model, history) where history has one row per epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    loss_fn = LOSSES[loss]

    Xtr = torch.as_tensor(X_train, dtype=torch.float32)
    Ptr = torch.as_tensor(P_train, dtype=torch.float32)
    Xva = torch.as_tensor(X_val, dtype=torch.float32)
    Pva = torch.as_tensor(P_val, dtype=torch.float32)
    val_true_mean = mean_score(P_val)

    model = Head(Xtr.shape[1], hidden, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state, best_epoch, waited, rows = float("inf"), None, 0, 0, []

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr))
        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start:start + batch_size])
            opt.zero_grad()
            batch_loss = loss_fn(model(Xtr[idx]), Ptr[idx])
            batch_loss.backward()
            opt.step()
            total += batch_loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_pred = model(Xva)
            val_loss = loss_fn(val_pred, Pva).item()
        val_srcc = spearmanr(val_true_mean, mean_score(val_pred.numpy())).correlation
        rows.append({"epoch": epoch, "train_loss": total / len(order),
                     "val_loss": val_loss, "val_SRCC": val_srcc})
        if verbose:
            print(f"epoch {epoch:2d}  train {rows[-1]['train_loss']:.4f}  "
                  f"val {val_loss:.4f}  val SRCC {val_srcc:.3f}")

        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, waited = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    history = pd.DataFrame(rows)
    history["best"] = history["epoch"] == best_epoch
    return model, history


def save_head(model, path, **info):
    """Save weights + the settings needed to rebuild the head (used by notebook 04)."""
    first = model.net[0]
    torch.save({"state_dict": model.state_dict(), "in_dim": first.in_features,
                "hidden": first.out_features, "dropout": model.net[2].p, **info}, path)


def load_head(path):
    saved = torch.load(path, map_location="cpu")
    model = Head(saved["in_dim"], saved["hidden"], saved["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved
