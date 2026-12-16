"""How well do predicted scores match people's scores?"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def score_metrics(true, pred, on_score_scale=True):
    """SRCC: do the two *orders* match? (1 = same order, 0 = unrelated) – the main number.
    LCC:  do the *values* move together in a straight line?
    Accuracy: share of photos put on the right side of 5 (good vs. not good), as in NIMA.
              Only meaningful when `pred` is on the 1–10 scale (on_score_scale=True)."""
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return {
        "SRCC": float(spearmanr(true, pred).correlation),
        "LCC": float(pearsonr(true, pred)[0]),
        "Accuracy@5": float(((true > 5) == (pred > 5)).mean()) if on_score_scale else float("nan"),
    }


def save_metrics(results_dir, model, split, metrics):
    """Add or update one row in results/metrics.csv (one row per model + split)."""
    path = results_dir / "metrics.csv"
    row = {"model": model, "split": split, **{k: round(v, 4) for k, v in metrics.items()}}
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=row.keys())
    df = df[~((df["model"] == model) & (df["split"] == split))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    return df
