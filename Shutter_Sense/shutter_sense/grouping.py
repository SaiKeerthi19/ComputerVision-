"""Group near-copies (several shots of the same scene) and keep the best of each group.

Two photos are near-copies when their CLIP features are almost the same (cosine similarity above a
threshold). Two ways to build groups:

- "single" (chain): if A≈B and B≈C, all three are one group, even if A and C are different.
  On a shoot with one backdrop this chains different poses into a few huge groups.
- "complete" (default): a group is only formed if EVERY pair inside it is above the threshold.
  This keeps different poses apart.
"""
import numpy as np
import pandas as pd


def cosine_matrix(features):
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    return f @ f.T


def group_near_copies(features, threshold=0.92, method="complete"):
    """Returns one group number per photo (0, 1, 2, ...), numbered in photo order."""
    if method == "complete":
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        dist = np.clip(1 - cosine_matrix(features), 0, None)
        np.fill_diagonal(dist, 0)
        raw = fcluster(linkage(squareform(dist, checks=False), method="complete"),
                       t=1 - threshold, criterion="distance")
        order = {}
        return np.array([order.setdefault(g, len(order)) for g in raw])
    sim = cosine_matrix(features)
    n = len(features)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                parent[find(i)] = find(j)
    roots, labels = {}, []
    for i in range(n):
        labels.append(roots.setdefault(find(i), len(roots)))
    return np.array(labels)


def pick_best(df, group_col="group", score_col="score"):
    """Mark the highest-scoring photo of each group as kept; rank the kept photos."""
    df = df.copy()
    best_idx = df.groupby(group_col)[score_col].idxmax()
    df["kept"] = df.index.isin(best_idx)
    df["rank_in_group"] = df.groupby(group_col)[score_col].rank(ascending=False, method="first").astype(int)
    return df


def threshold_sweep(features, thresholds=(0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.96),
                    methods=("single", "complete")):
    """How many groups each threshold and method makes (lower threshold = bigger, fewer groups)."""
    rows = []
    for m in methods:
        for t in thresholds:
            g = group_near_copies(features, t, m)
            sizes = pd.Series(g).value_counts()
            rows.append({"method": m, "threshold": t, "groups": int(g.max() + 1),
                         "largest group": int(sizes.max()), "single photos": int((sizes == 1).sum())})
    return pd.DataFrame(rows)
