"""Evaluation metrics. All take p_w = predicted probability for the actual winner."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def log_loss(p_w):
    return float(np.mean(-np.log(np.clip(p_w, EPS, 1))))


def brier(p_w):
    # For two outcomes, (1 - p_w)^2 per match (the standard binary Brier score).
    return float(np.mean((1 - p_w) ** 2))


def accuracy(p_w):
    p_w = np.asarray(p_w)
    return float(np.mean(p_w > 0.5) + 0.5 * np.mean(p_w == 0.5))


def ece(p_w, n_bins=10, seed=0):
    """Expected calibration error. Each match is put in a random orientation
    first, so the predicted probabilities cover the whole 0-1 range."""
    rng = np.random.default_rng(seed)
    flip = rng.random(len(p_w)) < 0.5
    p = np.where(flip, 1 - p_w, p_w)
    y = (~flip).astype(float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    err = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def summary(p_w):
    return {"accuracy": accuracy(p_w), "log_loss": log_loss(p_w), "brier": brier(p_w), "ece": ece(p_w)}


def bootstrap_diff(p_a, p_b, metric=log_loss, n=2000, seed=0):
    """95% CI for metric(a) - metric(b) on the same matches (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p_a), (n, len(p_a)))
    la = -np.log(np.clip(p_a, EPS, 1)) if metric is log_loss else None
    lb = -np.log(np.clip(p_b, EPS, 1)) if metric is log_loss else None
    if la is not None:
        d = la[idx].mean(axis=1) - lb[idx].mean(axis=1)
    else:
        d = np.array([metric(p_a[i]) - metric(p_b[i]) for i in idx])
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
