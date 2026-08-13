"""How close a predicted expression profile is to the real one, relative to control."""

from __future__ import annotations

import numpy as np


def _top(delta: np.ndarray, k: int) -> set[int]:
    """Indices of the k genes moved furthest from control, in either direction."""
    return set(np.argsort(np.abs(delta))[-k:].tolist())


TOP_K = 50


def score(pred: np.ndarray, real: np.ndarray, control: np.ndarray, *, top_k: int = TOP_K) -> dict:
    """Pearson on the deltas, plus the top-k differentially expressed gene overlap."""
    pred_delta = pred - control
    real_delta = real - control
    # A flat delta has no variance, so corrcoef gives nan; 0.0 keeps the loop comparable.
    r = np.corrcoef(pred_delta, real_delta)[0, 1]
    k = min(top_k, len(pred))
    return {
        "pearson_delta": 0.0 if np.isnan(r) else float(r),
        "deg_overlap": len(_top(pred_delta, k) & _top(real_delta, k)) / k,
    }
