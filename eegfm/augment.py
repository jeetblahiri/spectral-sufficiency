"""Physiologically meaningful, reference/montage augmentations.

These are (a) the invariance *targets* for pretraining (axis 03 §C) and (b) the views
used by the re-reference drift diagnostic (axis 06 §2). Re-referencing is a pure linear
recombination of channels, so it operates on the window contract's ``x``/``pos`` without
touching disk.
"""
from __future__ import annotations

import numpy as np


def common_average_reference(x: np.ndarray) -> np.ndarray:
    """CAR: subtract the instantaneous mean across channels. x[C,T] -> x[C,T]."""
    if x.shape[0] < 2:
        return x.copy()
    return x - x.mean(axis=0, keepdims=True)


def reference_to_channel(x: np.ndarray, ch_names: list[str], ref: str = "Cz") -> np.ndarray:
    """Re-reference to a single electrode (x_i - x_ref) — a strong montage change that is
    NOT a no-op on already-average-referenced data. Falls back to CAR if ref is absent."""
    if ref in ch_names:
        return x - x[ch_names.index(ref):ch_names.index(ref) + 1]
    return common_average_reference(x)


def amplitude_scale(x: np.ndarray, factor: float) -> np.ndarray:
    """Global gain change (electrode impedance nuisance)."""
    return x * float(factor)


def channel_dropout(x: np.ndarray, pos: np.ndarray, keep: float, rng: np.random.Generator):
    """Randomly drop channels (montage subsampling). Returns (x', pos')."""
    C = x.shape[0]
    n_keep = max(1, int(round(keep * C)))
    idx = np.sort(rng.choice(C, size=n_keep, replace=False))
    return x[idx], pos[idx]


def rereference_views(x: np.ndarray) -> dict[str, np.ndarray]:
    """Two reference views of the same window for the invariance diagnostic:
    the original (common-ref) and the common-average-referenced signal."""
    return {"orig": x, "car": common_average_reference(x)}
