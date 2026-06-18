"""Decode-once window cache + on-GPU reference/montage augmentation.

The B1 lesson: re-opening EDFs per run is the bottleneck (623 s / ~1,500 opens). So we
decode a fixed pool of windows once to ``X.npy`` (float16, padded to 19 ch + mask) and
train/eval from RAM. Views (the invariance signal) are generated cheaply on the GPU:
view1 = original; view2 = common-average-reference + channel dropout + amplitude jitter.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_cache(cache_dir: str | Path) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    X = np.load(cache_dir / "X.npy")        # [N,19,T] float16
    pos = np.load(cache_dir / "POS.npy")    # [N,19,3] float32
    mask = np.load(cache_dir / "MASK.npy")  # [N,19]   bool
    meta = [json.loads(l) for l in open(cache_dir / "meta.jsonl")]
    subjects = sorted({m["subject_id"] for m in meta})
    montages = sorted({m.get("montage_id", "unknown") for m in meta})
    subj_vocab = {s: i for i, s in enumerate(subjects)}
    mont_vocab = {m: i for i, m in enumerate(montages)}
    return {"X": X, "pos": pos, "mask": mask, "meta": meta,
            "subj_vocab": subj_vocab, "mont_vocab": mont_vocab,
            "subj_idx": np.array([subj_vocab[m["subject_id"]] for m in meta]),
            "mont_idx": np.array([mont_vocab[m.get("montage_id", "unknown")] for m in meta]),
            "split": np.array([m.get("split", "train") for m in meta])}


# --- on-GPU augmentation -------------------------------------------------------
def standardize(x, mask):
    """Per-channel z-score over time (masked). x[B,C,T], mask[B,C]."""
    mu = x.mean(-1, keepdim=True)
    sd = x.std(-1, keepdim=True) + 1e-5
    return ((x - mu) / sd) * mask.unsqueeze(-1)


def car(x, mask):
    """Common-average reference over valid channels."""
    m = mask.unsqueeze(-1).float()
    denom = m.sum(1, keepdim=True).clamp(min=1)
    mean = (x * m).sum(1, keepdim=True) / denom
    return (x - mean) * m


def channel_dropout(mask, keep_min=0.6):
    import torch

    B, C = mask.shape
    keep_p = keep_min + (1 - keep_min) * torch.rand(B, 1, device=mask.device)
    keepm = (torch.rand(B, C, device=mask.device) < keep_p) & mask
    empty = keepm.sum(1) == 0
    if empty.any():
        keepm[empty] = mask[empty]
    return keepm


def _aug_view(x, mask, amp, p_car):
    """One stochastic reference/montage view: optional CAR + channel dropout + amp jitter."""
    import torch

    use_car = torch.rand(x.shape[0], 1, 1, device=x.device) < p_car
    xc = torch.where(use_car, car(x, mask), x)
    xc = standardize(xc, mask)
    m = channel_dropout(mask)
    g = 1.0 + amp * (2 * torch.rand(x.shape[0], x.shape[1], 1, device=x.device) - 1)
    return xc * g * m.unsqueeze(-1), m


def make_views(x, mask, amp=0.2, symmetric=True, p_car=0.5):
    """Two reference/montage views of the same windows (the invariance target).

    ``symmetric=True``: BOTH views are independently re-referenced/dropped so the model
    cannot anchor on the original reference — a stronger invariance signal than orig-vs-CAR.
    """
    import torch  # noqa: F401

    if symmetric:
        x1, m1 = _aug_view(x, mask, amp, p_car)
        x2, m2 = _aug_view(x, mask, amp, p_car)
        return x1, m1, x2, m2
    x1 = standardize(x, mask)
    x2, m2 = _aug_view(x, mask, amp, 1.0)
    return x1, mask, x2, m2
