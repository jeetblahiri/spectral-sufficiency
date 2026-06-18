"""Segment by quasi-stationarity (axis 01 §2.1).

A slow-feature stream (band powers etc. at a coarse stride) is clustered into a small set
of states; temporal smoothing yields homogeneous segments and their boundaries. We
validate that these *unsupervised* states align with Sleep-EDF hypnogram stages (ARI) and
that boundaries land near true stage transitions (F1) — evidence the segmenter recovers
real physiological structure without labels.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..eval.baselines import BandPowerExtractor
from ..eval.labels import hypnogram_stage_at, load_hypnogram
from ..windows import load_windows_for_record


def slow_feature_stream(rec: dict[str, Any], win: float = 30.0, stride: float = 30.0,
                        target_fs: float = 200.0, max_windows: int = 600):
    """Slow features sampled across the WHOLE recording. Sleep-EDF cassette PSGs span
    ~20 h with long pre/post-sleep wake; sampling only the first N epochs sees one state.
    We stretch the stride so up to ``max_windows`` points cover the full duration."""
    dur = rec.get("duration_s", 0.0)
    if dur <= win:
        return np.array([]), np.zeros((0, 1))
    eff = max(stride, (dur - win) / (max_windows - 1))
    ts = [i * eff for i in range(max_windows) if i * eff + win <= dur]
    wins = list(load_windows_for_record(rec, ts, window_sec=win, target_fs=target_fs))
    feats = BandPowerExtractor(fs=target_fs).extract_batch(wins)
    return np.array([w["t_start"] for w in wins]), feats


def _median_smooth(labels: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1:
        return labels
    out = labels.copy()
    h = k // 2
    for i in range(len(labels)):
        lo, hi = max(0, i - h), min(len(labels), i + h + 1)
        vals, cnts = np.unique(labels[lo:hi], return_counts=True)
        out[i] = vals[cnts.argmax()]
    return out


def segment(feats: np.ndarray, n_states: int = 5, smooth: int = 3, seed: int = 0):
    """Cluster slow features into states; return (labels, boundary_indices)."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(feats)
    labels = KMeans(n_states, n_init=10, random_state=seed).fit_predict(X)
    labels = _median_smooth(labels, smooth)
    bnds = [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    return labels, bnds


def validate_against_hypnogram(rec: dict[str, Any], t_starts: np.ndarray, labels: np.ndarray,
                               win: float = 30.0, tol: float = 30.0) -> dict[str, Any]:
    """ARI between discovered states and hypnogram stages, + boundary detection F1."""
    from sklearn.metrics import adjusted_rand_score

    hp = (rec.get("label") or {}).get("hypnogram_path")
    if not hp:
        return {"note": "no hypnogram"}
    epochs = load_hypnogram(hp)
    stages = [hypnogram_stage_at(epochs, float(t) + win / 2) for t in t_starts]
    keep = [i for i, s in enumerate(stages) if s is not None]
    if len(keep) < 10:
        return {"note": "too few scored epochs", "n": len(keep)}
    y = np.array([stages[i] for i in keep])
    lab = labels[keep]
    ari = float(adjusted_rand_score(y, lab))

    # boundary F1: GT stage-change times vs detected boundary times (within tol).
    # adapt tolerance to the sample spacing (coarse stride when spanning a full night).
    tk = t_starts[keep]
    if len(tk) > 2:
        tol = max(tol, 1.5 * float(np.median(np.diff(tk))))
    gt = [tk[i] for i in range(1, len(y)) if y[i] != y[i - 1]]
    det = [tk[i] for i in range(1, len(lab)) if lab[i] != lab[i - 1]]
    tp = sum(any(abs(g - d) <= tol for d in det) for g in gt)
    prec = tp / len(det) if det else 0.0
    rec_ = tp / len(gt) if gt else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) else 0.0
    return {"n_epochs": len(keep), "n_states_used": int(len(np.unique(lab))),
            "ari_vs_hypnogram": round(ari, 3), "boundary_f1": round(f1, 3),
            "boundary_precision": round(prec, 3), "boundary_recall": round(rec_, 3),
            "n_gt_transitions": len(gt), "n_detected": len(det)}
