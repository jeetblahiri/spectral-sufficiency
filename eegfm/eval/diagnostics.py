"""Invariance & identity diagnostics (axis 06 §2).

These characterize *any* extractor and define the bars the EEG-FM must beat:

* :func:`rereference_drift` — feature change under a reference swap (orig vs CAR).
  A montage-invariant representation (axis 04 goal) should drift far less than the
  band-power floor. Lower is better; reported as normalized L2 drift + cosine sim.
* :func:`subject_id_decodability` — can a linear probe recover *subject identity* from
  the features? High = identity leaks (the cross-subject failure mode). Want ≈ chance.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from .. import augment


def rereference_drift(extractor, windows: list[dict[str, Any]]) -> dict[str, float]:
    """Mean normalized L2 drift and cosine similarity between features of the original
    and common-average-referenced views (referential windows with >=2 channels)."""
    multi = [w for w in windows if np.asarray(w["x"]).shape[0] >= 2]
    if not multi:
        return {"n": 0}
    orig = [dict(w, x=w["x"]) for w in multi]
    car = [dict(w, x=augment.common_average_reference(np.asarray(w["x"]))) for w in multi]
    Fo = extractor.extract_batch(orig)
    Fc = extractor.extract_batch(car)
    num = np.linalg.norm(Fo - Fc, axis=1)
    den = np.linalg.norm(Fo, axis=1) + 1e-8
    cos = (Fo * Fc).sum(1) / (np.linalg.norm(Fo, axis=1) * np.linalg.norm(Fc, axis=1) + 1e-8)
    return {"n": len(multi), "drift_l2_norm": float((num / den).mean()),
            "cosine_sim": float(cos.mean())}


def subject_id_decodability(X: np.ndarray, subjects: list[str], min_per_subject: int = 8,
                            seed: int = 0) -> dict[str, Any]:
    """Linear top-1 accuracy of predicting subject id from features vs chance."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    counts = Counter(subjects)
    keep = {s for s, c in counts.items() if c >= min_per_subject}
    idx = [i for i, s in enumerate(subjects) if s in keep]
    if len(keep) < 2:
        return {"n_subjects": len(keep), "note": "too few subjects with enough windows"}
    Xk = X[idx]
    yk = np.array([subjects[i] for i in idx])
    Xtr, Xte, ytr, yte = train_test_split(Xk, yk, test_size=0.3, random_state=seed, stratify=yk)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(Xtr), ytr)
    acc = float(clf.score(sc.transform(Xte), yte))
    return {"n_subjects": len(keep), "top1_acc": acc, "chance": 1.0 / len(keep),
            "leakage_ratio": acc * len(keep)}  # 1.0 == chance; >>1 == identity leaks
