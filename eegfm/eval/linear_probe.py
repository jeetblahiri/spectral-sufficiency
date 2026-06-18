"""Fixed linear-probe recipe + metrics + few-shot curves (axis 06 §1, §4).

Linear (not MLP) on frozen, standardized features: emergence = structure already
geometrically present. The recipe is identical across extractors so comparisons are
apples-to-apples. Splits are subject-disjoint upstream; few-shot subsamples the train
side only and reports mean±std over seeds.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

import numpy as np


def _fit(kind: str):
    from sklearn.linear_model import LogisticRegression, Ridge
    if kind == "classification":
        return LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    return Ridge(alpha=1.0)


def _standardize(Xtr, Xte):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def evaluate(Xtr, ytr, Xte, yte, kind: str, classes: Optional[list] = None,
             groups_te: Optional[list] = None) -> dict[str, Any]:
    """Fit the probe on train, evaluate on test. Returns metrics (incl. recording-level
    for classification when ``groups_te`` is given)."""
    Xtr, Xte = _standardize(Xtr, Xte)
    clf = _fit(kind)
    clf.fit(Xtr, ytr)
    if kind == "regression":
        from sklearn.metrics import mean_absolute_error, r2_score
        pred = clf.predict(Xte)
        return {"n_train": len(ytr), "n_test": len(yte),
                "mae": float(mean_absolute_error(yte, pred)),
                "r2": float(r2_score(yte, pred)),
                "pearson": float(np.corrcoef(yte, pred)[0, 1]) if len(set(yte)) > 1 else float("nan")}

    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    out = {"n_train": int(len(ytr)), "n_test": int(len(yte)),
           "balanced_acc": float(balanced_accuracy_score(yte, pred)),
           "kappa": float(cohen_kappa_score(yte, pred))}
    out["auroc"] = _safe_auroc(yte, proba, clf.classes_)
    if groups_te is not None:
        out["record_auroc"], out["record_acc"] = _record_level(yte, proba, clf.classes_, groups_te)
    return out


def _safe_auroc(y, proba, classes) -> float:
    from sklearn.metrics import roc_auc_score
    try:
        if len(classes) == 2:
            j = list(classes).index(classes[1])
            return float(roc_auc_score(y, proba[:, j]))
        return float(roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=classes))
    except Exception:
        return float("nan")


def _record_level(y, proba, classes, groups):
    """Aggregate window probabilities per recording, then score."""
    from sklearn.metrics import accuracy_score, roc_auc_score
    g_prob, g_true = defaultdict(list), {}
    for i, g in enumerate(groups):
        g_prob[g].append(proba[i])
        g_true[g] = y[i]
    gs = list(g_prob)
    P = np.stack([np.mean(g_prob[g], axis=0) for g in gs])
    yt = [g_true[g] for g in gs]
    pred = [classes[i] for i in P.argmax(1)]
    acc = float(accuracy_score(yt, pred))
    try:
        auroc = float(roc_auc_score(yt, P[:, 1])) if len(classes) == 2 else \
            float(roc_auc_score(yt, P, multi_class="ovr", average="macro", labels=list(classes)))
    except Exception:
        auroc = float("nan")
    return auroc, acc


def few_shot_curve(Xtr, ytr, Xte, yte, kind, classes, ks=(1, 5, 10, 50),
                   n_seeds=5) -> dict[int, dict[str, float]]:
    """k examples per class from train; mean±std over seeds. Classification only."""
    ytr = np.asarray(ytr)
    by_class = {c: np.where(ytr == c)[0] for c in (classes or np.unique(ytr))}
    curve = {}
    for k in ks:
        accs, kaps = [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 * k + s)
            idx = []
            ok = True
            for c, pool in by_class.items():
                if len(pool) < k:
                    ok = False
                    break
                idx.extend(rng.choice(pool, size=k, replace=False))
            if not ok:
                break
            m = evaluate(Xtr[idx], ytr[idx], Xte, yte, kind, classes)
            accs.append(m["balanced_acc"]); kaps.append(m["kappa"])
        if accs:
            curve[k] = {"balanced_acc_mean": float(np.mean(accs)), "balanced_acc_std": float(np.std(accs)),
                        "kappa_mean": float(np.mean(kaps)), "n_seeds": len(accs)}
    return curve
