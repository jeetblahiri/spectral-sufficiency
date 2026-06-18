"""Epilepsy vs Mimickers — ROBUST evaluation: subject-level 5-fold CV (within-site, mean±std)
+ full cross-site transfer, across many subject-wise aggregations + MIL, for several extractors.

The fixed 15/15 test set is too small to trust; we pool all records per site and 5-fold CV
(record=subject) for stable within-site estimates, and train-A->test-B (hundreds of records)
for cross-site. Aggregations: mean/std/max/median/p90/mean+std/quantiles/max+mean, plus MIL
(train a segment classifier, pool its per-segment SCORES per record: mean/max/top-3).

  PYTHONPATH=. python -u scripts/eval_mim_agg.py --fm <ckpt> --cosm <ckpt> --max_segs 40
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from eegfm import config
from eegfm.eval import mim
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.pathology import PathologyExtractor

AGGS = {
    "mean": lambda S: S.mean(0), "std": lambda S: S.std(0), "max": lambda S: S.max(0),
    "median": lambda S: np.median(S, 0), "p90": lambda S: np.percentile(S, 90, 0),
    "mean+std": lambda S: np.concatenate([S.mean(0), S.std(0)]),
    "q10_50_90": lambda S: np.percentile(S, [10, 50, 90], 0).ravel(),
    "max+mean": lambda S: np.concatenate([S.max(0), S.mean(0)]),
}
K = 5


def seg_features(ex, max_segs, log=print):
    data, t0 = {}, time.time()
    for site in ("site_a", "max"):
        recs = mim.list_records(site, "Train") + mim.list_records(site, "Test")
        lst = []
        for rid, label, segs, _ in recs:
            w = mim.record_windows(segs, max_segs)
            if w:
                lst.append((ex.extract_batch(w), label))
        data[site] = lst
        log(f"    {ex.name} {site}: {len(lst)} records ({time.time()-t0:.0f}s)")
    return data


def _clf():
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5)


def cv_within(records, aggfn):
    X = np.stack([aggfn(S) for S, _ in records]); y = np.array([l for _, l in records])
    aucs = []
    for tr, te in StratifiedKFold(K, shuffle=True, random_state=0).split(X, y):
        sc = StandardScaler().fit(X[tr]); clf = _clf().fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def cross(A, B, aggfn):
    Xa = np.stack([aggfn(S) for S, _ in A]); ya = np.array([l for _, l in A])
    Xb = np.stack([aggfn(S) for S, _ in B]); yb = np.array([l for _, l in B])
    sc = StandardScaler().fit(Xa); clf = _clf().fit(sc.transform(Xa), ya)
    return float(roc_auc_score(yb, clf.predict_proba(sc.transform(Xb))[:, 1]))


def mil_within(records, pool):
    X = [S for S, _ in records]; y = np.array([l for _, l in records])
    aucs = []
    for tr, te in StratifiedKFold(K, shuffle=True, random_state=0).split(np.zeros(len(y)), y):
        Xtr = np.concatenate([X[i] for i in tr]); ytr = np.concatenate([[y[i]] * len(X[i]) for i in tr])
        sc = StandardScaler().fit(Xtr); clf = _clf().fit(sc.transform(Xtr), ytr)
        sco = [pool(clf.predict_proba(sc.transform(X[i]))[:, 1]) for i in te]
        aucs.append(roc_auc_score(y[te], sco))
    return float(np.mean(aucs)), float(np.std(aucs))


POOLS = {"MILmean": np.mean, "MILmax": np.max, "MILtop3": lambda p: np.sort(p)[-3:].mean()}


def evaluate(ex, max_segs, log=print):
    data = seg_features(ex, max_segs, log)
    out = {"within_cv": {}, "cross": {}, "mil_within_cv": {}}
    for ag, fn in AGGS.items():
        out["within_cv"][ag] = {s: cv_within(data[s], fn) for s in ("site_a", "max")}
        out["cross"][ag] = {"site_a_max": cross(data["site_a"], data["max"], fn),
                            "max_site_a": cross(data["max"], data["site_a"], fn)}
    for name, pl in POOLS.items():
        out["mil_within_cv"][name] = {s: mil_within(data[s], pl) for s in ("site_a", "max")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", default=None); ap.add_argument("--cosm", default=None)
    ap.add_argument("--max_segs", type=int, default=40)
    ap.add_argument("--combined", action="store_true", help="ONLY eval the fused band-power+pathology+COSM repr")
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "mim_agg.json"))
    a = ap.parse_args()
    bp = BandPowerExtractor(fs=config.TARGET_FS); pa = PathologyExtractor(fs=config.TARGET_FS)
    extractors = {"bandpower": bp, "pathology": pa}
    if a.fm:
        from eegfm.eval.fm_extractor import FMExtractor
        extractors["FM_run5"] = FMExtractor(a.fm, repr_mode="content_state")
    if a.cosm:
        from eegfm.eval.cosm_extractor import CosmExtractor
        extractors["COSM"] = CosmExtractor(a.cosm)
    if a.combined:
        from eegfm.eval.combined import CombinedExtractor
        parts = {"bp": bp, "pa": pa}
        if a.cosm:
            parts["cosm"] = extractors["COSM"]
        extractors = {"combined": CombinedExtractor(parts)}

    report = {}
    for name, ex in extractors.items():
        print(f">> {name}")
        r = evaluate(ex, a.max_segs)
        report[name] = r
        for ag in AGGS:
            wi, wm = r["within_cv"][ag]["site_a"], r["within_cv"][ag]["max"]
            cr = (r["cross"][ag]["site_a_max"] + r["cross"][ag]["max_site_a"]) / 2
            print(f"   {ag:11s} site_aCV={wi[0]:.3f}±{wi[1]:.2f}  maxCV={wm[0]:.3f}±{wm[1]:.2f}  cross~={cr:.3f}")
        for nm in POOLS:
            wi, wm = r["mil_within_cv"][nm]["site_a"], r["mil_within_cv"][nm]["max"]
            print(f"   {nm:11s} site_aCV={wi[0]:.3f}±{wi[1]:.2f}  maxCV={wm[0]:.3f}±{wm[1]:.2f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
