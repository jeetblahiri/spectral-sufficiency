"""Quantify nuisance dominance (Prediction 2): how decodable is SUBJECT IDENTITY from the band-power
representation, relative to chance? Multiclass subject classification from band-power features on the
in-house pool, window-level stratified 5-fold CV (subjects appear in train and test, so this measures
how strongly the representation encodes subject identity).

  PYTHONPATH=. python -u scripts/subject_id.py --out artifacts/cosm/subject_id
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.seizure_control import bandpower


def main():
    from eegfm import config
    from eegfm.train.cache import load_cache
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(config.ARTIFACT_ROOT / "cache" / "fm_pool"))
    ap.add_argument("--min_win", type=int, default=20)
    ap.add_argument("--n_subj", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "subject_id"))

    d = load_cache(a.cache)
    X = d["X"].astype(np.float32)
    ref = np.where(d["mask"].sum(1) == 19)[0]                       # referential 19-ch windows
    subj = d["subj_idx"][ref]; X = X[ref]
    uniq, counts = np.unique(subj, return_counts=True)
    good = uniq[counts >= a.min_win]
    rng = np.random.default_rng(0); good = rng.permutation(good)[:a.n_subj]
    m = np.isin(subj, good)
    Xg, yg = X[m], subj[m]
    remap = {s: i for i, s in enumerate(sorted(set(yg)))}
    y = np.array([remap[s] for s in yg])
    S = len(set(y))
    print(f"subjects={S}, windows={len(Xg)}, windows/subj~{len(Xg)//S}", flush=True)

    F = bandpower(Xg)                                               # band-power features (Eq. 8 style)
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
        sc = StandardScaler().fit(F[tr])
        clf = LogisticRegression(max_iter=3000, C=1.0).fit(sc.transform(F[tr]), y[tr])
        accs.append(float((clf.predict(sc.transform(F[te])) == y[te]).mean()))
    acc = float(np.mean(accs)); chance = 1.0 / S
    report = {"n_subjects": S, "n_windows": int(len(Xg)), "top1_acc": round(acc, 3),
              "chance": round(chance, 4), "ratio_over_chance": round(acc / chance, 1),
              "acc_std": round(float(np.std(accs)), 3)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {out.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
