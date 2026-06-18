"""Axis-06 Test B — transfer under shift, FM vs band-power. The decisive test of whether
the FM's invariance (drift 0.0016) actually buys generalization where band-power is brittle.

Exp 1 — cross-REFERENCE transfer (controlled montage shift), abnormal/TUAB:
    fit the probe on original-reference features; evaluate test subjects on (a) original
    reference and (b) the SAME signal common-average-referenced. retention = cross/within.
    Invariance should keep FM retention ~1.0 while band-power drops.

Exp 2 — cross-SITE transfer (natural domain shift), age TUH<->SiteA:
    fit age regressor on one site, test on the other (different amplifier/population/fs).

  PYTHONPATH=. python -u scripts/eval_testB.py --manifest artifacts/manifest_split.jsonl \
      --ckpt artifacts/b3/run5/model.pt --out artifacts/testB/report.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.augment import common_average_reference, reference_to_channel
from eegfm.eval import linear_probe, probes
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.fm_extractor import FMExtractor
from eegfm.windows import load_windows_for_record


def extract_views(task, extractors, car=True, log=print):
    """Per recording (opened once): features for each extractor, original + (optional) CAR view."""
    by_rec = {}
    for it in task.items:
        by_rec.setdefault(it.group, (it.rec, []))[1].append(it)
    views = ["orig"] + (["car", "cz"] if car else [])
    feats = {name: {v: [] for v in views} for name in extractors}
    items, t0 = [], time.time()
    for n, (rid, (rec, its)) in enumerate(by_rec.items()):
        ts = [it.t_start for it in its]
        wins = list(load_windows_for_record(rec, ts, task.window_sec, task.target_fs))
        if not wins:
            continue
        its = its[:len(wins)]
        win_views = {"orig": wins}
        if car:
            win_views["car"] = [dict(w, x=common_average_reference(np.asarray(w["x"]))) for w in wins]
            win_views["cz"] = [dict(w, x=reference_to_channel(np.asarray(w["x"]), w["ch_names"], "Cz"))
                               for w in wins]
        for name, ex in extractors.items():
            for v in views:
                feats[name][v].append(ex.extract_batch(win_views[v]))
        items.extend(its)
        if (n + 1) % 40 == 0:
            log(f"    {n+1}/{len(by_rec)} recs ({time.time()-t0:.0f}s)")
    for name in extractors:
        for v in views:
            feats[name][v] = np.concatenate(feats[name][v])
    return feats, items


def _fit(Xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return sc, clf


def _rec_auroc(sc, clf, X, y, groups):
    proba = clf.predict_proba(sc.transform(X))
    auroc, _ = linear_probe._record_level(np.asarray(y), proba, clf.classes_, list(groups))
    return auroc


def exp1_cross_reference(recs, fm, bp, log):
    log(">> Exp1: cross-reference transfer (abnormal/TUAB)")
    task = probes.build_abnormal_task(recs, window_sec=10.0, target_fs=config.TARGET_FS,
                                      max_recs=240, windows_per_rec=12)
    feats, items = extract_views(task, {"bandpower": bp, "FM(run5)": fm}, car=True, log=log)
    y = np.array([it.y for it in items]); split = np.array([it.split for it in items])
    groups = np.array([it.group for it in items])
    tr, te = split == "train", split == "test"
    out = {}
    for name in ("bandpower", "FM(run5)"):
        sc, clf = _fit(feats[name]["orig"][tr], y[tr])
        within = _rec_auroc(sc, clf, feats[name]["orig"][te], y[te], groups[te])
        car = _rec_auroc(sc, clf, feats[name]["car"][te], y[te], groups[te])
        cz = _rec_auroc(sc, clf, feats[name]["cz"][te], y[te], groups[te])
        out[name] = {"within_ref_auroc": round(within, 3),
                     "cross_CAR_auroc": round(car, 3), "retention_CAR": round(car / within, 3) if within else None,
                     "cross_Cz_auroc": round(cz, 3), "retention_Cz": round(cz / within, 3) if within else None}
        log(f"   {name:12s} within={within:.3f}  CAR={car:.3f}(ret {out[name]['retention_CAR']})  "
            f"Cz-ref={cz:.3f}(ret {out[name]['retention_Cz']})")
    return out


def exp2_cross_site(recs, fm, bp, log):
    log(">> Exp2: cross-site transfer (age, TUH<->SiteA)")
    task = probes.build_age_task(recs, window_sec=10.0, target_fs=config.TARGET_FS,
                                 kind="regression", max_recs_per_site=200, windows_per_rec=8)
    feats, items = extract_views(task, {"bandpower": bp, "FM(run5)": fm}, car=False, log=log)
    dom = np.array([it.domain for it in items]); y = np.array([it.y for it in items], dtype=float)
    out = {}
    for name in ("bandpower", "FM(run5)"):
        X = feats[name]["orig"]
        res = {}
        for a, b in (("TUH", "SiteA"), ("SiteA", "TUH")):
            if (dom == a).sum() < 20 or (dom == b).sum() < 20:
                continue
            m = linear_probe.evaluate(X[dom == a], y[dom == a], X[dom == b], y[dom == b], "regression")
            res[f"{a}->{b}"] = {"mae": round(m["mae"], 2), "r2": round(m["r2"], 3)}
        out[name] = res
        log(f"   {name:12s} {json.dumps(res)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "testB" / "report.json"))
    args = ap.parse_args()
    recs = manifest.read_jsonl(args.manifest)
    fm = FMExtractor(args.ckpt, repr_mode="content_state")
    bp = BandPowerExtractor(fs=config.TARGET_FS)

    report = {"exp1_cross_reference": exp1_cross_reference(recs, fm, bp, print),
              "exp2_cross_site": exp2_cross_site(recs, fm, bp, print)}
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
