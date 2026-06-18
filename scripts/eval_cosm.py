"""Benchmark COSM vs the best transformer FM (run5) vs band-power.

Two questions:
  (A) INVARIANCE — does COSM hold under the unseen Cz-reference where run5 dropped to 0.91?
      (COSM is given the reference operator; run5/band-power see the re-referenced signal blind.)
  (B) DISCRIMINABILITY — abnormal (record-AUROC) and cross-site age (MAE), all on identical windows.

  PYTHONPATH=. python -u scripts/eval_cosm.py --manifest artifacts/manifest_split.jsonl \
      --fm artifacts/b3/run5/model.pt --cosm artifacts/cosm/run1/model.pt --out artifacts/cosm/bench.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.augment import reference_to_channel
from eegfm.eval import linear_probe, probes
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.cosm_extractor import CosmExtractor
from eegfm.eval.fm_extractor import FMExtractor
from eegfm.windows import load_windows_for_record


def extract_all(task, extractors, do_cz=True, log=print):
    by_rec = {}
    for it in task.items:
        by_rec.setdefault(it.group, (it.rec, []))[1].append(it)
    feats = {n: {"orig": [], "cz": []} for n in extractors}
    items, t0 = [], time.time()
    for k, (rid, (rec, its)) in enumerate(by_rec.items()):
        wins = list(load_windows_for_record(rec, [it.t_start for it in its], task.window_sec, task.target_fs))
        if not wins:
            continue
        its = its[:len(wins)]
        czw = [dict(w, x=reference_to_channel(np.asarray(w["x"]), w["ch_names"], "Cz")) for w in wins]
        for n, ex in extractors.items():
            feats[n]["orig"].append(ex.extract_batch(wins))
            if do_cz:
                feats[n]["cz"].append(ex.extract_batch(wins, ref_kind="cz") if n == "COSM"
                                      else ex.extract_batch(czw))
        items.extend(its)
        if (k + 1) % 50 == 0:
            log(f"    {k+1}/{len(by_rec)} recs ({time.time()-t0:.0f}s)")
    for n in extractors:
        feats[n]["orig"] = np.concatenate(feats[n]["orig"])
        if do_cz:
            feats[n]["cz"] = np.concatenate(feats[n]["cz"])
    return feats, items


def _fit(Xtr, ytr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    return sc, LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)


def _rec_auroc(sc, clf, X, y, g):
    proba = clf.predict_proba(sc.transform(X))
    return linear_probe._record_level(np.asarray(y), proba, clf.classes_, list(g))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--fm", required=True)
    ap.add_argument("--cosm", required=True)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "bench.json"))
    args = ap.parse_args()
    recs = manifest.read_jsonl(args.manifest)
    ext = {"bandpower": BandPowerExtractor(fs=config.TARGET_FS),
           "FM_run5": FMExtractor(args.fm, repr_mode="content_state"),
           "COSM": CosmExtractor(args.cosm)}
    report = {}

    print(">> abnormal: invariance (Cz) + discriminability")
    ab = probes.build_abnormal_task(recs, window_sec=10.0, target_fs=config.TARGET_FS,
                                    max_recs=240, windows_per_rec=12)
    fab, iab = extract_all(ab, ext, do_cz=True)
    y = np.array([it.y for it in iab]); sp = np.array([it.split for it in iab])
    g = np.array([it.group for it in iab]); tr, te = sp == "train", sp == "test"
    report["abnormal"] = {}
    for n in ext:
        sc, clf = _fit(fab[n]["orig"][tr], y[tr])
        within = _rec_auroc(sc, clf, fab[n]["orig"][te], y[te], g[te])
        cz = _rec_auroc(sc, clf, fab[n]["cz"][te], y[te], g[te])
        report["abnormal"][n] = {"within_auroc": round(within, 3), "cz_auroc": round(cz, 3),
                                 "retention_Cz": round(cz / within, 3) if within else None}
        print(f"   {n:10s} within={within:.3f} Cz={cz:.3f} retention={report['abnormal'][n]['retention_Cz']}")

    print(">> cross-site age (TUH->SiteA) MAE")
    age = probes.build_age_task(recs, window_sec=10.0, target_fs=config.TARGET_FS, kind="regression",
                                max_recs_per_site=150, windows_per_rec=8)
    fage, iage = extract_all(age, ext, do_cz=False)
    dom = np.array([it.domain for it in iage]); ya = np.array([it.y for it in iage], dtype=float)
    report["age_cross_site"] = {}
    for n in ext:
        X = fage[n]["orig"]; res = {}
        for a, b in (("TUH", "SiteA"), ("SiteA", "TUH")):
            if (dom == a).sum() > 20 and (dom == b).sum() > 20:
                m = linear_probe.evaluate(X[dom == a], ya[dom == a], X[dom == b], ya[dom == b], "regression")
                res[f"{a}->{b}"] = {"mae": round(m["mae"], 2), "r2": round(m["r2"], 3)}
        report["age_cross_site"][n] = res
        print(f"   {n:10s} {json.dumps(res)}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
