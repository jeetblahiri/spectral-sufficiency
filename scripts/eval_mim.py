"""Evaluate frozen representations on Epilepsy vs Mimickers (record-level), per-site +
cross-site. Compares band-power, the transformer FM (run5), and COSM.

  PYTHONPATH=. python -u scripts/eval_mim.py --fm artifacts/b3/run5/model.pt \
      --cosm artifacts/cosm/run6_readout/model.pt --out artifacts/cosm/mim_eval.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from eegfm import config
from eegfm.eval import mim
from eegfm.eval.baselines import BandPowerExtractor


def build_all_features(extractors, sites=("site_a", "max"), max_segs=12, log=print):
    """Load each record's windows ONCE, apply all extractors -> data[name][(site,split)]=(X,y)."""
    data = {n: {} for n in extractors}
    t0 = time.time()
    for site in sites:
        for split in ("Train", "Test"):
            recs = mim.list_records(site, split)
            feats = {n: [] for n in extractors}; ys = []
            for rid, label, segs, _ in recs:
                wins = mim.record_windows(segs, max_segs)
                if not wins:
                    continue
                for n, ex in extractors.items():
                    feats[n].append(ex.extract_batch(wins).mean(0))
                ys.append(label)
            for n in extractors:
                data[n][(site, split)] = (np.asarray(feats[n]), np.asarray(ys))
            log(f"    {site}/{split}: {len(ys)} records ({time.time()-t0:.0f}s)")
    return data


def _probe(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:, 1]
    return {"auroc": round(float(roc_auc_score(yte, p)), 3),
            "bacc": round(float(balanced_accuracy_score(yte, (p > 0.5).astype(int))), 3),
            "n_train": len(ytr), "n_test": len(yte)}


def evaluate_from(d):
    res = {}
    for site in ("site_a", "max"):                       # within-site: Train -> Test
        Xtr, ytr = d[(site, "Train")]; Xte, yte = d[(site, "Test")]
        res[f"within_{site}"] = _probe(Xtr, ytr, Xte, yte)
    for a, b in (("site_a", "max"), ("max", "site_a")):   # cross-site: train A (all) -> test B (all)
        Xtr = np.concatenate([d[(a, "Train")][0], d[(a, "Test")][0]])
        ytr = np.concatenate([d[(a, "Train")][1], d[(a, "Test")][1]])
        Xte = np.concatenate([d[(b, "Train")][0], d[(b, "Test")][0]])
        yte = np.concatenate([d[(b, "Train")][1], d[(b, "Test")][1]])
        res[f"cross_{a}_to_{b}"] = _probe(Xtr, ytr, Xte, yte)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fm", default=None)
    ap.add_argument("--cosm", default=None)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "mim_eval.json"))
    a = ap.parse_args()

    extractors = {"bandpower": BandPowerExtractor(fs=config.TARGET_FS)}
    if a.fm:
        from eegfm.eval.fm_extractor import FMExtractor
        extractors["FM_run5"] = FMExtractor(a.fm, repr_mode="content_state")
    if a.cosm:
        from eegfm.eval.cosm_extractor import CosmExtractor
        extractors["COSM"] = CosmExtractor(a.cosm)

    print(">> extracting record features (windows loaded once) ...")
    data = build_all_features(extractors)
    report = {}
    for name in extractors:
        report[name] = evaluate_from(data[name])
        print(f">> {name}")
        for k, v in report[name].items():
            print(f"   {k:22s} AUROC={v['auroc']}  bacc={v['bacc']}  (tr={v['n_train']} te={v['n_test']})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
