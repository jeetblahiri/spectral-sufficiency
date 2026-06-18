"""Scaling study on the Epilepsy-vs-Mimickers downstream task: does scaling IN-DOMAIN
pretraining (foundation_model_data) make the FM work where the small out-of-domain pool failed?

--mode data:        vary N pretraining windows at fixed --n_bands (data-scaling law)
--mode resolution:  vary --n_bands at fixed --n (resolution-scaling law)

Reports within-site (SiteA, MAX) + cross-site AUROC vs the scaled axis, with band-power flat.

  PYTHONPATH=. python -u scripts/scale_mim.py --cache artifacts/cache/fm_pool --mode data \
      --ns 2000 4000 8000 16000 32000 64000 --n_bands 12 --out artifacts/cosm/scale_mim_data
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from eegfm import config
from eegfm.eval import mim
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.cosm_extractor import CosmExtractor
from scripts.scale_cosm import train_cosm


def preload_mim(max_segs=12, log=print):
    data, t0 = {}, time.time()
    for site in ("site_a", "max"):
        for split in ("Train", "Test"):
            recs = mim.list_records(site, split)
            wl, ys = [], []
            for rid, label, segs, _ in recs:
                w = mim.record_windows(segs, max_segs)
                if w:
                    wl.append(w); ys.append(label)
            data[(site, split)] = (wl, np.array(ys))
            log(f"    loaded {site}/{split}: {len(ys)} records ({time.time()-t0:.0f}s)")
    return data


def feats(ex, wl):
    return np.stack([ex.extract_batch(w).mean(0) for w in wl])


def mim_auroc(ex, mim_data):
    F = {k: (feats(ex, wl), y) for k, (wl, y) in mim_data.items()}

    def probe(Xtr, ytr, Xte, yte):
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        return round(float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])), 3)
    out = {}
    for site in ("site_a", "max"):
        out[f"within_{site}"] = probe(*F[(site, "Train")], *F[(site, "Test")])
    for a, b in (("site_a", "max"), ("max", "site_a")):
        Xtr = np.concatenate([F[(a, "Train")][0], F[(a, "Test")][0]]); ytr = np.concatenate([F[(a, "Train")][1], F[(a, "Test")][1]])
        Xte = np.concatenate([F[(b, "Train")][0], F[(b, "Test")][0]]); yte = np.concatenate([F[(b, "Train")][1], F[(b, "Test")][1]])
        out[f"cross_{a}_{b}"] = probe(Xtr, ytr, Xte, yte)
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mode", choices=["data", "resolution"], default="data")
    ap.add_argument("--ns", type=int, nargs="+", default=[2000, 4000, 8000, 16000, 32000, 64000])
    ap.add_argument("--n", type=int, default=32000, help="fixed N for resolution mode")
    ap.add_argument("--n_bands", type=int, default=12)
    ap.add_argument("--nbands", type=int, nargs="+", default=[3, 6, 12, 24])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "scale_mim"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from eegfm.train.cache import load_cache
    d = load_cache(a.cache)
    ref = np.where(d["mask"].sum(1) == 19)[0]
    X = torch.from_numpy(d["X"][ref].astype(np.float32)); POS = torch.from_numpy(d["pos"][ref].astype(np.float32))
    print(f"pretraining pool: {len(ref)} referential windows, {len({d['meta'][i]['subject_id'] for i in ref})} subjects")

    print("preloading mim records ...")
    mim_data = preload_mim()
    bp = mim_auroc(BandPowerExtractor(fs=config.TARGET_FS), mim_data)
    print("  band-power (flat):", bp)

    rows = []
    sweep = a.ns if a.mode == "data" else a.nbands
    for v in sweep:
        N = v if a.mode == "data" else a.n
        nb = a.n_bands if a.mode == "data" else v
        if N > len(ref):
            continue
        t0 = time.time()
        sub = np.random.choice(len(ref), size=N, replace=False)
        model, sloss = train_cosm(X, POS, sub, a.steps, dev, n_bands=nb)
        au = mim_auroc(CosmExtractor(model=model), mim_data)
        rows.append({"axis": v, "N": int(N), "n_bands": nb, **au, "sloss": round(sloss, 2)})
        print(f"  {a.mode}={v}: {au}  (sloss {sloss:.2f}, {time.time()-t0:.0f}s)")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"mode": a.mode, "bandpower": bp, "cosm": rows}, indent=2))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        xs = [r["axis"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 5))
        for key, mk in [("within_site_a", "o-"), ("within_max", "s-"), ("cross_site_a_max", "^--"), ("cross_max_site_a", "v--")]:
            ax.plot(xs, [r[key] for r in rows], mk, label=f"COSM {key}")
        for key, c in [("within_site_a", "C0"), ("within_max", "C1")]:
            ax.axhline(bp[key], ls=":", c=c, alpha=0.6, label=f"band-power {key}")
        if a.mode == "data":
            ax.set_xscale("log")
        ax.set_xlabel(f"{a.mode} ({'pretraining windows' if a.mode=='data' else 'n_bands'})")
        ax.set_ylabel("Epilepsy-vs-Mimickers AUROC"); ax.set_title(f"COSM {a.mode}-scaling on epilepsy/mimickers")
        ax.legend(fontsize=7); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=120)
        print(f"wrote {out.with_suffix('.png')}")
    except Exception as e:
        print(f"[plot skipped: {e}]")
    print(f"wrote {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
