"""REAL beyond-CSD positive control (no synthetic data), tied directly to the paper's surrogate test.

Task: classify a real EEG window (label 1) against its OWN multivariate phase-randomized surrogate
(label 0). The surrogate preserves the entire cross spectral density exactly, so the two classes share
their CSD by construction and a band-power readout is at chance. The ONLY thing separating them is
structure beyond the sufficient statistic: non-Gaussian, transient, time-asymmetric morphology. A
learned temporal CNN that separates real from surrogate is therefore detecting genuinely beyond-CSD
information, and its accuracy as a function of training size measures whether that information is
learnable and scalable. This is the real-data instance of the positive control: it proves the learned
machinery works and scales when (and only when) the signal carries information beyond the CSD, while
the clinical tasks (seizure_control.py) show the clinical labels do not.

  PYTHONPATH=. python -u scripts/beyondcsd_control.py --out artifacts/cosm/beyondcsd_control
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.seizure_control import (bandpower, cnn_auroc, grouped_folds, load_mim,
                                     lr_auroc, surrogate)


def main():
    import torch
    from eegfm import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ns", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096, 8192])
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "beyondcsd_control"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(2)

    def log(s): print(s, flush=True)
    log("loading real EEG windows...")
    Xr, _y, grp = load_mim(rng, log=log)
    log("building CSD-matched surrogates...")
    Xs = surrogate(Xr, rng)                                  # identical CSD, Gaussianized
    X = np.concatenate([Xr, Xs]); y = np.concatenate([np.ones(len(Xr)), np.zeros(len(Xs))]).astype(int)
    g = np.concatenate([grp, grp])
    log(f"real-vs-CSD-surrogate task: {len(X)} windows ({len(Xr)} real + {len(Xs)} surrogate)")

    Xbp = bandpower(X)
    folds = grouped_folds(g, a.k, rng)
    bp, cnn = [], []
    for i, (tr, te) in enumerate(folds):
        bp.append(lr_auroc(Xbp[tr], y[tr], Xbp[te], y[te]))
        cnn.append(cnn_auroc(X[tr], y[tr], X[te], y[te], dev, seed=i))
        log(f"  [beyondCSD fold{i}] bandpower={bp[-1]:.3f} cnn={cnn[-1]:.3f}")
    # scaling (fold 0)
    tr0, te0 = folds[0]
    pos, neg = np.where(y[tr0] == 1)[0], np.where(y[tr0] == 0)[0]
    Xtr = X[tr0]; ytr = y[tr0]
    scaling = {}
    for N in a.ns:
        h = N // 2
        if h > len(pos) or h > len(neg):
            continue
        sel = np.concatenate([rng.choice(pos, h, False), rng.choice(neg, h, False)])
        scaling[N] = round(cnn_auroc(Xtr[sel], ytr[sel], X[te0], y[te0], dev, seed=100), 3)
        log(f"  [beyondCSD scale N={N}] auroc={scaling[N]}")

    report = {"beyond_csd": {
        "bandpower": round(float(np.mean(bp)), 3),
        "cnn": round(float(np.mean(cnn)), 3),
        "cnn_std": round(float(np.std(cnn)), 3),
        "scaling": scaling, "n_windows": int(len(X)), "n_groups": int(len(set(g)))}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    log(f"wrote {out.with_suffix('.json')}")
    log(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
