"""Is the cross-spectrum a SUFFICIENT statistic for EEG downstream tasks? (the FM-ceiling test)

Phase-randomized surrogates preserve 2nd-order structure but destroy everything else:
  * univariate PR  -> preserves per-channel PSD only (destroys connectivity + transients + higher-order)
  * multivariate PR -> preserves full CSD (PSD + cross-spectrum/connectivity), destroys transients/higher-order
We measure a rich representation's (pathology features: spectral + aperiodic + connectivity +
temporal/complexity) downstream AUROC on REAL vs each surrogate.
  real ≈ multivariate  => no usable info beyond the CSD  => band-power/CSD is sufficient => FM ceiling.
  real  > multivariate => transient/higher-order info exists (the only room an FM could ever have).
  multivariate > univariate => connectivity adds info.

  PYTHONPATH=. python -u scripts/sufficiency.py --max_segs 30 --out artifacts/cosm/sufficiency.json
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


def phase_randomize(x, mode, rng):
    """x[C,T] real -> surrogate. mode 'uv' (per-channel phase) or 'mv' (shared phase => keeps CSD)."""
    Xf = np.fft.rfft(x, axis=1)
    Tf = Xf.shape[1]
    if mode == "mv":
        ph = rng.uniform(0, 2 * np.pi, size=Tf)[None, :].repeat(x.shape[0], 0)
    else:
        ph = rng.uniform(0, 2 * np.pi, size=(x.shape[0], Tf))
    ph[:, 0] = 0.0
    if x.shape[1] % 2 == 0:
        ph[:, -1] = 0.0
    return np.fft.irfft(Xf * np.exp(1j * ph), n=x.shape[1], axis=1)


def features(ex, variant, max_segs, rng, log=print):
    """Per-site record features (mean+std over segments) for a surrogate variant."""
    data, t0 = {}, time.time()
    for site in ("site_a", "max"):
        recs = mim.list_records(site, "Train") + mim.list_records(site, "Test")
        X, y = [], []
        for rid, label, segs, _ in recs:
            wins = mim.record_windows(segs, max_segs)
            if not wins:
                continue
            if variant != "real":
                for w in wins:
                    w["x"] = phase_randomize(np.asarray(w["x"], np.float64), variant, rng).astype(np.float32)
            F = ex.extract_batch(wins)
            X.append(np.concatenate([F.mean(0), F.std(0)])); y.append(label)
        data[site] = (np.asarray(X), np.asarray(y))
        log(f"    {variant} {site}: {len(y)} recs ({time.time()-t0:.0f}s)")
    return data


def cv(X, y, k=5):
    aucs = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.5).fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
    return round(float(np.mean(aucs)), 3), round(float(np.std(aucs)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_segs", type=int, default=30)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "sufficiency.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    pa = PathologyExtractor(fs=config.TARGET_FS)
    bp = BandPowerExtractor(fs=config.TARGET_FS)

    report = {}
    print(">> band-power (real) — PSD-only reference")
    bd = features(bp, "real", a.max_segs, rng)
    report["bandpower_real"] = {s: cv(*bd[s]) for s in bd}
    for variant in ("real", "mv", "uv"):
        print(f">> pathology ({variant})")
        d = features(pa, variant, a.max_segs, rng)
        report[f"pathology_{variant}"] = {s: cv(*d[s]) for s in d}
    for k, v in report.items():
        print(f"   {k:18s} site_a={v['site_a']}  max={v['max']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
