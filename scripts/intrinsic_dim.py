"""P3 — intrinsic dimension of the EEG manifold (two-NN estimator, Facco et al. 2017).

Low ID explains the absence of a scaling law (test loss ~ D^{-4/d}: small d -> early saturation).
We estimate ID of the band-power feature manifold and of the raw-window manifold, vs an
isotropic-Gaussian reference (whose ID = ambient dim, validating the estimator).

  PYTHONPATH=. python -u scripts/intrinsic_dim.py --cache artifacts/cache/fm_pool
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from eegfm import config
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.train.cache import load_cache


def twonn(X, frac=0.9):
    """Two-NN intrinsic dimension. X[N,D] -> d."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=3).fit(X)
    dist, _ = nn.kneighbors(X)
    r1, r2 = dist[:, 1], dist[:, 2]
    mu = r2 / (r1 + 1e-12)
    mu = mu[np.isfinite(mu) & (mu > 1)]
    mu = np.sort(mu)[: int(frac * len(mu))]              # discard top tail (robust)
    F = np.arange(1, len(mu) + 1) / len(mu)
    x = np.log(mu); yv = -np.log(1 - F + 1e-12)
    return float(np.sum(x * yv) / np.sum(x * x))          # slope through origin = d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--m", type=int, default=4000)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cosm" / "intrinsic_dim.json"))
    a = ap.parse_args()
    d = load_cache(a.cache)
    idx = np.random.default_rng(0).permutation(len(d["X"]))[:a.m]
    X = d["X"][idx].astype(np.float32)                    # [m,19,2000]

    bp = BandPowerExtractor(fs=config.TARGET_FS)
    feats = bp.extract_batch([{"x": x, "fs": config.TARGET_FS} for x in X])   # [m,22]
    raw = X.reshape(len(X), -1)                            # [m, 38000] ambient
    rng = np.random.default_rng(0)
    report = {
        "bandpower_feats": {"ambient": feats.shape[1], "intrinsic_dim": round(twonn(feats), 2)},
        "raw_windows":     {"ambient": raw.shape[1], "intrinsic_dim": round(twonn(raw), 2)},
        "gaussian_ref_10d": {"ambient": 10, "intrinsic_dim": round(twonn(rng.standard_normal((a.m, 10))), 2)},
        "gaussian_ref_50d": {"ambient": 50, "intrinsic_dim": round(twonn(rng.standard_normal((a.m, 50))), 2)},
    }
    for k, v in report.items():
        print(f"   {k:18s} ambient={v['ambient']:>6}  intrinsic_dim={v['intrinsic_dim']}")
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
