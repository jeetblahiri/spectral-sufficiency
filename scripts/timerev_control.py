"""REAL beyond-spectrum positive control via time-irreversibility (no synthetic data).

Real clinical EEG windows are presented either forward (label 0) or time-reversed (label 1). Time
reversal leaves every channel power spectrum (and the magnitude of the CSD) EXACTLY unchanged, so a
band-power readout and a CSD-preserving phase-randomized surrogate are at chance by construction. Any
above-chance accuracy must come from beyond-spectrum structure: the time asymmetry (non-sinusoidal,
sharp-slow morphology) of real EEG. A learned temporal CNN should detect it and scale with data,
giving a clean, real-signal instance of the double dissociation.

  PYTHONPATH=. python -u scripts/timerev_control.py --out artifacts/cosm/timerev_control
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.seizure_control import load_mim, run_task


def main():
    import torch
    from eegfm import config
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ns", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096])
    a = ap.parse_args()
    out = Path(a.out or (config.ARTIFACT_ROOT / "cosm" / "timerev_control"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(1)

    def log(s): print(s, flush=True)
    log("loading real EEG windows (clinical recordings)...")
    X, _ylab, grp = load_mim(rng, log=log)               # real EEG; original labels ignored
    n = len(X)
    flip = rng.random(n) < 0.5                            # half forward, half time-reversed
    Xt = X.copy()
    Xt[flip] = X[flip][:, :, ::-1]                        # exact PSD-preserving transform
    y = flip.astype(int)
    log(f"time-reversal task: {n} real windows, {int(y.sum())} reversed / {n - int(y.sum())} forward")

    report = {"timereversal_beyond_spectrum": run_task("timerev", Xt, y, grp, dev, rng, a.k, a.ns, log)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    log(f"wrote {out.with_suffix('.json')}")
    log(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
