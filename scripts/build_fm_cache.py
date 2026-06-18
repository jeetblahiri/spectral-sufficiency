"""Build a LARGE pretraining pool from foundation_model_data (+ TUAB/SiteA) for the scaling
study. Scans the EDF folders, samples windows, pads to 19 canonical channels. Unsupervised
pool (no labels); the epilepsy/mimickers test records live in a separate finaldata path.

  PYTHONPATH=. python -u scripts/build_fm_cache.py --out artifacts/cache/fm_pool
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config
from eegfm.scan.fmdata import EDFFolderScanner, FMDATA_SCANNERS
from eegfm.scan.tuab import TUABScanner
from eegfm.scan.site_a import SiteAScanner
from eegfm.windows import load_windows_for_record

T = int(round(10.0 * config.TARGET_FS))


def spread(rec, n, margin=60.0, win=10.0):
    dur = rec.get("duration_s", 0.0); lo, hi = margin, dur - margin - win
    if hi <= lo:
        return []
    return [lo + i * (hi - lo) / max(1, n - 1) for i in range(n)] if n > 1 else [(lo + hi) / 2]


def pad19(w):
    x = np.zeros((19, T), np.float16); p = np.zeros((19, 3), np.float32); m = np.zeros(19, bool)
    c = min(w["x"].shape[0], 19)
    x[:c] = w["x"][:c, :T].astype(np.float16); p[:c] = w["pos"][:c]; m[:c] = True
    return x, p, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cache" / "fm_pool"))
    ap.add_argument("--wpr", type=int, default=10)
    ap.add_argument("--caps", type=str, default="fmd_max=1800,fmd_site_a_new=1800,fmd_site_a_old=1200,"
                    "fmd_site_d=600,fmd_max_nl=480,tuab=1200,site_a=480")
    args = ap.parse_args()
    caps = dict(kv.split("=") for kv in args.caps.split(","))
    caps = {k: int(v) for k, v in caps.items()}

    scanners = {}
    for name, cfg in FMDATA_SCANNERS.items():
        if name in caps:
            scanners[name] = EDFFolderScanner(name=name, **cfg)
    if "tuab" in caps:
        scanners["tuab"] = TUABScanner(config.TUAB_ROOT)
    if "site_a" in caps:
        scanners["site_a"] = SiteAScanner(config.SiteA_ROOT)

    Xs, Ps, Ms, meta = [], [], [], []
    t0 = time.time()
    for name, sc in scanners.items():
        n_rec = 0
        for rec in sc.scan(limit=caps[name] * 3):           # over-scan; many recs are too short/bad
            if n_rec >= caps[name]:
                break
            r = rec.to_json()
            if r.get("fs", 0) <= 0 or r.get("n_eeg", 0) < 19 or r.get("duration_s", 0) < 140:
                continue
            ts = spread(r, args.wpr)
            if not ts:
                continue
            got = 0
            for w in load_windows_for_record(r, ts, window_sec=10.0, target_fs=config.TARGET_FS):
                if w["x"].shape[0] < 19:
                    continue
                x, p, m = pad19(w); Xs.append(x); Ps.append(p); Ms.append(m)
                meta.append({"subject_id": r["subject_id"], "dataset": name, "rec_id": r["rec_id"]})
                got += 1
            if got:
                n_rec += 1
        print(f"  [{name}] {n_rec} recs, {len(meta)} windows total ({time.time()-t0:.0f}s)")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.stack(Xs)); np.save(out / "POS.npy", np.stack(Ps))
    np.save(out / "MASK.npy", np.stack(Ms))
    # all referential -> mark split train (pretraining pool); subject column for dedup if needed
    (out / "meta.jsonl").write_text("\n".join(json.dumps({**m, "split": "train"}) for m in meta))
    from collections import Counter
    print(f"wrote {len(meta)} windows -> {out}  ({time.time()-t0:.0f}s)")
    print("  by dataset:", dict(Counter(m["dataset"] for m in meta)),
          "| subjects:", len({m["subject_id"] for m in meta}))


if __name__ == "__main__":
    main()
