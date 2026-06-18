"""Decode a fixed pool of TRAIN-split windows once -> cached arrays for fast B2 training.

Padded to 19 channels + mask so variable montages (19-ch referential, 2-ch bipolar) share
one tensor. Train split only — test EEG stays unseen by the FM.

  PYTHONPATH=. python scripts/build_window_cache.py --manifest artifacts/manifest_split.jsonl \
      --out artifacts/cache/b2_pool [--tuab 500 --site_a 300 --sleep 60 ...]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.windows import load_windows_for_record

T = int(round(10.0 * config.TARGET_FS))  # 2000


def spread(rec, n, margin=60.0, window_sec=10.0):
    dur = rec.get("duration_s", 0.0)
    lo, hi = margin, dur - margin - window_sec
    if hi <= lo:
        return []
    return [lo + i * (hi - lo) / max(1, n - 1) for i in range(n)] if n > 1 else [(lo + hi) / 2]


def pad19(w):
    C = w["x"].shape[0]
    x = np.zeros((19, T), np.float16); p = np.zeros((19, 3), np.float32); m = np.zeros(19, bool)
    c = min(C, 19)
    x[:c] = w["x"][:c, :T].astype(np.float16)
    p[:c] = w["pos"][:c]
    m[:c] = True
    return x, p, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "cache" / "b2_pool"))
    ap.add_argument("--tuab", type=int, default=500)
    ap.add_argument("--site_a", type=int, default=300)
    ap.add_argument("--sleep", type=int, default=60)
    ap.add_argument("--wpr", type=int, default=10, help="windows per recording")
    ap.add_argument("--wpr_sleep", type=int, default=16)
    args = ap.parse_args()

    recs = [r for r in manifest.read_jsonl(args.manifest) if r.get("split") == "train"
            and r.get("fs", 0) > 0 and r.get("n_eeg", 0) >= 1]
    caps = {"tuab": args.tuab, "site_a": args.site_a, "sleep_edf": args.sleep}
    by_ds = {ds: [r for r in recs if r["dataset"] == ds][:caps[ds]] for ds in caps}

    Xs, Ps, Ms, meta = [], [], [], []
    t0 = time.time()
    for ds, rs in by_ds.items():
        wpr = args.wpr_sleep if ds == "sleep_edf" else args.wpr
        for n, r in enumerate(rs):
            ts = spread(r, wpr)
            if not ts:
                continue
            for w in load_windows_for_record(r, ts, window_sec=10.0, target_fs=config.TARGET_FS):
                x, p, m = pad19(w)
                Xs.append(x); Ps.append(p); Ms.append(m)
                meta.append({"subject_id": r["subject_id"], "dataset": ds,
                             "montage_id": r["montage_id"], "split": "train",
                             "rec_id": r["rec_id"], "t_start": w["t_start"]})
            if (n + 1) % 50 == 0:
                print(f"  [{ds}] {n+1}/{len(rs)} recs, {len(meta)} windows ({time.time()-t0:.0f}s)")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.stack(Xs))
    np.save(out / "POS.npy", np.stack(Ps))
    np.save(out / "MASK.npy", np.stack(Ms))
    with open(out / "meta.jsonl", "w") as fh:
        for m in meta:
            fh.write(json.dumps(m) + "\n")
    from collections import Counter
    print(f"wrote {len(meta)} windows -> {out}  ({time.time()-t0:.0f}s)")
    print("  by dataset:", dict(Counter(m["dataset"] for m in meta)),
          "| subjects:", len({m["subject_id"] for m in meta}),
          "| X:", np.stack(Xs).shape, np.stack(Xs).dtype)


if __name__ == "__main__":
    main()
