"""Build a cache of consecutive-epoch embedding SEQUENCES for temporal modeling.

For each Sleep-EDF recording we walk consecutive 30 s epochs across the scored sleep span
and store, per epoch: the frozen run5 embedding (z_content‖z_state) AND the band-power
baseline features AND the hypnogram stage. This lets us compare, on identical epochs:
per-window run5 vs band-power vs a temporal model that sees context.

  PYTHONPATH=. python -u scripts/build_seq_cache.py --manifest artifacts/manifest_split.jsonl \
      --ckpt artifacts/b3/run5/model.pt --out artifacts/seq/sleep --max_recs 100 --max_epochs 220
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.fm_extractor import FMExtractor
from eegfm.eval.labels import SLEEP_CLASSES, hypnogram_stage_at, load_hypnogram
from eegfm.eval.probes import _cap_by_split
from eegfm.windows import load_windows_for_record

STAGE2I = {s: i for i, s in enumerate(SLEEP_CLASSES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "seq" / "sleep"))
    ap.add_argument("--max_recs", type=int, default=100)
    ap.add_argument("--max_epochs", type=int, default=220)
    ap.add_argument("--epoch_sec", type=float, default=30.0)
    args = ap.parse_args()

    recs = [r for r in manifest.read_jsonl(args.manifest)
            if r.get("dataset") == "sleep_edf" and (r.get("label") or {}).get("hypnogram_path")]
    recs = _cap_by_split(sorted(recs, key=lambda r: r["rec_id"]), args.max_recs)

    fm = FMExtractor(args.ckpt, repr_mode="content_state")
    bp = BandPowerExtractor(fs=config.TARGET_FS)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    meta = []
    for i, r in enumerate(recs):
        epochs = load_hypnogram((r["label"] or {})["hypnogram_path"])
        if not epochs:
            continue
        # Sleep-EDF cassette starts with a long pre-sleep WAKE period; anchor the
        # consecutive-epoch sequence ~10 min before sleep onset so it captures the actual
        # sleep architecture (N1/N2/N3/REM), not a wake-only run.
        t0 = min(e[0] for e in epochs)
        t_last = max(e[0] + e[1] for e in epochs)
        sleep_onsets = [o for (o, d, s) in epochs if s != "W"]
        start = max(t0, min(sleep_onsets) - 20 * args.epoch_sec) if sleep_onsets else t0
        ts = [start + k * args.epoch_sec for k in range(args.max_epochs)
              if start + k * args.epoch_sec + args.epoch_sec <= min(t_last, r["duration_s"])]
        wins = list(load_windows_for_record(r, ts, window_sec=args.epoch_sec, target_fs=config.TARGET_FS))
        if len(wins) < 20:
            continue
        emb_fm = fm.extract_batch(wins)
        emb_bp = bp.extract_batch(wins)
        labels = np.array([STAGE2I.get(hypnogram_stage_at(epochs, w["t_start"] + args.epoch_sec / 2), -1)
                           for w in wins], dtype=np.int64)
        np.savez(out / f"{i:04d}.npz", emb_fm=emb_fm.astype(np.float32),
                 emb_bp=emb_bp.astype(np.float32), labels=labels)
        meta.append({"idx": i, "rec_id": r["rec_id"], "subject_id": r["subject_id"],
                     "split": r.get("split", "train"), "n": int(len(wins))})
        if (len(meta)) % 20 == 0:
            print(f"  {len(meta)}/{len(recs)} recs, last n={len(wins)}")
    (out / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta))
    n_tr = sum(m["split"] == "train" for m in meta)
    print(f"wrote {len(meta)} sequences -> {out}  (train={n_tr}, test={sum(m['split']=='test' for m in meta)})")
    print(f"  emb_fm dim={emb_fm.shape[1]}, emb_bp dim={emb_bp.shape[1]}")


if __name__ == "__main__":
    main()
