"""B1 — run the frozen-probe suite with the band-power baseline (the floor).

Produces the falsifiable numbers the EEG-FM must beat: sleep-staging kappa, abnormal
recording-AUROC, age MAE (+ cross-site), few-shot curves, and the invariance/identity
diagnostics. Runs end-to-end on gpu1x against the B0 manifest.

  PYTHONPATH=. /data/venv/bin/python scripts/eval_b1.py \
      --manifest artifacts/manifest_split.jsonl [--full] [--extractor bandpower|randomconv]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eegfm import config, manifest
from eegfm.eval import probes, protocol
from eegfm.eval.baselines import BandPowerExtractor, RandomConvExtractor
from eegfm.eval.run import run_suite
from eegfm.windows import load_window

PRESETS = {
    "fast": dict(sleep=dict(max_recs=20, max_windows_per_rec=80, epoch_stride=3),
                 abnormal=dict(max_recs=120, windows_per_rec=8),
                 age=dict(max_recs_per_site=80, windows_per_rec=6)),
    "full": dict(sleep=dict(max_recs=None, max_windows_per_rec=200, epoch_stride=1),
                 abnormal=dict(max_recs=600, windows_per_rec=16),
                 age=dict(max_recs_per_site=400, windows_per_rec=10)),
}


def build_tasks(recs, preset):
    fs = config.TARGET_FS
    return [
        probes.build_sleep_task(recs, window_sec=30.0, target_fs=fs, **preset["sleep"]),
        probes.build_abnormal_task(recs, window_sec=10.0, target_fs=fs, **preset["abnormal"]),
        probes.build_age_task(recs, window_sec=10.0, target_fs=fs, kind="regression", **preset["age"]),
    ]


def diag_windows(recs, n_recs=20, per_rec=8):
    """Referential windows for the invariance/identity diagnostics: several windows per
    recording so each subject has enough windows for the subject-id probe."""
    from eegfm.windows import load_windows_for_record
    out = []
    picked = 0
    for r in recs:
        if r.get("dataset") not in ("tuab", "site_a") or r.get("fs", 0) <= 0 or r["duration_s"] < 200:
            continue
        ts = [60.0 + i * 12.0 for i in range(per_rec)]
        try:
            out.extend(load_windows_for_record(r, ts, window_sec=10.0))
        except Exception:
            continue
        picked += 1
        if picked >= n_recs:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--preset", choices=list(PRESETS), default="fast")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--extractor", choices=["bandpower", "randomconv"], default="bandpower")
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "b1_report"))
    args = ap.parse_args()

    preset = PRESETS["full" if args.full else args.preset]
    recs = manifest.read_jsonl(args.manifest)
    print(f"loaded {len(recs)} records; preset={'full' if args.full else args.preset}")

    extractor = BandPowerExtractor(fs=config.TARGET_FS) if args.extractor == "bandpower" \
        else RandomConvExtractor()
    tasks = build_tasks(recs, preset)
    for t in tasks:
        print(f"  task {t.name}: {len(t.items)} windows, classes={t.classes}")

    t0 = time.time()
    dw = diag_windows(recs)
    print(f"  diagnostics on {len(dw)} referential windows")
    result = run_suite(tasks, extractor, diag_windows=dw)
    for task, r in result["tasks"].items():
        r["bar"] = r.get("bar")  # keep
    print(f"\n{protocol.format_report(result)}")
    print(f"\n[elapsed {time.time()-t0:.0f}s]")

    out = Path(args.out).with_suffix(f".{extractor.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
