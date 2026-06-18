"""Evaluate the frozen B2 model against the B1 floors + diagnostics, head-to-head with
the band-power baseline on the SAME windows. The headline B2 test is whether z_content
beats the band-power re-reference drift (0.146) and subject-id leakage (14.5x).

  PYTHONPATH=. python -u scripts/eval_b2.py --manifest artifacts/manifest_split.jsonl \
      --ckpt artifacts/b2/run1/model.pt --out artifacts/b2/run1/eval_report.json [--full]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from eegfm import config, manifest
from eegfm.eval import diagnostics, probes, protocol
from eegfm.eval.baselines import BandPowerExtractor
from eegfm.eval.fm_extractor import FMExtractor
from eegfm.eval.run import run_suite
from scripts.eval_b1 import PRESETS, build_tasks, diag_windows


def diag_compare(extractors, dw):
    """re-ref drift + subject-id decodability for each extractor on identical windows."""
    subs = [w["subject_id"] for w in dw]
    res = {}
    for ex in extractors:
        res[ex.name] = {
            "rereference_drift": diagnostics.rereference_drift(ex, dw),
            "subject_id_decodability": diagnostics.subject_id_decodability(ex.extract_batch(dw), subs),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "b2" / "eval_report.json"))
    ap.add_argument("--preset", choices=list(PRESETS), default="fast")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()

    recs = manifest.read_jsonl(args.manifest)
    preset = PRESETS["full" if args.full else args.preset]
    fm = FMExtractor(args.ckpt)
    bp = BandPowerExtractor(fs=config.TARGET_FS)
    print(f"loaded {len(recs)} records; FM={fm.name} dim probe...")

    t0 = time.time()
    dw = diag_windows(recs, n_recs=20, per_rec=8)
    diags = diag_compare([fm, bp], dw)
    print("=== DIAGNOSTICS (FM vs band-power, identical windows) ===")
    print(json.dumps(diags, indent=2))

    tasks = build_tasks(recs, preset)
    result = run_suite(tasks, fm)   # diagnostics computed separately above
    result["diagnostics_compare"] = diags
    print(f"\n{protocol.format_report(result)}")
    print(f"[elapsed {time.time()-t0:.0f}s]")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
