"""Axis-01 M1 validation: does unsupervised slow-feature segmentation recover sleep
structure? Run on several Sleep-EDF recordings; report ARI vs hypnogram + boundary F1.

  PYTHONPATH=. python -u scripts/validate_segmentation.py --manifest artifacts/manifest_split.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eegfm import config, manifest
from eegfm.state.segment import segment, slow_feature_stream, validate_against_hypnogram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n_recs", type=int, default=10)
    ap.add_argument("--n_states", type=int, default=5)
    ap.add_argument("--out", default=str(config.ARTIFACT_ROOT / "b3" / "segment_eval.json"))
    args = ap.parse_args()

    recs = [r for r in manifest.read_jsonl(args.manifest)
            if r.get("dataset") == "sleep_edf" and (r.get("label") or {}).get("hypnogram_path")]
    recs = sorted(recs, key=lambda r: r["rec_id"])[:args.n_recs]
    results = []
    for r in recs:
        ts, feats = slow_feature_stream(r)
        labels, _ = segment(feats, n_states=args.n_states)
        v = validate_against_hypnogram(r, ts, labels)
        v["rec_id"] = r["rec_id"]
        results.append(v)
        print(f"  {r['rec_id']}: ARI={v.get('ari_vs_hypnogram')} F1={v.get('boundary_f1')} "
              f"(epochs={v.get('n_epochs')})")

    ok = [v for v in results if "ari_vs_hypnogram" in v]
    summary = {"n_recs": len(ok),
               "mean_ari": round(float(np.mean([v["ari_vs_hypnogram"] for v in ok])), 3),
               "mean_boundary_f1": round(float(np.mean([v["boundary_f1"] for v in ok])), 3),
               "per_rec": results}
    print(f"\nSEGMENTATION vs hypnogram: mean ARI={summary['mean_ari']}  "
          f"mean boundary-F1={summary['mean_boundary_f1']}  (n={summary['n_recs']})")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
