"""EEG-FM B0 command line.

  python -m eegfm.cli build-manifest --out artifacts/manifest [--limit N] [--datasets tuab,site_a]
  python -m eegfm.cli coverage       --manifest artifacts/manifest.jsonl
  python -m eegfm.cli split          --manifest artifacts/manifest.jsonl --out artifacts/manifest_split.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config, coverage, manifest, splits
from .scan import scan_all


def _cmd_build(args):
    datasets = args.datasets.split(",") if args.datasets else None
    t0 = time.time()
    recs = list(scan_all(datasets=datasets, limit_per_dataset=args.limit))
    out = Path(args.out)
    n = manifest.write_jsonl(recs, out.with_suffix(".jsonl"))
    try:
        manifest.write_parquet(recs, out.with_suffix(".parquet"))
    except Exception as e:
        print(f"[warn] parquet write skipped: {e}")
    print(f"wrote {n} records -> {out.with_suffix('.jsonl')}  ({time.time()-t0:.1f}s)")
    print(coverage.format_report(coverage.summarize([r.to_json() for r in recs])))


def _cmd_coverage(args):
    recs = manifest.read_jsonl(args.manifest)
    print(coverage.format_report(coverage.summarize(recs)))


def _cmd_split(args):
    recs = manifest.read_jsonl(args.manifest)
    splits.assign_splits(recs, ratios=tuple(args.ratios), seed=args.seed)
    report = splits.check_leakage(recs)
    out = Path(args.out)
    with open(out, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(recs)} -> {out}")
    print("leakage ok:", report["ok"], "| split counts:", report["split_counts"],
          "| leaked:", len(report["leaked_subjects"]))


def main(argv=None):
    p = argparse.ArgumentParser("eegfm")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-manifest")
    b.add_argument("--out", default=str(config.ARTIFACT_ROOT / "manifest"))
    b.add_argument("--datasets", default=None, help="comma list; default all")
    b.add_argument("--limit", type=int, default=None, help="per-dataset cap (smoke)")
    b.set_defaults(fn=_cmd_build)

    c = sub.add_parser("coverage")
    c.add_argument("--manifest", required=True)
    c.set_defaults(fn=_cmd_coverage)

    s = sub.add_parser("split")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--ratios", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_split)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
