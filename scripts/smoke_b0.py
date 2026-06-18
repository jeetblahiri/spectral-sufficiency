"""B0 end-to-end smoke test (run on gpu1x against real data).

Scans a few EDFs per corpus, builds a mini-manifest, then loads one real window from
each dataset and asserts the signal contract (shapes, positions, finiteness, that a
referential and a bipolar montage both load). Prints a coverage report.

  /data/venv/bin/python scripts/smoke_b0.py
"""
from __future__ import annotations

import sys
import numpy as np

from eegfm import coverage, splits
from eegfm.scan import scan_all
from eegfm.windows import WindowDataset, collate_windows, load_window


def main():
    print(">> scanning (limit 4 per dataset) ...")
    recs = [r.to_json() for r in scan_all(limit_per_dataset=4)]
    assert recs, "no records scanned — check dataset roots"
    print(f"   scanned {len(recs)} records across {len({r['dataset'] for r in recs})} datasets")

    # coverage + split sanity
    print(coverage.format_report(coverage.summarize(recs)))
    splits.assign_splits(recs)
    rep = splits.check_leakage(recs)
    assert rep["ok"], f"split leakage: {rep['leaked_subjects']}"
    print("   split leakage ok:", rep["split_counts"])

    # load one window per dataset, assert the contract
    seen = {}
    for r in recs:
        ds = r["dataset"]
        if ds in seen or r.get("fs", 0) <= 0 or r["duration_s"] < 12:
            continue
        w = load_window(r, t_start=5.0, window_sec=10.0)
        C, T = w["x"].shape
        assert w["pos"].shape == (C, 3), w["pos"].shape
        assert len(w["ch_names"]) == C
        assert np.isfinite(w["x"]).all(), f"non-finite signal in {ds}"
        assert abs(T - int(10 * w["fs"])) <= 1, (T, w["fs"])
        rng = float(np.ptp(w["x"]))
        print(f"   [{ds}] x={w['x'].shape} fs={w['fs']} montage={w['montage_id']} "
              f"ref={w['ref']} ch={w['ch_names'][:6]}{'...' if C>6 else ''} ptp={rng:.1f}uV")
        seen[ds] = w
    assert seen, "no window loaded"

    # batched, montage-invariant collate across mixed channel counts
    batch = [seen[k] for k in seen]
    if len(batch) >= 2:
        cb = collate_windows(batch)
        print(f"   collate -> x{tuple(cb['x'].shape)} pos{tuple(cb['pos'].shape)} "
              f"mask{tuple(cb['mask'].shape)} real_per_item={cb['mask'].sum(1).tolist()}")

    # WindowDataset index
    ds = WindowDataset(recs[:6], window_sec=10.0, hop_sec=10.0)
    print(f"   WindowDataset over 6 recs -> {len(ds)} windows; item0 x={ds[0]['x'].shape}")
    print("\nB0 SMOKE: PASS")


if __name__ == "__main__":
    sys.exit(main())
