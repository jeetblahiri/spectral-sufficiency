"""Epilepsy vs Mimickers (PNES) downstream task — the clinical capstone.

Preprocessed 19x2000 segments (10 s @ 200 Hz, CANON19 order) under
finaldata/data_eeg_mim_prep_10s/data/data_{site_a,max,site_c}/{Train,Test}/{Epileptic,Mimickers}/<record>/seg_*.npy
Record-level classification (Epileptic=1, Mimickers=0): features are averaged over a
record's segments, then a linear probe is fit on Train records and evaluated on Test
records — per site and cross-site (the FM-transfer test).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import montage as M

SITES = {"site_a": "data_site_a", "max": "data_max", "site_c": "data_site_c"}
PREP_ROOT = "/data/finaldata/data_eeg_mim_prep_10s"
_POS = np.stack([M.get_position(c) for c in M.CANON19]).astype(np.float32)   # [19,3]


def list_records(site: str, split: str, prep_root: str = PREP_ROOT):
    """[(record_id, label, [seg_paths], site)] for a site/split."""
    base = Path(prep_root) / "data" / SITES[site] / split
    out = []
    for cls, label in (("Mimickers", 0), ("Epileptic", 1)):
        d = base / cls
        if not d.is_dir():
            continue
        for rec in sorted(d.iterdir()):
            segs = sorted(rec.glob("seg_*.npy"))
            if segs:
                out.append((f"{site}/{split}/{cls}/{rec.name}", label, segs, site))
    return out


def record_windows(seg_paths, max_segs: int = 20) -> list[dict[str, Any]]:
    """Load a record's segments as window-contract dicts (x[19,2000], pos, fs)."""
    if len(seg_paths) > max_segs:
        idx = np.linspace(0, len(seg_paths) - 1, max_segs).round().astype(int)
        seg_paths = [seg_paths[i] for i in idx]
    wins = []
    for p in seg_paths:
        try:
            x = np.load(p).astype(np.float32)
        except Exception:
            continue                                    # skip corrupt/empty segment files
        if x.ndim != 2 or x.shape[0] != 19 or not np.isfinite(x).all():
            continue
        wins.append({"x": x, "pos": _POS.copy(), "ch_names": list(M.CANON19), "fs": 200.0})
    return wins


def record_feature(extractor, seg_paths, max_segs=20, ref_kind=None):
    """Mean feature over a record's segments (record-level representation)."""
    wins = record_windows(seg_paths, max_segs)
    if not wins:
        return None
    feats = (extractor.extract_batch(wins, ref_kind=ref_kind) if ref_kind
             else extractor.extract_batch(wins))
    return feats.mean(0)
