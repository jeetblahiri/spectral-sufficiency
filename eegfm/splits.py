"""Subject- and site-disjoint splits (axis 05 §4, axis 06 §4).

Splitting by window leaks subject identity across train/test and silently inflates
cross-subject metrics — *the* EEG evaluation trap. We split by ``subject_id`` (which is
already site-namespaced, e.g. ``TUH:aaaaaaav``) using a deterministic hash so the same
subject always lands in the same fold regardless of dataset growth.
"""
from __future__ import annotations

import hashlib
from typing import Any


def _bucket(subject_id: str, seed: int) -> float:
    h = hashlib.sha1(f"{seed}:{subject_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assign_splits(records: list[dict[str, Any]], ratios=(0.8, 0.1, 0.1),
                  seed: int = 0) -> list[dict[str, Any]]:
    """Add a ``split`` field (train/val/test) to each record, subject-disjoint."""
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"
    tr, va = ratios[0], ratios[0] + ratios[1]
    for r in records:
        u = _bucket(r["subject_id"], seed)
        r["split"] = "train" if u < tr else ("val" if u < va else "test")
    return records


def check_leakage(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Assert no subject spans multiple splits. Returns a report."""
    by_subj: dict[str, set[str]] = {}
    for r in records:
        by_subj.setdefault(r["subject_id"], set()).add(r.get("split", "?"))
    leaked = {s: sorted(v) for s, v in by_subj.items() if len(v) > 1}
    counts: dict[str, int] = {}
    for r in records:
        counts[r.get("split", "?")] = counts.get(r.get("split", "?"), 0) + 1
    return {"n_subjects": len(by_subj), "leaked_subjects": leaked,
            "ok": len(leaked) == 0, "split_counts": counts}
