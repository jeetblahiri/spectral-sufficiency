"""Probe-task assembly: turn the manifest into (window, label, group, domain) items.

Three tasks are runnable today (we have the labels):
  * ``sleep``    — 5-class AASM stage from Sleep-EDF hypnograms (the vigilance/state probe)
  * ``abnormal`` — TUAB normal/abnormal (clinical capstone; recording-level metric)
  * ``age``      — developmental band (classification) + years (regression), TUH & SiteA

Each :class:`ProbeItem` references a window by (rec, t_start); features are extracted
lazily and per-recording in :mod:`eegfm.eval.run` so each EDF opens once. Caps are
explicit and logged — no silent truncation (axis 06 §"no silent caps").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from . import labels as L


@dataclass
class ProbeItem:
    rec: dict[str, Any]
    t_start: float
    y: Any                 # label (class str/int or float)
    group: str             # recording id (for recording-level aggregation)
    domain: str            # site (for cross-site transfer)
    split: str             # train/val/test (subject-disjoint, from manifest)


@dataclass
class ProbeTask:
    name: str
    kind: str              # "classification" | "regression"
    classes: Optional[list]
    items: list[ProbeItem]
    window_sec: float
    target_fs: float
    record_level: bool = False   # True only when the label is per-recording (e.g. abnormal).
                                 # Epoch-level tasks (sleep) span all classes per recording,
                                 # so record-level aggregation is meaningless.

    def by_split(self, split: str) -> list[ProbeItem]:
        return [it for it in self.items if it.split == split]


def _cap_by_split(recs, max_recs):
    """Cap the number of recordings while preserving train/val/test representation, so
    a capped task never collapses to a single split (which yields empty test/train)."""
    if not max_recs or len(recs) <= max_recs:
        return recs
    from collections import defaultdict
    by = defaultdict(list)
    for r in recs:
        by[r.get("split", "train")].append(r)
    total = len(recs)
    out = []
    for sp, rs in by.items():
        k = max(1, round(max_recs * len(rs) / total))
        out += rs[:k]
    return out


def _windows_spanning(rec, n: int, window_sec: float, margin: float = 30.0):
    """n evenly spaced window starts, skipping the first/last ``margin`` s (setup/teardown)."""
    dur = rec.get("duration_s", 0.0)
    lo, hi = margin, dur - margin - window_sec
    if hi <= lo:
        return []
    if n == 1:
        return [(lo + hi) / 2]
    return [lo + i * (hi - lo) / (n - 1) for i in range(n)]


def build_sleep_task(recs, window_sec=30.0, target_fs=200.0, max_recs=None,
                     max_windows_per_rec=180, epoch_stride=2) -> ProbeTask:
    """Sleep staging. Sleep-EDF epochs are 30 s; we sample one window per (strided) epoch."""
    sleep = [r for r in recs if r.get("dataset") == "sleep_edf" and r.get("label")]
    sleep = sorted(sleep, key=lambda r: r["rec_id"])
    sleep = _cap_by_split(sleep, max_recs)
    items = []
    for r in sleep:
        hp = (r.get("label") or {}).get("hypnogram_path")
        if not hp:
            continue
        try:
            epochs = L.load_hypnogram(hp)
        except Exception:
            continue
        epochs = epochs[::epoch_stride][:max_windows_per_rec]
        for onset, dur, stage in epochs:
            if onset + window_sec <= r.get("duration_s", 0):
                items.append(ProbeItem(r, onset, stage, r["rec_id"], r["site"], r.get("split", "train")))
    return ProbeTask("sleep", "classification", L.SLEEP_CLASSES, items, window_sec, target_fs)


def build_abnormal_task(recs, window_sec=10.0, target_fs=200.0, max_recs=400,
                        windows_per_rec=12) -> ProbeTask:
    tuab = [r for r in recs if r.get("dataset") == "tuab" and L.abnormal_label(r) is not None]
    tuab = sorted(tuab, key=lambda r: r["rec_id"])
    if max_recs:
        # balance normal/abnormal in the cap
        norm = [r for r in tuab if L.abnormal_label(r) == 0][: max_recs // 2]
        abn = [r for r in tuab if L.abnormal_label(r) == 1][: max_recs // 2]
        tuab = norm + abn
    items = []
    for r in tuab:
        y = L.abnormal_label(r)
        for t in _windows_spanning(r, windows_per_rec, window_sec, margin=60.0):
            items.append(ProbeItem(r, t, y, r["rec_id"], r["site"], r.get("split", "train")))
    return ProbeTask("abnormal", "classification", [0, 1], items, window_sec, target_fs,
                     record_level=True)


def build_age_task(recs, window_sec=10.0, target_fs=200.0, max_recs_per_site=300,
                   windows_per_rec=8, kind="regression") -> ProbeTask:
    have = [r for r in recs if L.age_years(r) is not None and r.get("dataset") in ("tuab", "site_a")]
    by_site: dict[str, list] = {}
    for r in sorted(have, key=lambda r: r["rec_id"]):
        by_site.setdefault(r["site"], []).append(r)
    items = []
    for site, rs in by_site.items():
        for r in rs[:max_recs_per_site]:
            y = L.age_years(r) if kind == "regression" else L.age_band(r)
            if y is None:
                continue
            for t in _windows_spanning(r, windows_per_rec, window_sec, margin=60.0):
                items.append(ProbeItem(r, t, y, r["rec_id"], site, r.get("split", "train")))
    classes = None if kind == "regression" else sorted({it.y for it in items})
    return ProbeTask("age", kind, classes, items, window_sec, target_fs)


BUILDERS = {"sleep": build_sleep_task, "abnormal": build_abnormal_task, "age": build_age_task}
