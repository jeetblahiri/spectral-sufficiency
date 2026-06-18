"""Label loaders for the probe tasks (EVAL-ONLY; never seen by pretraining).

* sleep: parse a Sleep-EDF Hypnogram annotation file -> (onset, stage) epochs, AASM-merged
  (stages 3+4 -> N3), dropping Movement/unscored.
* abnormal: TUAB normal/abnormal from the manifest label.
* age: developmental band / age-in-years from the manifest.
"""
from __future__ import annotations

from typing import Any, Optional

# Sleep-EDF annotation descriptions -> 5-class AASM labels.
_SLEEP_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3", "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}
SLEEP_CLASSES = ["W", "N1", "N2", "N3", "REM"]


def load_hypnogram(path: str) -> list[tuple[float, float, str]]:
    """Return [(onset_s, duration_s, stage)] for scored epochs only."""
    import mne

    ann = mne.read_annotations(path)
    out = []
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        stage = _SLEEP_MAP.get(str(desc).strip())
        if stage is not None:
            out.append((float(onset), float(dur), stage))
    return out


def hypnogram_stage_at(epochs: list[tuple[float, float, str]], t: float) -> Optional[str]:
    """Stage covering time ``t`` (seconds), or None."""
    for onset, dur, stage in epochs:
        if onset <= t < onset + dur:
            return stage
    return None


def abnormal_label(rec: dict[str, Any]) -> Optional[int]:
    lab = rec.get("label") or {}
    return lab.get("tuab_abnormal")


def age_years(rec: dict[str, Any]) -> Optional[float]:
    return rec.get("age_years")


def age_band(rec: dict[str, Any]) -> Optional[str]:
    return rec.get("age_band")
