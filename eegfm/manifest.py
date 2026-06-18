"""The recording-level manifest — the cross-axis data contract (axis 05 §4).

One :class:`Recording` per EDF. Rich metadata (montage, reference, subject, site,
health, paradigm, fs, channel inventory) is the whole point: the impoverished prior
manifest (``dataset/record/segment_index/preproc_local``) is what makes state-aware,
montage-invariant modeling impossible downstream.

Hard rules (enforced here + by the loaders):
  * ``label`` is EVAL-ONLY. Pretraining loaders must never read it.
  * splits are by subject+site, never by window (see :mod:`eegfm.splits`).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pyedflib

from . import montage as M


@dataclass
class Recording:
    rec_id: str                      # globally unique, stable id
    dataset: str                     # "tuab" | "sleep_edf" | "site_a"
    site: str                        # "TUH" | "SleepEDF" | "SiteA"
    subject_id: str                  # split key (subject+site disjoint)
    path: str                        # absolute EDF path
    fs: float                        # native EEG sample rate (Hz)
    duration_s: float
    n_times: int
    n_channels_total: int            # all signals in the EDF
    eeg_channels: list[str]          # canonical EEG channels present (referential or bipolar)
    n_eeg: int
    montage_id: str                  # "tcp_ar" | "common_ref_1020" | "sleep_edf_bipolar"
    ref: str                         # "common_ref" | "bipolar"
    has_positions: bool              # every eeg channel has a 3D coordinate
    line_freq: Optional[float] = None
    session: Optional[str] = None
    paradigm: str = "unknown"        # "clinical_routine" | "sleep" | "resting" | ...
    health: str = "unknown"          # "normal" | "abnormal" | "unknown_clinical"
    age_years: Optional[float] = None
    age_band: Optional[str] = None   # "infant"|"child"|"adolescent"|"adult"|"elderly"
    sex: Optional[str] = None
    label: Optional[dict[str, Any]] = None    # EVAL-ONLY
    quality_flags: list[str] = field(default_factory=list)
    license: str = "unknown"
    consent_scope: str = "unknown"

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


AGE_BANDS = [(0, 3, "infant"), (3, 12, "child"), (12, 18, "adolescent"),
             (18, 65, "adult"), (65, 200, "elderly")]


def _sane_age(a: Optional[float]) -> Optional[float]:
    """Reject implausible ages (EDF sentinels like 999, malformed birthdates giving
    >120 yr, or near-zero). Returns a valid age in years or None."""
    try:
        a = float(a)
    except (TypeError, ValueError):
        return None
    return a if 0.25 <= a <= 120.0 else None


def age_to_band(age: Optional[float]) -> Optional[str]:
    age = _sane_age(age)
    if age is None:
        return None
    for lo, hi, name in AGE_BANDS:
        if lo <= age < hi:
            return name
    return None


# --- EDF header reading (fast, no signal load) ---------------------------------
@dataclass
class EdfHeader:
    labels: list[str]
    eeg_fs: float
    n_channels: int
    duration_s: float
    n_times: int
    sex: Optional[str]
    age_years: Optional[float]
    eeg_ref: list[str]               # canonical referential channels present
    eeg_bipolar: list[str]           # original labels of bipolar EEG derivations


def _classify_eeg(labels: list[str], sfreqs: list[float]):
    eeg_ref, eeg_bip, eeg_fs_vals = [], [], []
    for lab, sf in zip(labels, sfreqs):
        kind, payload = M.classify_channel(lab)
        if kind == "eeg_ref":
            eeg_ref.append(payload)
            eeg_fs_vals.append(float(sf))
        elif kind == "eeg_bipolar":
            eeg_bip.append(lab)
            eeg_fs_vals.append(float(sf))
    return eeg_ref, eeg_bip, eeg_fs_vals


def read_edf_header(path: str) -> EdfHeader:
    """Read EDF header only (channel labels, fs, duration, demographics).

    Fast path: pyEDFlib (parses header without loading samples). Some EDF+ files are
    mildly non-compliant and pyEDFlib rejects them with OSError though they are valid
    enough for mne — so we fall back to a lenient mne header read rather than drop them.
    """
    try:
        return _read_header_pyedflib(path)
    except Exception:
        return _read_header_mne(path)


def _read_header_pyedflib(path: str) -> EdfHeader:
    f = pyedflib.EdfReader(path)
    try:
        labels = list(f.getSignalLabels())
        sfreqs = list(f.getSampleFrequencies())
        nsamps = list(f.getNSamples())
        duration = float(f.file_duration)
        try:
            sex = f.getSex() or None
        except Exception:
            sex = None
        age = _extract_age(f)

        eeg_ref, eeg_bip, eeg_fs_vals = _classify_eeg(labels, sfreqs)
        eeg_fs = _mode(eeg_fs_vals) if eeg_fs_vals else (float(sfreqs[0]) if sfreqs else 0.0)
        n_times = int(round(duration * eeg_fs)) if eeg_fs else (max(nsamps) if nsamps else 0)
        return EdfHeader(labels, eeg_fs, len(labels), duration, n_times, sex, age, eeg_ref, eeg_bip)
    finally:
        f.close()


def _read_header_mne(path: str) -> EdfHeader:
    """Lenient fallback header read via mne (no sample data loaded)."""
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    labels = list(raw.ch_names)
    fs = float(raw.info["sfreq"])
    n_times = int(raw.n_times)
    duration = float(n_times / fs) if fs else 0.0
    eeg_ref, eeg_bip, eeg_fs_vals = _classify_eeg(labels, [fs] * len(labels))
    eeg_fs = _mode(eeg_fs_vals) if eeg_fs_vals else fs
    sex, age = None, None
    info = raw.info.get("subject_info") or {}
    sx = info.get("sex")
    if sx in (1, 2):
        sex = "M" if sx == 1 else "F"
    try:
        bday, meas = info.get("birthday"), raw.info.get("meas_date")
        if bday and meas is not None:
            import datetime as _dt
            b = _dt.date(*bday) if isinstance(bday, (tuple, list)) else bday
            age = float(round((meas.date() - b).days / 365.25, 1))
    except Exception:
        pass
    return EdfHeader(labels, float(eeg_fs), len(labels), duration, n_times, sex, age, eeg_ref, eeg_bip)


def _mode(vals: list[float]) -> float:
    from collections import Counter
    return Counter(vals).most_common(1)[0][0]


def _extract_age(f: "pyedflib.EdfReader") -> Optional[float]:
    """Best-effort age. TUH sometimes encodes 'Age:NN' in patient fields; otherwise
    derive from birthdate/startdate. Returns None when unavailable (do not fabricate)."""
    import re

    blob = " ".join(str(x) for x in [
        getattr(f, "patient", ""), _safe(f, "getPatientCode"),
        _safe(f, "getPatientAdditional"), _safe(f, "getPatientName"),
    ])
    m = re.search(r"[Aa]ge[:\s]+(\d{1,3})", blob)
    if m:
        return float(m.group(1))
    try:
        bd, sd = f.getBirthdate(), f.getStartdatetime()
        if bd and sd is not None:
            from datetime import datetime
            for fmt in ("%d %b %Y", "%d-%b-%Y", "%Y-%m-%d"):
                try:
                    b = datetime.strptime(bd, fmt)
                    return round((sd - b).days / 365.25, 1)
                except Exception:
                    continue
    except Exception:
        pass
    return None


def _safe(f, attr):
    try:
        return getattr(f, attr)()
    except Exception:
        return ""


# --- manifest IO ----------------------------------------------------------------
def write_jsonl(records: Iterable[Recording], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as fh:
        for r in records:
            fh.write(json.dumps(r.to_json()) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_parquet(records: Iterable[Recording], path: str | Path) -> int:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_json() for r in records]
    df = pd.DataFrame(rows)
    # parquet dislikes python dict/list columns of mixed type -> JSON-encode them.
    for col in ("eeg_channels", "quality_flags", "label"):
        if col in df.columns:
            df[col] = df[col].apply(lambda v: json.dumps(v) if v is not None else None)
    df.to_parquet(path, index=False)
    return len(df)
