"""Montage-invariant window loader — the cross-axis signal contract.

Emits, per window:
  x[C, T]   float32  microvolts, channel order = canonical (referential) then bipolar
  pos[C, 3] float32  standard_1020 coordinates (meters); bipolar -> electrode midpoint
  ch_names, fs, ref, montage_id, rec_id, subject_id, t_start

C varies across recordings (19 for TUAB/SiteA, 2 for Sleep-EDF). That is deliberate:
montage invariance (axis 02/04) requires the model to consume variable channel sets
keyed by geometry, not a fixed index grid. :func:`collate_windows` pads to the batch
max and returns a channel mask.

Minimal, reproducible preprocessing only (axis 05 §5): channel select -> slice ->
polyphase resample to TARGET_FS -> uV scaling. No ICA, no epoch rejection. The loader
reads only the requested sample range from disk (``preload=False`` + ``get_data`` slice),
so loading many windows from a multi-hour recording is cheap; :func:`load_windows_for_record`
opens the file once and reuses the channel plan.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterator, Optional

import numpy as np

from . import config
from . import montage as M

# old<->canonical for resolving labels against real EDF channel lists
_CANON2OLD = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


@dataclass
class WindowSpec:
    rec: dict[str, Any]
    t_start: float
    window_sec: float
    target_fs: float


# --- channel planning ----------------------------------------------------------
def _plan(rec: dict[str, Any], raw_ch_names: list[str], allow_bipolar: bool):
    """Return (orig_labels, names, positions) for a recording's EEG channels,
    referential channels first (canonical order), then bipolar derivations."""
    present = set(rec.get("eeg_channels", []))
    orig_labels, names, positions = [], [], []
    for canon in M.CANON19:
        if canon not in present:
            continue
        lab = _resolve_ref_label(canon, raw_ch_names)
        if lab is not None:
            orig_labels.append(lab)
            names.append(canon)
            positions.append(M.get_position(canon))
    if allow_bipolar:
        for entry in rec.get("eeg_channels", []):
            if entry in M.CANON19:
                continue
            bip = M.parse_bipolar(entry)
            if bip is None:
                continue
            lab = entry if entry in raw_ch_names else _fuzzy(entry, raw_ch_names)
            if lab is not None:
                orig_labels.append(lab)
                names.append(entry)
                positions.append(M.bipolar_position(*bip))
    return orig_labels, names, positions


def _resolve_ref_label(canon: str, ch_names: list[str]) -> Optional[str]:
    forms = {canon.upper(), _CANON2OLD.get(canon, canon).upper()}
    for ch in ch_names:
        s = ch.upper()
        if s.startswith("EEG "):
            s = s[4:]
        if s.split("-")[0].strip() in forms:
            return ch
    return None


def _fuzzy(entry: str, ch_names: list[str]) -> Optional[str]:
    key = entry.upper().replace("EEG ", "").strip()
    for ch in ch_names:
        if key in ch.upper():
            return ch
    return None


# --- signal extraction ---------------------------------------------------------
def _resample(data: np.ndarray, native_fs: float, target_fs: float) -> np.ndarray:
    if abs(native_fs - target_fs) < 1e-6:
        return data
    from scipy.signal import resample_poly

    frac = Fraction(int(round(target_fs)), int(round(native_fs))).limit_denominator(1000)
    return resample_poly(data, frac.numerator, frac.denominator, axis=1)


def _fit_length(data: np.ndarray, want: int) -> np.ndarray:
    t = data.shape[1]
    if t == want:
        return data
    if t > want:
        return data[:, :want]
    return np.concatenate([data, np.zeros((data.shape[0], want - t), data.dtype)], axis=1)


def _slice_window(raw, orig_labels, t_start, window_sec, native_fs, target_fs,
                  notch=False, line_freq=None, highpass=None) -> np.ndarray:
    start = int(round(t_start * native_fs))
    stop = min(int(round((t_start + window_sec) * native_fs)), raw.n_times)
    data = raw.get_data(picks=orig_labels, start=start, stop=stop) * 1e6  # V -> uV
    if notch and line_freq:
        from scipy.signal import iirnotch, filtfilt
        b, a = iirnotch(line_freq, Q=30, fs=native_fs)
        data = filtfilt(b, a, data, axis=1)
    if highpass:
        from scipy.signal import butter, filtfilt
        b, a = butter(4, highpass / (native_fs / 2), btype="high")
        data = filtfilt(b, a, data, axis=1)
    data = _resample(data, native_fs, target_fs)
    return _fit_length(data, int(round(window_sec * target_fs))).astype(np.float32)


def _contract(x, names, positions, rec, t_start, target_fs):
    return {
        "x": x, "pos": np.stack(positions).astype(np.float32), "ch_names": names,
        "fs": float(target_fs), "ref": rec.get("ref", "unknown"),
        "montage_id": rec.get("montage_id", "unknown"), "rec_id": rec.get("rec_id"),
        "subject_id": rec.get("subject_id"), "t_start": float(t_start), "units": "uV",
    }


def load_window(rec: dict[str, Any], t_start: float,
                window_sec: float = config.DEFAULT_WINDOW_SEC,
                target_fs: float = config.TARGET_FS, allow_bipolar: bool = True,
                notch: bool = False, highpass: Optional[float] = None) -> dict[str, Any]:
    """Load a single window from an EDF and return the signal-contract dict."""
    import mne

    raw = mne.io.read_raw_edf(rec["path"], preload=False, verbose="ERROR")
    orig, names, pos = _plan(rec, raw.ch_names, allow_bipolar)
    if not orig:
        raise ValueError(f"no loadable EEG channels for {rec['rec_id']}")
    native = float(raw.info["sfreq"])
    x = _slice_window(raw, orig, t_start, window_sec, native, target_fs,
                      notch, rec.get("line_freq"), highpass)
    return _contract(x, names, pos, rec, t_start, target_fs)


def load_windows_for_record(rec: dict[str, Any], t_starts: list[float],
                            window_sec: float = config.DEFAULT_WINDOW_SEC,
                            target_fs: float = config.TARGET_FS, allow_bipolar: bool = True,
                            notch: bool = False, highpass: Optional[float] = None
                            ) -> Iterator[dict[str, Any]]:
    """Open the EDF once, yield a window per ``t_start`` (efficient for many windows)."""
    import mne

    raw = mne.io.read_raw_edf(rec["path"], preload=False, verbose="ERROR")
    orig, names, pos = _plan(rec, raw.ch_names, allow_bipolar)
    if not orig:
        return
    native = float(raw.info["sfreq"])
    for t in t_starts:
        x = _slice_window(raw, orig, t, window_sec, native, target_fs,
                          notch, rec.get("line_freq"), highpass)
        yield _contract(x, names, pos, rec, t, target_fs)


# --- torch glue ----------------------------------------------------------------
def build_window_index(recs: list[dict[str, Any]], window_sec: float, hop_sec: float,
                        min_eeg: int = 1) -> list[tuple[int, float]]:
    idx = []
    for i, r in enumerate(recs):
        if r.get("fs", 0) <= 0 or r.get("n_eeg", 0) < min_eeg:
            continue
        t, dur = 0.0, r.get("duration_s", 0.0)
        while t + window_sec <= dur:
            idx.append((i, t))
            t += hop_sec
    return idx


class WindowDataset:
    """torch-style ``Dataset`` over manifest windows (torch imported only in collate)."""

    def __init__(self, recs, window_sec=config.DEFAULT_WINDOW_SEC, hop_sec=None,
                 target_fs=config.TARGET_FS, allow_bipolar=True):
        self.recs = recs
        self.window_sec = window_sec
        self.hop_sec = hop_sec or window_sec
        self.target_fs = target_fs
        self.allow_bipolar = allow_bipolar
        self.index = build_window_index(recs, window_sec, self.hop_sec)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        rec_idx, t_start = self.index[i]
        return load_window(self.recs[rec_idx], t_start, self.window_sec,
                           self.target_fs, self.allow_bipolar)


def collate_windows(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable channel counts to the batch max; return a channel mask.
    Montage-invariant batching for axis 02: x[B,Cmax,T], pos[B,Cmax,3], mask[B,Cmax]."""
    import torch

    B = len(batch)
    Cmax = max(b["x"].shape[0] for b in batch)
    T = batch[0]["x"].shape[1]
    x = torch.zeros(B, Cmax, T, dtype=torch.float32)
    pos = torch.zeros(B, Cmax, 3, dtype=torch.float32)
    mask = torch.zeros(B, Cmax, dtype=torch.bool)
    for b, item in enumerate(batch):
        c = item["x"].shape[0]
        x[b, :c] = torch.from_numpy(item["x"])
        pos[b, :c] = torch.from_numpy(item["pos"])
        mask[b, :c] = True
    return {"x": x, "pos": pos, "mask": mask,
            "ch_names": [b.get("ch_names") for b in batch],
            "montage_id": [b.get("montage_id") for b in batch],
            "rec_id": [b.get("rec_id") for b in batch],
            "subject_id": [b.get("subject_id") for b in batch], "fs": batch[0]["fs"]}
