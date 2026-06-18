"""Pathology-aware per-segment features — the distributed signature of the epileptic brain.

Epilepsy is a network pathology that alters interictal EEG diffusely, not just via spikes.
This extractor captures that signature richer than band-power:
  * full relative band power (incl. sigma) per channel,
  * the APERIODIC 1/f slope + offset (excitation/inhibition balance — a key epilepsy marker),
  * spectral entropy + spectral edge (background organization),
  * Hjorth mobility/complexity (signal dynamics),
  * inter-channel CONNECTIVITY (epilepsy = network disorder): mean correlation in broadband,
    delta, alpha (within-site, so montage-invariance is not a concern here).
Per-channel features are aggregated over channels by mean AND std (std keeps focal/asymmetric
abnormality that a mean would wash out).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureExtractor

BANDS = [(0.5, 4), (4, 8), (8, 13), (12, 16), (16, 30), (30, 45)]


def _bandpass(x, fs, lo, hi):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [lo / (fs / 2), min(hi, fs / 2 - 1) / (fs / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def _mean_offdiag_corr(x):
    if x.shape[0] < 2:
        return 0.0
    c = np.corrcoef(x)
    iu = np.triu_indices(c.shape[0], 1)
    v = np.abs(c[iu])
    return float(np.nanmean(v)) if v.size else 0.0


class PathologyExtractor(FeatureExtractor):
    name = "pathology"

    def __init__(self, fs: float = 200.0):
        self.fs = fs

    def _per_channel(self, x, fs):
        from scipy.signal import welch
        nperseg = min(x.shape[1], int(fs * 2))
        freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=1)         # [C,nf]
        total = np.trapezoid(psd, freqs, axis=1) + 1e-12
        feats = [np.log(np.trapezoid(psd[:, (freqs >= lo) & (freqs < hi)],
                 freqs[(freqs >= lo) & (freqs < hi)], axis=1) / total + 1e-8) for lo, hi in BANDS]
        # aperiodic 1/f fit on log-log over 2-40 Hz
        m = (freqs >= 2) & (freqs <= 40)
        lf, lp = np.log10(freqs[m] + 1e-8), np.log10(psd[:, m] + 1e-12)
        slope = np.polyfit(lf, lp.T, 1)                               # [2, C]
        feats.append(slope[0]); feats.append(slope[1])                # aperiodic slope, offset
        p = psd / (psd.sum(1, keepdims=True) + 1e-12)
        feats.append(-(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1]))   # spectral entropy
        cum = np.cumsum(psd, 1) / (psd.sum(1, keepdims=True) + 1e-12)
        feats.append(freqs[np.argmax(cum >= 0.95, axis=1)])           # spectral edge 95%
        dx = np.diff(x, axis=1); ddx = np.diff(dx, axis=1)
        v0 = x.var(1) + 1e-12; v1 = dx.var(1) + 1e-12; v2 = ddx.var(1) + 1e-12
        mob = np.sqrt(v1 / v0); feats.append(mob); feats.append(np.sqrt(v2 / v1) / (mob + 1e-12))
        return np.stack(feats, axis=1)                                # [C, n_feat]

    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        out = []
        for w in windows:
            x = np.asarray(w["x"], dtype=np.float64); fs = float(w.get("fs", self.fs))
            per = self._per_channel(x, fs)                            # [C, F]
            agg = np.concatenate([per.mean(0), per.std(0)])           # mean + std over channels
            conn = [_mean_offdiag_corr(x),
                    _mean_offdiag_corr(_bandpass(x, fs, 1, 4)),
                    _mean_offdiag_corr(_bandpass(x, fs, 8, 13))]      # broadband, delta, alpha connectivity
            out.append(np.concatenate([agg, conn]))
        return np.asarray(out, dtype=np.float32)
