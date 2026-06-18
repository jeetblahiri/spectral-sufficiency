"""Baseline feature extractors — the floors the EEG-FM must beat (axis 06 §3).

* :class:`BandPowerExtractor` — the embarrassingly-strong classical floor: relative
  band power (incl. the sigma/spindle band), spectral entropy, and Hjorth parameters,
  aggregated across whatever channels exist (mean+std) so it is montage-agnostic and
  yields a fixed-D vector for both 19-ch referential and 2-ch bipolar windows.
* :class:`RandomConvExtractor` — an untrained random 1D conv + global pool: the
  "zero learning" reference. If a pretrained model can't beat random features, it
  hasn't learned anything transferable.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .features import FeatureExtractor

# Canonical bands (Hz). Sigma (12–16) is kept distinct because spindles live there.
BANDS = {
    "delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
    "sigma": (12.0, 16.0), "beta": (16.0, 30.0), "gamma": (30.0, 45.0),
}


def _hjorth(x: np.ndarray) -> np.ndarray:
    """Hjorth activity(log var), mobility, complexity per channel. x[C,T] -> [C,3]."""
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    var0 = x.var(axis=1) + 1e-12
    var1 = dx.var(axis=1) + 1e-12
    var2 = ddx.var(axis=1) + 1e-12
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / (mob + 1e-12)
    return np.stack([np.log(var0), mob, comp], axis=1)


class BandPowerExtractor(FeatureExtractor):
    name = "bandpower"

    def __init__(self, fs: float = 200.0):
        self.fs = fs

    def _per_channel(self, x: np.ndarray, fs: float) -> np.ndarray:
        """x[C,T] -> [C, F] per-channel features."""
        from scipy.signal import welch

        nperseg = min(x.shape[1], int(fs * 2))
        freqs, psd = welch(x, fs=fs, nperseg=nperseg, axis=1)  # psd[C,nf]
        total = np.trapezoid(psd, freqs, axis=1) + 1e-12
        feats = []
        for lo, hi in BANDS.values():
            m = (freqs >= lo) & (freqs < hi)
            bp = np.trapezoid(psd[:, m], freqs[m], axis=1)
            feats.append(np.log(bp / total + 1e-8))     # log relative power
        feats.append(np.log(total))                      # log total power
        p = psd / (psd.sum(axis=1, keepdims=True) + 1e-12)   # +eps: flat/zero channels (e.g. the
        spec_ent = -(p * np.log(p + 1e-12)).sum(axis=1) / np.log(p.shape[1])  # reference electrode)
        feats.append(spec_ent)
        per = np.stack(feats, axis=1)                    # [C, n_bands+2]
        return np.concatenate([per, _hjorth(x)], axis=1)  # [C, n_bands+5]

    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        out = []
        for w in windows:
            per = self._per_channel(np.asarray(w["x"], dtype=np.float64), float(w.get("fs", self.fs)))
            # montage-agnostic aggregation across channels: mean + std -> fixed D
            agg = np.concatenate([per.mean(axis=0), per.std(axis=0)])
            out.append(agg)
        return np.asarray(out, dtype=np.float32)


class RandomConvExtractor(FeatureExtractor):
    name = "randomconv"

    def __init__(self, dim: int = 64, kernel: int = 25, seed: int = 0):
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.filters = rng.standard_normal((dim, kernel)).astype(np.float32) / np.sqrt(kernel)

    def extract_batch(self, windows: list[dict[str, Any]]) -> np.ndarray:
        out = []
        K = self.filters.shape[1]
        for w in windows:
            x = np.asarray(w["x"], dtype=np.float32)
            x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
            xm = x.mean(axis=0)  # channel-pool -> [T]
            # valid correlation with each random filter, then mean-abs pool over time
            feats = [np.abs(np.convolve(xm, f[::-1], mode="valid")).mean() for f in self.filters]
            out.append(np.asarray(feats, dtype=np.float32))
        return np.asarray(out, dtype=np.float32)
