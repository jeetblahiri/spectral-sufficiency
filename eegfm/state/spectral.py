"""Differentiable slow (vigilance) features — the physiological anchor for ``z_state``.

Vigilance/sleep depth lives in *relative* band power (e.g. delta/alpha balance), which is
invariant to per-channel standardization, so we can compute the target from the same
(standardized) signal the model sees. ``z_state`` is trained to reconstruct this
descriptor, anchoring it to the vigilance manifold rather than a free, uninterpretable code.
"""
from __future__ import annotations

import torch

# (lo, hi) Hz — sigma kept distinct (spindles); order fixed = z_state decode target.
BANDS = [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (12.0, 16.0), (16.0, 30.0), (30.0, 45.0)]
N_SLOW = len(BANDS)


@torch.no_grad()
def compute_slow_features(x: torch.Tensor, fs: float, mask: torch.Tensor) -> torch.Tensor:
    """x[B,C,T], mask[B,C] -> [B, N_SLOW] log relative band power, channel-mean (masked)."""
    B, C, T = x.shape
    psd = torch.fft.rfft(x, dim=-1).abs().pow(2)              # [B,C,F]
    freqs = torch.fft.rfftfreq(T, d=1.0 / fs).to(x.device)
    total = psd.sum(-1) + 1e-8                                # [B,C]
    feats = []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        bp = psd[:, :, m].sum(-1)
        feats.append(torch.log(bp / total + 1e-6))
    f = torch.stack(feats, dim=-1)                            # [B,C,N_SLOW]
    mm = mask.unsqueeze(-1).float()
    return (f * mm).sum(1) / mm.sum(1).clamp(min=1)           # [B, N_SLOW]
