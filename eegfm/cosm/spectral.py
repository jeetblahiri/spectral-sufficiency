"""Empirical + model cross-spectral density, and the spectral-matching loss.

Near the fixed point (μ<0) the coupled Stuart-Landau network is linear: ż = A z + noise,
with A = diag(μ + i·2π·ω) + coupling. Its analytic transfer function H(f) = (i2πf·I − A)⁻¹
gives a closed-form scalp cross-spectrum  S_y(f) = L·H·Σ·Hᴴ·Lᴴ. Training matches this to the
window's empirical CSD (log-power on the diagonal + coherence off-diagonal) — i.e. fit the
oscillator parameters so the model reproduces the signal's second-order structure.
"""
from __future__ import annotations

import math

import torch


def empirical_csd(y: torch.Tensor, fs: float, freqs: torch.Tensor, seg: int | None = None):
    """y[B,C,T] -> S[B,F,C,C] complex (Welch cross-spectrum at the nearest FFT bins)."""
    B, C, T = y.shape
    seg = seg or min(T, int(fs * 2))
    hop = max(1, seg // 2)
    win = torch.hann_window(seg, device=y.device)
    segs = [y[:, :, s:s + seg] * win for s in range(0, T - seg + 1, hop)]
    X = torch.stack([torch.fft.rfft(s, dim=-1) for s in segs], dim=2)   # [B,C,nseg,nf]
    S = torch.einsum("bcsf,bdsf->bfcd", X, X.conj()) / X.shape[2]        # [B,nf,C,C]
    fft_f = torch.fft.rfftfreq(seg, d=1.0 / fs).to(y.device)
    idx = torch.clamp(torch.bucketize(freqs, fft_f), 0, len(fft_f) - 1)
    return S[:, idx]                                                     # [B,F,C,C]


def model_csd(mu, omega, Cmat, sigma2, L, freqs):
    """mu[B,K], omega[B,K](Hz), Cmat[B,K,K] (>=0, 0-diag), sigma2[B,K], L[B,C,K], freqs[F]
    -> S_y[B,F,C,C] complex."""
    B, K = mu.shape
    F = freqs.shape[0]
    w = 2 * math.pi * omega
    diag = (mu + 1j * w).to(torch.cfloat)                               # [B,K]
    if Cmat is not None:
        diag = diag - Cmat.sum(-1).to(torch.cfloat)
        A = Cmat.to(torch.cfloat) + torch.diag_embed(diag)
    else:
        A = torch.diag_embed(diag)
    eye = torch.eye(K, device=mu.device, dtype=torch.cfloat)
    iwf = (1j * 2 * math.pi * freqs).to(torch.cfloat)                   # [F]
    Mf = iwf.view(1, F, 1, 1) * eye.view(1, 1, K, K) - A.view(B, 1, K, K)
    H = torch.linalg.inv(Mf)                                            # [B,F,K,K]
    Hs = H * sigma2.view(B, 1, 1, K).to(torch.cfloat)
    S_src = Hs @ H.conj().transpose(-1, -2)                            # [B,F,K,K]
    Lc = L.to(torch.cfloat).view(B, 1, L.shape[1], K)
    return Lc @ S_src @ Lc.conj().transpose(-1, -2)                    # [B,F,C,C]


def _coherence(S):
    d = torch.diagonal(S, dim1=-2, dim2=-1).real.clamp(min=1e-8)        # [B,F,C]
    denom = torch.sqrt(d[..., :, None] * d[..., None, :])
    return S.abs() / (denom + 1e-8)


def spectral_loss(S_model, S_emp, coh_w: float = 1.0):
    pm = torch.diagonal(S_model.real, dim1=-2, dim2=-1).clamp(min=1e-8)
    pe = torch.diagonal(S_emp.real, dim1=-2, dim2=-1).clamp(min=1e-8)
    lp = ((torch.log(pm) - torch.log(pe)) ** 2).mean()
    lc = ((_coherence(S_model) - _coherence(S_emp)) ** 2).mean()
    return lp + coh_w * lc, {"logpow": lp.detach().item(), "coh": lc.detach().item()}
