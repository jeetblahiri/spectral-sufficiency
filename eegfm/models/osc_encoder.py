"""B4 — oscillation + coupling encoder (axis 02).

Why: the band-power floor already captures spectral *power*; to exceed it the model must
represent what power throws away — **phase** and **coupling**. So:

  raw x[B,C,T]
    -> learnable COMPLEX (analytic) filterbank          -> a[B,C,F,T] (amplitude+phase)
    -> per-channel band-power feats -> geometry attention -> demix weights W[B,K,C]
    -> apply W to the complex signal                     -> K complex virtual sources s[B,K,F,T]
    -> source band power  +  source-source phase-locking (PLV, per band)  -> z_content

z_content is montage-invariant by construction (K fixed; W from masked, position-keyed
attention; PLV computed in source space). z_state stays a PARALLEL latent (B3 finding:
do not FiLM-condition content on state). Connectivity (PLV) lives in source space to
suppress volume-conduction sensor leakage and stay montage-invariant.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .encoder import _PosMLP
from .grl import grad_reverse

# 6 band centers (Hz): delta, theta, alpha, sigma, beta, gamma
_BAND_CENTERS = [2.0, 6.0, 10.5, 14.0, 23.0, 37.5]


class ComplexFilterbank(nn.Module):
    """Learnable analytic filterbank: a Conv1d with 2F outputs (real/imag), initialized
    as Gabor (Gaussian-windowed cos/sin) at canonical band centers, then trained freely."""

    def __init__(self, n_bands: int = 6, kernel: int = 101, fs: float = 200.0, stride: int = 4):
        super().__init__()
        self.n_bands = n_bands
        self.conv = nn.Conv1d(1, 2 * n_bands, kernel, stride=stride, padding=kernel // 2, bias=False)
        with torch.no_grad():
            t = torch.arange(kernel, dtype=torch.float32) - kernel // 2
            env = torch.exp(-0.5 * (t / (kernel / 6.0)) ** 2)
            for b in range(n_bands):
                f0 = _BAND_CENTERS[b % len(_BAND_CENTERS)] / fs
                self.conv.weight[b, 0] = env * torch.cos(2 * math.pi * f0 * t)
                self.conv.weight[n_bands + b, 0] = env * torch.sin(2 * math.pi * f0 * t)

    def forward(self, x):  # x[N,1,T] -> ar, ai [N,F,T']
        h = self.conv(x)
        return h[:, :self.n_bands], h[:, self.n_bands:]


class OscContentStyleModel(nn.Module):
    def __init__(self, d: int = 128, n_src: int = 8, d_content: int = 128, d_style: int = 64,
                 d_state: int = 16, n_slow: int = 6, n_montage: int = 8, n_subject: int = 4096,
                 n_bands: int = 6, fs: float = 200.0, condition_content: bool = False, **kw):
        super().__init__()
        self.n_bands, self.n_src = n_bands, n_src
        self.fb = ComplexFilterbank(n_bands, fs=fs)
        self.chan_proj = nn.Sequential(nn.Linear(2 * n_bands, d), nn.GELU(), nn.Linear(d, d))
        self.pos_mlp = _PosMLP(d)
        self.queries = nn.Parameter(torch.randn(n_src, d) * 0.02)
        n_pairs = n_src * (n_src - 1) // 2
        coup_dim = n_src * n_bands + n_pairs * n_bands          # source power + PLV
        self.content_mlp = nn.Sequential(nn.Linear(coup_dim, d_content), nn.GELU(),
                                         nn.Linear(d_content, d_content))
        # state / style / subject heads (identical roles to the conv model)
        self.state_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_state))
        self.state_decode = nn.Sequential(nn.Linear(d_state, d), nn.GELU(), nn.Linear(d, n_slow))
        self.style_pos = _PosMLP(d)
        self.style_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_style))
        self.style_head = nn.Linear(d_style, n_montage)
        self.subject_head = nn.Linear(d_content, n_subject)
        self.d_content, self.d_state = d_content, d_state
        iu, ju = torch.triu_indices(n_src, n_src, offset=1)
        self.register_buffer("iu", iu, persistent=False)
        self.register_buffer("ju", ju, persistent=False)

    def _channel_feats(self, x, mask):
        B, C, T = x.shape
        ar, ai = self.fb(x.reshape(B * C, 1, T))
        Fb, Tp = ar.shape[1], ar.shape[2]
        ar = ar.reshape(B, C, Fb, Tp); ai = ai.reshape(B, C, Fb, Tp)
        power = ar.pow(2) + ai.pow(2)                          # [B,C,F,T']
        e_in = torch.cat([torch.log(power.mean(-1) + 1e-6),
                          torch.log(power.std(-1) + 1e-6)], dim=-1)   # [B,C,2F]
        e = self.chan_proj(e_in) * mask.unsqueeze(-1)
        return e, ar, ai

    def _demix(self, e, pos, mask):
        keys = e + self.pos_mlp(pos)
        q = self.queries.unsqueeze(0).expand(e.shape[0], -1, -1)
        logits = torch.einsum("bkd,bcd->bkc", q, keys) / (e.shape[-1] ** 0.5)
        logits = logits.masked_fill(~mask.unsqueeze(1), -1e9)
        return torch.softmax(logits, dim=-1)                   # W[B,K,C]

    def _content_from(self, e, ar, ai, pos, mask):
        W = self._demix(e, pos, mask)
        sr = torch.einsum("bkc,bcft->bkft", W, ar)             # complex virtual sources
        si = torch.einsum("bkc,bcft->bkft", W, ai)
        spow = sr.pow(2) + si.pow(2)                           # [B,K,F,T']
        src_logpow = torch.log(spow.mean(-1) + 1e-6)           # [B,K,F]
        mag = torch.sqrt(spow + 1e-8)
        ur, ui = sr / mag, si / mag                            # unit phasors
        Tp = ur.shape[-1]
        re = (torch.einsum("bkft,blft->bklf", ur, ur) + torch.einsum("bkft,blft->bklf", ui, ui)) / Tp
        im = (torch.einsum("bkft,blft->bklf", ui, ur) - torch.einsum("bkft,blft->bklf", ur, ui)) / Tp
        plv = torch.sqrt(re.pow(2) + im.pow(2) + 1e-8)         # [B,K,K,F] phase-locking
        plv_vec = plv[:, self.iu, self.ju, :].reshape(e.shape[0], -1)
        feat = torch.cat([src_logpow.reshape(e.shape[0], -1), plv_vec], dim=-1)
        return self.content_mlp(feat)

    def _masked_mean(self, t, mask):
        return (t * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

    def encode_state(self, e, mask):
        return self.state_mlp(self._masked_mean(e, mask))

    def encode_content(self, x, pos, mask):
        e, ar, ai = self._channel_feats(x, mask)
        return self._content_from(e, ar, ai, pos, mask)

    def encode_repr(self, x, pos, mask):
        e, ar, ai = self._channel_feats(x, mask)
        return self._content_from(e, ar, ai, pos, mask), self.encode_state(e, mask)

    def forward(self, x, pos, mask, grl_lambda: float = 1.0):
        e, ar, ai = self._channel_feats(x, mask)
        zc = self._content_from(e, ar, ai, pos, mask)
        zs = self.encode_state(e, mask)
        z_style = self.style_mlp(self._masked_mean(e + self.style_pos(pos), mask))
        return {
            "z_content": zc, "z_state": zs, "z_style": z_style,
            "state_recon": self.state_decode(zs),
            "style_logits": self.style_head(z_style),
            "subject_logits": self.subject_head(grad_reverse(zc, grl_lambda)),
        }
