"""Montage-invariant content/style encoder + state-conditioning (B2 + B3).

Forward path:  x[B,C,T] (+ pos[B,C,3], mask[B,C])
  -> per-channel temporal conv (shared)                  -> e[B,C,D]
  -> masked-mean pool -> MLP                              -> z_state[B,Ds]   (vigilance; axis 01)
  -> FiLM(z_state) modulates e                           -> e'              (state-conditioned)
  -> position-aware masked set-attention (K queries)     -> z_content[B,Dc] (montage-invariant)
  -> position-aware masked mean + MLP                    -> z_style[B,Dstyle] (carries nuisance)

z_state FiLM-conditions the content path so the *same* modules behave differently across
wake/sleep (axis 02 §E). The probe representation is [z_content ‖ z_state] — state is
signal for clinical/sleep tasks, not a nuisance to scrub.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .grl import grad_reverse


class TemporalConvEncoder(nn.Module):
    """Per-channel shared 1D conv stack -> per-channel embedding (length-agnostic)."""

    def __init__(self, d: int = 128):
        super().__init__()
        chans = [1, 32, 64, d]
        ks, st = [25, 9, 5], [5, 3, 2]
        layers = []
        for i in range(3):
            layers += [nn.Conv1d(chans[i], chans[i + 1], ks[i], st[i], padding=ks[i] // 2),
                       nn.GroupNorm(8, chans[i + 1]), nn.GELU()]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(2 * d, d)
        self.d = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x[N,1,T] -> [N,d]
        h = self.net(x)
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], dim=-1))


class _PosMLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, pos):
        return self.net(pos)


class GeometrySetEncoder(nn.Module):
    """K learned queries cross-attend over position-keyed channel tokens (masked) ->
    z_content. Permutation-invariant over channels, tolerant of variable C."""

    def __init__(self, d: int = 128, n_src: int = 8, d_out: int = 128, heads: int = 4):
        super().__init__()
        self.pos_mlp = _PosMLP(d)
        self.queries = nn.Parameter(torch.randn(n_src, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Sequential(nn.Linear(n_src * d, d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, e, pos, mask):
        tokens = self.norm(e + self.pos_mlp(pos))
        q = self.queries.unsqueeze(0).expand(e.shape[0], -1, -1)
        out, _ = self.attn(q, tokens, tokens, key_padding_mask=~mask)
        return self.proj(out.flatten(1))


class ContentStyleModel(nn.Module):
    def __init__(self, d: int = 128, n_src: int = 8, d_content: int = 128, d_style: int = 64,
                 d_state: int = 16, n_slow: int = 6, n_montage: int = 8, n_subject: int = 4096,
                 condition_content: bool = True, **kw):  # **kw absorbs arch-specific args (fs, ...)
        super().__init__()
        # FiLM-condition z_content on z_state? Empirically this trades away montage
        # invariance (a window-derived modulator re-injects reference nuisance), so the
        # cleaner option is z_state as a *parallel* latent (condition_content=False).
        self.condition_content = condition_content
        self.temporal = TemporalConvEncoder(d)
        # state path (vigilance): masked-mean pool -> z_state -> decode slow features
        self.state_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_state))
        self.state_decode = nn.Sequential(nn.Linear(d_state, d), nn.GELU(), nn.Linear(d, n_slow))
        self.film = nn.Linear(d_state, 2 * d)            # FiLM gamma,beta for channel embeddings
        # content + style
        self.content = GeometrySetEncoder(d, n_src, d_content)
        self.style_pos = _PosMLP(d)
        self.style_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d_style))
        self.style_head = nn.Linear(d_style, n_montage)
        self.subject_head = nn.Linear(d_content, n_subject)
        self.d_content, self.d_state = d_content, d_state

    def channel_embed(self, x, mask):  # x[B,C,T] -> e[B,C,d]
        B, C, T = x.shape
        e = self.temporal(x.reshape(B * C, 1, T)).reshape(B, C, -1)
        return e * mask.unsqueeze(-1)

    def _masked_mean(self, t, mask):
        denom = mask.sum(1, keepdim=True).clamp(min=1)
        return (t * mask.unsqueeze(-1)).sum(1) / denom

    def encode_state(self, e, mask):
        return self.state_mlp(self._masked_mean(e, mask))

    def _condition(self, e, z_state, mask):
        if not self.condition_content:
            return e
        gamma, beta = self.film(z_state).chunk(2, dim=-1)         # [B,d] each
        e = e * (1 + gamma).unsqueeze(1) + beta.unsqueeze(1)
        return e * mask.unsqueeze(-1)

    def encode_content(self, x, pos, mask):
        e = self.channel_embed(x, mask)
        zs = self.encode_state(e, mask)
        return self.content(self._condition(e, zs, mask), pos, mask)

    def encode_repr(self, x, pos, mask):
        """Probe representation: (z_content, z_state). Concatenated by the extractor."""
        e = self.channel_embed(x, mask)
        zs = self.encode_state(e, mask)
        zc = self.content(self._condition(e, zs, mask), pos, mask)
        return zc, zs

    def forward(self, x, pos, mask, grl_lambda: float = 1.0):
        e = self.channel_embed(x, mask)
        zs = self.encode_state(e, mask)
        zc = self.content(self._condition(e, zs, mask), pos, mask)
        z_style = self.style_mlp(self._masked_mean(e + self.style_pos(pos), mask))
        return {
            "z_content": zc,
            "z_state": zs,
            "z_style": z_style,
            "state_recon": self.state_decode(zs),
            "style_logits": self.style_head(z_style),
            "subject_logits": self.subject_head(grad_reverse(zc, grl_lambda)),
        }
