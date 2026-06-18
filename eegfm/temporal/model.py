"""Bidirectional temporal Transformer over frozen per-window embedding sequences.

Self-supervised objective: mask a fraction of epochs (replace with a learned mask token)
and predict their original frozen embedding from the surrounding context — masked-latent
modeling (JEPA-style, in latent space). The contextualized output ``h_t`` is then the
representation a frozen linear probe reads for sleep staging.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalTransformer(nn.Module):
    def __init__(self, d_in: int = 144, d_model: int = 128, nhead: int = 4, nlayers: int = 3,
                 max_len: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.in_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=4 * d_model,
                                           dropout=dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.head = nn.Linear(d_model, d_in)     # predict masked input embedding
        self.d_model = d_model

    def contextualize(self, x, pad_mask, mask_pos=None):
        """x[B,L,d_in], pad_mask[B,L] True=pad, mask_pos[B,L] True=masked -> h[B,L,d_model]."""
        h = self.proj(x) + self.pos[:x.shape[1]]
        if mask_pos is not None:
            h = torch.where(mask_pos.unsqueeze(-1), self.mask_token, h)
        return self.enc(self.in_norm(h), src_key_padding_mask=pad_mask)

    def forward(self, x, pad_mask, mask_pos):
        h = self.contextualize(x, pad_mask, mask_pos)
        return self.head(h)                       # predicted input embeddings
