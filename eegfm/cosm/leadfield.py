"""Template lead-field + reference operators (the observation model).

K cortical sources sit radially inward under the canonical 10-20 electrodes; the lead-field
spreads each source to the scalp by a Gaussian of electrode-source distance (a crude but
montage-aware volume-conduction operator). Re-referencing is a linear channel operator R;
applying it to BOTH the signal and the lead-field (L_eff = R·L) keeps the inferred source
parameters invariant — this is the structural montage/reference invariance COSM is built for.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import montage as M

SOURCE_INSET = 0.8     # push sources to 0.8x electrode radius (toward head center)
KERNEL_ELL = 0.06      # Gaussian volume-conduction length scale (meters)


def source_positions() -> np.ndarray:
    """K=19 source xyz, the canonical electrodes pushed inward toward the head center."""
    P = np.stack([M.get_position(c) for c in M.CANON19])      # [19,3]
    center = P.mean(0, keepdims=True)
    return center + SOURCE_INSET * (P - center)


def lead_field(chan_pos: np.ndarray, src_pos: np.ndarray | None = None, ell: float = KERNEL_ELL) -> np.ndarray:
    """L[C,K] = Gaussian(||elec_c - src_k||). chan_pos[C,3] (the recording's channels)."""
    if src_pos is None:
        src_pos = source_positions()
    d2 = ((chan_pos[:, None, :] - src_pos[None, :, :]) ** 2).sum(-1)   # [C,K]
    return np.exp(-d2 / (2 * ell ** 2)).astype(np.float32)


def reference_operator(n_ch: int, kind: str = "none", ref_idx: int | None = None) -> np.ndarray:
    """Channel re-reference operator R[C,C]: 'none' | 'car' | 'monopolar'(subtract ref_idx)."""
    I = np.eye(n_ch, dtype=np.float32)
    if kind == "car":
        return I - np.ones((n_ch, n_ch), np.float32) / n_ch
    if kind == "monopolar" and ref_idx is not None:
        R = I.copy(); R[:, ref_idx] -= 1.0
        return R
    return I


def torch_pinv(L: torch.Tensor, rcond: float = 1e-3) -> torch.Tensor:
    """Regularized pseudo-inverse L^+ [.,K,C] for source projection (L is [.,C,K])."""
    return torch.linalg.pinv(L, rcond=rcond)
