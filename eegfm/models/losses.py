"""VICReg loss — variance/invariance/covariance (axis 03 §A anti-collapse).

Invariance pulls the two reference/montage views of a window together; the variance hinge
and covariance penalty stop the representation from collapsing (no negatives needed).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _var_cov(z: torch.Tensor):
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_term = F.relu(1.0 - std).mean()              # encourage unit std per dim
    n, d = z.shape
    cov = (z.T @ z) / (n - 1)
    cov_term = (cov.pow(2).sum() - cov.diag().pow(2).sum()) / d  # off-diagonal decorrelation
    return var_term, cov_term


def vicreg_loss(z1, z2, sim_w=25.0, var_w=25.0, cov_w=1.0):
    inv = F.mse_loss(z1, z2)
    v1, c1 = _var_cov(z1)
    v2, c2 = _var_cov(z2)
    total = sim_w * inv + var_w * (v1 + v2) + cov_w * (c1 + c2)
    parts = {"inv": inv.detach().item(), "var": ((v1 + v2) / 2).detach().item(),
             "cov": ((c1 + c2) / 2).detach().item()}
    return total, parts
