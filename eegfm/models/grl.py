"""Gradient-reversal layer for adversarial subject scrubbing (axis 04 §2.2)."""
from __future__ import annotations

import torch


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Identity forward; negated, scaled gradient backward. The adversary minimizes its
    loss while the encoder is pushed to *destroy* the predicted attribute (subject id)."""
    return _GradReverse.apply(x, lambd)
