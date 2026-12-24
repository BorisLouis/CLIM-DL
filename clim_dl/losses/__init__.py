"""Losses per output head and their weighted sum. All are ignore-aware.

semantic  cross-entropy (ignore 255) + Dice on the fluctuating class. With 2 output channels the static
          class (2) is merged into background (0); 3 channels = background / fluctuating / static.
boundary  class-balanced BCE with logits (optional focal term) + Dice, on valid pixels
corr_sr   L1 + L1 on spatial gradients (keeps the boundary dips sharp)
ntraps    Gaussian negative log-likelihood of log(1 + n) with predicted mean and log-variance
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..targets import IGNORE


def dice_loss(prob: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob, target = prob * mask, target * mask
    dims = tuple(range(1, prob.dim()))
    inter = (prob * target).sum(dims)
    return (1 - (2 * inter + eps) / (prob.sum(dims) + target.sum(dims) + eps)).mean()


def semantic_loss(logits: torch.Tensor, target: torch.Tensor, dice_weight: float = 1.0) -> torch.Tensor:
    """logits (B, 3 or 2, H, W); target (B, H, W) in {0, 1, 2, 255}. 2 channels: static -> background."""
    if logits.shape[1] == 2:
        target = target.masked_fill(target == 2, 0)
    valid = target != IGNORE
    if not valid.any():
        return logits.sum() * 0
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    p_fl = logits.softmax(1)[:, 1]
    return ce + dice_weight * dice_loss(p_fl, (target == 1).float(), valid.float())


def boundary_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, pos_weight: float | None = None,
                  focal_gamma: float = 0.0, dice_weight: float = 1.0) -> torch.Tensor:
    """logits, target, mask: (B, 1, Hh, Wh); target is soft in [0, 1]."""
    m = mask.float()
    n = m.sum().clamp(min=1)
    if pos_weight is None:                       # balance classes per batch, capped
        pos = (target * m).sum()
        pos_weight = float(((n - pos) / pos.clamp(min=1)).clamp(1, 30))
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    w = 1 + (pos_weight - 1) * target
    if focal_gamma > 0:
        p = torch.sigmoid(logits)
        w = w * (target * (1 - p) + (1 - target) * p) ** focal_gamma
    bce = (bce * w * m).sum() / (w * m).sum().clamp(min=1e-6)
    return bce + dice_weight * dice_loss(torch.sigmoid(logits), target, m)


def corr_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, grad_weight: float = 1.0) -> torch.Tensor:
    """pred, target, mask: (B, 1, Hh, Wh); pred is the predicted correlation (any range)."""
    m = mask.float()
    l1 = ((pred - target).abs() * m).sum() / m.sum().clamp(min=1)
    gx = lambda a: a[..., :, 1:] - a[..., :, :-1]
    gy = lambda a: a[..., 1:, :] - a[..., :-1, :]
    mx, my = m[..., :, 1:] * m[..., :, :-1], m[..., 1:, :] * m[..., :-1, :]
    g = ((gx(pred) - gx(target)).abs() * mx).sum() / mx.sum().clamp(min=1) + \
        ((gy(pred) - gy(target)).abs() * my).sum() / my.sum().clamp(min=1)
    return l1 + grad_weight * g


def ntraps_loss(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL on pixels where the target is finite. mean, logvar, target: (B, H, W)."""
    valid = torch.isfinite(target)
    if not valid.any():
        return mean.sum() * 0
    lv = logvar[valid].clamp(-8, 8)
    return (0.5 * (lv + (mean[valid] - target[valid]) ** 2 * torch.exp(-lv))).mean()


class MultiTaskLoss(torch.nn.Module):
    """Weighted sum over the enabled heads. `outputs` keys: semantic (B,3,H,W) logits,
    boundary (B,1,Hh,Wh) logits, corr_sr (B,1,Hh,Wh), ntraps (B,2,H,W) = mean, log-variance."""

    def __init__(self, heads: dict):
        super().__init__()
        self.heads = heads

    def forward(self, outputs: dict, targets: dict):
        parts = {}
        h = self.heads
        if h.get("semantic", {}).get("weight", 0) > 0 and "semantic" in outputs:
            parts["semantic"] = semantic_loss(outputs["semantic"], targets["semantic"], h["semantic"].get("dice_weight", 1.0))
        if h.get("boundary", {}).get("weight", 0) > 0 and "boundary" in outputs:
            c = h["boundary"]
            parts["boundary"] = boundary_loss(outputs["boundary"], targets["boundary"], targets["boundary_mask"],
                                              c.get("pos_weight"), c.get("focal_gamma", 0.0), c.get("dice_weight", 1.0))
        if h.get("corr_sr", {}).get("weight", 0) > 0 and "corr_sr" in outputs:
            parts["corr_sr"] = corr_loss(outputs["corr_sr"], targets["corr_sr"], targets["corr_mask"],
                                         h["corr_sr"].get("grad_weight", 1.0))
        if h.get("ntraps", {}).get("weight", 0) > 0 and "ntraps" in outputs:
            parts["ntraps"] = ntraps_loss(outputs["ntraps"][:, 0], outputs["ntraps"][:, 1], targets["ntraps"])
        total = sum(h[k]["weight"] * v for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
