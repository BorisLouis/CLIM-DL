"""Discriminative loss for pixel embeddings (De Brabandere et al. 2017), vectorised.

Differences from the notebook prototype (CODE_AUDIT B10):
  - instance means by index_add (no Python loop over instances or pairs);
  - the push term acts only between instances that are close in the image (within `radius` px),
    so two distant domains may share an embedding (they are separated spatially afterwards);
  - samples with 0 or 1 instance are valid (no push term); background and ignored pixels are not
    in this loss, the `semantic` head decides what is foreground.
"""
from __future__ import annotations

import torch


def neighbour_pairs(inst: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """inst (H, W) long with ids 1..K (<= 0 not an instance). Returns unique (P, 2) pairs a < b."""
    H, W = inst.shape
    K = int(inst.max())
    if K < 2:
        return inst.new_zeros(0, 2)
    codes = []
    for dy in range(0, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx <= 0:
                continue
            a = inst[:H - dy, max(0, -dx):W - max(0, dx)]
            b = inst[dy:, max(0, dx):W - max(0, -dx)]
            m = (a > 0) & (b > 0) & (a != b)
            if m.any():
                lo, hi = torch.minimum(a[m], b[m]), torch.maximum(a[m], b[m])
                codes.append(torch.unique(lo * (K + 1) + hi))
    if not codes:
        return inst.new_zeros(0, 2)
    code = torch.unique(torch.cat(codes))
    return torch.stack([code // (K + 1), code % (K + 1)], 1)


def discriminative_loss(emb: torch.Tensor, instance: torch.Tensor, delta_v: float = 0.5, delta_d: float = 1.5,
                        radius: int = 3, reg: float = 1e-3):
    """emb (B, D, H, W); instance (B, H, W) with 0 background, -1 ignore, > 0 instances.

    Returns (loss, dict of parts). Pull: pixels within delta_v of their instance mean.
    Push: means of neighbouring instances at least 2 * delta_d apart.
    """
    B, D = emb.shape[:2]
    pull, push, regl, n = emb.sum() * 0, emb.sum() * 0, emb.sum() * 0, 0
    for b in range(B):
        lab = instance[b]
        m = lab > 0
        if not m.any():
            continue
        ids, inv = torch.unique(lab[m], return_inverse=True)
        K = len(ids)
        e = emb[b].float().permute(1, 2, 0)[m]                                # (N, D)
        cnt = torch.zeros(K, device=e.device).index_add_(0, inv, torch.ones(len(inv), device=e.device))
        mu = torch.zeros(K, D, device=e.device).index_add_(0, inv, e) / cnt[:, None]
        d = (e - mu[inv]).norm(dim=1)
        per_inst = torch.zeros(K, device=e.device).index_add_(0, inv, torch.relu(d - delta_v) ** 2) / cnt
        pull = pull + per_inst.mean()
        regl = regl + mu.norm(dim=1).mean()
        if K > 1:
            dense = torch.zeros_like(lab)
            dense[m] = inv + 1
            pairs = neighbour_pairs(dense, radius)
            if len(pairs):
                dist = (mu[pairs[:, 0] - 1] - mu[pairs[:, 1] - 1]).norm(dim=1)
                push = push + (torch.relu(2 * delta_d - dist) ** 2).mean()
        n += 1
    n = max(n, 1)
    pull, push, regl = pull / n, push / n, regl / n
    return pull + push + reg * regl, dict(emb_pull=float(pull.detach()), emb_push=float(push.detach()))
