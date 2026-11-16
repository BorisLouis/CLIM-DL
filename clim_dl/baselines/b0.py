"""Baseline B0: the trace itself as a pixel embedding (training-free).

The unit-norm, zero-mean trace of a pixel is an embedding whose cosine similarity is the Pearson
correlation. It is projected to `dim` dimensions with a fixed random matrix and clustered with the
same code as the learned embedding. Squared distance between two pixels = 2 * (1 - correlation),
so `corr_thr` is converted to a mean-shift bandwidth. A learned embedding must beat this.
"""
from __future__ import annotations

import numpy as np
import torch

from ..inference.cluster import cluster_embedding
from ..models.corr_frontend import corr_features
from ..models.normalise import normalise


@torch.no_grad()
def b0_embedding(video: torch.Tensor, dim: int = 64, seed: int = 0, time_bin: int = 1):
    """video (T, H, W) -> (embedding (dim, H, W), mean correlation with the 8 neighbours (H, W))."""
    x, _ = normalise(video[None])
    x = x[0]
    T = x.shape[0]
    if time_bin > 1:
        x = x[:(T // time_bin) * time_bin].reshape(T // time_bin, time_bin, *x.shape[1:]).sum(1)
    cm = corr_features(x[None], r=1, bins=(1,))[0].mean(0) * 8 / _n_valid(x.shape[1], x.shape[2], x.device)
    z = x - x.mean(0, keepdim=True)
    z = z / z.norm(dim=0, keepdim=True).clamp(min=1e-12)
    g = torch.Generator(device="cpu").manual_seed(seed)
    P = (torch.randn(dim, z.shape[0], generator=g) / dim ** 0.5).to(z.device)
    return torch.einsum("dt,thw->dhw", P, z), cm


def _n_valid(H: int, W: int, device) -> torch.Tensor:
    """Number of in-image neighbours of every pixel (8 inside, 5 on edges, 3 in corners)."""
    n = torch.full((H, W), 8.0, device=device)
    n[0], n[-1], n[:, 0], n[:, -1] = 5, 5, 5, 5
    n[0, 0] = n[0, -1] = n[-1, 0] = n[-1, -1] = 3
    return n


@torch.no_grad()
def b0_instances(video: torch.Tensor, dim: int = 64, corr_thr: float = 0.5, fg_thr: float = 0.2,
                 method: str = "meanshift", time_bin: int = 1, min_size: int = 4) -> np.ndarray:
    emb, cm = b0_embedding(video, dim, time_bin=time_bin)
    bw = float(np.sqrt(2 * (1 - corr_thr)))
    return cluster_embedding(emb, cm > fg_thr, bw, method, min_size=min_size)
