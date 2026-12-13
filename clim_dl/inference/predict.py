"""Network outputs -> numbered cluster maps (numpy), for model A and model B."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .cluster import cluster_embedding
from .watershed import instances_from_boundary

FLUCT = 1


@torch.no_grad()
def instances_from_outputs(out: dict, boundary_thr: float = 0.5, bandwidth: float = 0.75,
                           cluster_method: str = "meanshift", fill: bool | str = False,
                           rescue: bool = False) -> list[np.ndarray]:
    """One int32 map per sample. Model A (has `boundary`): on the hi-res grid, threshold + invert +
    label. Model B (has `embedding`): clustering on the grid of the embedding."""
    sem = out["semantic"].float()
    res = []
    if "boundary" in out:
        hr = out["boundary"].shape[-1] // sem.shape[-1]
        fg = F.interpolate(sem, scale_factor=hr, mode="bilinear", align_corners=False).argmax(1) == FLUCT
        prob = torch.sigmoid(out["boundary"].float())[:, 0]
        for b in range(sem.shape[0]):
            res.append(instances_from_boundary(fg[b].cpu().numpy(), prob[b].cpu().numpy(), boundary_thr, fill=fill, rescue=rescue))
        return res
    emb = out["embedding"].float()
    s = emb.shape[-1] // sem.shape[-1]
    if s > 1:
        sem = F.interpolate(sem, scale_factor=s, mode="bilinear", align_corners=False)
    fg = sem.argmax(1) == FLUCT
    for b in range(emb.shape[0]):
        res.append(cluster_embedding(emb[b], fg[b], bandwidth, cluster_method))
    return res
