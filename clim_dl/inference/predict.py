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
                           rescue: bool = False, edge_scale: int = 1) -> list[np.ndarray]:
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
    if cluster_method == "edges":
        # model B used like model A: the embedding edge map is the boundary map (threshold = `bandwidth`),
        # optionally upsampled to a finer grid (`edge_scale`), then threshold + label (+ watershed fill).
        edge = embedding_edges(emb)[:, None]
        s = edge_scale * emb.shape[-1] // sem.shape[-1]
        if edge_scale > 1:
            edge = F.interpolate(edge, scale_factor=edge_scale, mode="bilinear", align_corners=False)
        if s > 1:
            sem = F.interpolate(sem, scale_factor=s, mode="bilinear", align_corners=False)
        fg = (sem.argmax(1) == FLUCT).cpu().numpy()
        edge = edge[:, 0].cpu().numpy()
        return [instances_from_boundary(fg[b], edge[b], bandwidth, fill=fill, rescue=rescue) for b in range(len(edge))]
    s = emb.shape[-1] // sem.shape[-1]
    if s > 1:
        sem = F.interpolate(sem, scale_factor=s, mode="bilinear", align_corners=False)
    fg = sem.argmax(1) == FLUCT
    for b in range(emb.shape[0]):
        res.append(cluster_embedding(emb[b], fg[b], bandwidth, cluster_method))
    return res


@torch.no_grad()
def embedding_edges(emb: torch.Tensor) -> torch.Tensor:
    """emb (B, D, H, W) -> (B, H, W): largest embedding distance from each pixel to its 4 neighbours.
    The discriminative loss makes this < 2*delta_v inside a domain and > 2*(delta_d - delta_v) across
    the boundary between two touching domains, so it is model B's own boundary map."""
    d = emb.new_zeros(emb.shape[0], *emb.shape[2:])
    dy = (emb[:, :, 1:] - emb[:, :, :-1]).norm(dim=1)
    dx = (emb[:, :, :, 1:] - emb[:, :, :, :-1]).norm(dim=1)
    d[:, 1:] = torch.maximum(d[:, 1:], dy)
    d[:, :-1] = torch.maximum(d[:, :-1], dy)
    d[:, :, 1:] = torch.maximum(d[:, :, 1:], dx)
    d[:, :, :-1] = torch.maximum(d[:, :, :-1], dx)
    return d
