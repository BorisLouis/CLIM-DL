"""Classical CLIM correlation map, vectorised in torch.

Port of the correlation step of CLIM (`+corrAnalysis/getCorrRelation`, `deconvolveFromMean` in
github.com/BorisLouis/CLIM; Louis et al., Adv. Mater. 37, 2413126, 2025). The original CLIM code
is licensed for non-commercial academic research and teaching only; that restriction applies to
this port as well.
"""
from __future__ import annotations

import torch

SHIFTS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def remove_global_trend(video: torch.Tensor) -> torch.Tensor:
    """Subtract the global (frame-mean) intensity trace from every pixel trace.

    CLIM's `deconvolveFromMean` computes x - (x[0] / m[0]) * m + mean(x) with m the spatial mean
    trace. Here the scale is mean(x) / mean(m) instead of the first-frame ratio (less noisy).
    Note: on a field of view dominated by a few domains this imprints their fluctuation on all
    other pixels, exactly as the MATLAB code does.
    """
    v = video.float()
    g = v.mean((1, 2), keepdim=True)
    mx = v.mean(0, keepdim=True)
    return v - (mx / g.mean().clamp(min=1e-6)) * g + mx


@torch.no_grad()
def neighbour_correlations(video: torch.Tensor, detrend: bool = True) -> torch.Tensor:
    """(8, H, W) Pearson correlation of every pixel trace with its 8 neighbours (NaN off-image)."""
    v = remove_global_trend(video) if detrend else video.float()
    z = v - v.mean(0, keepdim=True)
    z = z / z.norm(dim=0, keepdim=True).clamp(min=1e-12)
    T, H, W = z.shape
    out = torch.full((8, H, W), float("nan"), device=z.device)
    for i, (dy, dx) in enumerate(SHIFTS):
        ya, yb = max(0, -dy), H - max(0, dy)
        xa, xb = max(0, -dx), W - max(0, dx)
        out[i, ya:yb, xa:xb] = (z[:, ya:yb, xa:xb] * z[:, ya + dy:yb + dy, xa + dx:xb + dx]).sum(0)
    return out


@torch.no_grad()
def corr_map(video: torch.Tensor, detrend: bool = True) -> torch.Tensor:
    """(H, W) mean correlation with the 8 neighbours: the classical CLIM `corrMap`."""
    return torch.nanmean(neighbour_correlations(video, detrend), dim=0)
