"""Input normalisation, identical in training and inference.

x = (v - a * g(t)) / s   with  g(t) the spatial mean of frame t (common-mode trend, as CLIM's
`deconvolveFromMean`), a = mean_t(v) / mean_t(g) per pixel (so x has zero temporal mean), and s ONE
robust noise scale per movie (MAD of temporal differences). No per-pixel z-score: background stays
small. Everything is computed in time chunks so that long, large movies fit in memory.
"""
from __future__ import annotations

import torch

CLAMP = 30.0


@torch.no_grad()
def compute_stats(video: torch.Tensor, chunk: int = 256, detrend: bool = True) -> dict:
    """video (B, T, H, W), any dtype. Returns mu, a (B,1,H,W), g (B,T), s (B,1,1,1), static (B,2,H,W)."""
    B, T, H, W = video.shape
    dev = video.device
    mu = torch.zeros(B, H, W, device=dev, dtype=torch.float64)
    g = torch.empty(B, T, device=dev)
    for t0 in range(0, T, chunk):
        v = video[:, t0:t0 + chunk].float()
        mu += v.sum(1)
        g[:, t0:t0 + chunk] = v.mean((2, 3))
    mu = (mu / T).float().unsqueeze(1)
    if detrend:
        a = mu / g.mean(1).clamp(min=1e-6).view(B, 1, 1, 1)
    else:
        a, g = mu, torch.ones_like(g)
    ps = max(1, H // 32)
    ex2 = torch.zeros(B, H, W, device=dev, dtype=torch.float64)
    diffs, last = [], None
    for t0 in range(0, T, chunk):
        x = video[:, t0:t0 + chunk].float() - a * g[:, t0:t0 + chunk, None, None]
        ex2 += (x.double() ** 2).sum(1)
        sub = x[:, :, ::ps, ::ps]
        if last is not None:
            sub = torch.cat([last, sub], 1)
        diffs.append((sub[:, 1:] - sub[:, :-1]).abs().reshape(B, -1))
        last = sub[:, -1:]
    d = torch.cat(diffs, 1)
    s = (1.4826 * d.median(1).values / 2 ** 0.5).clamp(min=1e-6).view(B, 1, 1, 1)
    std = (ex2 / T).float().sqrt().unsqueeze(1) / s                    # temporal std in noise units
    m = mu - mu.amin((2, 3), keepdim=True)                               # camera offset removed
    static = torch.cat([torch.log1p(m / s) / 4, torch.log(std.clamp(min=1e-3)).clamp(-3, 5) / 2], 1)
    return dict(mu=mu, a=a, g=g, s=s, static=static, std=std)


def apply_norm(frames: torch.Tensor, stats: dict, t0: int) -> torch.Tensor:
    """frames = video[:, t0:t0+n] -> normalised float (B, n, H, W)."""
    n = frames.shape[1]
    x = (frames.float() - stats["a"] * stats["g"][:, t0:t0 + n, None, None]) / stats["s"]
    return x.clamp(-CLAMP, CLAMP)


@torch.no_grad()
def normalise(video: torch.Tensor, detrend: bool = True):
    """Convenience for short movies: returns (x (B,T,H,W), static (B,2,H,W))."""
    st = compute_stats(video, detrend=detrend)
    return apply_norm(video, st, 0), st["static"]
