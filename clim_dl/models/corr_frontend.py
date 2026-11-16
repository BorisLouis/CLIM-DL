"""Correlation front-end (optional network input, also used by the training-free baselines).

Pearson correlation of every pixel trace with all neighbours in a (2r+1)^2 window, at several
temporal bin sizes. Accumulated over time chunks, so the cost is O(T * H * W * window) and the
output does not depend on T. Input traces must already have zero temporal mean (see normalise.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def shifts(r: int) -> list[tuple[int, int]]:
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if (dy, dx) != (0, 0)]


class CorrAccumulator:
    def __init__(self, r: int = 2, bins: tuple[int, ...] = (1, 4)):
        self.r, self.bins, self.sh = r, tuple(bins), shifts(r)
        self.xy = self.xx = None

    @property
    def channels(self) -> int:
        return len(self.sh) * len(self.bins)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """x (B, n, H, W) with n a multiple of every bin size (a remainder is dropped)."""
        B, n, H, W = x.shape
        r = self.r
        if self.xy is None:
            self.xy = torch.zeros(B, len(self.bins), len(self.sh), H, W, device=x.device)
            self.xx = torch.zeros(B, len(self.bins), H, W, device=x.device)
        for bi, b in enumerate(self.bins):
            xb = x if b == 1 else x[:, :(n // b) * b].reshape(B, n // b, b, H, W).sum(2)
            if xb.shape[1] == 0:
                continue
            xp = F.pad(xb, (r, r, r, r))
            self.xx[:, bi] += (xb * xb).sum(1)
            for si, (dy, dx) in enumerate(self.sh):
                self.xy[:, bi, si] += (xb * xp[:, :, r + dy:r + dy + H, r + dx:r + dx + W]).sum(1)

    @torch.no_grad()
    def result(self) -> torch.Tensor:
        """(B, bins * shifts, H, W); 0 where the neighbour is outside the image."""
        B, nb, ns, H, W = self.xy.shape
        r = self.r
        nrm = self.xx.clamp(min=1e-12).sqrt()
        npad = F.pad(nrm, (r, r, r, r))
        out = torch.empty_like(self.xy)
        for si, (dy, dx) in enumerate(self.sh):
            out[:, :, si] = self.xy[:, :, si] / (nrm * npad[:, :, r + dy:r + dy + H, r + dx:r + dx + W]).clamp(min=1e-12)
        return out.reshape(B, nb * ns, H, W)


@torch.no_grad()
def corr_features(x: torch.Tensor, r: int = 2, bins: tuple[int, ...] = (1, 4), chunk: int = 256) -> torch.Tensor:
    acc = CorrAccumulator(r, bins)
    step = max(chunk // max(bins), 1) * max(bins)
    for t0 in range(0, x.shape[1], step):
        acc.update(x[:, t0:t0 + step])
    return acc.result()
