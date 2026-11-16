"""Spatial decoders and output heads.

Two decoders with the same interface (B, C, H, W) -> (B, width, H, W):
  ConvDecoder  a few conv layers at camera resolution (closest to the original v2 model)
  UNetDecoder  3-level UNet, wider field of view for domains that span many pixels
Heads: `semantic` at camera resolution; `boundary` and `corr_sr` on the xS grid through learned
PixelShuffle x2 stages (only this last stage runs at high resolution); optional `embedding`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(min(8, cout), cout), nn.GELU())


class ConvDecoder(nn.Module):
    def __init__(self, cin: int, width: int = 48, depth: int = 2):
        super().__init__()
        self.net = nn.Sequential(*[block(cin if i == 0 else width, width) for i in range(depth)])

    def forward(self, x):
        return self.net(x)


class UNetDecoder(nn.Module):
    def __init__(self, cin: int, width: int = 48, levels: int = 3):
        super().__init__()
        w = [width * 2 ** i for i in range(levels)]
        self.down = nn.ModuleList([block(cin if i == 0 else w[i - 1], w[i]) for i in range(levels)])
        self.up = nn.ModuleList([block(w[i] + w[i + 1], w[i]) for i in range(levels - 1)])
        self.levels = levels

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** (self.levels - 1)
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for i in range(self.levels - 2, -1, -1):
            x = self.up[i](torch.cat([skips[i], F.interpolate(x, scale_factor=2, mode="nearest")], 1))
        return x[..., :H, :W]


class HiResHead(nn.Module):
    """(B, width, H, W) -> (B, out, sH, sW) with s a power of two."""

    def __init__(self, width: int, out: int, scale: int = 4, mid: int = 32):
        super().__init__()
        n = int(math.log2(scale))
        assert 2 ** n == scale, "scale must be a power of two"
        layers, c = [], width
        for _ in range(n):
            layers += [nn.Conv2d(c, 4 * mid, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),
                       nn.Conv2d(mid, mid, 3, padding=1), nn.GELU()]
            c = mid
        self.net = nn.Sequential(*layers, nn.Conv2d(c, out, 3, padding=1))

    def forward(self, x):
        return self.net(x)


def make_decoder(kind: str, cin: int, width: int) -> nn.Module:
    if kind == "convs":
        return ConvDecoder(cin, width)
    if kind == "unet":
        return UNetDecoder(cin, width)
    raise ValueError(f"unknown decoder '{kind}'")
