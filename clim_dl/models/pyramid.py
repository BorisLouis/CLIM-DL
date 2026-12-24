"""Multi-scale ("pyramid") ConvLSTM, movie only (`type: pyramid`). A separate model; ClimNet is unchanged.

  video (B, T, H, W)
    -> normalise (per movie)                          normalise.py (identical to ClimNet)
    -> temporal stem: Conv3d over t_stride frames     (identical to ClimNet; <= max_steps steps)
    -> zero-pad the normalised movie to a multiple of 2**(levels-1) (cropped again before the heads)
    -> level 1 (full res): bidirectional ConvLSTM over ALL steps -> output sequence
       level l+1 (1/2):    stride-2 3x3 conv on every step of level l's sequence + GroupNorm + GELU,
                           then a bidirectional ConvLSTM over all steps (optionally pairs of steps
                           merged at the coarsest level: `merge_coarsest`)
    -> skip of each level: mean + max over time of its output sequence
    -> decoder: starts at the coarsest skip; per level: nearest x2, concat the same-level skip,
       2 x (Conv3x3-GroupNorm-GELU)
    -> HiResHead -> semantic (x4, `semantic_classes`) / boundary (x4) / corr_sr (x4)

No static maps and no mean/std-of-stem-features shortcut anywhere: the movie is the only input.
`hidden`, `layers` and `widths` take one value per level (or one int for all levels).
"""
from __future__ import annotations

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .common import load_checkpoint, save_checkpoint, step_plan
from .convlstm import ConvLSTMCell, _chunk_seq
from .decoders import HiResHead
from .normalise import apply_norm, compute_stats

VERSION = 1
MODEL_TYPE = "PyramidNet"

DEFAULTS = dict(
    type="pyramid",
    heads=("semantic", "boundary", "corr_sr"),
    semantic_classes=2,          # 2 = static grains merged into background; 3 = background / fluctuating / static
    stem_channels=16, t_stride=4,
    max_steps=64,                # ConvLSTM steps (longer movies are averaged in feature space, as ClimNet)
    chunk_frames=128,
    levels=3,
    hidden=(32, 32, 32),         # ConvLSTM hidden channels per level (per direction)
    layers=(2, 1, 1),            # ConvLSTM layers per level
    widths=(48, 48, 48),         # decoder width per level; widths[0] feeds the heads
    bidirectional=True,
    merge_coarsest=False,        # average pairs of steps before the coarsest ConvLSTM
    chunk_steps=8, tbptt_chunks=None,
    hr_scale=4, semantic_scale=4,
    detrend=True,
)
HEADS = ("semantic", "boundary", "corr_sr")


def _per_level(v, n: int, name: str) -> tuple:
    v = (v,) * n if isinstance(v, int) else tuple(v)
    if len(v) != n:
        raise ValueError(f"`{name}` needs one value per level ({n}), got {list(v)}")
    return tuple(int(x) for x in v)


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, c), c)          # = GroupNorm(8, c) of decoders.block for widths divisible by 8


def conv_block(cin: int, cout: int) -> nn.Sequential:
    """(Conv3x3 - GroupNorm - GELU) x 2, as decoders.block."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), _gn(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1), _gn(cout), nn.GELU())


class SeqBiConvLSTM(nn.Module):
    """(B, S, C, H, W) -> full output sequence (B, S, dirs * hidden, H, W). Same cell and chunked
    gradient checkpointing as convlstm.BiConvLSTM, but every layer (also the last) returns its sequence."""

    def __init__(self, cin: int, hidden: int, layers: int, bidirectional: bool = True, chunk_steps: int = 8,
                 tbptt_chunks: int | None = None):
        super().__init__()
        self.hidden, self.dirs = hidden, 2 if bidirectional else 1
        self.chunk_steps, self.tbptt_chunks = chunk_steps, tbptt_chunks
        self.cells = nn.ModuleList(
            nn.ModuleList(ConvLSTMCell(cin if i == 0 else hidden * self.dirs, hidden) for _ in range(self.dirs))
            for i in range(layers))
        self.out_channels = self.dirs * hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _, H, W = x.shape
        starts = list(range(0, S, self.chunk_steps))
        ckpt = self.training and torch.is_grad_enabled()
        for cells in self.cells:
            per_dir = []
            for d, cell in enumerate(cells):
                rev = d == 1
                h = x.new_zeros(B, self.hidden, H, W)
                c = torch.zeros_like(h)
                outs = {}
                for k, t0 in enumerate(reversed(starts) if rev else starts):
                    if self.tbptt_chunks and k and k % self.tbptt_chunks == 0:
                        h, c = h.detach(), c.detach()
                    xc = x[:, t0:t0 + self.chunk_steps]
                    fn = partial(_chunk_seq, cell, rev)
                    outs[t0], h, c = checkpoint(fn, xc, h, c, use_reentrant=False) if ckpt else fn(xc, h, c)
                per_dir.append(torch.cat([outs[t0] for t0 in starts], 1))
            x = torch.cat(per_dir, 2)
        return x


class Down(nn.Module):
    """Stride-2 3x3 conv + GroupNorm + GELU, applied independently to every step of a sequence."""

    def __init__(self, cin: int, cout: int, chunk_steps: int = 8):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1), _gn(cout), nn.GELU())
        self.chunk_steps = chunk_steps

    def _fn(self, x):
        B, S, C, H, W = x.shape
        y = self.net(x.reshape(B * S, C, H, W))
        return y.reshape(B, S, *y.shape[1:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ckpt = self.training and torch.is_grad_enabled()
        out = [checkpoint(self._fn, x[:, t0:t0 + self.chunk_steps], use_reentrant=False) if ckpt
               else self._fn(x[:, t0:t0 + self.chunk_steps]) for t0 in range(0, x.shape[1], self.chunk_steps)]
        return torch.cat(out, 1)


class PyramidNet(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        c = self.cfg = {**DEFAULTS, **cfg}
        if c["type"] != "pyramid":
            raise ValueError(f"PyramidNet got type '{c['type']}'")
        L = c["levels"] = int(c["levels"])
        if L < 1:
            raise ValueError("levels must be >= 1")
        c["heads"] = tuple(c["heads"])
        if set(c["heads"]) - set(HEADS):
            raise ValueError(f"PyramidNet supports the heads {HEADS}, got {c['heads']}")
        for k in ("hidden", "layers", "widths"):
            c[k] = _per_level(c[k], L, k)
        k_sem = c["semantic_classes"] = int(c["semantic_classes"])
        if k_sem not in (2, 3):
            raise ValueError("semantic_classes must be 2 or 3")
        cs = c["stem_channels"]
        self.stem = nn.Sequential(
            nn.Conv3d(1, cs, (c["t_stride"], 3, 3), stride=(c["t_stride"], 1, 1), padding=(0, 1, 1)), nn.GELU(),
            nn.Conv3d(cs, cs, 1), nn.GELU())
        self.lstms, self.downs = nn.ModuleList(), nn.ModuleList()
        cin = cs
        for i in range(L):
            if i > 0:
                self.downs.append(Down(self.lstms[-1].out_channels, c["hidden"][i], c["chunk_steps"]))
                cin = c["hidden"][i]
            self.lstms.append(SeqBiConvLSTM(cin, c["hidden"][i], c["layers"][i], c["bidirectional"],
                                            c["chunk_steps"], c["tbptt_chunks"]))
        skip = [2 * m.out_channels for m in self.lstms]                       # mean + max over time
        w = c["widths"]
        self.dec = nn.ModuleList(conv_block(skip[i] + (w[i + 1] if i < L - 1 else 0), w[i]) for i in range(L))
        self._hr = [h for h in ("boundary", "corr_sr") if h in c["heads"]]
        self._sem_hr = "semantic" in c["heads"] and c["semantic_scale"] > 1
        if self._sem_hr and c["semantic_scale"] != c["hr_scale"]:
            raise ValueError("semantic_scale must be 1 or equal to hr_scale")
        self.heads = nn.ModuleDict()
        if "semantic" in c["heads"] and not self._sem_hr:
            self.heads["semantic"] = nn.Conv2d(w[0], k_sem, 1)
        if self._hr or self._sem_hr:
            self.heads["hires"] = HiResHead(w[0], len(self._hr) + k_sem * self._sem_hr, c["hr_scale"])

    def _stem_block(self, x: torch.Tensor, gs: int) -> torch.Tensor:
        f = self.stem(x.unsqueeze(1))                                        # (B, C, n * gs, H, W)
        B, C, S, H, W = f.shape
        return f.reshape(B, C, S // gs, gs, H, W).mean(3)

    def step_plan(self, T: int, max_steps: int | None = -1) -> tuple[int, int, int]:
        return step_plan(T, self.cfg["t_stride"], self.cfg["max_steps"] if max_steps == -1 else max_steps)

    def forward(self, video: torch.Tensor, max_steps: int | None = -1) -> dict:
        c = self.cfg
        B, T, H, W = video.shape
        if T < c["t_stride"]:
            raise ValueError(f"need at least {c['t_stride']} frames, got {T}")
        f, n, _ = self.step_plan(T, max_steps)
        gs = f // c["t_stride"]
        stats = compute_stats(video[:, :n * f], detrend=c["detrend"])
        m = 2 ** (c["levels"] - 1)
        ph, pw = (-H) % m, (-W) % m
        nb = max(1, c["chunk_frames"] // f)
        ckpt = self.training and torch.is_grad_enabled()
        seq = []
        for s0 in range(0, n, nb):
            x = apply_norm(video[:, s0 * f:min(s0 + nb, n) * f], stats, s0 * f)
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph))                                 # zero = no fluctuation
            seq.append(checkpoint(self._stem_block, x, gs, use_reentrant=False) if ckpt else self._stem_block(x, gs))
        x = torch.cat(seq, 2).transpose(1, 2)                                # (B, S, C, Hp, Wp)
        skips = []
        for i, lstm in enumerate(self.lstms):
            if i > 0:
                x = self.downs[i - 1](x)
            if i == c["levels"] - 1 and c["merge_coarsest"] and x.shape[1] >= 2:
                S2 = x.shape[1] // 2
                x = x[:, :2 * S2].reshape(B, S2, 2, *x.shape[2:]).mean(2)
            x = lstm(x)
            skips.append(torch.cat([x.mean(1), x.amax(1)], 1))
        z = self.dec[-1](skips[-1])
        for i in range(c["levels"] - 2, -1, -1):
            z = self.dec[i](torch.cat([skips[i], F.interpolate(z, scale_factor=2, mode="nearest")], 1))
        z = z[..., :H, :W]
        out = {}
        if "semantic" in self.heads:
            out["semantic"] = self.heads["semantic"](z)
        if "hires" in self.heads:
            h = self.heads["hires"](z)
            for i, key in enumerate(self._hr):
                out[key] = torch.sigmoid(h[:, i:i + 1]) if key == "corr_sr" else h[:, i:i + 1]
            if self._sem_hr:
                out["semantic"] = h[:, len(self._hr):]
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str | Path, **extra) -> None:
        save_checkpoint(self, path, MODEL_TYPE, VERSION, **extra)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "PyramidNet":
        return load_checkpoint(cls, path, MODEL_TYPE, VERSION, device)
