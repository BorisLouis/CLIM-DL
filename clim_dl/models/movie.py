"""Control model: the ClimNet ConvLSTM, fed with the movie only (`type: climnet_movie`).

Identical to ClimNet (model A) in normalisation, temporal stem, bidirectional ConvLSTM, decoder and
heads, except that the decoder sees ONLY the ConvLSTM pooling (+ correlations if `corr_input`):
no static maps (log-mean / log-std image) and no mean/std of the stem features. The semantic head
has `semantic_classes` outputs (2 = static grains merged into background, 3 = as ClimNet).

Used as control A (small preset) and control B (large_convs preset) for the pyramid ConvLSTM, so that
a gain of the pyramid is not confounded with removing the static inputs. ClimNet itself is not changed.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .common import load_checkpoint, save_checkpoint
from .corr_frontend import CorrAccumulator
from .decoders import HiResHead, make_decoder
from .net import ClimNet
from .normalise import apply_norm, compute_stats

VERSION = 1
MODEL_TYPE = "ClimNetMovie"


class ClimNetMovie(ClimNet):
    def __init__(self, **cfg):
        cfg = dict(cfg)
        typ = cfg.pop("type", "climnet_movie")
        if typ != "climnet_movie":
            raise ValueError(f"ClimNetMovie got type '{typ}'")
        k = int(cfg.pop("semantic_classes", 2))
        if k not in (2, 3):
            raise ValueError("semantic_classes must be 2 or 3")
        super().__init__(**cfg)
        c = self.cfg
        if self.lstm is None:
            raise ValueError("ClimNetMovie needs temporal: convlstm (without it the decoder has no input)")
        c["type"], c["semantic_classes"] = "climnet_movie", k
        cin = self.lstm.out_channels
        if c["corr_input"]:
            cin += CorrAccumulator(c["corr_radius"], c["corr_bins"]).channels
        w = c["width"]
        self.decoder = make_decoder(c["decoder"], cin, w)            # only the input width differs from ClimNet
        if "semantic" in self.heads:
            self.heads["semantic"] = nn.Conv2d(w, k, 1)
        if "hires" in self.heads:
            self.heads["hires"] = HiResHead(w, len(self._hr) + k * self._sem_hr, c["hr_scale"])

    def forward(self, video: torch.Tensor, max_steps: int | None = -1) -> dict:
        c = self.cfg
        B, T, H, W = video.shape
        if T < c["t_stride"]:
            raise ValueError(f"need at least {c['t_stride']} frames, got {T}")
        f, n, _ = self.step_plan(T, max_steps)
        gs = f // c["t_stride"]
        stats = compute_stats(video[:, :n * f], detrend=c["detrend"])
        acc = CorrAccumulator(c["corr_radius"], c["corr_bins"]) if c["corr_input"] else None
        nb = max(1, c["chunk_frames"] // f)
        seq = []
        ckpt = self.training and torch.is_grad_enabled()
        for s0 in range(0, n, nb):
            x = apply_norm(video[:, s0 * f:min(s0 + nb, n) * f], stats, s0 * f)
            if acc is not None:
                acc.update(x)
            p = checkpoint(self._stem_block, x, gs, use_reentrant=False) if ckpt else self._stem_block(x, gs)
            seq.append(p[0])
        feats = [self.lstm(torch.cat(seq, 2).transpose(1, 2))]           # movie only: no static / stem statistics
        if acc is not None:
            feats.append(acc.result().to(feats[0].dtype))
        z = self.decoder(torch.cat(feats, 1))
        out = {}
        if "semantic" in self.heads:
            out["semantic"] = self.heads["semantic"](z)
        if "hires" in self.heads:
            h = self.heads["hires"](z)
            for i, key in enumerate(self._hr):
                out[key] = torch.sigmoid(h[:, i:i + 1]) if key == "corr_sr" else h[:, i:i + 1]
            if self._sem_hr:
                out["semantic"] = h[:, len(self._hr):]
        if "embedding" in self.heads:
            out["embedding"] = self.heads["embedding"](z)
        if "ntraps" in self.heads:
            out["ntraps"] = self.heads["ntraps"](z)
        return out

    def save(self, path: str | Path, **extra) -> None:
        save_checkpoint(self, path, MODEL_TYPE, VERSION, **extra)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "ClimNetMovie":
        return load_checkpoint(cls, path, MODEL_TYPE, VERSION, device)
