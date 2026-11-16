"""CLIM-DL network: raw (x, y, t) stack -> maps. One class, configured for model A or model B.

  video (B, T, H, W)
    -> normalise (per movie)                                   normalise.py
    -> temporal stem: Conv3d over `t_stride` frames (learned, no frames skipped)
    -> if more than `max_steps` steps: average stem features over groups of steps
    -> bidirectional ConvLSTM, mean + max over all steps       convlstm.py
    -> concat [LSTM pooling, mean/std of stem features, log-mean image, temporal std,
               (optional) neighbour correlations]
    -> decoder (convs | unet) -> heads                          decoders.py

Model A: heads = semantic + boundary (x4) + corr_sr (x4).
Model B: heads = semantic + embedding.
Works for any T >= t_stride and any H, W. Size (hidden, layers, widths, max_steps) is configuration.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .convlstm import BiConvLSTM
from .corr_frontend import CorrAccumulator
from .decoders import HiResHead, make_decoder
from .normalise import apply_norm, compute_stats

VERSION = 1

DEFAULTS = dict(
    heads=("semantic", "boundary", "corr_sr"),
    temporal="convlstm",        # convlstm | none (statistics of the stem only)
    stem_channels=16, t_stride=4,
    hidden=32, lstm_layers=2, bidirectional=True,
    max_steps=64,               # None = one ConvLSTM step per t_stride frames, whatever T is
    chunk_steps=8, tbptt_chunks=None, chunk_frames=128,
    decoder="convs", width=48,
    corr_input=False, corr_radius=2, corr_bins=(1, 4),
    hr_scale=4, semantic_scale=1,   # semantic_scale = hr_scale puts the semantic head on the hi-res grid
    emb_dim=16, emb_scale=1, detrend=True,
)


class ClimNet(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        c = self.cfg = {**DEFAULTS, **cfg}
        c["heads"], c["corr_bins"] = tuple(c["heads"]), tuple(c["corr_bins"])
        cs = c["stem_channels"]
        self.stem = nn.Sequential(
            nn.Conv3d(1, cs, (c["t_stride"], 3, 3), stride=(c["t_stride"], 1, 1), padding=(0, 1, 1)), nn.GELU(),
            nn.Conv3d(cs, cs, 1), nn.GELU())
        cin = 2 * cs + 2
        self.lstm = None
        if c["temporal"] == "convlstm":
            self.lstm = BiConvLSTM(cs, c["hidden"], c["lstm_layers"], bidirectional=c["bidirectional"],
                                   chunk_steps=c["chunk_steps"], tbptt_chunks=c["tbptt_chunks"])
            cin += self.lstm.out_channels
        elif c["temporal"] != "none":
            raise ValueError(f"unknown temporal encoder '{c['temporal']}'")
        if c["corr_input"]:
            cin += CorrAccumulator(c["corr_radius"], c["corr_bins"]).channels
        w = c["width"]
        self.decoder = make_decoder(c["decoder"], cin, w)
        self.heads = nn.ModuleDict()
        hr = [h for h in ("boundary", "corr_sr") if h in c["heads"]]
        self._sem_hr = "semantic" in c["heads"] and c["semantic_scale"] > 1
        if self._sem_hr and c["semantic_scale"] != c["hr_scale"]:
            raise ValueError("semantic_scale must be 1 or equal to hr_scale")
        if "semantic" in c["heads"] and not self._sem_hr:
            self.heads["semantic"] = nn.Conv2d(w, 3, 1)
        if hr or self._sem_hr:
            self.heads["hires"] = HiResHead(w, len(hr) + 3 * self._sem_hr, c["hr_scale"])
        self._hr = hr
        if "embedding" in c["heads"]:
            self.heads["embedding"] = (nn.Conv2d(w, c["emb_dim"], 1) if c["emb_scale"] == 1
                                       else HiResHead(w, c["emb_dim"], c["emb_scale"]))
        if "ntraps" in c["heads"]:
            self.heads["ntraps"] = nn.Conv2d(w, 2, 1)

    # ---- temporal stem on one block of frames -------------------------------------------------
    def _stem_block(self, x: torch.Tensor, gs: int):
        f = self.stem(x.unsqueeze(1))                               # (B, C, n * gs, H, W)
        B, C, S, H, W = f.shape
        return f.reshape(B, C, S // gs, gs, H, W).mean(3), f.sum(2), (f * f).sum(2)

    def step_plan(self, T: int, max_steps: int | None = -1) -> tuple[int, int, int]:
        """(frames per ConvLSTM step, number of steps, frames used). A tail shorter than one step is dropped."""
        kt = self.cfg["t_stride"]
        ms = self.cfg["max_steps"] if max_steps == -1 else max_steps
        S = max(T // kt, 1)
        gs = max(1, math.ceil(S / ms)) if ms else 1
        return kt * gs, S // gs, (S // gs) * kt * gs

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
        seq, fsum, fsq = [], 0.0, 0.0
        ckpt = self.training and torch.is_grad_enabled()
        for s0 in range(0, n, nb):
            x = apply_norm(video[:, s0 * f:min(s0 + nb, n) * f], stats, s0 * f)
            if acc is not None:
                acc.update(x)
            p, a, b = (checkpoint(self._stem_block, x, gs, use_reentrant=False) if ckpt else self._stem_block(x, gs))
            seq.append(p if self.lstm is not None else None)
            fsum, fsq = fsum + a, fsq + b
        S = n * gs
        mean = fsum / S
        feats = [mean, (fsq / S - mean * mean).clamp(min=0).add(1e-6).sqrt(), stats["static"].to(mean.dtype)]
        if self.lstm is not None:
            feats.append(self.lstm(torch.cat(seq, 2).transpose(1, 2)))
        if acc is not None:
            feats.append(acc.result().to(mean.dtype))
        z = self.decoder(torch.cat(feats, 1))
        out = {}
        if "semantic" in self.heads:
            out["semantic"] = self.heads["semantic"](z)
        if "hires" in self.heads:
            h = self.heads["hires"](z)
            for i, k in enumerate(self._hr):
                out[k] = torch.sigmoid(h[:, i:i + 1]) if k == "corr_sr" else h[:, i:i + 1]
            if self._sem_hr:
                out["semantic"] = h[:, len(self._hr):]
        if "embedding" in self.heads:
            out["embedding"] = self.heads["embedding"](z)
        if "ntraps" in self.heads:
            out["ntraps"] = self.heads["ntraps"](z)
        return out

    # ---- persistence (config + weights + version, as the original SaveableModel) -------------------
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str | Path, **extra) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.cfg.items()}
        torch.save(dict(model_type="ClimNet", version=VERSION, config=cfg, state_dict=self.state_dict(), **extra), path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "ClimNet":
        d = torch.load(path, map_location=device, weights_only=True)
        if d.get("model_type") != "ClimNet" or d.get("version", 0) > VERSION:
            raise ValueError(f"{path}: not a ClimNet checkpoint of version <= {VERSION}")
        model = cls(**d["config"])
        model.load_state_dict(d["state_dict"])
        return model.to(device)


def build_model(cfg: dict) -> ClimNet:
    """cfg: the `model` section of a YAML config."""
    return ClimNet(**cfg)
