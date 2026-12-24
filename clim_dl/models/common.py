"""Helpers shared by the model types added after ClimNet (ClimNetMovie, PyramidNet)."""
from __future__ import annotations

import math
from pathlib import Path

import torch


def step_plan(T: int, t_stride: int, max_steps: int | None) -> tuple[int, int, int]:
    """Same rule as ClimNet.step_plan: (frames per step, number of steps, frames used)."""
    S = max(T // t_stride, 1)
    gs = max(1, math.ceil(S / max_steps)) if max_steps else 1
    return t_stride * gs, S // gs, (S // gs) * t_stride * gs


def save_checkpoint(model, path: str | Path, model_type: str, version: int, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in model.cfg.items()}
    torch.save(dict(model_type=model_type, version=version, config=cfg, state_dict=model.state_dict(), **extra), path)


def load_checkpoint(cls, path: str | Path, model_type: str, version: int, device: str = "cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d.get("model_type") != model_type or d.get("version", 0) > version:
        raise ValueError(f"{path}: not a {model_type} checkpoint of version <= {version}")
    model = cls(**d["config"])
    model.load_state_dict(d["state_dict"])
    return model.to(device)
