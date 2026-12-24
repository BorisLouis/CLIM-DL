"""Model factory. `model.type` in the config picks the class; no `type` = ClimNet (unchanged).

  (none)          ClimNet        model A / model B (net.py)
  climnet_movie   ClimNetMovie   ClimNet fed with the movie only (controls A and B, movie.py)
  pyramid         PyramidNet     multi-scale ConvLSTM, movie only (pyramid.py)
The Colab 3D U-Net (`type: unet3d`) is added by clim_colab.register(), which wraps `build_model`.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .movie import ClimNetMovie
from .net import ClimNet
from .net import build_model as _build_climnet
from .pyramid import PyramidNet

MODEL_TYPES = {"climnet_movie": ClimNetMovie, "pyramid": PyramidNet}
CHECKPOINT_TYPES = {"ClimNet": ClimNet, "ClimNetMovie": ClimNetMovie, "PyramidNet": PyramidNet}


def build_model(cfg: dict):
    """cfg: the `model` section of a YAML config."""
    t = cfg.get("type")
    return MODEL_TYPES[t](**cfg) if t in MODEL_TYPES else _build_climnet(cfg)


def load_model(path: str | Path, device: str = "cpu"):
    """best.pt / last.pt of any clim_dl model type (the Colab UNet3D needs clim_colab.load_model)."""
    kind = torch.load(path, map_location="cpu", weights_only=True).get("model_type")
    if kind not in CHECKPOINT_TYPES:
        raise ValueError(f"{path}: model_type '{kind}' is not a clim_dl model (UNet3D: use clim_colab.load_model)")
    return CHECKPOINT_TYPES[kind].load(path, device)


__all__ = ["ClimNet", "ClimNetMovie", "PyramidNet", "build_model", "load_model"]
