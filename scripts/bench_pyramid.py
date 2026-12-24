"""Training speed and peak GPU memory of control A vs the pyramid ConvLSTM (run on Colab, L4 / A100).

  python scripts/bench_pyramid.py                       # control A, pyramid small, pyramid large
  python scripts/bench_pyramid.py --configs configs/model_a_large_movie_only.yaml configs/model_pyramid_large.yaml
  python scripts/bench_pyramid.py --tiny --device cpu   # smoke test (seconds, CPU)

Per model, one training step = forward + backward + AdamW step under AMP (fp16), random movies, model only
(no rendering, no validation):
  worst    the biggest batch the loader can produce for each crop size (batch, T at the max_voxels cap):
           seconds per step and peak GPU memory -> does it fit?
  sampled  `--n` batch shapes drawn exactly like RenderLoader (crop size uniform, T log-uniform, batch capped
           by max_pixels, T capped by max_voxels), the same shapes for every model -> expected it/h
  flops    (optional, --flops) GFLOP per forward pass at batch 1, T=256 (64 steps), 128x128
Real training is slower (on-the-fly rendering, EMA, validation): compare the it/h of the models with each
other (ratio to control A), and with control A's real run (a_small_A100_v1: ~2 340 it/h on an A100).
Defaults are the reference budget: batch 16, max_pixels 3.2e5, max_voxels 1e8.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clim_dl.models import build_model  # noqa: E402
from clim_dl.sim.scene import load_config, log_uniform  # noqa: E402

DEFAULT_CONFIGS = ["configs/model_a_movie_only.yaml", "configs/model_pyramid_small.yaml",
                   "configs/model_pyramid_large.yaml"]


def batch_shapes(rc: dict, bs0: int, max_pixels: float, max_voxels: float, n: int, seed: int = 0) -> list:
    """(batch, T, H) like clim_dl.data.dataset.RenderLoader (curriculum ignored)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        H = int(rng.choice(rc["crop_sizes"]))
        T = int(round(log_uniform(rng, *rc["n_frames"])))
        bs = max(1, min(bs0, int(max_pixels / (H * H)))) if max_pixels else bs0
        T = max(rc["n_frames"][0], min(T, int(max_voxels / (bs * H * H))))
        out.append((bs, T, H))
    return out


def worst_shapes(rc: dict, bs0: int, max_pixels: float, max_voxels: float) -> list:
    out = []
    for H in sorted(set(rc["crop_sizes"])):
        bs = max(1, min(bs0, int(max_pixels / (H * H)))) if max_pixels else bs0
        out.append((bs, max(rc["n_frames"][0], min(rc["n_frames"][1], int(max_voxels / (bs * H * H)))), H))
    return out


class Stepper:
    def __init__(self, cfg_model: dict, dev: str, amp: bool):
        self.model = build_model(cfg_model).to(dev).train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.dev, self.amp = dev, amp and dev == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=self.amp)

    def __call__(self, bs: int, T: int, H: int) -> tuple[float, float]:
        """One training step; returns (seconds, peak GB allocated)."""
        dev = self.dev
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        video = torch.rand(bs, T, H, H, device=dev) * 50 + 500
        t0 = time.perf_counter()
        with torch.autocast(dev, dtype=torch.float16, enabled=self.amp):
            out = self.model(video)
        loss = sum(v.float().mean() for v in out.values())
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")
        return dt, peak


def gflops(cfg_model: dict, T: int, H: int) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    m = build_model(cfg_model).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.rand(1, T, H, H) * 50 + 500)
    return fc.get_total_flops() / 1e9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS)
    ap.add_argument("--scenarios", default="configs/scenarios.yaml", help="crop_sizes and n_frames of the loader")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_pixels", type=float, default=3.2e5)
    ap.add_argument("--max_voxels", type=float, default=1e8)
    ap.add_argument("--n", type=int, default=30, help="sampled batch shapes per model")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--flops", action="store_true", help="also GFLOP per forward (CPU-friendly)")
    ap.add_argument("--tiny", action="store_true", help="smoke test: tiny crops/frames/batch")
    ap.add_argument("--out", default="bench_pyramid.csv")
    a = ap.parse_args()
    rc = dict(load_config(a.scenarios)["render"])
    if a.tiny:
        rc.update(crop_sizes=[24, 32], n_frames=[8, 40])
        a.batch, a.max_pixels, a.max_voxels, a.n = 2, 2 * 32 * 32, 2 * 32 * 32 * 40, 3
    dev = a.device
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"device {gpu} | batch {a.batch}, max_pixels {a.max_pixels:.3g}, max_voxels {a.max_voxels:.3g} | "
          f"crops {rc['crop_sizes']}, frames {rc['n_frames']}")
    shapes = batch_shapes(rc, a.batch, a.max_pixels, a.max_voxels, a.n)
    rows, worst_rows = [], []
    for path in a.configs:
        cfg = load_config(path)
        name = Path(path).stem
        st = Stepper(cfg["model"], dev, not a.no_amp)
        n_par = sum(p.numel() for p in st.model.parameters())
        st(*shapes[0])                                                       # warm-up (cuDNN autotune, allocator)
        for bs, T, H in worst_shapes(rc, a.batch, a.max_pixels, a.max_voxels):
            try:
                dt, peak = min(st(bs, T, H) for _ in range(2))
            except torch.cuda.OutOfMemoryError:
                dt, peak = float("nan"), float("inf")
            worst_rows.append(dict(model=name, H=H, batch=bs, T=T, s_per_step=round(dt, 3), peak_GB=round(peak, 2)))
        times, peaks = [], []
        for bs, T, H in shapes:
            try:
                dt, peak = st(bs, T, H)
            except torch.cuda.OutOfMemoryError:
                dt, peak = float("nan"), float("inf")
            times.append(dt)
            peaks.append(peak)
        r = dict(model=name, type=cfg["model"].get("type", "climnet"), params_M=round(n_par / 1e6, 3),
                 s_per_step=round(float(np.nanmean(times)), 3), it_per_h=round(3600 / float(np.nanmean(times))),
                 peak_GB=round(float(np.nanmax(peaks)), 2) if dev == "cuda" else float("nan"),
                 worst_peak_GB=max(w["peak_GB"] for w in worst_rows if w["model"] == name),
                 worst_s_per_step=max(w["s_per_step"] for w in worst_rows if w["model"] == name))
        if a.flops:
            r["GFLOP_fwd_T256_128px"] = round(gflops(cfg["model"], 40 if a.tiny else 256, 32 if a.tiny else 128), 2)
        rows.append(r)
        del st
        if dev == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    ref = df["it_per_h"].iloc[0]
    df["time_vs_first"] = (ref / df["it_per_h"]).round(2)
    wd = pd.DataFrame(worst_rows)
    pd.set_option("display.width", 200)
    print("\nWorst batch per crop size (fits if peak_GB < ~95 % of the GPU memory):")
    print(wd.to_string(index=False))
    print(f"\nExpected training speed over {a.n} loader-like batch shapes (model only; time_vs_first = cost "
          f"relative to {df['model'].iloc[0]}):")
    print(df.to_string(index=False))
    df.to_csv(a.out, index=False)
    wd.to_csv(Path(a.out).with_name(Path(a.out).stem + "_worst.csv"), index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
