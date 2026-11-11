"""Generate the scene bank and the fixed pre-rendered val/test sets.

  python scripts/make_dataset.py scenes --split train --n 5000 --workers 6
  python scripts/make_dataset.py prerender --split val
  python scripts/make_dataset.py bench            # rendering throughput at 128^2 x 500
Outputs go to CLIM_DATA_DIR. Fixed splits are never overwritten without --force.
"""
import argparse
import json
import time

import numpy as np
import torch

from clim_dl import data_dir
from clim_dl.data.bank import SceneBank, generate_split
from clim_dl.data.dataset import prerender_split
from clim_dl.sim.render import render, sample_render_params
from clim_dl.sim.scene import load_config


def bench(split: str, device: str, n_scenes: int = 24, reps: int = 3):
    bank = SceneBank(data_dir(), split)
    rng = np.random.default_rng(0)
    scenes = [bank.load(int(i)) for i in rng.choice(len(bank), min(n_scenes, len(bank)), replace=False)]
    res = {}
    for gt in ("none", "basic", "full"):
        params = [sample_render_params(s, bank.cfg, rng, H=128, T=500, time_bin=1) for s in scenes]
        render(scenes[0], params[0], bank.cfg, device=device, gt=gt)          # warm-up
        if device == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t = time.time()
        for _ in range(reps):
            for s, p in zip(scenes, params):
                render(s, p, bank.cfg, device=device, gt=gt)
        if device == "cuda":
            torch.cuda.synchronize()
        res[gt] = dict(samples_per_s=round(reps * len(scenes) / (time.time() - t), 2),
                       peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device == "cuda" else None)
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scenes", "prerender", "bench"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = data_dir()
    t0 = time.time()
    if a.cmd == "scenes":
        df = generate_split(load_config(a.config), root, a.split, a.n, a.seed, a.workers, a.force)
        print(f"{a.split}: {len(df)} scenes, {df['bytes'].sum() / 2 ** 30:.2f} GB, {time.time() - t0:.0f} s")
        print(df.groupby("scenario").size().to_string())
    elif a.cmd == "prerender":
        rows = prerender_split(SceneBank(root, a.split), root, a.device, force=a.force, limit=a.limit)
        print(f"{a.split}: {len(rows)} samples, {sum(r['bytes'] for r in rows) / 2 ** 30:.2f} GB, {time.time() - t0:.0f} s")
    else:
        bench(a.split, a.device)
