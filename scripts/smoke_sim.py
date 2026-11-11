"""Tiny smoke test of the simulator: one small sample per scenario, prints one line each."""
import argparse
import time

import numpy as np
import torch

from clim_dl.baselines.corrmap import corr_map
from clim_dl.sim.api import simulate
from clim_dl.sim.scene import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--T", type=int, default=30)
    a = ap.parse_args()
    cfg = load_config()
    cfg["scene"].update(size=512, n_frames=128)
    rng = np.random.default_rng(0)
    for name in cfg["scenarios"]:
        t = time.time()
        s = simulate(cfg, rng, scenario=name, device=a.device, H=a.H, T=a.T, time_bin=1)
        cm = corr_map(s.video)
        m = s.meta
        print(f"{name:16s} {time.time() - t:5.2f}s video {tuple(s.video.shape)} max {int(s.video.int().max()):5d} "
              f"K {m['n_local_domains']:3d} inst {m['n_instances']:3d} ign {m['n_ignored']:3d} "
              f"fSNR {m['fsnr_median']:5.2f}/{m['fsnr_target']:5.2f} d {m['d_fwhm']:5.2f} "
              f"sig {m['sigma']:.2f} corr {float(cm.mean()):.2f} corr_hr {float(s.gt['corr_hr'].mean()):.2f}")
