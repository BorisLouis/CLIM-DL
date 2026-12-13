"""Export example training movies in readable formats (for inspection and presentations).

Renders N scenes per scenario from the TRAIN scene bank with the same on-the-fly renderer and the
same random render settings as training (crop size, frames, PSF, noise, ...). Per sample it writes
  <scenario>_<k>_movie.tif         raw movie, uint16, (T, H, W) ImageJ stack (open in Fiji/ImageJ)
  <scenario>_<k>_movie.gif         contrast-stretched preview of the first frames
  <scenario>_<k>_gt_clusters.tif   GT instance map on the camera grid (0 background, -1 ignored)
  <scenario>_<k>_gt_clusters_x4.tif   GT instance map on the x4 grid
  <scenario>_<k>_panel.png         mean | std | classical corrMap | GT | GT corr | traces
  <scenario>_<k>_info.json         render settings and counts
plus <scenario>/overview.png and README.md (table of all samples).

  python scripts/export_examples.py --n 5          # -> CLIM_DATA_DIR/examples/train_<date>/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

from clim_dl import data_dir
from clim_dl.data.bank import SceneBank
from clim_dl.sim.render import render, sample_render_params
from clim_dl.viz import save_gif, save_panel

KEYS = ("scene_scenario", "H", "T", "time_bin", "sigma", "d_fwhm", "fsnr_target", "fsnr_median", "emccd",
        "mean_photons", "n_instances", "n_ignored", "n_static")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5, help="samples per scenario")
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gif-frames", type=int, default=150)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out or data_dir() / "examples" / f"{a.split}_{time.strftime('%Y-%m-%d')}")
    bank = SceneBank(data_dir(), a.split)
    rng = np.random.default_rng(a.seed)
    rows = []
    for scen, df in bank.manifest.groupby("scenario", sort=True):
        d = out / scen
        d.mkdir(parents=True, exist_ok=True)
        samples = []
        for k, i in enumerate(rng.choice(df.index.to_numpy(), min(a.n, len(df)), replace=False)):
            sc = bank.load(int(i))
            s = render(sc, sample_render_params(sc, bank.cfg, rng), bank.cfg, device=dev)
            s.meta["sample_id"] = f"{scen}_{k}"
            stem = d / f"{scen}_{k}"
            video = s.video.cpu().numpy()
            tifffile.imwrite(f"{stem}_movie.tif", video, imagej=True, metadata={"axes": "TYX"})
            save_gif(s.video, f"{stem}_movie.gif", n_frames=a.gif_frames, max_px=384)
            for key, suf in (("instance", ""), ("instance_hr", "_x4")):
                tifffile.imwrite(f"{stem}_gt_clusters{suf}.tif", s.gt[key].cpu().numpy().astype(np.int16))
            save_panel([s], f"{stem}_panel.png", dpi=90)
            info = {k: s.meta.get(k) for k in KEYS} | {"scene_index": int(i), "scene_file": bank.manifest.loc[i, "path"],
                                                       "movie_dtype": str(video.dtype)}
            Path(f"{stem}_info.json").write_text(json.dumps(info, indent=1, default=float))
            rows.append({"file": f"{scen}/{scen}_{k}"} | {k: info[k] for k in KEYS[1:]})
            samples.append(s)
            print(f"{scen}_{k}: H={s.meta['H']} T={s.meta['T']} inst={s.meta['n_instances']}", flush=True)
        save_panel(samples, d / "overview.png", dpi=80)
    import pandas as pd
    tab = pd.DataFrame(rows).round(2)
    (out / "README.md").write_text(
        f"# Example training movies ({a.split} scene bank, on-the-fly renderer)\n\n"
        f"Made {time.strftime('%Y-%m-%d')} by `scripts/export_examples.py --n {a.n} --seed {a.seed}`.\n"
        "Movies are raw camera counts (uint16 TIF, open in Fiji). GT cluster maps: 0 = background, "
        "-1 = ignored (too weak / too small), k > 0 = cluster k. `_x4` = 4x finer grid.\n\n"
        + tab.to_markdown(index=False) + "\n", encoding="utf-8")
    print("written to", out)


if __name__ == "__main__":
    main()
