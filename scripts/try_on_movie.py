"""Minimal test of the trained models on your own movie(s) (.spe or .tif).

  python scripts/try_on_movie.py movie.spe [more.spe | folder] [--a a_4h] [--b b_4h] [--out out_dir]
                                 [--crop y0 y1 x0 x1] [--frames N] [--no-classical]

Runs model A (boundary -> clusters, x4 grid) and model B (embedding -> clusters, camera grid), optionally the
classical CLIM port, and writes per movie into --out:
  <name>_panel.png   mean image | classical CLIM | A clusters | A + watershed | A boundary | B clusters
  <name>_A.tif / <name>_A_ws.tif / <name>_B.tif   integer cluster maps (0 = background)
  <name>_boundary.tif   model A boundary probability (x4 grid)
Raw counts are fine: the network normalises each movie itself. From Spyder use scripts/spyder_try.py.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

from clim_dl import data_dir
from clim_dl.inference.predict import instances_from_outputs
from clim_dl.io_movie import read_movie
from clim_dl.models import load_model
from clim_dl.runs import run_dir
from clim_dl.viz import _stretch, instance_rgb, plt

B_PREDICT = dict(cluster_method="edges", bandwidth=0.6, fill=True, rescue=True)   # model B: embedding edge map, thr 0.6 (val sweep)


def load_models(a="a_4h", b="b_4h", dev=None):
    """Checkpoints <run>/best.pt; run found by name via clim_dl.runs.run_dir. Pass 'none' to skip a model."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    ld = lambda n: load_model(run_dir(n) / "best.pt", dev).eval() if n != "none" else None
    return dict(A=ld(a), B=ld(b), dev=dev)


@torch.no_grad()
def _run(model, video, dev):
    t0 = time.time()
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        out = model(video[None].to(dev))
    out = {k: v.float() for k, v in out.items()}
    if dev == "cuda":
        torch.cuda.synchronize()
    return out, time.time() - t0


def analyse(path, models, out_dir=None, crop=None, frames=None, classical=True, show=False):
    """Run the models on one movie. Returns a dict of numpy maps (+ 'info' text); saves files if out_dir is given."""
    dev = models["dev"]
    v = read_movie(path, frames)
    if crop:
        y0, y1, x0, x1 = crop
        v = v[:, y0:y1, x0:x1]
    v = torch.from_numpy(np.ascontiguousarray(v))
    T, H, W = v.shape
    name = Path(path).stem
    res = dict(mean=v.mean(0).numpy())
    ims, titles, msg = [(_stretch(res["mean"]), dict(cmap="gray"))], ["mean image"], [f"{name}: T={T} {H}x{W}"]
    if classical:
        from clim_dl.baselines.clim import clim_segment
        t0 = time.time()
        res["classical_corrmap"] = clim_segment(v.to(dev))["corr_map"]
        msg.append(f"classical {time.time() - t0:.1f}s")
        ims.append((res["classical_corrmap"], dict(cmap="viridis", vmin=0, vmax=1))); titles.append("classical corrMap")
    if models["A"] is not None:
        o, dt = _run(models["A"], v, dev)
        res["A"] = instances_from_outputs(o)[0]
        res["A_ws"] = instances_from_outputs(o, fill=True, rescue=True)[0]
        res["boundary"] = torch.sigmoid(o["boundary"][0, 0]).cpu().numpy()
        msg.append(f"A {dt:.2f}s, {int(res['A'].max())} / {int(res['A_ws'].max())} clusters (label / +watershed)")
        ims += [(instance_rgb(res["A"]), {}), (instance_rgb(res["A_ws"]), {}), (res["boundary"], dict(cmap="gray", vmin=0, vmax=1))]
        titles += ["A clusters (threshold + label)", "A + watershed fill", "A boundary (x4)"]
        if "corr_sr" in o:   # super-resolved correlation head (x4, 0-1): kept in res + saved, not plotted (poor, see PROGRESS)
            res["corr_sr"] = o["corr_sr"][0, 0].cpu().numpy()
        # grain map: (1 - boundary) on fluctuating pixels (x4). Not a correlation; grains = bright patches, dark lines between
        res["grain_map"] = ((1 - res["boundary"]) * (res["A_ws"] > 0)).astype(np.float32)
        ims.append((res["grain_map"], dict(cmap="viridis", vmin=0, vmax=1))); titles.append("A grain map (1 - boundary) x fg")
    if models["B"] is not None:
        o, dt = _run(models["B"], v, dev)
        res["B"] = instances_from_outputs(o, **B_PREDICT)[0]
        msg.append(f"B {dt:.2f}s, {int(res['B'].max())} clusters")
        ims.append((instance_rgb(res["B"]), {})); titles.append("B clusters (camera grid)")
    fig, ax = plt.subplots(1, len(ims), figsize=(3.2 * len(ims), 3.4), squeeze=False)
    for x, (im, kw), t in zip(ax[0], ims, titles):
        x.imshow(im, **kw); x.set_title(t, fontsize=8); x.set_xticks([]); x.set_yticks([])
    fig.tight_layout()
    res["info"] = " | ".join(msg)
    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}_panel.png", dpi=80)
        for k, f in (("A", "A"), ("A_ws", "A_ws"), ("B", "B")):
            if k in res:
                tifffile.imwrite(out_dir / f"{name}_{f}.tif", res[k].astype(np.int32))
        if "boundary" in res:
            tifffile.imwrite(out_dir / f"{name}_boundary.tif", res["boundary"].astype(np.float32))
        if "grain_map" in res:
            tifffile.imwrite(out_dir / f"{name}_grain_map.tif", res["grain_map"])
        if "corr_sr" in res:
            tifffile.imwrite(out_dir / f"{name}_corr_sr.tif", res["corr_sr"].astype(np.float32))
    if show:
        plt.show()
    else:
        plt.close(fig)
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--a", default="a_4h")
    ap.add_argument("--b", default="b_4h")
    ap.add_argument("--out", default="try_on_movie_out")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Y0", "Y1", "X0", "X1"))
    ap.add_argument("--frames", type=int, help="use only the first N frames")
    ap.add_argument("--no-classical", action="store_true")
    a = ap.parse_args()
    models = load_models(a.a, a.b)
    files = []
    for p in map(Path, a.inputs):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in (".spe", ".tif", ".tiff")) if p.is_dir() else [p]
    for f in files:
        print(analyse(f, models, a.out, a.crop, a.frames, not a.no_classical)["info"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CLIM_DATA_DIR", r"E:\Boris_CLIM\training_data")
    main()
