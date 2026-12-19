"""Inference time of the trained models on one movie, for several frame counts and field sizes.

Network time (AMP, batch 1, median of --repeat runs after a warm-up) and post-processing time
(model A: boundary map only, threshold + label, watershed fill + rescue; model B: embedding edge map only,
edges 0.6, mean-shift). "Only" = no clustering, just the map copied to the CPU.

  python scripts/bench_inference.py --movie movie.tif --frames 50 100 1000 --sizes 256 512
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from clim_dl.inference.predict import embedding_edges, instances_from_outputs
from clim_dl.io_movie import read_movie
from clim_dl.models import ClimNet
from clim_dl.runs import run_dir

POST = {"A": [("boundary map only", "boundary"), ("thr + label", {}), ("watershed + rescue", dict(fill=True, rescue=True))],
        "B": [("edge map only", "boundary"), ("edges 0.6 (default)", dict(cluster_method="edges", bandwidth=0.6, fill=True, rescue=True)),
              ("mean-shift 1.25", dict(cluster_method="meanshift", bandwidth=1.25))]}


def boundary_only(out: dict) -> np.ndarray:
    """No clustering: model A boundary probability (x4 grid) or model B embedding edge map, as numpy."""
    if "boundary" in out:
        return torch.sigmoid(out["boundary"][0, 0]).cpu().numpy()
    return embedding_edges(out["embedding"])[0].cpu().numpy()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def net(model, v, dev):
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        out = model(v)
    out = {k: o.float() for k, o in out.items()}
    sync(dev)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movie", required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[50, 100, 1000])
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--a", default="a_4h")
    ap.add_argument("--b", default="b_4h")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = {"A": ClimNet.load(run_dir(a.a) / "best.pt", dev).eval(), "B": ClimNet.load(run_dir(a.b) / "best.pt", dev).eval()}
    full = read_movie(a.movie, max(a.frames))
    rows = []
    for H in a.sizes:
        for T in a.frames:
            v = torch.from_numpy(np.ascontiguousarray(full[:T, :H, :H]))[None].to(dev)
            for name, m in models.items():
                net(m, v, dev)                                   # warm-up
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ts = []
                for _ in range(a.repeat):
                    t0 = time.time(); out = net(m, v, dev); ts.append(time.time() - t0)
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else float("nan")
                for pname, kw in POST[name]:
                    t0 = time.time()
                    p = boundary_only(out) if kw == "boundary" else instances_from_outputs(out, **kw)[0]
                    tp = time.time() - t0
                    rows.append(dict(model=name, size=f"{H}x{H}", T=T, post=pname, net_s=np.median(ts), post_s=tp,
                                     total_s=np.median(ts) + tp, vram_gb=mem,
                                     n_clusters=None if kw == "boundary" else int(p.max())))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows).round(3)
    if a.out:
        df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
