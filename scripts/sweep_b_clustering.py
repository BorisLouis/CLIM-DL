"""Compare post-processing variants of model B on a fixed split (network run once per sample).

Variants: mean-shift (current default) and "edges" = embedding edge map used as a boundary map
(threshold + label, optionally watershed fill + rescue, on the camera grid or upsampled x4).

  python scripts/sweep_b_clustering.py --run b_4h --split val --n 100 --out reports/model_b/sweep_val.csv
  python scripts/sweep_b_clustering.py --run b_4h --split test --variants "edges thr=1.2 x4 ws" --out ...
"""
from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl.data.dataset import PrerenderedDataset, collate
from clim_dl.models import ClimNet
from clim_dl.runs import run_dir
from clim_dl.train import evaluate_rows, to_device

COLS = ["pq", "ari", "ap50", "bf1_05", "bf1_1"]


def variant(name: str) -> dict:
    """'meanshift bw=1.25' | 'edges thr=1.2 x4 ws' -> predict kwargs."""
    w = name.split()
    kw = dict(cluster_method=w[0])
    for t in w[1:]:
        if t.startswith(("bw=", "thr=")):
            kw["bandwidth"] = float(t.split("=")[1])
        elif t == "x4":
            kw["edge_scale"] = 4
        elif t == "ws":
            kw |= dict(fill=True, rescue=True)
    return kw


def default_variants() -> list[str]:
    v = ["meanshift bw=1.25"]
    for thr, sc, ws in itertools.product([0.8, 1.0, 1.2, 1.5, 1.8, 2.2], ["", " x4"], ["", " ws"]):
        v.append(f"edges thr={thr}{sc}{ws}")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="b_4h")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, help="evenly spaced subset of the split")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClimNet.load(run_dir(a.run) / "best.pt", dev).eval()
    ds = PrerenderedDataset(data_dir(), a.split)
    idx = np.unique(np.linspace(0, len(ds) - 1, a.n or len(ds)).astype(int))
    names = a.variants or default_variants()
    rows, t0 = [], time.time()
    for j, i in enumerate(idx):
        s = ds[int(i)]
        batch = to_device(collate([s]), dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            out = {k: v.float() for k, v in model(batch["video"]).items()}
        m = s.meta
        for nm in names:
            r = evaluate_rows(out, batch, **variant(nm))[0]
            rows.append(dict(variant=nm, sample_id=m["sample_id"], scenario=m["scene_scenario"], n_gt=m["n_instances"],
                             **{k: r[k] for k in COLS + ["n_pred"] if k in r}))
        if j % 20 == 0:
            print(f"{j}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    d = df[df["n_gt"] > 0]
    print(d.groupby("variant", sort=False)[[c for c in COLS if c in d]].mean().round(3).sort_values("pq").to_string())


if __name__ == "__main__":
    main()
