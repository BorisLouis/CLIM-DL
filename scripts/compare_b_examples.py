"""Example figures: model A vs model B post-processing variants on fixed test samples.

Row per sample: mean | GT (x4) | A watershed + rescue | B mean-shift | B embedding edge map | B edges | B edges x4
(PQ against the GT in each title).

  python scripts/compare_b_examples.py --per-scenario 2 --out reports/model_b/examples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl import metrics as M
from clim_dl.data.dataset import PrerenderedDataset, collate
from clim_dl.inference.predict import embedding_edges, instances_from_outputs
from clim_dl.models import ClimNet
from clim_dl.runs import run_dir
from clim_dl.train import to_device
from clim_dl.viz import _stretch, instance_rgb, plt

B_VARIANTS = [("B mean-shift", dict(cluster_method="meanshift", bandwidth=1.25)),
              ("B edges 0.6", dict(cluster_method="edges", bandwidth=0.6, fill=True, rescue=True)),
              ("B edges 0.6 x4", dict(cluster_method="edges", bandwidth=0.6, fill=True, rescue=True, edge_scale=4))]


@torch.no_grad()
def run(model, video, dev):
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        return {k: v.float() for k, v in model(video).items()}


def pq(pred, s):
    on_hr = pred.shape[-1] == s.gt["instance_hr"].shape[-1]
    gt = s.gt["instance_hr" if on_hr else "instance"].numpy().astype(int)
    return M.instance_metrics(pred, gt)["pq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="a_4h")
    ap.add_argument("--b", default="b_4h")
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-scenario", type=int, default=2)
    ap.add_argument("--rows", type=int, default=6, help="rows per figure")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "model_b" / "examples"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A = ClimNet.load(run_dir(a.a) / "best.pt", dev).eval()
    B = ClimNet.load(run_dir(a.b) / "best.pt", dev).eval()
    ds = PrerenderedDataset(data_dir(), a.split)
    idx = pd.DataFrame(ds.index)
    idx = idx[idx["n_instances"] > 0]
    pick = idx.groupby("scenario", sort=False).head(a.per_scenario).index.tolist()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = ["mean", "GT (x4)", "A: watershed + rescue"] + [n for n, _ in B_VARIANTS[:1]] + ["B: embedding edge map"] + \
           [n for n, _ in B_VARIANTS[1:]]
    for f, k in enumerate(range(0, len(pick), a.rows)):
        chunk = pick[k:k + a.rows]
        fig, ax = plt.subplots(len(chunk), len(cols), figsize=(2.1 * len(cols), 2.25 * len(chunk)), squeeze=False)
        for r, i in enumerate(chunk):
            s = ds[int(i)]
            batch = to_device(collate([s]), dev)
            oa, ob = run(A, batch["video"], dev), run(B, batch["video"], dev)
            pa = instances_from_outputs(oa, fill=True, rescue=True)[0]
            pb = [instances_from_outputs(ob, **kw)[0] for _, kw in B_VARIANTS]
            edge = embedding_edges(ob["embedding"])[0].cpu().numpy()
            m = s.meta
            ims = [(_stretch(s.video.float().mean(0).numpy()), dict(cmap="gray"), f"{m['sample_id']} {m['scene_scenario']}"),
                   (instance_rgb(s.gt["instance_hr"].numpy()), {}, f"GT ({m['n_instances']})"),
                   (instance_rgb(pa), {}, f"A ws  PQ {pq(pa, s):.2f}"),
                   (instance_rgb(pb[0]), {}, f"{B_VARIANTS[0][0]}  PQ {pq(pb[0], s):.2f}"),
                   (edge, dict(cmap="inferno", vmin=0, vmax=3), "B edge map (thr 0.6)")]
            ims += [(instance_rgb(p), {}, f"{n}  PQ {pq(p, s):.2f}") for (n, _), p in zip(B_VARIANTS[1:], pb[1:])]
            for c, (im, kw, t) in enumerate(ims):
                ax[r, c].imshow(im, **kw)
                ax[r, c].set_title(t, fontsize=7)
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            ax[r, 0].set_xlabel(f"fSNR {m['fsnr_median']:.1f}  {m['d_fwhm']:.1f} FWHM  T={m['T']}", fontsize=6)
        fig.tight_layout(pad=0.3)
        fig.savefig(out / f"compare_{a.split}_{f}.png", dpi=75)
        plt.close(fig)
        print("wrote", out / f"compare_{a.split}_{f}.png", flush=True)


if __name__ == "__main__":
    main()
