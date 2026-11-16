"""Training-free baselines on a fixed pre-rendered split: classical CLIM port and B0.

  python scripts/eval_baselines.py --split val --out reports/step3/baselines_val.csv [--limit 20]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl import metrics as M
from clim_dl.baselines.b0 import b0_instances
from clim_dl.baselines.clim import clim_segment
from clim_dl.data.dataset import PrerenderedDataset

KEYS = ("ap50", "ap75", "pq", "ari", "over_segmented", "under_segmented", "n_pred")


def score(pred, s, hr=4):
    gt = s.gt["instance"].numpy().astype(int)
    gth = s.gt["instance_hr"].numpy().astype(int)
    r = {k: M.instance_metrics(pred, gt)[k] for k in KEYS}
    pb = M.boundaries_from_instances(pred.repeat(hr, 0).repeat(hr, 1))
    r["bf1_05"] = M.boundary_f1(pb, s.gt["boundary_hr"].numpy(), 0.5 * hr, gth >= 0)["f1"]
    r["fp_area"] = M.false_positive_area(pred > 0, s.gt["semantic"].numpy())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    ds = PrerenderedDataset(data_dir(), a.split)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n = len(ds) if a.limit is None else min(a.limit, len(ds))
    rows = []
    for i in np.linspace(0, len(ds) - 1, n).astype(int):
        s = ds[int(i)]
        v = s.video.to(dev)
        row = dict(sample_id=s.meta["sample_id"], scenario=s.meta["scene_scenario"], fsnr=s.meta["fsnr_median"],
                   d_fwhm=s.meta["d_fwhm"], T=s.meta["T"], H=s.meta["H"], n_gt=s.meta["n_instances"])
        t0 = time.time()
        res = clim_segment(v)
        row["clim_time"], row["clim_thr"] = time.time() - t0, res["threshold"]
        row.update({f"clim_{k}": x for k, x in score(res["mask"], s).items()})
        t0 = time.time()
        p = b0_instances(v)
        row["b0_time"] = time.time() - t0
        row.update({f"b0_{k}": x for k, x in score(p, s).items()})
        rows.append(row)
        if len(rows) % 20 == 0:
            pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["clim_time", "b0_time", "clim_pq", "b0_pq", "clim_ari", "b0_ari"]].mean().round(3).to_string())
