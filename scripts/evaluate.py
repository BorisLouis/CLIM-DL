"""Score a trained checkpoint on a fixed pre-rendered split (one CSV row per sample).

  python scripts/evaluate.py --run model_a_1h --split test --out reports/step4/model_a_1h_test.csv
Model A is scored twice: threshold + label (main columns) and watershed fill + rescue of isolated emitters (columns `ws_*`).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from clim_dl import data_dir
from clim_dl.runs import run_dir
from clim_dl.data.dataset import PrerenderedDataset, collate
from clim_dl.models import load_model
from clim_dl.train import evaluate_rows, to_device


def evaluate(run: Path, split: str, limit: int | None = None, ckpt: str = "best.pt", dev: str = "cuda") -> pd.DataFrame:
    model = load_model(run / ckpt, dev).eval()
    kw = (yaml.safe_load((run / "config.yaml").read_text()) or {}).get("predict", {})
    ds = PrerenderedDataset(data_dir(), split)
    n = len(ds) if limit is None else min(limit, len(ds))
    amp = dev == "cuda"
    rows = []
    for i in np.unique(np.linspace(0, len(ds) - 1, n).astype(int)):
        s = ds[int(i)]
        batch = to_device(collate([s]), dev)
        t0 = time.time()
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
            out = model(batch["video"])
        if amp:
            torch.cuda.synchronize()
        t1 = time.time()
        r = {k: v for k, v in evaluate_rows(out, batch, **kw)[0].items() if np.isscalar(v)}
        m = s.meta
        row = {**r, **dict(sample_id=m["sample_id"], scenario=m["scene_scenario"], fsnr=m["fsnr_median"], d_fwhm=m["d_fwhm"],
                           T=m["T"], H=m["H"], n_gt=m["n_instances"], time_net=t1 - t0)}
        if "boundary" in out:
            w = evaluate_rows(out, batch, **{**kw, "fill": True, "rescue": True})[0]
            row.update({f"ws_{k}": v for k, v in w.items() if np.isscalar(v)})
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name (newest match under CLIM_DATA_DIR/runs, see clim_dl/runs.py)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ckpt", default="best.pt")
    a = ap.parse_args()
    df = evaluate(run_dir(a.run), a.split, a.limit, a.ckpt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    d = df[df["n_gt"] > 0]
    cols = [c for c in ("pq", "ari", "ap50", "bf1_05", "bf1_1", "ws_pq", "ws_ari", "ws_bf1_05", "time_net") if c in d]
    print(d[cols].mean().round(3).to_string())
