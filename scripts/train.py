"""Train a CLIM-DL model from a YAML config.

  python scripts/train.py --config configs/model_a.yaml --overfit --iters 300 --name overfit_a
"""
import argparse

from clim_dl.sim.scene import load_config
from clim_dl.train import fit

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--overfit", action="store_true", help="train on one fixed batch (sanity check)")
    ap.add_argument("--set", nargs="*", default=[], help="model overrides, e.g. decoder=unet corr_input=true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.name:
        cfg["name"] = a.name
    if a.iters:
        cfg.setdefault("train", {})["iters"] = a.iters
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg["model"][k] = {"true": True, "false": False, "none": None}.get(v.lower(), int(v) if v.isdigit() else v)
    print("run folder:", fit(cfg, overfit=a.overfit))
