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
    ap.add_argument("--hours", type=float, help="time budget; the schedule is fitted to it (replaces --iters)")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt of the run folder")
    ap.add_argument("--set", nargs="*", default=[], help="model overrides, e.g. decoder=unet corr_input=true")
    ap.add_argument("--train", nargs="*", default=[], help="train overrides, e.g. lr=1e-3 val_every=200")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.name:
        cfg["name"] = a.name
    if a.iters:
        cfg.setdefault("train", {})["iters"] = a.iters
    if a.hours:
        cfg.setdefault("train", {})["hours"] = a.hours

    def parse(v):
        if v.lower() in ("true", "false", "none"):
            return {"true": True, "false": False, "none": None}[v.lower()]
        for f in (int, float):
            try:
                return f(v)
            except ValueError:
                pass
        return v

    for sec, kvs in (("model", a.set), ("train", a.train)):
        for kv in kvs:
            k, v = kv.split("=", 1)
            cfg.setdefault(sec, {})[k] = parse(v)
    print("run folder:", fit(cfg, overfit=a.overfit, resume=a.resume))
