"""Comparable evaluation of trained models on the fixed pre-rendered validation set (read-only on checkpoints).

Stages (run in order; each one reads what the previous one wrote):
  infer   run every model once on every movie and cache the raw outputs (semantic logits, boundary logits)
  eval    decoder sweep + decoder-free boundary metrics + localisation + error decomposition, one row per
          (model, movie, decoder setting), from the cache only (CPU)
  report  tables (per scenario, mean +- standard error over movies) and small PNGs

Example (PowerShell, from the repo root, venv active):
  python scripts/compareModel.py infer  --runs "E:/Boris_CLIM/colab/First round/Trained models" --out E:/Boris_CLIM/results/compare_round1
  python scripts/compareModel.py eval   --out E:/Boris_CLIM/results/compare_round1
  python scripts/compareModel.py report --out E:/Boris_CLIM/results/compare_round1

Use `--split test` only once, at the very end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_RUNS = {          # short name -> run folder name (the three models of the first Colab round)
    "convlstm_small": "2026-12-21_a_small_A100_v1",
    "convlstm_large": "2026-12-20_a_large_convs_A100_v1",
    "unet3d_medium": "2026-12-21_u3d_large_v1",
    "convlstm_a4h_prev": r"E:/Boris_CLIM/training_data/runs/model_A/2026-11-17_a_4h",   # earlier local model (main.py)
}
COLAB_CODE = Path(r"E:/Boris_CLIM/colab/First round")       # holds clim_colab/ (UNet3D + loader)


def load_any(path: Path, dev: str):
    """best.pt of any architecture (clim_dl types: ClimNet, ClimNetMovie, PyramidNet; Colab UNet3D), read-only."""
    from clim_dl.models import CHECKPOINT_TYPES, load_model
    if torch.load(path, map_location="cpu", weights_only=True).get("model_type") in CHECKPOINT_TYPES:
        return load_model(path, dev).eval()
    sys.dont_write_bytecode = True               # never write __pycache__ into the Colab bundle
    sys.path.insert(0, str(COLAB_CODE))
    from clim_colab import load_model
    return load_model(path, dev).eval()


# ---------------------------------------------------------------------------------------------------------
def cmd_infer(a) -> None:
    from clim_dl.data.dataset import PrerenderedDataset, collate
    from clim_dl.train import to_device
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = PrerenderedDataset(a.data, a.split)
    out_root = Path(a.out) / "cache" / a.split
    for name, folder in _runs(a).items():
        run = Path(folder) if Path(folder).is_absolute() else Path(a.runs) / folder
        model = load_any(run / "best.pt", dev)
        n_par = sum(p.numel() for p in model.parameters())
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.json").write_text(json.dumps(dict(run=str(run), params=n_par), indent=1))
        t0 = time.time()
        n = len(ds) if a.limit is None else min(a.limit, len(ds))
        for i in range(n):
            f = d / f"{i:05d}.npz"
            if f.exists():
                continue
            s = ds[i]
            batch = to_device(collate([s]), dev)
            used = dev
            try:
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    out = model(batch["video"])
            except torch.OutOfMemoryError:                     # large movie on the 8 GB card: same model on CPU
                torch.cuda.empty_cache()
                model.cpu()
                with torch.no_grad():
                    out = model(batch["video"].cpu())
                model.to(dev)
                used = "cpu"
            np.savez_compressed(f, semantic=out["semantic"][0].float().cpu().numpy().astype(np.float16),
                                boundary=out["boundary"][0, 0].float().cpu().numpy().astype(np.float16),
                                device=used)
            del out, batch
        print(f"{name}: {n} movies, {n_par / 1e6:.2f} M params, {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()


def _runs(a) -> dict:
    return dict(DEFAULT_RUNS) if not a.models else {k: DEFAULT_RUNS[k] for k in a.models}


def cmd_eval(a) -> None:
    import compare_report as CM
    CM.run_eval(Path(a.out), Path(a.data), a.split, list(_runs(a)), workers=a.workers, limit=a.limit)


def cmd_report(a) -> None:
    import compare_report as CM
    CM.run_report(Path(a.out), a.split, list(_runs(a)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["infer", "eval", "report"])
    p.add_argument("--runs", default=r"E:/Boris_CLIM/colab/First round/Trained models")
    p.add_argument("--data", default=r"E:/Boris_CLIM/training_data")
    p.add_argument("--out", default=r"E:/Boris_CLIM/results/compare_round1")
    p.add_argument("--split", default="val")
    p.add_argument("--models", nargs="*", default=None, help=f"subset of {list(DEFAULT_RUNS)}")
    p.add_argument("--limit", type=int, default=None, help="first N movies only (smoke test)")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    {"infer": cmd_infer, "eval": cmd_eval, "report": cmd_report}[a.stage](a)


if __name__ == "__main__":
    main()
