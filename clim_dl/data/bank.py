"""Scene bank on disk: CLIM_DATA_DIR/scenes/{split}/{scenario}/scene_XXXXX.npz + manifest.parquet.

Seeds are derived from (base_seed, split, index), so any scene can be regenerated on its own.
Fixed val/test splits are never overwritten unless `force=True`.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..sim.scene import FLUCT, Scene, make_scene

SPLIT_ID = {"train": 0, "val": 1, "test": 2, "smoke": 9}


def scenario_counts(cfg: dict, n: int) -> dict:
    names = list(cfg["scenarios"])
    w = np.array([cfg["scenarios"][k]["weight"] for k in names], float)
    raw = w / w.sum() * n
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
        cnt[i] += 1
    return dict(zip(names, cnt.tolist()))


def _one(args):
    cfg, split, idx, scenario, seed_seq, out = args
    rng = np.random.default_rng(np.random.SeedSequence(seed_seq))
    sc = make_scene(cfg, scenario, rng, seed=idx)
    path = Path(out) / split / scenario / f"scene_{idx:05d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    sc.save(path)
    t, fl = sc.table, sc.table["kind"] == FLUCT
    med = lambda k: float(np.median(t[k][fl])) if fl.any() else float("nan")
    return dict(split=split, index=idx, scenario=scenario, path=str(path.relative_to(out)).replace("\\", "/"),
                n_domains=sc.n_domains, n_fluct=int(fl.sum()), n_instances=sc.meta["n_instances"],
                n_points=len(sc.points), ref_diameter=sc.meta["ref_diameter"],
                n_comm_pairs=int((t["partner"] >= 0).sum()), has_envelope=bool((t["env_type"] != 0).any()),
                n_traps_med=med("n_traps"), eps_med=med("eps"), tau_c_med=med("tau_c"), duty_med=med("duty"),
                rel_amp_med=float(np.median(t["q_std"][fl] / t["q_mean"][fl])) if fl.any() else float("nan"),
                bytes=path.stat().st_size)


def git_hash(repo: Path) -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def run_info(cfg: dict, **extra) -> dict:
    import scipy
    import torch
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), git=git_hash(Path(__file__).resolve().parents[2]),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, platform=platform.platform(), config=cfg, **extra)


def generate_split(cfg: dict, root: Path, split: str, n: int, base_seed: int = 2026, workers: int = 4,
                   force: bool = False) -> pd.DataFrame:
    out = Path(root) / "scenes"
    man = out / f"manifest_{split}.parquet"
    if man.exists() and not force:
        raise FileExistsError(f"{man} exists; fixed splits are not regenerated silently (use force).")
    counts = scenario_counts(cfg, n)
    order = [s for s, c in counts.items() for _ in range(c)]
    jobs = [(cfg, split, i, s, [base_seed, SPLIT_ID[split], i], str(out)) for i, s in enumerate(order)]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(_one, jobs, chunksize=4)
    else:
        rows = [_one(j) for j in jobs]
    df = pd.DataFrame(rows)
    df.to_parquet(man)
    info = run_info(cfg, split=split, n=n, base_seed=base_seed, seconds=time.time() - t0,
                    total_bytes=int(df["bytes"].sum()))
    (out / f"info_{split}.json").write_text(json.dumps(info, indent=1))
    (out / f"config_{split}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return df


class SceneBank:
    """Scenes of one split. Scene settings come from the config stored with the bank; rendering
    settings (PSF, camera, crops, ...) come from the current config file unless
    `stored_render=True`, so renderer changes do not require regenerating scenes."""

    def __init__(self, root: str | Path | None = None, split: str = "train", stored_render: bool = False,
                 config: str | Path | None = None):
        from ..sim.scene import load_config
        root = Path(root or os.environ["CLIM_DATA_DIR"])
        self.dir = root / "scenes"
        self.split = split
        self.manifest = pd.read_parquet(self.dir / f"manifest_{split}.parquet")
        self.cfg = yaml.safe_load((self.dir / f"config_{split}.yaml").read_text())
        if not stored_render:
            self.cfg["render"] = load_config(config)["render"]

    def __len__(self) -> int:
        return len(self.manifest)

    def load(self, i: int) -> Scene:
        return Scene.load(self.dir / self.manifest.iloc[i]["path"])
