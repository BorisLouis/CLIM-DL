"""Loaders: on-the-fly GPU rendering of banked scenes, and fixed pre-rendered val/test samples.

`RenderLoader` yields batches that share (H, T, time_bin) but differ in everything else
(scene, PSF, magnification, noise, flips, ...). T changes from batch to batch: T ~ log-U[50, 2000].
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..sim.render import Sample, render, sample_render_params
from ..sim.scene import log_uniform
from .bank import SceneBank

GT_KEYS = ("instance", "instance_hr", "semantic", "semantic_hr", "boundary_hr", "fg", "corr_hr",
           "ntraps_map", "ntraps_map_hr")


class _SceneDataset(Dataset):
    def __init__(self, bank: SceneBank):
        self.bank = bank

    def __len__(self):
        return len(self.bank)

    def __getitem__(self, i):
        return i, self.bank.load(i)


class RenderLoader:
    """Infinite-style iterator over rendered training batches.

    max_voxels caps batch_size * T * H * H (VRAM guard): T is reduced for large crops.
    max_pixels caps batch_size * H * H: the batch is made smaller for large crops.
    """

    def __init__(self, bank: SceneBank, batch_size: int = 4, device: str = "cuda", seed: int = 0,
                 batches_per_epoch: int = 1000, gt: str = "full", num_workers: int = 0,
                 max_voxels: float = 6e7, cfg: dict | None = None,
                 max_pixels: float | None = None):
        self.bank, self.cfg = bank, cfg or bank.cfg
        self.bs, self.device, self.gt = batch_size, device, gt
        self.n_batches, self.max_voxels = batches_per_epoch, max_voxels
        self.seed, self.epoch = seed, 0
        self.num_workers = num_workers
        self.max_pixels = max_pixels   # caps batch_size * H * H: fewer samples per batch for large crops
        self.ease = 0.0          # curriculum: 1 = easiest (high fSNR, large domains), 0 = full mixture

    def _easy(self, sc, rng) -> dict:
        kw, e = {}, float(self.ease)
        if e > 0:
            for k in ("fsnr", "d_fwhm"):
                lo, hi = sc.meta[k]
                if hi > lo > 0:
                    kw[k] = log_uniform(rng, lo * (hi / lo) ** (0.6 * e), hi)
        return kw

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1
        rc = self.cfg["render"]
        idx = rng.integers(0, len(self.bank), self.n_batches * self.bs)
        ds = torch.utils.data.Subset(_SceneDataset(self.bank), idx.tolist())
        dl = DataLoader(ds, batch_size=self.bs, shuffle=False, num_workers=self.num_workers,
                        collate_fn=lambda b: b, persistent_workers=False)
        for items in dl:
            H = int(rng.choice(rc["crop_sizes"]))
            tb = int(rng.choice(rc["time_bin"]))
            T = int(round(log_uniform(rng, *rc["n_frames"])))
            bs = self.bs if not self.max_pixels else max(1, min(self.bs, int(self.max_pixels / (H * H))))
            items = items[:bs]
            T = max(rc["n_frames"][0], min(T, int(self.max_voxels / (bs * H * H))))
            samples = [render(sc, sample_render_params(sc, self.cfg, rng, H=H, T=T, time_bin=tb, **self._easy(sc, rng)),
                              self.cfg, device=self.device, gt=self.gt) for _, sc in items]
            yield collate(samples, [i for i, _ in items])


def collate(samples: list[Sample], scene_idx: list[int] | None = None) -> dict:
    T = min(s.video.shape[0] for s in samples)       # time_bin clamping can shorten single samples
    batch = dict(video=torch.stack([s.video[:T] for s in samples]),
                 meta=[s.meta for s in samples], domains=[s.domains for s in samples],
                 scene_index=scene_idx)
    for k in samples[0].gt:
        batch[k] = torch.stack([s.gt[k] for s in samples])
    return batch


# ---------------------------------------------------------------------------------------------
def save_sample(s: Sample, path: str | Path) -> None:
    arr = {f"gt_{k}": v.cpu().numpy() for k, v in s.gt.items()}
    arr["gt_corr_hr"] = arr["gt_corr_hr"].astype(np.float16)
    arr.update({f"dom_{k}": np.asarray(v) for k, v in s.domains.items()})
    arr["dom_trace"] = arr["dom_trace"].astype(np.float32)
    np.savez_compressed(path, video=s.video.cpu().numpy(), meta=np.array(json.dumps(s.meta)), **arr)


def load_sample(path: str | Path, with_video: bool = True) -> Sample:
    with np.load(path, allow_pickle=False) as z:
        gt = {k[3:]: torch.from_numpy(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k])
              for k in z.files if k.startswith("gt_")}
        dom = {k[4:]: z[k] for k in z.files if k.startswith("dom_")}
        video = torch.from_numpy(z["video"]) if with_video else None
        return Sample(video, gt, dom, json.loads(str(z["meta"])))


def prerender_split(bank: SceneBank, root: Path, device: str = "cuda", base_seed: int = 7,
                    force: bool = False, limit: int | None = None) -> list[dict]:
    """Render every scene of a fixed split once (one sample per scene) and store it."""
    out = Path(root) / "rendered" / bank.split
    if (out / "index.json").exists() and not force:
        raise FileExistsError(f"{out} exists; fixed rendered sets are not regenerated silently.")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(bank) if limit is None else min(limit, len(bank))):
        rng = np.random.default_rng([base_seed, i])
        sc = bank.load(i)
        s = render(sc, sample_render_params(sc, bank.cfg, rng), bank.cfg, device=device)
        s.meta.update(sample_id=f"{bank.split}_{i:05d}", scene_index=i)
        p = out / f"sample_{i:05d}.npz"
        save_sample(s, p)
        m = s.meta
        rows.append(dict(sample_id=m["sample_id"], file=p.name, scenario=m["scene_scenario"], H=m["H"], T=m["T"],
                         time_bin=m["time_bin"], sigma=m["sigma"], d_fwhm=m["d_fwhm"],
                         fsnr_target=m["fsnr_target"], fsnr_median=m["fsnr_median"], emccd=m["emccd"],
                         mean_photons=m["mean_photons"], n_instances=m["n_instances"], n_ignored=m["n_ignored"],
                         n_static=m["n_static"], n_local_domains=m["n_local_domains"], bytes=p.stat().st_size))
    (out / "index.json").write_text(json.dumps(rows, indent=1))
    from .bank import run_info
    (out / "info.json").write_text(json.dumps(run_info(bank.cfg, split=bank.split, base_seed=base_seed), indent=1))
    return rows


class PrerenderedDataset(Dataset):
    def __init__(self, root: str | Path, split: str):
        self.dir = Path(root) / "rendered" / split
        self.index = json.loads((self.dir / "index.json").read_text())

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i) -> Sample:
        return load_sample(self.dir / self.index[i]["file"])
