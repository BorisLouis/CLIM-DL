"""Training loop.

Driven by a YAML config + seed. Writes config, run info, `log.csv` (training), `val.csv` (fixed
validation subset, per scenario), `best.pt` (EMA weights, best validation score) and `last.pt`
(for resuming) to CLIM_DATA_DIR/runs/<model_A|model_B>/<date>_<name>/ (see clim_dl/runs.py).
AdamW, warm-up + cosine per iteration, AMP, gradient clipping, EMA, curriculum, optional time budget.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import data_dir
from . import metrics as M
from .data.bank import SceneBank, run_info
from .runs import find_run, model_group, new_run_dir
from .data.dataset import PrerenderedDataset, RenderLoader, collate
from .inference.predict import instances_from_outputs
from .losses import MultiTaskLoss
from .losses.discriminative import discriminative_loss
from .models import build_model
from .sim.render import render, sample_render_params
from .sim.scene import load_config
from .targets import build_targets

TRAIN_DEFAULTS = dict(iters=300, batch_size=4, lr=2e-3, weight_decay=1e-4, amp=True, grad_clip=1.0, warmup=20,
                      log_every=10, eval_every=50, max_voxels=6e7, overfit_H=96, overfit_T=300,
                      max_pixels=8.3e4, hours=None, ema=0.999, val_every=500, n_val=48, curriculum=0.3)
KEYS = ("ap50", "ap75", "pq", "ari", "bf1_05", "iou_fluct")


def to_device(batch: dict, dev: str) -> dict:
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def compute_loss(out: dict, targets: dict, mtl: MultiTaskLoss, emb_cfg: dict | None):
    out = {k: v.float() for k, v in out.items()}
    if "semantic" in out and out["semantic"].shape[-1] != targets["semantic"].shape[-1]:
        targets = {**targets, "semantic": targets["semantic_hr"]}          # semantic head on the hi-res grid
    total, parts = mtl(out, targets)
    if "embedding" in out and emb_cfg and emb_cfg.get("weight", 0) > 0:
        inst = targets["instance"] if out["embedding"].shape[-1] == targets["instance"].shape[-1] else targets["instance_hr"]
        le, pe = discriminative_loss(out["embedding"], inst, emb_cfg.get("delta_v", 0.5), emb_cfg.get("delta_d", 1.5),
                                     emb_cfg.get("radius", 3))
        total = total + emb_cfg["weight"] * le
        parts.update(pe)
    return total, parts


@torch.no_grad()
def evaluate_rows(out: dict, batch: dict, hr: int = 4, **predict_kw) -> list[dict]:
    """Instance / boundary / semantic scores, one dict per sample."""
    preds = instances_from_outputs(out, **predict_kw)
    sem = out["semantic"].argmax(1).cpu().numpy()
    rows = []
    for b, p in enumerate(preds):
        on_hr = p.shape[-1] == batch["instance_hr"].shape[-1]
        gt = batch["instance_hr" if on_hr else "instance"][b].cpu().numpy().astype(int)
        r = M.instance_metrics(p, gt)
        gb = batch["boundary_hr"][b].cpu().numpy()
        gth = batch["instance_hr"][b].cpu().numpy().astype(int)
        pb = M.boundaries_from_instances(p if on_hr else p.repeat(hr, 0).repeat(hr, 1))
        r["bf1_05"] = M.boundary_f1(pb, gb, 0.5 * hr, gth >= 0)["f1"]
        r["bf1_1"] = M.boundary_f1(pb, gb, 1.0 * hr, gth >= 0)["f1"]
        sk = "semantic" if sem.shape[-1] == batch["semantic"].shape[-1] else "semantic_hr"
        r["iou_fluct"] = M.semantic_iou(sem[b], batch[sk][b].cpu().numpy())["iou_fluctuating"]
        r["fp_area"] = M.false_positive_area(p > 0, batch["semantic_hr" if on_hr else "semantic"][b].cpu().numpy())
        rows.append(r)
    return rows


def _nanmean(x) -> float:
    x = np.asarray(list(x), float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def evaluate_batch(out: dict, batch: dict, hr: int = 4, **predict_kw) -> dict:
    rows = evaluate_rows(out, batch, hr, **predict_kw)
    return {k: _nanmean(r[k] for r in rows) for k in KEYS}


@torch.no_grad()
def validate(model, ds, idx, dev: str, amp: bool, predict_kw: dict) -> pd.DataFrame:
    """Scores of `model` on fixed pre-rendered samples (one row per sample)."""
    model.eval()
    rows = []
    for i in idx:
        s = ds[int(i)]
        batch = to_device(collate([s]), dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            out = model(batch["video"])
        r = {k: v for k, v in evaluate_rows(out, batch, **predict_kw)[0].items() if np.isscalar(v)}
        m = s.meta
        r.update(sample_id=m["sample_id"], scenario=m["scene_scenario"], fsnr=m["fsnr_median"], d_fwhm=m["d_fwhm"],
                 T=m["T"], H=m["H"], n_gt=m["n_instances"])
        rows.append(r)
    return pd.DataFrame(rows)


def val_score(df: pd.DataFrame) -> float:
    """Model-selection score: mean of PQ and boundary F1@0.5 px over samples that contain domains."""
    d = df[df["n_gt"] > 0]
    return 0.5 * (_nanmean(d["pq"]) + _nanmean(d["bf1_05"])) if len(d) else float("nan")


class EMA:
    def __init__(self, model, decay: float):
        self.model, self.decay, self.n = copy.deepcopy(model).eval().requires_grad_(False), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, p_ in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p_.detach(), 1 - d)
        for be, b_ in zip(self.model.buffers(), model.buffers()):
            be.copy_(b_)


def fixed_batch(bank: SceneBank, cfg: dict, n: int, H: int, T: int, dev: str, seed: int = 0) -> dict:
    """One reproducible batch of scenes that contain domains (for overfit checks)."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in rng.permutation(len(bank)):
        sc = bank.load(int(i))
        s = render(sc, sample_render_params(sc, cfg, rng, H=H, T=T, time_bin=1), cfg, device=dev)
        if int(s.gt["instance"].max()) >= 3:
            samples.append(s)
        if len(samples) == n:
            break
    return collate(samples)


def fit(cfg: dict, overfit: bool = False, device: str | None = None, resume: bool = False) -> Path:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    heads = load_config(cfg.get("heads_config", "configs/heads.yaml"))
    scen = load_config(cfg.get("scenarios_config", "configs/scenarios.yaml"))
    prev = find_run(cfg["name"]) if resume else None
    resume = prev is not None and (prev / "last.pt").exists()
    run = prev if resume else new_run_dir(cfg["name"], model_group(cfg) + ("/dev" if overfit else ""))
    run.mkdir(parents=True, exist_ok=True)
    if not resume:
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (run / "info.json").write_text(json.dumps(run_info(cfg, overfit=overfit), indent=1, default=str))
        for f in ("log.csv", "val.csv"):
            (run / f).unlink(missing_ok=True)

    model = build_model(cfg["model"]).to(dev)
    ema = EMA(model, float(tc["ema"]))
    mtl = MultiTaskLoss(heads["heads"])
    emb_cfg, predict_kw = cfg.get("embedding_loss"), cfg.get("predict", {})
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    amp = bool(tc["amp"]) and dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    it, elapsed0, best = 0, 0.0, -1.0
    if resume:
        d = torch.load(run / "last.pt", map_location=dev, weights_only=True)
        model.load_state_dict(d["state_dict"])
        ema.model.load_state_dict(d["ema"])
        opt.load_state_dict(d["opt"])
        it, elapsed0, best, ema.n = int(d["iters"]), float(d["elapsed"]), float(d["best"]), int(d["iters"])
    budget = float(tc["hours"]) * 3600 if tc["hours"] else None
    n_iters = int(tc["iters"])

    bank = SceneBank(data_dir(), "train", config=cfg.get("scenarios_config", "configs/scenarios.yaml"))
    tk = heads.get("targets", {})
    loader = val_ds = val_idx = None
    if overfit:
        batch = to_device(fixed_batch(bank, scen, tc["batch_size"], tc["overfit_H"], tc["overfit_T"], dev, seed), dev)
        batches = iter(lambda: batch, None)
    else:
        loader = RenderLoader(bank, tc["batch_size"], dev, seed + it, cfg=scen, max_voxels=float(tc["max_voxels"]), max_pixels=float(tc["max_pixels"] or 0),
                              batches_per_epoch=200_000 if budget else max(n_iters - it, 1))
        batches = iter(loader)
        if tc["n_val"]:
            val_ds = PrerenderedDataset(data_dir(), "val")
            val_idx = np.unique(np.linspace(0, len(val_ds) - 1, int(tc["n_val"])).astype(int))
    t0 = time.time()

    def elapsed() -> float:
        return time.time() - t0 + elapsed0

    def progress() -> float:
        return elapsed() / budget if budget else it / max(n_iters, 1)

    def run_val():
        nonlocal best
        df = validate(ema.model, val_ds, val_idx, dev, amp, predict_kw)
        score = val_score(df)
        g = pd.concat([df.assign(scenario="ALL"), df]).groupby("scenario", sort=False)
        tab = g[list(KEYS) + ["bf1_1", "fp_area"]].mean().round(4)
        tab.insert(0, "n", g.size())
        tab.insert(0, "score", round(score, 4))
        tab.insert(0, "time", round(elapsed()))
        tab.insert(0, "iter", it)
        f = run / "val.csv"
        tab.to_csv(f, mode="a", header=not f.exists())
        if score > best:
            best = score
            ema.model.save(run / "best.pt", iters=it, score=score)

    def save_last():
        model.save(run / "last.pt", iters=it, elapsed=elapsed(), best=best, ema=ema.model.state_dict(),
                   opt=opt.state_dict())

    log, writer = open(run / "log.csv", "a", newline=""), None
    last_shape, loss_v = None, 0.0
    while progress() < 1.0:
        p = progress()
        for gr in opt.param_groups:
            gr["lr"] = tc["lr"] * min(1.0, (it + 1) / max(tc["warmup"], 1)) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
        if loader is not None:
            loader.ease = max(0.0, 1 - p / tc["curriculum"]) if tc["curriculum"] else 0.0
        batch = to_device(next(batches), dev)
        targets = build_targets(batch, tk.get("boundary_sigma", 1.0), tk.get("ignore_band", 2))
        model.train()
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            out = model(batch["video"])
        loss, parts = compute_loss(out, targets, mtl, emb_cfg)
        loss_v = float(loss.detach())
        if not math.isfinite(loss_v):
            raise FloatingPointError(f"loss is {loss_v} at iteration {it}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        it += 1
        shape = tuple(batch["video"].shape)
        if dev == "cuda" and shape != last_shape:
            del out, loss, targets
            torch.cuda.empty_cache()     # batch shapes vary: without this the cached blocks pile up beyond the VRAM
        last_shape = shape
        last = progress() >= 1.0
        if (it - 1) % tc["log_every"] == 0 or last:
            row = dict(iter=it - 1, time=round(elapsed(), 1), loss=loss_v, lr=opt.param_groups[0]["lr"],
                       mem=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if dev == "cuda" else 0,
                       T=batch["video"].shape[1], H=batch["video"].shape[-1], B=batch["video"].shape[0], **parts)
            if overfit and ((it - 1) % tc["eval_every"] == 0 or last):
                model.eval()
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    row.update(evaluate_batch(model(batch["video"]), batch, **predict_kw))
            if writer is None:
                keys = list(row) + [k for k in KEYS if k not in row]
                writer = csv.DictWriter(log, fieldnames=keys, restval="", extrasaction="ignore")
                if log.tell() == 0:
                    writer.writeheader()
            writer.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()})
            log.flush()
        if val_ds is not None and (it % tc["val_every"] == 0 or last):
            run_val()
            save_last()
    log.close()
    save_last()
    if val_ds is None:
        ema.model.save(run / "best.pt", iters=it)
    return run
