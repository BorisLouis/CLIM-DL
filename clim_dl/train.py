"""Training loop (Step 3 version: enough for smoke tests and overfit-one-batch checks).

Driven by a YAML config + seed. Writes config, run info, a CSV log and the last checkpoint to
CLIM_DATA_DIR/runs/<name>/. The full schedule (EMA, curriculum, validation set, best checkpoint)
is added in Step 4.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data_dir
from . import metrics as M
from .data.bank import SceneBank, run_info
from .data.dataset import RenderLoader, collate
from .inference.predict import instances_from_outputs
from .losses import MultiTaskLoss
from .losses.discriminative import discriminative_loss
from .models import build_model
from .sim.render import render, sample_render_params
from .sim.scene import load_config
from .targets import build_targets

TRAIN_DEFAULTS = dict(iters=300, batch_size=4, lr=2e-3, weight_decay=1e-4, amp=True, grad_clip=1.0, warmup=20,
                      log_every=10, eval_every=50, max_voxels=6e7, overfit_H=96, overfit_T=300)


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
def evaluate_batch(out: dict, batch: dict, hr: int = 4, **predict_kw) -> dict:
    """Mean instance / boundary / semantic scores of a batch (samples with domains only for PQ etc.)."""
    preds = instances_from_outputs(out, **predict_kw)
    sem = out["semantic"].argmax(1).cpu().numpy()
    rows = []
    for b, p in enumerate(preds):
        on_hr = p.shape[-1] == batch["instance_hr"].shape[-1]
        gt = batch["instance_hr" if on_hr else "instance"][b].cpu().numpy().astype(int)
        r = M.instance_metrics(p, gt)
        gb = batch["boundary_hr"][b].cpu().numpy()
        gth = batch["instance_hr"][b].cpu().numpy().astype(int)
        ph = p if on_hr else p.repeat(hr, 0).repeat(hr, 1)
        r["bf1_05"] = M.boundary_f1(M.boundaries_from_instances(ph), gb, 0.5 * hr, gth >= 0)["f1"]
        sk = "semantic" if sem.shape[-1] == batch["semantic"].shape[-1] else "semantic_hr"
        r["iou_fluct"] = M.semantic_iou(sem[b], batch[sk][b].cpu().numpy())["iou_fluctuating"]
        rows.append(r)
    keys = ("ap50", "ap75", "pq", "ari", "bf1_05", "iou_fluct")
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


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


def fit(cfg: dict, overfit: bool = False, device: str | None = None) -> Path:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc = {**TRAIN_DEFAULTS, **cfg.get("train", {})}
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    heads = load_config(cfg.get("heads_config", "configs/heads.yaml"))
    scen = load_config(cfg.get("scenarios_config", "configs/scenarios.yaml"))
    run = data_dir() / "runs" / cfg["name"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run / "info.json").write_text(json.dumps(run_info(cfg, overfit=overfit), indent=1, default=str))

    model = build_model(cfg["model"]).to(dev)
    mtl = MultiTaskLoss(heads["heads"])
    emb_cfg = cfg.get("embedding_loss")
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / max(tc["warmup"], 1)) *
                                              0.5 * (1 + math.cos(math.pi * min(i / max(tc["iters"], 1), 1.0))))
    amp = bool(tc["amp"]) and dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    bank = SceneBank(data_dir(), "train", config=cfg.get("scenarios_config", "configs/scenarios.yaml"))
    tk = heads.get("targets", {})
    if overfit:
        batch = to_device(fixed_batch(bank, scen, tc["batch_size"], tc["overfit_H"], tc["overfit_T"], dev, seed), dev)
        batches = iter(lambda: batch, None)
    else:
        loader = RenderLoader(bank, tc["batch_size"], dev, seed, batches_per_epoch=tc["iters"], cfg=scen,
                              max_voxels=tc["max_voxels"])
        batches = iter(loader)

    log, t0, writer = open(run / "log.csv", "w", newline=""), time.time(), None
    for it in range(tc["iters"]):
        batch = to_device(next(batches), dev)
        targets = build_targets(batch, tk.get("boundary_sigma", 1.0), tk.get("ignore_band", 2))
        model.train()
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            out = model(batch["video"])
        loss, parts = compute_loss(out, targets, mtl, emb_cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        last = it == tc["iters"] - 1
        if it % tc["log_every"] == 0 or last:
            row = dict(iter=it, time=round(time.time() - t0, 1), loss=float(loss.detach()), lr=sched.get_last_lr()[0], **parts)
            if it % tc["eval_every"] == 0 or last:
                model.eval()
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    row.update(evaluate_batch(model(batch["video"]), batch, **cfg.get("predict", {})))
            if writer is None:
                keys = list(row) + [k for k in ("ap50", "ap75", "pq", "ari", "bf1_05", "iou_fluct") if k not in row]
                writer = csv.DictWriter(log, fieldnames=keys, restval="")
                writer.writeheader()
            writer.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()})
            log.flush()
    log.close()
    model.save(run / "last.pt", iters=tc["iters"])
    return run
