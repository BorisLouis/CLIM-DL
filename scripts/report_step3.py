"""Gate 3 figures and tables (called by make_report.py --step 3).

Needs: runs/overfit_* (scripts/train.py --overfit), reports/step3/bench.json (bench_models.py),
reports/step3/baselines_val.csv (eval_baselines.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl.runs import find_run
from clim_dl import metrics as M
from clim_dl.baselines.b0 import b0_instances
from clim_dl.baselines.clim import clim_segment
from clim_dl.data.bank import SceneBank
from clim_dl.data.dataset import PrerenderedDataset
from clim_dl.inference.predict import instances_from_outputs
from clim_dl.models import ClimNet
from clim_dl.sim.scene import load_config
from clim_dl.train import fixed_batch, to_device
from clim_dl.viz import _stretch, instance_rgb, plt

RUNS = {"overfit_a_convs": "A convs (default)", "overfit_a_unet": "A unet", "overfit_a_corr": "A convs + corr input",
        "overfit_b": "B embedding"}
SCENARIOS = ("film_baseline", "film_irregular", "film_sparse", "shaped_emitters", "single_molecule", "single_crystal")
NEGATIVES = ["silent", "noise_only"]


def _run(name):
    """Run folder by short name (a non-existing path if missing, so .exists() checks still work)."""
    return find_run(name) or data_dir() / "runs" / "_missing" / name


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])


def step3(out: Path):
    root = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- overfit-one-batch curves ----------------------------------------------------------------
    logs = {k: pd.read_csv(_run(k) / "log.csv") for k in RUNS if (_run(k) / "log.csv").exists()}
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for k, d in logs.items():
        e = d.dropna(subset=["pq"])
        ax[0].semilogy(d["iter"], d["loss"], label=RUNS[k])
        for a_, col in zip(ax[1:], ("bf1_05", "pq", "ari")):
            a_.plot(e["iter"], e[col], "o-", ms=3, label=RUNS[k])
    for a_, t in zip(ax, ("training loss (one fixed batch)", "boundary F1 @ 0.5 native px", "PQ", "ARI")):
        a_.set_title(t, fontsize=9); a_.set_xlabel("iteration", fontsize=8); a_.grid(alpha=0.3)
    for a_ in ax[1:]:
        a_.set_ylim(0, 1)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "overfit_curves.png", dpi=100); plt.close(fig)
    last = pd.DataFrame({RUNS[k]: d.dropna(subset=["pq"]).iloc[-1][["loss", "ap50", "ap75", "pq", "ari", "bf1_05", "iou_fluct"]]
                         for k, d in logs.items()}).T.astype(float)
    last.insert(0, "s / iteration", [round(d["time"].iloc[-1] / d["iter"].iloc[-1], 2) for d in logs.values()])
    lines += ["### Overfit-one-batch: scores on the memorised batch after the last iteration", "", last.round(3).to_markdown(), ""]

    # ---- what the overfitted models output on that batch ---------------------------------------------
    scen = load_config("configs/scenarios.yaml")
    bank = SceneBank(root, "train", config="configs/scenarios.yaml")
    batch = to_device(fixed_batch(bank, scen, 4, 96, 300, dev, 0), dev)
    outs = {}
    for k in ("overfit_a_convs", "overfit_b"):
        m = ClimNet.load(_run(k) / "last.pt", dev).eval()
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            outs[k] = {n: v.float() for n, v in m(batch["video"]).items()}
    pa = instances_from_outputs(outs["overfit_a_convs"])
    pb = instances_from_outputs(outs["overfit_b"])
    gt_fg = batch["instance"] > 0
    from clim_dl.inference.cluster import cluster_embedding
    ari_gtfg = [M.instance_metrics(cluster_embedding(outs["overfit_b"]["embedding"][b], gt_fg[b]),
                                   batch["instance"][b].cpu().numpy().astype(int))["ari"] for b in range(4)]
    lines += [f"Model B with the true foreground mask instead of the predicted one: ARI {np.mean(ari_gtfg):.3f} "
              "(the predicted mask also covers the weak domains that the ground truth marks as 'ignore').", ""]
    cols = ["input mean", "GT clusters (x4)", "A: boundary (x4)", "A: clusters (x4)", "A: corr_sr (x4)", "corr_sr target",
            "B: embedding (3 of 16)", "B: clusters"]
    fig, ax = plt.subplots(4, 8, figsize=(16, 8.3))
    for b in range(4):
        e = outs["overfit_b"]["embedding"][b, :3].permute(1, 2, 0).cpu().numpy()
        e = (e - e.min((0, 1))) / np.ptp(e, axis=(0, 1)).clip(1e-6)
        ims = [(_stretch(batch["video"][b].float().mean(0).cpu().numpy()), dict(cmap="gray")),
               (instance_rgb(batch["instance_hr"][b].cpu().numpy()), {}),
               (torch.sigmoid(outs["overfit_a_convs"]["boundary"][b, 0]).cpu().numpy(), dict(cmap="gray", vmin=0, vmax=1)),
               (instance_rgb(pa[b]), {}),
               (outs["overfit_a_convs"]["corr_sr"][b, 0].cpu().numpy(), dict(cmap="viridis", vmin=0, vmax=1)),
               (batch["corr_hr"][b].float().cpu().numpy(), dict(cmap="viridis", vmin=0, vmax=1)),
               (e, {}), (instance_rgb(pb[b]), {})]
        for c, (im, kw) in enumerate(ims):
            ax[b, c].imshow(im, **kw); off(ax[b, c])
            if b == 0:
                ax[b, c].set_title(cols[c], fontsize=9)
        mt = batch["meta"][b]
        ax[b, 0].set_ylabel(f"{mt['scene_scenario']}\nfSNR {mt['fsnr_median']:.1f}, {mt['d_fwhm']:.1f} FWHM", fontsize=7)
    fig.tight_layout(); fig.savefig(out / "overfit_outputs.png", dpi=72); plt.close(fig)

    # ---- memory / speed ---------------------------------------------------------------------------------
    bj = json.loads((out / "bench.json").read_text())
    fmt = lambda x: "OOM" if x[0] is None else f"{x[0]:.2f} s / {x[1]:.1f} GB"
    rows = []
    for name, r in bj["models"].items():
        row = {"model": name, "parameters": f"{r['params'] / 1e6:.2f} M"}
        for H in (128, 512):
            for T in (100, 500, 2000):
                k = f"{H}_{T}"
                row[f"infer {H}², T={T}"] = fmt(r["infer"][k]) if k in r["infer"] else "not run"
        for T in (100, 500, 2000):
            k = f"128_{T}"
            row[f"train 128², T={T}"] = fmt(r["train"][k]) if k in r["train"] else "not run"
        rows.append(row)
    bt = pd.DataFrame(rows).set_index("model")
    lines += [f"### Parameters, speed and peak GPU memory ({bj['gpu']}, mixed precision)", "",
              "Inference: one movie. Training: one step, batch 4 (batch 2 at T = 2000).", "",
              bt[[c for c in bt.columns if not c.startswith("train")]].to_markdown(), "",
              bt[[c for c in bt.columns if c.startswith("train")]].to_markdown(), "",
              "Post-processing and training-free baselines (seconds): " +
              ", ".join(f"{k} {v}" for k, v in bj["post"].items()), ""]

    # ---- baselines on the fixed val set -------------------------------------------------------------------
    df = pd.read_csv(out / "baselines_val.csv")
    s2 = Path(out.parent / "step2" / "worked_example_val.csv")
    if s2.exists():
        df = df.merge(pd.read_csv(s2)[["sample_id", "cm_ap50", "cm_pq", "cm_ari", "cm_bf1_05"]], on="sample_id", how="left")
    pos, neg = df[~df["scenario"].isin(NEGATIVES)], df[df["scenario"].isin(NEGATIVES)]
    order = list(json.loads((root / "scenes" / "info_val.json").read_text())["config"]["scenarios"])
    names = {"clim_ap50": "CLIM AP@0.5", "clim_pq": "CLIM PQ", "clim_ari": "CLIM ARI", "clim_bf1_05": "CLIM bF1@0.5px",
             "b0_ap50": "B0 AP@0.5", "b0_pq": "B0 PQ", "b0_ari": "B0 ARI", "b0_bf1_05": "B0 bF1@0.5px"}
    if "cm_pq" in df:
        names.update({"cm_ap50": "watershed AP@0.5", "cm_pq": "watershed PQ"})
    g = pos.groupby("scenario")[list(names)].mean().rename(columns=names)
    g = g.loc[[o for o in order if o in g.index]]
    g.insert(0, "samples", pos.groupby("scenario").size())
    g.loc["ALL (with domains)"] = [len(pos)] + pos[list(names)].mean().tolist()
    fbin = pd.cut(pos["fsnr"], [0, 0.5, 1, 2, 5, 100])
    by_f = pos.groupby(fbin, observed=True)[list(names)].mean().rename(columns=names)
    by_f.insert(0, "samples", pos.groupby(fbin, observed=True).size())
    lines += [f"### Training-free baselines on the {len(df)} fixed val samples (mean per scenario)", "",
              "CLIM = Python port of classical CLIM; B0 = trace as embedding + mean-shift; watershed = crude baseline of Gate 2.", "",
              g.round(2).to_markdown(), "", "### Same baselines by median fluctuation SNR of the sample", "",
              by_f.round(2).to_markdown(), "",
              f"Negatives (silent + noise-only, {len(neg)} samples): false-positive area CLIM "
              f"{100 * neg['clim_fp_area'].mean():.1f} %, B0 {100 * neg['b0_fp_area'].mean():.1f} %; samples with at least one "
              f"false cluster: CLIM {100 * (neg['clim_n_pred'] > 0).mean():.0f} %, B0 {100 * (neg['b0_n_pred'] > 0).mean():.0f} %.", "",
              f"Time per movie: CLIM port median {df['clim_time'].median():.1f} s (threshold scan of 7 values), "
              f"B0 median {df['b0_time'].median():.2f} s. CLIM threshold chosen: median {df['clim_thr'].median():.2f}.", ""]

    # ---- baseline examples ----------------------------------------------------------------------------------------
    val = PrerenderedDataset(root, "val")
    vi = pd.DataFrame(val.index)
    fig, ax = plt.subplots(4, 6, figsize=(15, 10.2))
    for c, sc in enumerate(SCENARIOS):
        d = vi[vi["scenario"] == sc].sort_values("fsnr_median").reset_index(drop=True)
        s = val[int(vi.index[vi["sample_id"] == d.iloc[len(d) // 2]["sample_id"]][0])]
        v = s.video.to(dev)
        res, p0 = clim_segment(v), b0_instances(v)
        gt = s.gt["instance"].numpy().astype(int)
        ax[0, c].imshow(res["corr_map"], cmap="viridis", vmin=0, vmax=1)
        ax[0, c].set_title(f"{sc}\nfSNR {s.meta['fsnr_median']:.1f}, T={s.meta['T']}", fontsize=8)
        ax[1, c].imshow(instance_rgb(gt))
        for r_, (p, nm) in enumerate(((res["mask"], f"thr {res['threshold']:.2f}"), (p0, "")), start=2):
            mm = M.instance_metrics(p, gt)
            ax[r_, c].imshow(instance_rgb(p, seed=1))
            ax[r_, c].set_title(f"{nm} AP50 {mm['ap50']:.2f} PQ {mm['pq']:.2f} ARI {mm['ari']:.2f}", fontsize=7)
        for r_ in range(4):
            off(ax[r_, c])
    for r_, lab in enumerate(("classical corrMap", "GT clusters (grey = ignore)", "classical CLIM (Python port)", "B0: trace embedding")):
        ax[r_, 0].set_ylabel(lab, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "baselines.png", dpi=72); plt.close(fig)

    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("report folder MB:", round(sum(f.stat().st_size for f in out.iterdir()) / 2 ** 20, 2))
