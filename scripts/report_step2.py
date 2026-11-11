"""Gate 2 figures and tables (called by make_report.py --step 2).

Targets of every head on 6 fixed val samples, plus a worked metric example on the whole fixed val
set against two references:
  - GT boundaries -> watershed: the upper bound of the "instances from boundaries" route
  - classical corrMap -> watershed: a training-free baseline
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl import metrics as M
from clim_dl.baselines.corrmap import corr_map
from clim_dl.data.dataset import PrerenderedDataset, collate
from clim_dl.inference.watershed import corrmap_watershed, instances_from_boundary
from clim_dl.targets import IGNORE, build_targets
from clim_dl.viz import _stretch, instance_rgb, plt

SCENARIOS = ("film_baseline", "film_irregular", "film_sparse", "shaped_emitters", "single_molecule", "single_crystal")
NEGATIVES = ["silent", "noise_only"]


def evaluate(s, dev):
    gt, gth = s.gt["instance"].numpy().astype(int), s.gt["instance_hr"].numpy().astype(int)
    sem = s.gt["semantic"].numpy()
    hr = gth.shape[0] // gt.shape[0]
    cm = corr_map(s.video.to(dev)).cpu().numpy()
    base = corrmap_watershed(cm)
    up = instances_from_boundary(gth > 0, s.gt["boundary_hr"].numpy(), fill=True)
    lab = M.instance_metrics(instances_from_boundary(gth > 0, s.gt["boundary_hr"].numpy()), gth)
    r = dict(sample_id=s.meta["sample_id"], scenario=s.meta["scene_scenario"], fsnr=s.meta["fsnr_median"],
             d_fwhm=s.meta["d_fwhm"], T=s.meta["T"], lab_ap50=lab["ap50"], lab_ap75=lab["ap75"], lab_pq=lab["pq"])
    base_hr = base.repeat(hr, 0).repeat(hr, 1)                 # baseline lives on the native grid
    for name, pred, ref in (("gtb", up, gth), ("cm", base, gt)):
        m = M.instance_metrics(pred, ref)
        r.update({f"{name}_{q}": m[q] for q in ("ap50", "ap75", "pq", "ari", "vi", "over_segmented", "under_segmented")})
    gb = s.gt["boundary_hr"].numpy()
    for name, pred in (("gtb", up), ("cm", base_hr)):          # boundaries compared on the hi-res grid
        pb = M.boundaries_from_instances(pred)
        for tag, tol in (("05", 0.5), ("1", 1.0)):
            r[f"{name}_bf1_{tag}"] = M.boundary_f1(pb, gb, tol * hr, gth >= 0)["f1"]
    r["cm_iou_fluct"] = M.semantic_iou((base > 0).astype(int), np.where(sem == 2, 0, sem), 2)["iou_fluctuating"]
    r["cm_fp_area"] = M.false_positive_area(base > 0, sem)
    ch = s.gt["corr_hr"].numpy().astype(np.float32)
    cu = np.clip(np.nan_to_num(cm), 0, 1).repeat(hr, 0).repeat(hr, 1)          # classical corrMap, nearest x4
    c = M.corr_metrics(cu, ch, s.gt["semantic_hr"].numpy() != IGNORE, s.gt["boundary_hr"].numpy(), hr)
    r.update(cm_psnr=c["psnr"], cm_ssim=c["ssim"], cm_bwidth=c["boundary_width_pred"], gt_bwidth=c["boundary_width_target"])
    return r, cm, base


def step2(out: Path):
    root = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    val = PrerenderedDataset(root, "val")
    vi = pd.DataFrame(val.index)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    picks = []
    for sc in SCENARIOS:
        d = vi[vi["scenario"] == sc].sort_values("fsnr_median").reset_index(drop=True)
        picks.append(d.iloc[len(d) // 2]["sample_id"])

    rows, keep = [], {}
    for i in range(len(val)):
        s = val[i]
        r, cm, base = evaluate(s, dev)
        rows.append(r)
        if r["sample_id"] in picks:
            keep[r["sample_id"]] = (s, cm, base, r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "worked_example_val.csv", index=False)

    # ---- figure 1: every target on 6 samples -----------------------------------------------------
    cols = ["input mean", "semantic target", "boundary target (x4, soft)", "instances (x4)", "corr_sr target (x4)",
            "ntraps target log(1+n)", "boundaries on mean"]
    fig, ax = plt.subplots(6, 7, figsize=(15.5, 13.6))
    sem_lut = np.array([[0, 0, 0], [0.2, 0.8, 0.3], [0.2, 0.3, 0.9]])
    for r_, sid in enumerate(picks):
        s = keep[sid][0]
        t = build_targets(collate([s]))
        mean = _stretch(s.video.float().mean(0).numpy())
        sem = t["semantic"][0].numpy()
        rgb = sem_lut[np.minimum(sem, 2)]
        rgb[sem == IGNORE] = 0.45
        b = t["boundary"][0, 0].numpy()
        ax[r_, 0].imshow(mean, cmap="gray")
        ax[r_, 1].imshow(rgb)
        ax[r_, 2].imshow(np.where(t["boundary_mask"][0, 0].numpy(), b, 0.35), cmap="gray", vmin=0, vmax=1)
        ax[r_, 3].imshow(instance_rgb(t["instance_hr"][0].numpy()))
        ax[r_, 4].imshow(t["corr_sr"][0, 0].numpy(), cmap="viridis", vmin=0, vmax=1)
        ax[r_, 5].set_facecolor("0.45")
        ax[r_, 5].imshow(t["ntraps"][0].numpy(), cmap="plasma", vmin=0, vmax=float(np.log1p(200)))
        hr = b.shape[0] // mean.shape[0]
        ov = np.repeat(np.repeat(mean, hr, 0), hr, 1)[..., None].repeat(3, 2)
        ov[s.gt["boundary_hr"].numpy()] = (1, 0.85, 0)
        ax[r_, 6].imshow(ov)
        m = s.meta
        ax[r_, 0].set_ylabel(f"{sid}\n{m['scene_scenario']}\nPSF {m['sigma']:.1f} px, {m['d_fwhm']:.1f} FWHM\n"
                             f"fSNR {m['fsnr_median']:.1f}, T={m['T']}", fontsize=7)
        for c_ in range(7):
            ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
            if r_ == 0:
                ax[r_, c_].set_title(cols[c_], fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "targets.png", dpi=95)
    plt.close(fig)

    # ---- figure 2: worked metric example on the same samples ---------------------------------------
    fig, ax = plt.subplots(4, 6, figsize=(15.5, 10.8))
    for c_, sid in enumerate(picks):
        s, cm, base, r = keep[sid]
        ax[0, c_].imshow(cm, cmap="viridis", vmin=0, vmax=1)
        ax[0, c_].set_title(f"{r['scenario']}\nfSNR {r['fsnr']:.1f}", fontsize=8)
        ax[1, c_].imshow(instance_rgb(s.gt["instance"].numpy()))
        ax[2, c_].imshow(instance_rgb(base, seed=1))
        ax[2, c_].set_title(f"AP50 {r['cm_ap50']:.2f}  PQ {r['cm_pq']:.2f}  ARI {r['cm_ari']:.2f}\n"
                            f"bF1@0.5px {r['cm_bf1_05']:.2f}  over {r['cm_over_segmented']}  under {r['cm_under_segmented']}", fontsize=7)
        ax[3, c_].imshow(s.gt["corr_hr"].numpy().astype(np.float32), cmap="viridis", vmin=0, vmax=1)
        ax[3, c_].set_title(f"classical vs target: PSNR {r['cm_psnr']:.1f} dB, SSIM {r['cm_ssim']:.2f}\n"
                            f"boundary width {r['cm_bwidth']:.1f} vs {r['gt_bwidth']:.1f} px", fontsize=7)
        for r_ in range(4):
            ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
    for r_, lab in enumerate(("classical corrMap", "GT instances (grey = ignore)", "baseline: corrMap + watershed",
                              "corr_sr target (x4)")):
        ax[r_, 0].set_ylabel(lab, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "worked_example.png", dpi=95)
    plt.close(fig)

    # ---- tables ----------------------------------------------------------------------------------------
    order = list(json.loads((root / "scenes" / "info_val.json").read_text())["config"]["scenarios"])
    pos = df[~df["scenario"].isin(NEGATIVES)]
    neg = df[df["scenario"].isin(NEGATIVES)]
    names = {"cm_ap50": "AP@0.5", "cm_ap75": "AP@0.75", "cm_pq": "PQ", "cm_ari": "ARI", "cm_vi": "VI",
             "cm_bf1_05": "bF1@0.5px", "cm_bf1_1": "bF1@1px", "cm_iou_fluct": "IoU fluct.", "cm_psnr": "corr PSNR dB",
             "cm_ssim": "corr SSIM", "cm_bwidth": "bnd width px"}
    g = pos.groupby("scenario")[list(names)].mean().rename(columns=names)
    g = g.loc[[o for o in order if o in g.index]]
    g.loc["ALL (with domains)"] = pos[list(names)].mean().rename(names)
    fbin = pd.cut(pos["fsnr"], [0, 0.5, 1, 2, 5, 100])
    by_f = pos.groupby(fbin, observed=True)[["cm_ap50", "cm_pq", "cm_ari", "cm_bf1_05"]].mean().rename(columns=names)
    by_f.insert(0, "samples", pos.groupby(fbin, observed=True).size())
    up = pos[["gtb_ap50", "gtb_ap75", "gtb_pq", "gtb_ari", "gtb_bf1_05"]].mean()
    lines = ["### Baseline: classical corrMap + watershed on the 300 fixed val samples (mean per scenario)", "",
             g.round(2).to_markdown(), "",
             "### Same baseline by median fluctuation SNR of the sample", "", by_f.round(2).to_markdown(), "",
             "### Upper bound of the boundary route: GT boundaries -> watershed (hi-res), samples with domains", "",
             f"AP@0.5 {up['gtb_ap50']:.3f} | AP@0.75 {up['gtb_ap75']:.3f} | PQ {up['gtb_pq']:.3f} | "
             f"ARI {up['gtb_ari']:.3f} | bF1@0.5px {up['gtb_bf1_05']:.3f}", "",
             f"### Negatives (silent + noise-only, {len(neg)} samples)", "",
             f"Baseline false-positive area: mean {100 * neg['cm_fp_area'].mean():.1f} % of the image; "
             f"samples with at least one false instance: {100 * (neg['cm_ap50'] < 1).mean():.0f} %", "",
             f"Boundary width in the `corr_sr` target: median {pos['gt_bwidth'].median():.2f} native px; "
             f"in the classical corrMap: median {pos['cm_bwidth'].median():.2f} native px", ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("picks", picks)
    print("report folder MB:", round(sum(f.stat().st_size for f in out.iterdir()) / 2 ** 20, 2))
