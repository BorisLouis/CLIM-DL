"""Gate 4 figures and tables (called by make_report.py --step 4).

Needs: runs/<name>/ (scripts/train.py), reports/step4/<name>_test.csv (scripts/evaluate.py) for every run in
RUNS that exists, and reports/step4/baselines_test.csv (scripts/eval_baselines.py --split test).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clim_dl import data_dir
from clim_dl.runs import find_run
from clim_dl.baselines.clim import clim_segment
from clim_dl.data.dataset import PrerenderedDataset
from clim_dl.inference.predict import instances_from_outputs
from clim_dl.models import ClimNet
from clim_dl.viz import _stretch, instance_rgb, plt, save_gif

# run name -> label. The first existing run of FINAL_A / FINAL_B is used for the example panels.
RUNS = {"a_1h": "A raw stack, 1 h", "a_corr_1h": "A + correlation input, 1 h", "a_unet_1h": "A + UNet decoder, 1 h",
        "a_fix_1h": "A adjusted, 1 h", "b_1h": "B embedding, 1 h", "a_4h": "A final, 4 h", "b_4h": "B final, 4 h"}
FINAL_A, FINAL_B = ("a_4h", "a_fix_1h", "a_1h"), ("b_4h", "b_1h")
NEGATIVES = ["silent", "noise_only"]
COLS = {"ap50": "AP@0.5", "ap75": "AP@0.75", "pq": "PQ", "ari": "ARI", "bf1_05": "bF1@0.5px", "bf1_1": "bF1@1px"}


def _run(name):
    """Run folder by short name (a non-existing path if missing, so .exists() checks still work)."""
    return find_run(name) or data_dir() / "runs" / "_missing" / name


def off(ax):
    ax.set_xticks([]); ax.set_yticks([])


def methods(out: Path) -> dict:
    """label -> DataFrame with the COLS columns (+ sample info), all on the same test samples."""
    res = {}
    f = out / "baselines_test.csv"
    if f.exists():
        b = pd.read_csv(f)
        info = ["sample_id", "scenario", "fsnr", "d_fwhm", "T", "H", "n_gt"]
        for pre, name in (("clim", "classical CLIM (port)"), ("b0", "B0 (trace embedding)")):
            d = b[info + [c for c in b if c.startswith(pre + "_")]].rename(columns=lambda c: c[len(pre) + 1:] if c.startswith(pre + "_") else c)
            res[name] = d
    for k, lab in RUNS.items():
        f = out / f"{k}_test.csv"
        if f.exists():
            d = pd.read_csv(f)
            res[lab] = d[[c for c in d if not c.startswith("ws_")]].rename(columns={"time_net": "time"})
            if "ws_pq" in d:
                w = d[[c for c in d if c.startswith("ws_") or c in ("sample_id", "scenario", "fsnr", "d_fwhm", "T", "H")]]
                res[lab + " + watershed"] = w.rename(columns=lambda c: c[3:] if c.startswith("ws_") else c)
    return res


def table(res: dict, by=None, col=None) -> pd.DataFrame:
    """Mean scores over samples with domains: overall (by=None) or one column `col` split by `by`."""
    rows = {}
    for name, d in res.items():
        d = d[~d["scenario"].isin(NEGATIVES) & (d["n_gt"] > 0)]
        if by is None:
            r = d[[c for c in COLS if c in d]].mean().rename(COLS)
            if "time" in d:
                r["s / movie (median)"] = d["time"].median()
            rows[name] = r
        else:
            rows[name] = d.groupby(by(d), observed=True)[col].mean()
    return pd.DataFrame(rows).T


@torch.no_grad()
def run_model(run: Path, video, dev):
    m = ClimNet.load(run / "best.pt", dev).eval()
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        return {k: v.float() for k, v in m(video[None].to(dev)).items()}


def panel(samples, runs, path: Path, dev, dpi=58):
    """One row per sample: input | classical corrMap | GT | A boundary | A clusters | A watershed | corr_sr | target | B."""
    cols = ["input mean", "classical corrMap", "GT clusters (x4)", "A: boundary (x4)", "A: clusters", "A: + watershed",
            "A: corr_sr (x4)", "corr_sr target", "B: clusters"]
    fig, ax = plt.subplots(len(samples), len(cols), figsize=(2 * len(cols), 2.05 * len(samples)), squeeze=False)
    for r, s in enumerate(samples):
        v = s.video
        ims = [(_stretch(v.float().mean(0).numpy()), dict(cmap="gray")),
               (clim_segment(v.to(dev))["corr_map"], dict(cmap="viridis", vmin=0, vmax=1)),
               (instance_rgb(s.gt["instance_hr"].numpy()), {})]
        if runs.get("A"):
            o = run_model(_run(runs["A"]), v, dev)
            ims += [(torch.sigmoid(o["boundary"][0, 0]).cpu().numpy(), dict(cmap="gray", vmin=0, vmax=1)),
                    (instance_rgb(instances_from_outputs(o)[0]), {}),
                    (instance_rgb(instances_from_outputs(o, fill=True, rescue=True)[0]), {}),
                    (o["corr_sr"][0, 0].cpu().numpy(), dict(cmap="viridis", vmin=0, vmax=1))]
        else:
            ims += [None] * 4
        ims.append((s.gt["corr_hr"].float().numpy(), dict(cmap="viridis", vmin=0, vmax=1)))
        if runs.get("B"):
            o = run_model(_run(runs["B"]), v, dev)
            ims.append((instance_rgb(instances_from_outputs(o, **runs.get("B_kw", {}))[0]), {}))
        else:
            ims.append(None)
        for c, im in enumerate(ims):
            if im is not None:
                ax[r, c].imshow(im[0], **im[1])
            off(ax[r, c])
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=9)
        m = s.meta
        ax[r, 0].set_ylabel(f"{m['scene_scenario']}\nfSNR {m['fsnr_median']:.1f}, {m['d_fwhm']:.1f} FWHM\nT={m['T']}", fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=dpi); plt.close(fig)


def step4(out: Path):
    root = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lines = []
    runs = [k for k in RUNS if (_run(k) / "val.csv").exists()]

    # ---- training curves ----------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.6))
    info = []
    for k in runs:
        lg = pd.read_csv(_run(k) / "log.csv")
        va = pd.read_csv(_run(k) / "val.csv")
        va = va[va["scenario"] == "ALL"]
        ax[0].semilogy(lg["time"] / 60, lg["loss"].rolling(50, min_periods=1).mean(), label=RUNS[k])
        for a_, c in zip(ax[1:], ("score", "pq", "bf1_05")):
            a_.plot(va["time"] / 60, va[c], "o-", ms=3, label=RUNS[k])
        info.append({"run": RUNS[k], "iterations": int(lg["iter"].iloc[-1]) + 1, "hours": round(lg["time"].iloc[-1] / 3600, 2),
                     "s / iteration": round(lg["time"].iloc[-1] / (lg["iter"].iloc[-1] + 1), 2),
                     "best val score": va["score"].max(), "at iteration": int(va.loc[va["score"].idxmax(), "iter"])})
    for a_, t in zip(ax, ("training loss (running mean)", "val score = (PQ + bF1@0.5px) / 2, samples with domains", "val PQ", "val boundary F1 @ 0.5 px")):
        a_.set_title(t, fontsize=9); a_.set_xlabel("minutes", fontsize=8); a_.grid(alpha=0.3)
    for a_ in ax[1:]:
        a_.set_ylim(0, 1)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=90); plt.close(fig)
    lines += ["### Training runs", "", pd.DataFrame(info).set_index("run").round(3).to_markdown(), ""]

    # ---- test tables -----------------------------------------------------------------------------------
    res = methods(out)
    n_pos = int(((~next(iter(res.values()))["scenario"].isin(NEGATIVES)) & (next(iter(res.values()))["n_gt"] > 0)).sum())
    lines += [f"### Fixed test set, {n_pos} samples that contain domains (mean)", "", table(res).round(3).to_markdown(), ""]
    order = list(json.loads((root / "scenes" / "info_test.json").read_text())["config"]["scenarios"])
    for col in ("pq", "bf1_05"):
        t = table(res, lambda d: d["scenario"], col)
        lines += [f"### {COLS[col]} per scenario", "", t[[o for o in order if o in t.columns]].round(2).to_markdown(), ""]
        t = table(res, lambda d: pd.cut(d["fsnr"], [0, 0.5, 1, 2, 5, 100]), col)
        lines += [f"### {COLS[col]} by median fluctuation SNR of the sample", "", t.round(2).to_markdown(), ""]
        t = table(res, lambda d: pd.cut(d["d_fwhm"], [0, 1, 2, 4, 100]), col)
        lines += [f"### {COLS[col]} by domain diameter (in PSF FWHM)", "", t.round(2).to_markdown(), ""]
    neg = {n: d[d["scenario"].isin(NEGATIVES)] for n, d in res.items()}
    nt = pd.DataFrame({n: {"false-positive area %": 100 * d["fp_area"].mean(),
                           "samples with a false cluster %": 100 * (d["n_pred"] > 0).mean()} for n, d in neg.items()}).T
    lines += [f"### Negatives (silent + noise-only, {len(next(iter(neg.values())))} samples)", "", nt.round(1).to_markdown(), ""]

    # ---- examples ------------------------------------------------------------------------------------------
    pick = {"A": next((k for k in FINAL_A if k in runs), None), "B": next((k for k in FINAL_B if k in runs), None)}
    if pick["B"]:
        import yaml
        pick["B_kw"] = yaml.safe_load((_run(pick["B"]) / "config.yaml").read_text()).get("predict", {})
    test = PrerenderedDataset(root, "test")
    ti = pd.DataFrame(test.index)
    ex, bad = [], []
    for sc in [o for o in order if o not in ("noise_only",)]:
        d = ti[ti["scenario"] == sc].sort_values("fsnr_median")
        if len(d):
            ex.append(int(d.index[len(d) // 2]))
            if sc != "silent":
                bad.append(int(d.index[len(d) // 10]))
    samples = [test[i] for i in ex]
    lines += ["### Examples: the median-fSNR test sample of each scenario", ""]
    for j in range(0, len(samples), 5):
        panel(samples[j:j + 5], pick, out / f"examples_{j // 5 + 1}.png", dev)
        lines += [f"![examples](examples_{j // 5 + 1}.png)", ""]
    lines += ["### Bad examples: a low-fSNR test sample (10th percentile) of each scenario", ""]
    bs = [test[i] for i in bad]
    for j in range(0, len(bs), 5):
        panel(bs[j:j + 5], pick, out / f"examples_bad_{j // 5 + 1}.png", dev)
        lines += [f"![bad examples](examples_bad_{j // 5 + 1}.png)", ""]
    gifs = []
    for s in samples:
        name = f"{s.meta['scene_scenario']}.gif"
        save_gif(s.video, out / name)
        gifs.append(f"![{name}]({name})")
    lines += ["Input movies of the examples above, in the same order:", "", " ".join(gifs), ""]

    # ---- failures of the final model A: lowest PQ among samples with fSNR > 2 --------------------------
    if pick["A"] and (out / f"{pick['A']}_test.csv").exists():
        d = pd.read_csv(out / f"{pick['A']}_test.csv")
        d = d[(d["n_gt"] > 0) & (d["fsnr"] > 2) & ~d["scenario"].isin(NEGATIVES)].sort_values("pq").head(5)
        idx = [int(ti.index[ti["sample_id"] == sid][0]) for sid in d["sample_id"]]
        panel([test[i] for i in idx], pick, out / "failures.png", dev)
        lines += ["### Failure gallery: the 5 lowest PQ of model A among test samples with fSNR > 2", "",
                  "![failures](failures.png)", "", d[["sample_id", "scenario", "fsnr", "d_fwhm", "T", "pq", "bf1_05"]].round(2).to_markdown(index=False), ""]

    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    sizes = sorted(((f.stat().st_size, f.name) for f in out.iterdir()), reverse=True)
    print("report folder MB:", round(sum(s for s, _ in sizes) / 2 ** 20, 2), "largest:", sizes[:3])
