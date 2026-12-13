"""Build the figures and tables of a gate report.

  python scripts/make_report.py --step 1 [--out reports/step1]
Uses the fixed pre-rendered val set (by sample ID), so reports are comparable across steps.
REPORT.md itself is written by hand around the generated `tables.md`.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clim_dl import data_dir
from clim_dl.data.dataset import PrerenderedDataset, load_sample
from clim_dl.viz import plt, save_gif, save_panel


def step1(out: Path):
    root = data_dir()
    out.mkdir(parents=True, exist_ok=True)
    val, test = PrerenderedDataset(root, "val"), PrerenderedDataset(root, "test")
    idx = pd.concat([pd.DataFrame(val.index).assign(split="val"), pd.DataFrame(test.index).assign(split="test")])
    lines = []

    # ---- scenario table ------------------------------------------------------------------------------
    cnt = {}
    for split in ("train", "val", "test"):
        f = root / "scenes" / f"manifest_{split}.parquet"
        if f.exists():
            cnt[split] = pd.read_parquet(f).groupby("scenario").size()
    tab = pd.DataFrame(cnt).fillna(0).astype(int)
    g = idx.groupby("scenario")
    tab["instances / sample"] = g["n_instances"].mean().round(1)
    tab["ignored domains %"] = (100 * g["n_ignored"].sum() / (g["n_ignored"].sum() + g["n_instances"].sum()).clip(lower=1)).round(1)
    tab["empty-GT samples %"] = (100 * g.apply(lambda d: (d["n_instances"] == 0).mean(), include_groups=False)).round(0)
    tab["median fSNR"] = g["fsnr_median"].median().round(2)
    order = list(json.loads((root / "scenes" / "info_val.json").read_text())["config"]["scenarios"])
    tab = tab.loc[[o for o in order if o in tab.index]]
    tab.loc["TOTAL"] = [tab[c].sum() if c in cnt else np.nan for c in tab.columns]
    lines += ["### Scenario table (realised counts; last four columns from the 600 rendered val+test samples)", "",
              tab.to_markdown(), ""]

    # ---- parameter histograms -----------------------------------------------------------------------
    dom = {k: [] for k in ("fsnr", "diam_fwhm", "n_traps", "eps", "tau_c", "duty")}
    for ds in (val, test):
        for r in ds.index:
            with np.load(ds.dir / r["file"]) as z:
                keep = (z["dom_kind"] == 0)
                for k in dom:
                    dom[k].append(z[f"dom_{k}"][keep])
    dom = {k: np.concatenate(v) for k, v in dom.items()}
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.2))
    lg = lambda lo, hi, n=40: np.logspace(np.log10(lo), np.log10(hi), n)
    def h(a, x, bins, title, log=True):
        a.hist(x, bins=bins, color="#3b6ea5"); a.set_title(title, fontsize=9)
        if log:
            a.set_xscale("log")
    film = idx["scenario"].str.startswith(("film", "high", "low", "silent"))
    h(ax[0, 0], idx.loc[film, "d_fwhm"], lg(0.2, 40), "domain size / PSF FWHM (film samples)")
    h(ax[0, 1], idx["sigma"], 30, "σ_PSF (native px)", log=False)
    h(ax[0, 2], np.clip(dom["fsnr"], 1e-2, None), lg(1e-2, 60), "realised fSNR per fluctuating domain")
    ax[0, 3].loglog(idx["fsnr_target"], idx["fsnr_median"].clip(lower=1e-2), ".", ms=3, color="#3b6ea5")
    ax[0, 3].plot([0.1, 40], [0.1, 40], "k--", lw=0.7); ax[0, 3].set_title("sample fSNR: target (x) vs realised median (y)", fontsize=9)
    h(ax[1, 0], dom["n_traps"], lg(1, 500), "n_traps per domain")
    h(ax[1, 1], dom["eps"], lg(0.01, 60), "ε per domain (>1: single molecules)")
    h(ax[1, 2], dom["tau_c"], lg(2, 200), "τ_c per domain (frames, before binning)")
    h(ax[1, 3], idx["T"], lg(50, 2048), "frames per sample T")
    fig.tight_layout(); fig.savefig(out / "histograms.png", dpi=100); plt.close(fig)
    q = lambda x: np.round(np.percentile(x, [5, 50, 95]), 3).tolist()
    stats = dict(fsnr_domain_p5_50_95=q(dom["fsnr"]), sigma_p5_50_95=q(idx["sigma"]), T_p5_50_95=q(idx["T"]),
                 d_fwhm_film_p5_50_95=q(idx.loc[film, "d_fwhm"]), n_traps_p5_50_95=q(dom["n_traps"]),
                 frac_domains_fsnr_above_2=float((dom["fsnr"] > 2).mean()),
                 emccd_frac=float(idx["emccd"].mean()), rendered_gb=float(idx["bytes"].sum() / 2 ** 30),
                 H_counts=idx["H"].value_counts().sort_index().to_dict())
    for split in ("train", "val", "test"):
        f = root / "scenes" / f"info_{split}.json"
        if f.exists():
            i = json.loads(f.read_text())
            stats[f"scenes_{split}"] = dict(n=i["n"], gb=round(i["total_bytes"] / 2 ** 30, 3),
                                           seconds=round(i["seconds"]), git=i["git"])
    (out / "stats.json").write_text(json.dumps(stats, indent=1))

    # ---- two examples per scenario: the median one and a bad (low-fSNR) one ---------------------------
    vi = pd.DataFrame(val.index)
    lines += ["### Examples (fixed val samples: median-fSNR and low-fSNR example per scenario)", ""]
    for sc in tab.index[:-1]:
        d = vi[vi["scenario"] == sc].sort_values("fsnr_median").reset_index(drop=True)
        picks = [d.iloc[len(d) // 2], d.iloc[max(0, len(d) // 10)]]
        samples = [load_sample(val.dir / p["file"]) for p in picks]
        save_panel(samples, out / f"panel_{sc}.png", dpi=105)
        lines += [f"**{sc}**", "", f"![{sc}](panel_{sc}.png)", ""]
        gifs = []
        for s, tag in zip(samples, ("median", "bad")):
            name = f"{sc}_{tag}.gif"
            save_gif(s.video, out / name)
            gifs.append(f"![{name}]({name})")
        lines += [" ".join(gifs), ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    sizes = sorted(((f.stat().st_size, f.name) for f in out.iterdir()), reverse=True)
    print("report folder MB:", round(sum(s for s, _ in sizes) / 2 ** 20, 2), "largest:", sizes[:3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(__file__).resolve().parents[1] / "reports" / f"step{a.step}")
    if a.step == 4:
        from report_step4 import step4
        step4(out)
    elif a.step == 3:
        from report_step3 import step3
        step3(out)
    elif a.step == 2:
        from report_step2 import step2
        step2(out)
    else:
        step1(out)
