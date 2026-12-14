"""Look at what model B's pixel embedding encodes, before any clustering.

Per sample (one figure row):
  mean | GT clusters | P(fluctuating) | embedding PCA -> RGB | embedding edge map | B mean-shift | B graph | PCA scatter
- PCA -> RGB: the 3 main directions of the 16-D embedding (fitted on foreground pixels) shown as colours.
  Same colour = similar embedding. Training only pushes apart domains that touch (loss radius 3 px), so
  distant domains may share a colour; that is expected.
- Edge map: largest embedding distance from a pixel to its 4 neighbours. The loss wants < 2*delta_v = 1
  inside a domain and > 2*delta_d - 2*delta_v = 2 across a boundary between two domains, so this is the
  embedding's own "boundary map" (compare it with model A's boundary output).
- PCA scatter: foreground pixels in the first two PCA directions, coloured like the GT (sim) or like the
  mean-shift clusters (real movie).
Simulated samples also get numbers (CSV): spread inside a domain and distance between touching domains,
against the margins the loss asks for.

  python scripts/inspect_embedding.py --run b_4h --split val --per-scenario 2
  python scripts/inspect_embedding.py --run b_4h --movie E:/path/movie.tif [--crop y0 y1 x0 x1] [--frames N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from clim_dl import data_dir
from clim_dl.data.dataset import PrerenderedDataset
from clim_dl.inference.cluster import cluster_embedding
from clim_dl.losses.discriminative import neighbour_pairs
from clim_dl.models import ClimNet
from clim_dl.runs import run_dir
from clim_dl.viz import _stretch, instance_rgb, plt

FLUCT = 1


@torch.no_grad()
def run_b(model, video, dev):
    with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        out = model(video[None].to(dev))
    emb, sem = out["embedding"][0].float(), torch.softmax(out["semantic"][0].float(), 0)
    return emb, sem[FLUCT], sem.argmax(0) == FLUCT


def pca_rgb(emb: torch.Tensor, fg: torch.Tensor):
    """emb (D,H,W) -> rgb (H,W,3), projection (H,W,3), explained-variance ratios of the first 3 PCs."""
    D, H, W = emb.shape
    X = emb.permute(1, 2, 0).reshape(-1, D)
    ref = X[fg.reshape(-1)] if int(fg.sum()) > 10 else X
    mu = ref.mean(0)
    U, S, V = torch.linalg.svd(ref - mu, full_matrices=False)
    ev = (S ** 2 / (S ** 2).sum()).cpu().numpy()
    P = ((X - mu) @ V[:3].T).reshape(H, W, 3).cpu().numpy()
    Pr = P[fg.cpu().numpy()] if int(fg.sum()) > 10 else P.reshape(-1, 3)
    lo, hi = np.percentile(Pr, 1, axis=0), np.percentile(Pr, 99, axis=0)
    rgb = np.clip((P - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    rgb[~fg.cpu().numpy()] *= 0.25
    return rgb, P, ev[:3]


def edge_map(emb: torch.Tensor) -> np.ndarray:
    d = torch.zeros(emb.shape[1:], device=emb.device)
    dy = (emb[:, 1:] - emb[:, :-1]).norm(dim=0)
    dx = (emb[:, :, 1:] - emb[:, :, :-1]).norm(dim=0)
    d[1:] = torch.maximum(d[1:], dy); d[:-1] = torch.maximum(d[:-1], dy)
    d[:, 1:] = torch.maximum(d[:, 1:], dx); d[:, :-1] = torch.maximum(d[:, :-1], dx)
    return d.cpu().numpy()


def emb_stats(emb: torch.Tensor, inst: torch.Tensor, dv: float, dd: float) -> dict:
    """Per sample: how well the embedding meets the loss margins on the GT instances."""
    inst = inst.long().to(emb.device)
    m = inst > 0
    K = int(inst.max())
    if K < 1 or int(m.sum()) == 0:
        return {}
    D = emb.shape[0]
    x, lab = emb.permute(1, 2, 0)[m], inst[m]
    cnt = torch.bincount(lab, minlength=K + 1).float()
    mu = torch.zeros(K + 1, D, device=emb.device).index_add_(0, lab, x) / cnt.clamp(min=1)[:, None]
    dist = (x - mu[lab]).norm(dim=1)
    r = dict(n_inst=int((cnt[1:] > 0).sum()), intra_median=float(dist.median()),
             frac_within_dv=float((dist < dv).float().mean()), emb_norm_median=float(x.norm(dim=1).median()))
    pr = neighbour_pairs(inst.cpu(), 1).to(emb.device)
    if len(pr):
        cd = (mu[pr[:, 0]] - mu[pr[:, 1]]).norm(dim=1)
        r |= dict(n_touching_pairs=len(pr), centre_dist_median=float(cd.median()),
                  frac_pairs_apart=float((cd > 2 * dd).float().mean()),
                  frac_pairs_merged=float((cd < 1.25).float().mean()))   # closer than the mean-shift bandwidth
    return r


def row(ax, video, emb, pfg, fg, gt, title, bw, dv, dd):
    mean = video.float().mean(0).numpy()
    rgb, P, ev = pca_rgb(emb, fg)
    fgn = fg.cpu().numpy()
    ms = cluster_embedding(emb, fg, bw, "meanshift")
    gr = cluster_embedding(emb, fg, 1.0, "graph")
    ax[0].imshow(_stretch(mean), cmap="gray"); ax[0].set_title(title, fontsize=7, loc="left")
    if gt is not None:
        ax[1].imshow(instance_rgb(gt)); ax[1].set_title(f"GT clusters ({int(gt.max())})", fontsize=7)
    else:
        ax[1].imshow(_stretch(video.float().std(0).numpy()), cmap="magma"); ax[1].set_title("temporal std (no GT)", fontsize=7)
    ax[2].imshow(pfg.cpu().numpy(), cmap="gray", vmin=0, vmax=1); ax[2].set_title("B: P(fluctuating)", fontsize=7)
    ax[3].imshow(rgb); ax[3].set_title(f"embedding PCA→RGB (var {ev.sum():.0%})", fontsize=7)
    e = edge_map(emb)
    im = ax[4].imshow(np.where(fgn, e, np.nan), cmap="inferno", vmin=0, vmax=2 * dd); ax[4].set_facecolor("0.5")
    ax[4].set_title("embedding edge map (0-3)", fontsize=7)
    ax[5].imshow(instance_rgb(ms)); ax[5].set_title(f"B mean-shift bw {bw} ({ms.max()})", fontsize=7)
    ax[6].imshow(instance_rgb(gr)); ax[6].set_title(f"B graph thr 1.0 ({gr.max()})", fontsize=7)
    for a in ax[:7]:
        a.set_xticks([]); a.set_yticks([])
    if fgn.sum() > 10:
        pts = P[fgn][:, :2]
        col = instance_rgb(gt if gt is not None else ms)[fgn]
        if gt is not None:
            col[gt[fgn] <= 0] = 0.6
        sel = np.random.default_rng(0).permutation(len(pts))[:6000]
        ax[7].scatter(pts[sel, 0], pts[sel, 1], s=1, c=col[sel], linewidths=0)
        ax[7].add_patch(plt.Circle((pts[:, 0].min(), pts[:, 1].min()), dv, fill=False, color="k", lw=0.6))
        ax[7].set_aspect("equal", "datalim")
    ax[7].set_title("PC1 vs PC2 (circle = δv)", fontsize=7)
    ax[7].tick_params(labelsize=5)
    return dict(n_ms=int(ms.max()), n_graph=int(gr.max()), pca3_var=float(ev.sum()), edge_median_fg=float(np.median(e[fgn])) if fgn.any() else np.nan)


def figure(rows, path, dpi=70):
    fig, ax = plt.subplots(len(rows), 8, figsize=(17, 2.15 * len(rows)), squeeze=False)
    stats = [row(ax[i], *r) for i, r in enumerate(rows)]
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="b_4h")
    ap.add_argument("--split", default="val")
    ap.add_argument("--per-scenario", type=int, default=2)
    ap.add_argument("--movie", nargs="*", default=[])
    ap.add_argument("--crop", type=int, nargs=4)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "model_b"))
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rd = run_dir(a.run)
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    el, bw = cfg["embedding_loss"], float(cfg.get("predict", {}).get("bandwidth", 1.25))
    dv, dd = float(el["delta_v"]), float(el["delta_d"])
    model = ClimNet.load(rd / "best.pt", dev).eval()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("run", rd)

    if a.movie:
        from clim_dl.io_movie import read_movie
        for p in a.movie:
            v = read_movie(p, a.frames)
            if a.crop:
                y0, y1, x0, x1 = a.crop
                v = v[:, y0:y1, x0:x1]
            v = torch.from_numpy(np.ascontiguousarray(v))
            emb, pfg, fg = run_b(model, v, dev)
            s = figure([(v, emb, pfg, fg, None, f"{Path(p).stem} T={v.shape[0]}", bw, dv, dd)],
                       out / f"embedding_{Path(p).stem}.png", dpi=110)
            print(Path(p).stem, json.dumps(s[0]))
        return

    ds = PrerenderedDataset(data_dir(), a.split)
    idx = pd.DataFrame(ds.index)
    pick = idx.groupby("scenario", sort=False).head(a.per_scenario).index.tolist()
    rows, recs = [], []
    for i in pick:
        s = ds[i]
        emb, pfg, fg = run_b(model, s.video, dev)
        gt = s.gt["instance"].numpy()
        m = s.meta
        title = f"{m['sample_id']} {m['scene_scenario']}  fSNR {m['fsnr_median']:.1f}  {m['d_fwhm']:.1f} FWHM  T={m['T']}"
        rows.append((s.video, emb, pfg, fg, gt, title, bw, dv, dd))
        recs.append(dict(sample=m["sample_id"], scenario=m["scene_scenario"], fsnr=m["fsnr_median"], d_fwhm=m["d_fwhm"],
                         **emb_stats(emb, s.gt["instance"], dv, dd)))
    stats = []
    for k in range(0, len(rows), 8):
        stats += figure(rows[k:k + 8], out / f"embedding_{a.split}_{k // 8}.png")
    df = pd.DataFrame([r | s for r, s in zip(recs, stats)])
    df.round(3).to_csv(out / f"embedding_stats_{a.split}.csv", index=False)
    print(df.drop(columns=["sample"]).groupby("scenario", sort=False).mean(numeric_only=True).round(2).to_string())


if __name__ == "__main__":
    main()
