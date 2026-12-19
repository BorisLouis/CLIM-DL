"""Quality of a cluster map without ground truth, from the movie itself.

Both measures use the pixel traces of the movie (camera grid), detrended (default: each pixel minus its
200-frame moving average, see `detrended_traces`), and each cluster's MEAN trace, so they stay cheap:

- fast silhouette (per pixel), with correlation distance d = 1 - r:
    d_own   = 1 - r(pixel, mean of its own cluster without that pixel)
    d_other = 1 - max over the clusters touching its cluster of r(pixel, that cluster's mean)
    s = (d_other - d_own) / max(d_own, d_other)          in [-1, 1]
  s ~ 1: the pixel follows its own cluster much better than any neighbour; s < 0: it is in the wrong
  cluster. Pixels of clusters with no touching cluster get s = NaN (r_own is still given).
- neighbour correlation (per touching pair): r between the two clusters' mean traces. High = the two
  clusters blink together, i.e. probably one domain cut in two (over-segmentation).

Clusters may be on a finer grid (model A: x4). Each camera pixel takes the majority label of its
block (needs >= half of the block labelled, else it is left out). Touching = closer than `gap` fine-grid
px, because threshold + label leaves a thin unlabelled boundary line between clusters.
Noise lowers every r; use the silhouette (relative) rather than raw r to compare movies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def detrended_traces(video, detrend: bool | int = 200) -> torch.Tensor:
    """video (T, H, W) -> unit-norm, zero-mean pixel traces (H*W, T), float32 on the CPU.

    detrend: True  = subtract the scaled frame-mean trace (as the network input). With only a few large
                     domains in the field, that mean IS their blinking and makes them anti-correlated.
             int n = subtract each pixel's own moving average over n frames (removes bleaching and slow
                     drifts, keeps blinking faster than n frames; safer for few large grains).
             False = no detrending.
    """
    v = torch.as_tensor(np.asarray(video)).float()
    T, H, W = v.shape
    v = v.reshape(T, H * W)
    if detrend is True:
        g = v.mean(1, keepdim=True)                                    # (T, 1) common-mode trend
        v = v - (v.mean(0, keepdim=True) / g.mean().clamp(min=1e-6)) * g
    elif detrend and int(detrend) > 1:
        n = min(int(detrend), T)
        c = torch.cat([torch.zeros(1, v.shape[1]), v.double().cumsum(0)])
        lo = (torch.arange(T) - n // 2).clamp(0, T - n)                 # centred window, clipped at the ends
        v = v - ((c[lo + n] - c[lo]) / n).float()
    v = v - v.mean(0, keepdim=True)
    v = v / v.norm(dim=0, keepdim=True).clamp(min=1e-12)
    return v.T.contiguous()


def labels_to_camera(labels: np.ndarray, H: int, W: int, min_frac: float = 0.5) -> np.ndarray:
    """Majority label of each s x s block (0 if fewer than min_frac of the block carry that label)."""
    labels = np.asarray(labels)
    s = labels.shape[0] // H
    if s == 1:
        return labels.astype(np.int64)
    blk = torch.as_tensor(labels[:H * s, :W * s].astype(np.int64)).reshape(H, s, W, s).permute(0, 2, 1, 3).reshape(H, W, s * s)
    cnt = (blk[..., :, None] == blk[..., None, :]).sum(-1)
    cnt[blk == 0] = 0
    c, i = cnt.max(-1)
    lab = blk.gather(-1, i[..., None])[..., 0]
    lab[c < min_frac * s * s] = 0
    return lab.numpy()


def touching_pairs(labels: np.ndarray, gap: int = 6) -> np.ndarray:
    """(P, 2) unique pairs (i < j) of labels closer than `gap` px on the label grid (0 = background)."""
    lab = torch.as_tensor(np.asarray(labels).astype(np.int64))
    H, W = lab.shape
    K = int(lab.max()) + 1
    keys = []
    for dy in range(0, gap + 1):
        for dx in range(-gap, gap + 1):
            if (dy == 0 and dx <= 0) or dy * dy + dx * dx > gap * gap:
                continue
            a = lab[:H - dy, max(0, -dx):W - max(0, dx)]
            b = lab[dy:, max(0, dx):W + min(0, dx)]
            m = (a > 0) & (b > 0) & (a != b)
            if m.any():
                lo, hi = torch.minimum(a[m], b[m]), torch.maximum(a[m], b[m])
                keys.append(torch.unique(lo * K + hi))
    if not keys:
        return np.zeros((0, 2), dtype=np.int64)
    k = torch.unique(torch.cat(keys))
    return torch.stack([k // K, k % K], 1).numpy()


@torch.no_grad()
def cluster_quality(video, labels: np.ndarray, neighbour_labels: np.ndarray | None = None, gap: int = 6,
                    detrend: bool | int = 200, min_frac: float = 0.5, device: str | None = None) -> dict:
    """Silhouette map + neighbour-cluster correlation for one cluster map.

    video  (T, H, W) movie (camera grid; crop/frames as used for the prediction)
    labels (H*s, W*s) integer cluster map (0 = no cluster), e.g. res["A"] (model A, threshold + label)
    neighbour_labels  optional map with the SAME cluster ids, grown until clusters meet, e.g. res["A_ws"]
           (watershed fill). Used only to decide which clusters touch (regions in contact, gap 2 px), so the
           result does not depend on the thickness of the boundary lines in `labels`. The traces, means
           and silhouette still use `labels` only.
    gap    without neighbour_labels: max distance (label-grid px) between two clusters of `labels` that
           count as touching
    detrend int n (default 200: per-pixel moving average over n frames), True (frame-mean trend, as the
           network; biased when a few large domains fill the field) or False; see detrended_traces
    Returns dict with camera-grid maps 'silhouette', 'r_own', 'r_other', 'labels_cam'; label-grid maps
    'sil_cluster_map', 'neigh_corr_map' (one value painted per cluster); tables 'clusters' and 'pairs'.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    video = np.asarray(video)
    T, H, W = video.shape
    labels = np.asarray(labels).astype(np.int64)
    lab_cam = labels_to_camera(labels, H, W, min_frac).reshape(-1)
    Z = detrended_traces(video, detrend)                               # (H*W, T) on CPU
    px = np.flatnonzero(lab_cam > 0)
    px = px[np.argsort(lab_cam[px], kind="stable")]                    # pixels grouped by cluster
    lp = lab_cam[px]
    K = int(labels.max()) + 1
    ids, starts, counts = np.unique(lp, return_index=True, return_counts=True)

    # mean traces (as sums S_k and unit vectors M_k)
    S = torch.zeros(K, T)
    S.index_add_(0, torch.as_tensor(lp), Z[px])
    Sn = S.norm(dim=1)
    M = S / Sn[:, None].clamp(min=1e-12)

    # touching clusters (on the label grid), kept if both have camera pixels
    if neighbour_labels is not None:
        nl = np.asarray(neighbour_labels).astype(np.int64)
        assert nl.shape == labels.shape, "neighbour_labels must be on the same grid as labels"
        pairs = touching_pairs(nl, 2)
        pairs = pairs[(pairs < K).all(1)] if len(pairs) else pairs        # ids absent from labels are ignored
    else:
        pairs = touching_pairs(labels, gap)
    has = np.zeros(K, bool); has[ids] = True
    pairs = pairs[has[pairs[:, 0]] & has[pairs[:, 1]]] if len(pairs) else pairs
    nb = [[] for _ in range(K)]
    for i, j in pairs:
        nb[i].append(j); nb[j].append(i)

    r_own = np.full(H * W, np.nan, np.float32)
    r_other = np.full(H * W, np.nan, np.float32)
    Md = M.to(device)
    for k, a, n in zip(ids, starts, counts):
        zk = Z[px[a:a + n]].to(device)                                 # (n, T)
        d = zk @ S[k].to(device)                                       # z_i . S_k
        if n > 1:                                                      # leave-one-out own mean
            r_own[px[a:a + n]] = ((d - 1) / (Sn[k] ** 2 - 2 * d + 1).clamp(min=1e-12).sqrt()).cpu().numpy()
        if nb[k]:
            r_other[px[a:a + n]] = (zk @ Md[nb[k]].T).max(1).values.cpu().numpy()
    d_own, d_oth = 1 - r_own, 1 - r_other
    sil = (d_oth - d_own) / np.maximum(d_own, d_oth)

    # neighbour correlation per pair and per cluster
    pc = (M[pairs[:, 0]] * M[pairs[:, 1]]).sum(1).numpy() if len(pairs) else np.zeros(0, np.float32)
    pair_df = pd.DataFrame(dict(i=pairs[:, 0], j=pairs[:, 1], corr=pc))
    rows = []
    for k, a, n in zip(ids, starts, counts):
        sel = px[a:a + n]
        c = pc[(pairs[:, 0] == k) | (pairs[:, 1] == k)] if len(pairs) else pc
        rows.append(dict(label=int(k), n_px_cam=int(n), silhouette=float(np.nanmean(sil[sel])) if np.isfinite(sil[sel]).any() else np.nan,
                         r_own=float(np.nanmean(r_own[sel])) if n > 1 else np.nan, n_neighbours=len(c),
                         neigh_corr_mean=float(c.mean()) if len(c) else np.nan,
                         neigh_corr_max=float(c.max()) if len(c) else np.nan))
    cl = pd.DataFrame(rows)

    def paint(col):
        lut = np.full(K, np.nan, np.float32)
        lut[cl["label"].to_numpy()] = cl[col].to_numpy()
        out = lut[labels]
        out[labels == 0] = np.nan
        return out

    return dict(silhouette=sil.reshape(H, W), r_own=r_own.reshape(H, W), r_other=r_other.reshape(H, W),
                labels_cam=lab_cam.reshape(H, W), sil_cluster_map=paint("silhouette"),
                neigh_corr_map=paint("neigh_corr_mean"), clusters=cl, pairs=pair_df)


def plot_quality(q: dict, title: str = "", path=None, show: bool = False):
    """2 x 3 figure: maps (pixel silhouette, cluster silhouette, mean neighbour correlation) + histograms."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 8.2))
    maps = [(q["silhouette"], "pixel silhouette", "RdBu", -1, 1),
            (q["sil_cluster_map"], "cluster mean silhouette", "RdBu", -1, 1),
            (q["neigh_corr_map"], "mean corr. with touching clusters", "magma", -0.2, 1)]
    for a, (m, t, cm, lo, hi) in zip(ax[0], maps):
        a.set_facecolor("0.85")
        im = a.imshow(m, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    cl, pr = q["clusters"], q["pairs"]
    hists = [(q["silhouette"][np.isfinite(q["silhouette"])], "pixel silhouette", "pixels", (-1, 1)),
             (cl["silhouette"].dropna().to_numpy(), "cluster mean silhouette", "clusters", (-1, 1)),
             (pr["corr"].to_numpy(), "corr. between touching clusters (per pair)", "pairs", (-0.5, 1))]
    for a, (x, t, u, rg) in zip(ax[1], hists):
        a.hist(x, bins=50, range=rg, color="0.35")
        if len(x):
            a.axvline(np.median(x), color="C3", lw=1)
            a.set_title(f"{t}\nmedian {np.median(x):.2f}, n = {len(x)} {u}", fontsize=9)
        a.set_ylabel(u)
    n_iso = int((cl["n_neighbours"] == 0).sum())
    fig.suptitle(f"{title}  ({len(cl)} clusters, {n_iso} without touching neighbour)", fontsize=11)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=90)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
