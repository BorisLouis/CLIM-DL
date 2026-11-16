"""Classical CLIM clustering, ported to Python (comparison baseline only, never a training target).

Port of github.com/BorisLouis/CLIM (Louis et al., Adv. Mater. 37, 2413126, 2025):
`mainCorrMovie.m`, `+corrAnalysis/getCorrRelation.m`, `corrClustering.m`,
`enforceClusterConsistency.m` and `CorrClusterMovie.findOptimalThreshold / cleanCorrMask`.
The original CLIM code is licensed for non-commercial academic research and teaching only; that
restriction applies to this port as well.

Pipeline: remove global trend -> correlation with the 8 neighbours -> drop pixels whose
correlations are all < 0.2 -> for each threshold in the scan: seeded region growing (seeds in
order of mean neighbour correlation; a new pixel must correlate above the threshold with >= 70 %
of 10 random pixels of the cluster; clusters < 5 px dropped) -> silhouette map against the mean
traces of the 10 nearest clusters -> best threshold = max(mean silhouette x treated area) ->
pixels with silhouette < 0.2 removed.

Differences from MATLAB: no drift correction, no intensity background mask, the threshold scan
runs on the whole image (the simulated crops are <= 192 px), fixed random seed.
"""
from __future__ import annotations

import numpy as np
import torch

from .corrmap import SHIFTS, neighbour_correlations, remove_global_trend


def region_growing(nc: np.ndarray, z: np.ndarray, thr: float, min_corr: float = 0.2, min_size: int = 5,
                   seed: int = 0) -> np.ndarray:
    """nc (8, H, W) neighbour correlations (NaN off-image); z (H*W, T) unit-norm zero-mean traces."""
    _, H, W = nc.shape
    rng = np.random.default_rng(seed)
    c = np.nan_to_num(nc, nan=-1.0)
    valid = (c >= min_corr).any(0).ravel()
    with np.errstate(invalid="ignore"):
        mean_px = np.nanmean(nc, 0).ravel()
    link = (c >= thr).reshape(8, -1)
    treated = ~valid
    mask = np.zeros(H * W, np.int32)
    yy, xx = np.divmod(np.arange(H * W), W)

    def neighbours(front: np.ndarray) -> np.ndarray:
        out = []
        for i, (dy, dx) in enumerate(SHIFTS):
            f = front[link[i, front]]
            ny, nx = yy[f] + dy, xx[f] + dx
            ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
            out.append(ny[ok] * W + nx[ok])
        cand = np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)
        return cand[~treated[cand]]

    group = 1
    for s in np.argsort(-np.where(valid, mean_px, -np.inf)):
        if treated[s]:
            continue
        treated[s] = True
        first = neighbours(np.array([s]))
        treated[first] = True
        cluster = [np.array([s]), first]
        front = np.concatenate(cluster)
        while front.size:
            cand = neighbours(front)
            if cand.size:
                members = np.concatenate(cluster)
                sub = rng.choice(members, 10, replace=False) if members.size >= 10 else members
                cand = cand[((z[cand] @ z[sub].T) > thr).mean(1) >= 0.7]
            treated[cand] = True
            cluster.append(cand)
            front = cand
        members = np.concatenate(cluster)
        if members.size >= min_size:
            mask[members] = group
            group += 1
    return mask.reshape(H, W)


def silhouette_map(mask: np.ndarray, z: np.ndarray, n_near: int = 10) -> np.ndarray:
    """(corr to own cluster trace - best corr to another near cluster) / max of the two."""
    H, W = mask.shape
    lab = mask.ravel()
    K = int(lab.max())
    sil = np.zeros(H * W, np.float32)
    if K < 2:
        return sil.reshape(H, W)
    fg = lab > 0
    onehot_sum = np.zeros((K, z.shape[1]), np.float32)
    np.add.at(onehot_sum, lab[fg] - 1, z[fg])
    m = onehot_sum - onehot_sum.mean(1, keepdims=True)
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    yy, xx = np.divmod(np.nonzero(fg)[0], W)
    cnt = np.bincount(lab[fg] - 1, minlength=K)
    cen = np.stack([np.bincount(lab[fg] - 1, yy, K) / cnt, np.bincount(lab[fg] - 1, xx, K) / cnt], 1)
    d = np.linalg.norm(cen[:, None] - cen[None], axis=2)
    near = np.argsort(d, 1)[:, :min(n_near, K)]                       # includes the cluster itself
    allowed = np.zeros((K, K), bool)
    np.put_along_axis(allowed, near, True, 1)
    cm = z[fg] @ m.T                                                   # (N, K)
    own = lab[fg] - 1
    c_own = cm[np.arange(len(own)), own]
    other = np.where(allowed[own], cm, -np.inf)
    other[np.arange(len(own)), own] = -np.inf
    c_oth = other.max(1)
    den = np.maximum(c_own, c_oth)
    sil[fg] = np.where(np.isfinite(c_oth) & (den > 0), (c_own - c_oth) / np.where(den > 0, den, 1), 0)
    return sil.reshape(H, W)


@torch.no_grad()
def clim_segment(video: torch.Tensor, thresholds=(0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7), sil_thr: float = 0.2,
                 seed: int = 0) -> dict:
    """video (T, H, W) -> dict(mask, raw_mask, corr_map, threshold, silhouette, scan)."""
    v = remove_global_trend(video)
    nc = neighbour_correlations(video).cpu().numpy()
    zt = v - v.mean(0, keepdim=True)
    zt = zt / zt.norm(dim=0, keepdim=True).clamp(min=1e-12)
    z = zt.reshape(zt.shape[0], -1).T.contiguous().cpu().numpy()
    best, scan = None, []
    for thr in thresholds:
        raw = region_growing(nc, z, float(thr), seed=seed)
        sil = silhouette_map(raw, z)
        score = float(sil.mean() * (raw > 0).mean())
        scan.append((float(thr), score))
        if best is None or score > best[0]:
            best = (score, float(thr), raw, sil)
    _, thr, raw, sil = best
    # with a single cluster the silhouette is undefined (0 in MATLAB, which would erase it): keep it
    clean = raw if raw.max() < 2 else np.where(sil < sil_thr, 0, raw)
    with np.errstate(invalid="ignore"):
        cmap = np.nanmean(nc, 0)
    return dict(mask=clean.astype(np.int32), raw_mask=raw, corr_map=cmap, threshold=thr, silhouette=sil, scan=scan)
