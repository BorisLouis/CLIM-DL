"""Non-learned clustering of pixel embeddings into a numbered cluster map.

meanshift  GPU mean-shift with a flat kernel from a subset of seed pixels, modes merged, every
           foreground pixel assigned to the nearest mode, then spatially disconnected pieces split.
graph      neighbouring pixels are linked when their embeddings are closer than `bandwidth`;
           clusters are the connected components. O(N), the fastest option.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import label as sk_label


def _finish(lab: np.ndarray, min_size: int) -> np.ndarray:
    lab = sk_label(lab, background=0, connectivity=1)              # split disconnected pieces
    if min_size > 1 and lab.max() > 0:
        area = np.bincount(lab.ravel())
        lab[np.isin(lab, np.nonzero(area < min_size)[0])] = 0
        lab = _compact(lab)
    return lab.astype(np.int32)


def _compact(lab: np.ndarray) -> np.ndarray:
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape)
    return inv if u[0] == 0 else inv + 1


@torch.no_grad()
def mean_shift(points: torch.Tensor, bandwidth: float, n_seeds: int = 1024, n_iter: int = 20, seed: int = 0,
               merge_dist: float | None = None):
    """points (N, D) -> (centres (K, D), assignment (N,) long).

    Modes closer than `merge_dist` (default: the bandwidth) are merged. Domains that are far apart in
    the image may share a mode; they are separated afterwards as disconnected pieces.
    """
    N = points.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(N, generator=g)[:min(n_seeds, N)].to(points.device)
    s = points[idx].clone()
    for _ in range(n_iter):
        w = (torch.cdist(s, points) < bandwidth).to(points.dtype)
        new = (w @ points) / w.sum(1, keepdim=True).clamp(min=1)
        moved = (new - s).norm(dim=1).max()
        s = new
        if moved < 1e-3 * bandwidth:
            break
    adj = (torch.cdist(s, s) < (bandwidth if merge_dist is None else merge_dist)).cpu().numpy()
    k, comp = connected_components(coo_matrix(adj), directed=False)
    comp = torch.as_tensor(comp, device=points.device)
    centres = torch.zeros(k, points.shape[1], device=points.device, dtype=points.dtype).index_add_(0, comp, s)
    centres = centres / torch.bincount(comp, minlength=k)[:, None]
    assign = torch.cat([torch.cdist(points[i:i + 65536], centres).argmin(1) for i in range(0, N, 65536)])
    return centres, assign


@torch.no_grad()
def cluster_embedding(emb: torch.Tensor, fg: torch.Tensor, bandwidth: float = 0.75, method: str = "meanshift",
                      xy_weight: float = 0.0, min_size: int = 4, n_seeds: int = 1024,
                      merge_dist: float | None = None) -> np.ndarray:
    """emb (D, H, W) float, fg (H, W) bool -> int32 cluster map (0 = background)."""
    D, H, W = emb.shape
    out = np.zeros((H, W), np.int32)
    if int(fg.sum()) == 0:
        return out
    e = emb.float()
    if method == "graph":
        f = fg
        right = (f[:, :-1] & f[:, 1:] & ((e[:, :, :-1] - e[:, :, 1:]).norm(dim=0) < bandwidth)).cpu().numpy()
        down = (f[:-1] & f[1:] & ((e[:, :-1] - e[:, 1:]).norm(dim=0) < bandwidth)).cpu().numpy()
        idx = np.arange(H * W).reshape(H, W)
        r = np.concatenate([idx[:, :-1][right], idx[:-1][down]])
        c = np.concatenate([idx[:, 1:][right], idx[1:][down]])
        _, comp = connected_components(coo_matrix((np.ones(len(r), bool), (r, c)), shape=(H * W, H * W)), directed=False)
        out = np.where(fg.cpu().numpy(), comp.reshape(H, W) + 1, 0)
        return _finish(_compact(out), min_size)
    pts = e.permute(1, 2, 0)[fg]
    if xy_weight > 0:
        yy, xx = torch.nonzero(fg, as_tuple=True)
        pts = torch.cat([pts, xy_weight * torch.stack([yy, xx], 1).to(pts.dtype)], 1)
    _, assign = mean_shift(pts, bandwidth, n_seeds, merge_dist=merge_dist)
    out[fg.cpu().numpy()] = assign.cpu().numpy() + 1
    return _finish(out, min_size)
