"""Evaluation metrics (numpy, per sample). Ignore regions (instance == -1, semantic == 255) never count.

semantic   IoU per class; false-positive area fraction on samples with empty GT
boundary   F1 with a distance tolerance (1 and 2 native px)
instances  AP@0.5, AP@0.75 (= TP / (TP + FP + FN)), PQ, ARI, VI, over-/under-segmentation counts
corr_sr    PSNR, SSIM, mean boundary width
ntraps     Spearman rho, RMSE and calibration of log(1 + n)
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr

IGNORE = 255


# ---- semantic ----------------------------------------------------------------------------------
def semantic_iou(pred: np.ndarray, gt: np.ndarray, n_classes: int = 3) -> dict:
    """n_classes 2: the static class of the ground truth counts as background (2-class semantic head).
    iou_fluctuating is the same for both."""
    if n_classes == 2:
        gt = np.where(gt == 2, 0, gt)
    valid = gt != IGNORE
    out = {}
    for c, name in zip(range(n_classes), ("background", "fluctuating", "static")):
        p, g = (pred == c) & valid, (gt == c) & valid
        union = (p | g).sum()
        out[f"iou_{name}"] = float((p & g).sum() / union) if union else float("nan")
    return out


def false_positive_area(pred_fg: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of valid non-fluctuating pixels predicted as fluctuating (use on silent samples)."""
    neg = (gt != 1) & (gt != IGNORE)
    return float((pred_fg & neg).sum() / max(neg.sum(), 1))


# ---- boundary ------------------------------------------------------------------------------------
def boundaries_from_instances(inst: np.ndarray) -> np.ndarray:
    """Same rule as the renderer: 1-px line between different labels, at least one of them > 0."""
    b = np.zeros(inst.shape, bool)
    dh = (inst[:, :-1] != inst[:, 1:]) & (np.maximum(inst[:, :-1], inst[:, 1:]) > 0)
    dv = (inst[:-1] != inst[1:]) & (np.maximum(inst[:-1], inst[1:]) > 0)
    b[:, :-1] |= dh
    b[:-1] |= dv
    return b


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: float, valid: np.ndarray | None = None) -> dict:
    """pred, gt: bool boundary maps on the same grid; tol in pixels of that grid."""
    if valid is not None:
        pred, gt = pred & valid, gt & valid
    if not pred.any() and not gt.any():
        return dict(precision=1.0, recall=1.0, f1=1.0)
    if not pred.any() or not gt.any():
        return dict(precision=0.0, recall=0.0, f1=0.0)
    prec = float((distance_transform_edt(~gt)[pred] <= tol).mean())
    rec = float((distance_transform_edt(~pred)[gt] <= tol).mean())
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9))


# ---- instances ---------------------------------------------------------------------------------------
def _relabel(x: np.ndarray) -> np.ndarray:
    u, inv = np.unique(x, return_inverse=True)
    inv = inv.reshape(x.shape)
    return inv if u[0] == 0 else inv + 1


def instance_metrics(pred: np.ndarray, gt: np.ndarray, split_frac: float = 0.25) -> dict:
    """pred: int map (0 = background). gt: int map (0 background, -1 ignore)."""
    valid = gt >= 0
    pred = pred.copy()
    # predictions lying mostly on ignored domains are neither right nor wrong
    if (~valid).any() and pred.max() > 0:
        tot = np.bincount(pred.ravel())
        ign = np.bincount(pred[~valid].ravel(), minlength=len(tot))
        pred[np.isin(pred, np.nonzero(ign > 0.5 * np.maximum(tot, 1))[0])] = 0
    p = _relabel(np.where(valid, pred, 0))
    g = _relabel(np.where(valid, gt, 0))
    n_p, n_g = int(p.max()), int(g.max())
    v = valid.ravel()
    cont = sparse.coo_matrix((np.ones(v.sum()), (g.ravel()[v], p.ravel()[v])), shape=(n_g + 1, n_p + 1)).toarray()
    a_g, a_p = cont.sum(1), cont.sum(0)
    inter = cont[1:, 1:]
    union = a_g[1:, None] + a_p[None, 1:] - inter
    iou = inter / np.maximum(union, 1)
    out = dict(n_gt=n_g, n_pred=n_p)
    for thr in (0.5, 0.75):
        tp = int((iou > thr).sum())
        fp, fn = n_p - tp, n_g - tp
        out[f"ap{int(thr * 100)}"] = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
        if thr == 0.5:
            out["pq"] = float(iou[iou > thr].sum() / (tp + 0.5 * fp + 0.5 * fn)) if (tp + fp + fn) else 1.0
            out["mean_matched_iou"] = float(iou[iou > thr].mean()) if tp else 0.0
    frac = inter / np.maximum(a_g[1:, None], 1)                 # share of each GT domain per prediction
    out["over_segmented"] = int(((frac >= split_frac).sum(1) >= 2).sum())      # GT split in >= 2 pieces
    big = inter >= split_frac * np.maximum(a_g[1:, None], 1)
    out["under_segmented"] = int((big.sum(0) >= 2).sum())                       # prediction merging >= 2 GT
    # ARI and variation of information on pixels that are foreground in either map
    sel = (g.ravel() > 0) | (p.ravel() > 0)
    sel &= v
    if sel.sum() < 2:
        out.update(ari=1.0, vi=0.0)
        return out
    c = sparse.coo_matrix((np.ones(sel.sum()), (g.ravel()[sel], p.ravel()[sel])), shape=(n_g + 1, n_p + 1)).toarray()
    n = c.sum()
    comb = lambda x: x * (x - 1) / 2
    s_ij, s_a, s_b = comb(c).sum(), comb(c.sum(1)).sum(), comb(c.sum(0)).sum()
    exp = s_a * s_b / comb(n)
    den = 0.5 * (s_a + s_b) - exp
    out["ari"] = float((s_ij - exp) / den) if den > 0 else 1.0
    pij = c / n
    pa, pb = pij.sum(1, keepdims=True), pij.sum(0, keepdims=True)
    i, j = np.nonzero(pij)
    out["vi"] = float(-(pij[i, j] * (np.log(pij[i, j] / pa[i, 0]) + np.log(pij[i, j] / pb[0, j]))).sum())
    return out


# ---- super-resolved correlation map ------------------------------------------------------------------
def boundary_width(corr: np.ndarray, gt_boundary: np.ndarray, valid: np.ndarray, hr: int = 4) -> float:
    """Mean full width at half depth of the correlation dips at domain boundaries, in native px.

    Width = (area where the dip 1 - corr exceeds half its median depth on the GT boundary)
            / (boundary length), measured within 3 native px of a GT boundary.
    """
    b = gt_boundary & valid
    if b.sum() < 10:
        return float("nan")
    depth = np.median(1 - corr[b])
    if depth <= 0.02:
        return float("nan")
    near = (distance_transform_edt(~b) <= 3 * hr) & valid
    return float((((1 - corr) > 0.5 * depth) & near).sum() / b.sum() / hr)


def corr_metrics(pred: np.ndarray, target: np.ndarray, valid: np.ndarray, gt_boundary: np.ndarray | None = None,
                 hr: int = 4) -> dict:
    from skimage.metrics import structural_similarity
    mse = float(((pred - target)[valid] ** 2).mean()) if valid.any() else 0.0
    out = dict(psnr=float(10 * np.log10(1.0 / max(mse, 1e-10))),
               ssim=float(structural_similarity(np.where(valid, pred, target), target, data_range=1.0)))
    if gt_boundary is not None:
        out["boundary_width_pred"] = boundary_width(pred, gt_boundary, valid, hr)
        out["boundary_width_target"] = boundary_width(target, gt_boundary, valid, hr)
    return out


# ---- trap counts ----------------------------------------------------------------------------------------
def ntraps_metrics(mean: np.ndarray, sigma: np.ndarray, target: np.ndarray) -> dict:
    """Per-domain predictions of log(1 + n): mean, predicted sigma, and the true value."""
    ok = np.isfinite(target) & np.isfinite(mean)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), spearman=float("nan"), rmse=float("nan"), within_1sigma=float("nan"), z_std=float("nan"))
    m, s, t = mean[ok], np.maximum(sigma[ok], 1e-6), target[ok]
    z = (m - t) / s
    return dict(n=int(ok.sum()), spearman=float(spearmanr(m, t).statistic), rmse=float(np.sqrt(((m - t) ** 2).mean())),
                within_1sigma=float((np.abs(z) < 1).mean()), z_std=float(z.std()))
