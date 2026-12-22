"""Model-comparison metrics on cached raw outputs (semantic logits + boundary logits on the hi-res grid).

Everything here works on one movie at a time, in numpy, from the network outputs of model A / the 3D U-Net:
  decode                  semantic + boundary -> instance map (same rule as inference.predict, any settings)
  standard_scores         PQ, AP, ARI, bF1 ... exactly as train.evaluate_rows (validation score)
  boundary_pr_counts      decoder-free: precision / recall counts of the thinned boundary map at many thresholds
  pooled_pr               AP, ODS-F1 from summed counts
  error_decomposition     missed / extra / split / merged domains (25 % rule of metrics.instance_metrics)
  point_metrics           single molecules: true position covered?, centroid error, domain size vs GT
  object_shape_metrics    detection F1 at IoU > 0.5, matched IoU, HD95 contour distance (shaped emitters)
All distances are reported in native pixels; the hi-res grid is `hr` times finer.
Coordinates: native pixel i covers [i, i + 1); hi-res pixel j has its centre at (j + 0.5) / hr.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import thin

from . import boundaries_from_instances, boundary_f1, false_positive_area, instance_metrics, semantic_iou
from ..inference.watershed import instances_from_boundary

FLUCT = 1
PR_THRESHOLDS = np.round(np.linspace(0.05, 0.95, 19), 2)


# ---- decoding -------------------------------------------------------------------------------------------
def foreground(sem_logits: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Fluctuating-class mask on `shape`, as in inference.predict (bilinear upsampling of logits, argmax)."""
    s = torch.from_numpy(np.asarray(sem_logits, np.float32))[None]
    if s.shape[-2:] != shape:
        s = F.interpolate(s, size=shape, mode="bilinear", align_corners=False)
    return (s.argmax(1)[0] == FLUCT).numpy()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float32)))


def decode(fg: np.ndarray, prob: np.ndarray, thr: float = 0.5, fill: bool | str = False, min_size: int = 4,
           rescue: bool = False) -> np.ndarray:
    """Instance map from a foreground mask and a boundary probability map (hi-res grid). Defaults = validation."""
    return instances_from_boundary(fg, prob, thr, min_size=min_size, fill=fill, rescue=rescue)


# ---- the validation score, unchanged ---------------------------------------------------------------------
def standard_scores(pred: np.ndarray, gt: dict, sem_logits: np.ndarray, hr: int = 4) -> dict:
    """Same numbers as clim_dl.train.evaluate_rows for a hi-res prediction. gt: arrays of one pre-rendered sample."""
    gth = gt["instance_hr"].astype(int)
    r = instance_metrics(pred, gth)
    pb = boundaries_from_instances(pred)
    r["bf1_05"] = boundary_f1(pb, gt["boundary_hr"], 0.5 * hr, gth >= 0)["f1"]
    r["bf1_1"] = boundary_f1(pb, gt["boundary_hr"], 1.0 * hr, gth >= 0)["f1"]
    sem = np.asarray(sem_logits, np.float32).argmax(0)
    sk = "semantic" if sem.shape == gt["semantic"].shape else "semantic_hr"
    r["iou_fluct"] = semantic_iou(sem, gt[sk])["iou_fluctuating"]
    r["fp_area"] = false_positive_area(pred > 0, gt["semantic_hr"])
    return r


# ---- decoder-free boundary metric ---------------------------------------------------------------------------
def boundary_pr_counts(prob: np.ndarray, gt_boundary: np.ndarray, valid: np.ndarray, tols=(2.0, 4.0),
                       thresholds=PR_THRESHOLDS) -> dict:
    """For each threshold t: thin(prob > t) restricted to `valid`, then
    n_pred, ok_pred (pred pixels within tol of GT) and n_gt, ok_gt (GT pixels within tol of pred), per tolerance.
    Returns {tol: array (len(thresholds), 4)} with columns n_pred, ok_pred, n_gt, ok_gt. Tolerances in hi-res px."""
    gb = gt_boundary & valid
    d_gt = distance_transform_edt(~gb) if gb.any() else None
    out = {t: np.zeros((len(thresholds), 4), np.int64) for t in tols}
    for i, th in enumerate(thresholds):
        pb = thin(prob > th) & valid
        npred, ngt = int(pb.sum()), int(gb.sum())
        d_pr = distance_transform_edt(~pb) if pb.any() else None
        for t in tols:
            okp = int((d_gt[pb] <= t).sum()) if (d_gt is not None and npred) else 0
            okg = int((d_pr[gb] <= t).sum()) if (d_pr is not None and ngt) else 0
            out[t][i] = (npred, okp, ngt, okg)
    return out


def pr_from_counts(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """c: (n_thr, 4) counts (summed over movies or not) -> precision, recall, F1 per threshold."""
    c = np.asarray(c, float)
    prec = np.where(c[:, 0] > 0, c[:, 1] / np.maximum(c[:, 0], 1), 1.0)
    rec = np.where(c[:, 2] > 0, c[:, 3] / np.maximum(c[:, 2], 1), np.nan)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1


def average_precision(prec: np.ndarray, rec: np.ndarray) -> float:
    """Area under the precision-recall curve (recall from 0 to its largest value, interpolated precision)."""
    ok = np.isfinite(rec)
    if not ok.any():
        return float("nan")
    r, p = rec[ok], prec[ok]
    o = np.argsort(r)
    r, p = np.concatenate([[0.0], r[o]]), np.concatenate([[p[o][0]], p[o]])
    p = np.maximum.accumulate(p[::-1])[::-1]                 # interpolated precision (monotone)
    return float(np.sum(np.diff(r) * p[1:]))


# ---- error decomposition ----------------------------------------------------------------------------------
def _contingency(pred: np.ndarray, gt: np.ndarray):
    """Same ignore handling as metrics.instance_metrics. Returns inter (n_g, n_p), area_g, area_p,
    fraction of each prediction on GT foreground, and the relabelled prediction / GT maps (1..n)."""
    valid = gt >= 0
    pred = pred.copy()
    if (~valid).any() and pred.max() > 0:
        tot = np.bincount(pred.ravel())
        ign = np.bincount(pred[~valid].ravel(), minlength=len(tot))
        pred[np.isin(pred, np.nonzero(ign > 0.5 * np.maximum(tot, 1))[0])] = 0
    p = _relabel(np.where(valid, pred, 0))
    g = _relabel(np.where(valid, gt, 0))
    v = valid.ravel()
    n_g, n_p = int(g.max()), int(p.max())
    c = sparse.coo_matrix((np.ones(v.sum()), (g.ravel()[v], p.ravel()[v])), shape=(n_g + 1, n_p + 1)).toarray()
    return c[1:, 1:], c[1:].sum(1), c[:, 1:].sum(0), c[1:, 1:].sum(0) / np.maximum(c[:, 1:].sum(0), 1), p, g


def _relabel(x: np.ndarray) -> np.ndarray:
    u, inv = np.unique(x, return_inverse=True)
    inv = inv.reshape(x.shape)
    return inv if u[0] == 0 else inv + 1


def error_decomposition(pred: np.ndarray, gt: np.ndarray, frac: float = 0.25, iou_thr: float = 0.5,
                        extra_fg: float = 0.5) -> dict:
    """Per-domain error classes (counts).
    split   GT domain with >= 2 predictions each covering >= `frac` of it
    merged  prediction covering >= `frac` of >= 2 GT domains (n_merged_gt = GT domains inside such predictions)
    matched GT domain with a prediction of IoU > `iou_thr`
    missed  GT domain neither matched, split nor merged
    extra   prediction with < `extra_fg` of its area on GT foreground (valid pixels)
    """
    inter, a_g, a_p, on_fg, _, _ = _contingency(pred, gt)
    n_g, n_p = inter.shape
    out = dict(n_gt_dom=n_g, n_pred_dom=n_p)
    if n_g == 0:
        out.update(n_matched=0, n_split=0, n_merged_pred=0, n_merged_gt=0, n_missed=0,
                   n_extra=int((on_fg < extra_fg).sum()) if n_p else 0)
        return out
    iou = inter / np.maximum(a_g[:, None] + a_p[None, :] - inter, 1)
    cov = inter / np.maximum(a_g[:, None], 1) >= frac           # prediction covers >= frac of GT domain
    split = cov.sum(1) >= 2
    merged_p = cov.sum(0) >= 2
    merged_g = cov[:, merged_p].any(1) if n_p else np.zeros(n_g, bool)
    matched = (iou > iou_thr).any(1) if n_p else np.zeros(n_g, bool)
    missed = ~matched & ~split & ~merged_g
    out.update(n_matched=int(matched.sum()), n_split=int(split.sum()), n_merged_pred=int(merged_p.sum()),
               n_merged_gt=int(merged_g.sum()), n_missed=int(missed.sum()), n_extra=int((on_fg < extra_fg).sum()))
    return out


# ---- single molecules -------------------------------------------------------------------------------------
def point_metrics(pred: np.ndarray, gt_inst_hr: np.ndarray, dom: dict, hr: int = 4) -> list[dict]:
    """One row per true point emitter (not ignored, labelled). The predicted domain of a molecule is the one
    under its true position; if that hi-res pixel is background, the prediction overlapping most of the native
    pixel that contains it. Reports: hit_hr (true hi-res pixel inside a domain), hit_native (native pixel
    touched by a domain), centroid error (native px), domain area and GT area (native px^2), their ratio."""
    rows = []
    H = pred.shape[0]
    for k in np.nonzero(np.asarray(dom["is_point"]) & ~np.asarray(dom["ignore"]) & (np.asarray(dom["instance"]) > 0))[0]:
        cy, cx = float(dom["cy"][k]), float(dom["cx"][k])
        jy, jx = min(int(cy * hr), H - 1), min(int(cx * hr), H - 1)
        lab = int(pred[jy, jx])
        r = dict(hit_hr=lab > 0, gt_area=float((gt_inst_hr == dom["instance"][k]).sum()) / hr ** 2)
        if lab == 0:
            iy, ix = int(cy) * hr, int(cx) * hr
            blk = pred[iy:iy + hr, ix:ix + hr]
            lab = int(np.bincount(blk[blk > 0]).argmax()) if (blk > 0).any() else 0
        r["hit_native"] = lab > 0
        if lab:
            yy, xx = np.nonzero(pred == lab)
            r["loc_err"] = float(np.hypot((yy + 0.5).mean() / hr - cy, (xx + 0.5).mean() / hr - cx))
            r["area"] = len(yy) / hr ** 2
            r["area_ratio"] = r["area"] / max(r["gt_area"], 1e-9)
        else:
            r.update(loc_err=np.nan, area=np.nan, area_ratio=np.nan)
        rows.append(r)
    return rows


# ---- shaped emitters / any object -----------------------------------------------------------------------------
def _hd95(a: np.ndarray, b: np.ndarray) -> float:
    ca, cb = a & ~binary_erosion(a), b & ~binary_erosion(b)
    if not ca.any() or not cb.any():
        return float("nan")
    d = np.concatenate([distance_transform_edt(~cb)[ca], distance_transform_edt(~ca)[cb]])
    return float(np.percentile(d, 95))


def object_shape_metrics(pred: np.ndarray, gt: np.ndarray, hr: int = 4, iou_thr: float = 0.5) -> dict:
    """Detection F1 at IoU > iou_thr, mean IoU and mean HD95 (native px) of the matched pairs."""
    inter, a_g, a_p, _, p, g = _contingency(pred, gt)
    n_g, n_p = inter.shape
    if n_g + n_p == 0:
        return dict(det_f1=1.0, matched_iou=np.nan, hd95=np.nan)
    iou = inter / np.maximum(a_g[:, None] + a_p[None, :] - inter, 1)
    gi, pj = np.nonzero(iou > iou_thr)                           # IoU > 0.5 matches are unique
    tp = len(gi)
    out = dict(det_f1=2 * tp / (2 * tp + (n_p - tp) + (n_g - tp)), matched_iou=float(iou[gi, pj].mean()) if tp else np.nan)
    hds = []
    for a, b in zip(gi, pj):
        ma, mb = g == a + 1, p == b + 1
        ys, xs = np.nonzero(ma | mb)
        sl = np.s_[max(ys.min() - 2, 0):ys.max() + 3, max(xs.min() - 2, 0):xs.max() + 3]
        hds.append(_hd95(ma[sl], mb[sl]) / hr)
    out["hd95"] = float(np.nanmean(hds)) if hds else np.nan
    return out


# ---- agreement between two predictions (no ground truth, e.g. two models on an experimental movie) ---------------
def compare_cluster_maps(ref: np.ndarray, new: np.ndarray, hr: int = 4, iou_thr: float = 0.5, frac: float = 0.25):
    """Cluster-by-cluster agreement of two integer maps on the same grid (0 = no cluster).

    Returns (summary dict, per-cluster DataFrame of `ref` clusters). A `ref` cluster is matched if one `new`
    cluster has IoU > iou_thr with it; for matched pairs: centroid shift (native px), area of each (native px^2),
    area ratio new / ref, IoU. The error classes of error_decomposition with `ref` playing the ground truth say
    how `new` differs: split (ref cluster cut in pieces), merged (several ref clusters in one new cluster),
    missed (ref cluster with no counterpart), extra (new cluster mostly outside ref clusters).
    ARI on pixels that are a cluster in either map."""
    import pandas as pd
    a, b = _relabel(np.asarray(ref, int)), _relabel(np.asarray(new, int))
    inter, a_a, a_b, _, _, _ = _contingency(b, a)
    n_a, n_b = inter.shape
    iou = inter / np.maximum(a_a[:, None] + a_b[None, :] - inter, 1)
    cy_a, cx_a = _centroids(a, n_a, hr)
    cy_b, cx_b = _centroids(b, n_b, hr)
    rows = []
    for i in range(n_a):
        j = int(iou[i].argmax()) if n_b else -1
        ok = n_b > 0 and iou[i, j] > iou_thr
        rows.append(dict(ref_id=i + 1, cy=cy_a[i], cx=cx_a[i], area_ref=a_a[i] / hr ** 2, matched=bool(ok),
                         new_id=j + 1 if ok else 0, iou=float(iou[i, j]) if ok else np.nan,
                         shift=float(np.hypot(cy_b[j] - cy_a[i], cx_b[j] - cx_a[i])) if ok else np.nan,
                         area_new=a_b[j] / hr ** 2 if ok else np.nan,
                         area_ratio=a_b[j] / max(a_a[i], 1) if ok else np.nan))
    df = pd.DataFrame(rows)
    e = error_decomposition(b, a, frac=frac, iou_thr=iou_thr)
    m = instance_metrics(b, a)
    summ = dict(n_ref=n_a, n_new=n_b, frac_matched=e["n_matched"] / max(n_a, 1), frac_split=e["n_split"] / max(n_a, 1),
                frac_merged=e["n_merged_gt"] / max(n_a, 1), frac_missed=e["n_missed"] / max(n_a, 1),
                frac_extra=e["n_extra"] / max(n_b, 1), ari=m["ari"], pq=m["pq"],
                median_shift=float(df["shift"].median()) if len(df) else np.nan,
                median_area_ratio=float(df.area_ratio.median()) if len(df) else np.nan,
                median_iou=float(df.iou.median()) if len(df) else np.nan)
    return summ, df


def _centroids(lab: np.ndarray, n: int, hr: int):
    yy, xx = np.indices(lab.shape)
    cnt = np.maximum(np.bincount(lab.ravel(), minlength=n + 1), 1)
    cy = (np.bincount(lab.ravel(), (yy + 0.5).ravel(), minlength=n + 1) / cnt / hr)[1:]
    cx = (np.bincount(lab.ravel(), (xx + 0.5).ravel(), minlength=n + 1) / cnt / hr)[1:]
    return cy, cx
