import numpy as np

from clim_dl.metrics import compare as C


def _two_grains(n=32):
    gt = np.zeros((n, n), int)
    gt[4:28, 4:16] = 1
    gt[4:28, 16:28] = 2
    return gt


def test_error_decomposition_split_merge_missed_extra():
    gt = _two_grains()
    merged = (gt > 0).astype(int)                            # one prediction over both grains
    e = C.error_decomposition(merged, gt)
    assert e["n_merged_pred"] == 1 and e["n_merged_gt"] == 2 and e["n_matched"] == 0
    split = gt.copy()
    split[4:16, 4:16] = 3                                     # grain 1 cut in two halves
    e = C.error_decomposition(split, gt)
    assert e["n_split"] == 1 and e["n_matched"] == 1
    extra = gt.copy()
    extra[0:3, 0:3] = 9                                      # off the foreground
    e = C.error_decomposition(extra, gt)
    assert e["n_extra"] == 1 and e["n_matched"] == 2
    e = C.error_decomposition(np.zeros_like(gt), gt)
    assert e["n_missed"] == 2


def test_boundary_pr_perfect_and_ap():
    gt = _two_grains()
    from clim_dl.metrics import boundaries_from_instances
    gb = boundaries_from_instances(gt)
    prob = gb.astype(np.float32)
    c = C.boundary_pr_counts(prob, gb, np.ones_like(gb), tols=(1.0,))[1.0]
    p, r, f1 = C.pr_from_counts(c)
    assert np.allclose(p, 1) and np.allclose(r, 1)
    assert abs(C.average_precision(p, r) - 1) < 1e-6


def test_point_metrics_hit_and_size():
    hr = 4
    pred = np.zeros((64, 64), int)
    pred[38:42, 18:22] = 1                                    # 1 native px² domain around native (10, 5)
    gt = np.zeros_like(pred)
    gt[36:44, 16:24] = 1                                      # GT disc of 4 native px²
    dom = dict(is_point=np.array([True]), ignore=np.array([False]), instance=np.array([1]),
               cy=np.array([10.0]), cx=np.array([5.0]))
    (r,) = C.point_metrics(pred, gt, dom, hr)
    assert r["hit_hr"] and r["hit_native"]
    assert r["loc_err"] < 1e-6 and abs(r["area"] - 1) < 1e-6 and abs(r["area_ratio"] - 0.25) < 1e-6


def test_object_shape_metrics_identity():
    gt = _two_grains()
    o = C.object_shape_metrics(gt, gt)
    assert o["det_f1"] == 1 and o["matched_iou"] == 1 and o["hd95"] == 0


def test_compare_cluster_maps_identity_and_shift():
    gt = _two_grains()
    s, df = C.compare_cluster_maps(gt, gt)
    assert s["frac_matched"] == 1 and s["median_shift"] == 0 and s["median_area_ratio"] == 1
    moved = np.roll(gt, 2, axis=1)                             # 2 hi-res px = 0.5 native px
    s, df = C.compare_cluster_maps(gt, moved)
    assert abs(s["median_shift"] - 0.5) < 1e-6
