import numpy as np

from clim_dl.inference.quality import cluster_quality, labels_to_camera, touching_pairs


def _scene():
    """Three vertical bands; band 3 blinks exactly like band 2 (= one domain cut in two)."""
    rng = np.random.default_rng(0)
    T, H, W = 2000, 12, 36
    tr = [np.repeat(rng.random(200) > 0.5, 10).astype(float) for _ in range(2)]
    v = np.empty((T, H, W))
    v[:, :, :12] = 100 + 50 * tr[0][:, None, None]
    v[:, :, 12:] = 100 + 50 * tr[1][:, None, None]
    v *= np.exp(-np.arange(T) / 1500)[:, None, None]          # bleaching, common to all
    v += rng.normal(0, 5, v.shape)
    lab = np.zeros((H * 4, W * 4), int)
    lab[:, :47], lab[:, 49:95], lab[:, 97:] = 1, 2, 3        # x4 grid, 2 px unlabelled lines between bands
    return v, lab


def test_labels_and_pairs():
    v, lab = _scene()
    cam = labels_to_camera(lab, 12, 36)
    assert set(np.unique(cam)) == {1, 2, 3}
    assert sorted(map(tuple, touching_pairs(lab, gap=4).tolist())) == [(1, 2), (2, 3)]


def test_quality_flags_split_domain():
    v, lab = _scene()
    q = cluster_quality(v, lab, gap=4, detrend=50, device="cpu")   # few large domains: moving average
    cl = q["clusters"].set_index("label")
    pr = {(int(i), int(j)): c for i, j, c in q["pairs"][["i", "j", "corr"]].to_numpy()}
    assert pr[(2, 3)] > 0.9 and abs(pr[(1, 2)]) < 0.3          # split domain vs independent neighbours
    assert cl.loc[1, "silhouette"] > 0.5                       # good cluster
    assert abs(cl.loc[3, "silhouette"]) < 0.2                  # no better than its twin
    assert q["silhouette"].shape == (12, 36) and q["neigh_corr_map"].shape == lab.shape
