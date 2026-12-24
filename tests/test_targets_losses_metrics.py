import numpy as np
import pytest
import torch

from clim_dl import metrics as M
from clim_dl.data.dataset import collate
from clim_dl.inference.watershed import corrmap_watershed, instances_from_boundary
from clim_dl.losses import MultiTaskLoss, boundary_loss, corr_loss, ntraps_loss, semantic_loss
from clim_dl.sim.api import simulate
from clim_dl.sim.scene import load_config
from clim_dl.targets import IGNORE, build_targets, soft_boundary


@pytest.fixture(scope="module")
def batch():
    cfg = load_config()
    cfg["scene"].update(size=256, n_frames=128)
    rng = np.random.default_rng(2)
    ss = [simulate(cfg, rng, scenario=n, H=64, T=60, time_bin=1, fsnr=3.0) for n in ("film_baseline", "film_sparse")]
    return collate(ss)


def perfect_outputs(t):
    sem = torch.full((t["semantic"].shape[0], 3) + t["semantic"].shape[1:], -20.0)
    sem.scatter_(1, t["semantic"].clamp(max=2).unsqueeze(1), 20.0)
    b = t["boundary"].clamp(1e-6, 1 - 1e-6)
    nt = torch.stack([torch.nan_to_num(t["ntraps"]), torch.full_like(t["ntraps"], -8.0)], 1)
    return dict(semantic=sem, boundary=torch.log(b / (1 - b)), corr_sr=t["corr_sr"].clone(), ntraps=nt)


def test_targets_shapes_and_ranges(batch):
    t = build_targets(batch)
    assert t["semantic"].shape == (2, 64, 64) and set(t["semantic"].unique().tolist()) <= {0, 1, 2, IGNORE}
    assert t["boundary"].shape == (2, 1, 256, 256) and float(t["boundary"].max()) == 1.0
    assert bool((t["boundary"][batch["boundary_hr"].unsqueeze(1)] == 1).all())
    assert t["corr_sr"].shape == (2, 1, 256, 256) and t["boundary_mask"].dtype == torch.bool
    line = torch.zeros(1, 9, 9, dtype=torch.bool)
    line[0, :, 4] = True
    s = soft_boundary(line)[0, 0, 4]
    assert s[4] == 1 and 0.5 < float(s[3]) < 0.7 and float(s[1]) < 0.05


def test_losses_are_minimal_for_perfect_prediction(batch):
    t = build_targets(batch)
    good, bad = perfect_outputs(t), perfect_outputs(t)
    bad["semantic"] = -bad["semantic"]
    bad["boundary"] = -bad["boundary"]
    bad["corr_sr"] = 1 - bad["corr_sr"]
    bad["ntraps"][:, 0] += 2.0
    heads = load_config("configs/heads.yaml")["heads"]
    heads["ntraps"]["weight"] = 0.2          # the trap head is off by default; test it anyway
    crit = MultiTaskLoss(heads)
    lg, pg = crit(good, t)
    lb, pb = crit(bad, t)
    assert set(pg) == {"semantic", "boundary", "corr_sr", "ntraps"}
    assert pg["semantic"] < 1e-3 and pg["corr_sr"] < 1e-6 and all(pb[k] > pg[k] for k in pg)
    assert float(lb) > float(lg)


def test_ignore_regions_do_not_contribute():
    tgt = torch.zeros(1, 8, 8, dtype=torch.long)
    tgt[0, :4] = 1
    logits = torch.zeros(1, 3, 8, 8)
    logits[:, 1, :4] = 10
    logits[:, 0, 4:] = 10
    base = float(semantic_loss(logits, tgt))
    tgt2, logits2 = tgt.clone(), logits.clone()
    tgt2[0, 0, :] = IGNORE
    logits2[:, :, 0, :] = torch.randn(3, 8) * 5              # garbage on ignored pixels
    assert abs(float(semantic_loss(logits2, tgt2)) - base) < 0.05
    b = torch.zeros(1, 1, 8, 8); b[..., 4] = 1
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool); mask[..., :2, :] = False
    lg = torch.where(b > 0, 8.0, -8.0)
    lg2 = lg.clone(); lg2[..., :2, :] = -lg2[..., :2, :]
    assert abs(float(boundary_loss(lg, b, mask)) - float(boundary_loss(lg2, b, mask))) < 1e-6
    c = torch.rand(1, 1, 8, 8)
    p = c.clone(); p[..., :2, :] = 5.0
    assert float(corr_loss(p, c, mask)) < 1e-6
    nt = torch.full((1, 8, 8), float("nan")); nt[0, 4:] = 2.0
    assert float(ntraps_loss(torch.full((1, 8, 8), 2.0), torch.zeros(1, 8, 8), nt)) == 0.0
    assert float(ntraps_loss(torch.zeros(1, 8, 8), torch.zeros(1, 8, 8), torch.full((1, 8, 8), float("nan")))) == 0.0


def test_instance_metrics_on_known_cases():
    gt = np.zeros((20, 20), int)
    gt[2:10, 2:10], gt[2:10, 10:18], gt[12:18, 2:18] = 1, 2, -1
    perfect = np.where(gt > 0, gt, 0)
    m = M.instance_metrics(perfect, gt)
    assert m["ap50"] == m["ap75"] == m["pq"] == m["ari"] == 1.0 and m["vi"] < 1e-9
    merged = np.where(gt > 0, 1, 0)                           # under-segmentation
    m = M.instance_metrics(merged, gt)
    assert m["under_segmented"] == 1 and m["over_segmented"] == 0 and m["ap50"] == 0.0 and m["ari"] < 0.1
    split = perfect.copy(); split[2:10, 6:10] = 3              # GT 1 cut in two halves
    m = M.instance_metrics(split, gt)
    assert m["over_segmented"] == 1 and m["under_segmented"] == 0 and m["ap50"] == 0.25   # TP 1, FP 2, FN 1
    extra = perfect.copy(); extra[12:18, 2:18] = 7             # a prediction on an ignored domain
    assert M.instance_metrics(extra, gt)["ap50"] == 1.0
    empty = np.zeros((20, 20), int)
    assert M.instance_metrics(empty, empty)["ap50"] == 1.0 and M.instance_metrics(perfect, empty)["ap50"] == 0.0


def test_boundary_and_other_metrics():
    gt = np.zeros((30, 30), bool); gt[:, 15] = True
    shifted = np.zeros((30, 30), bool); shifted[:, 17] = True
    assert M.boundary_f1(gt, gt, 1)["f1"] == 1.0
    assert M.boundary_f1(shifted, gt, 1)["f1"] == 0.0 and M.boundary_f1(shifted, gt, 2)["f1"] == 1.0
    assert M.boundary_f1(np.zeros_like(gt), gt, 2)["f1"] == 0.0
    sem = np.zeros((10, 10), int); sem[:5] = 1; sem[9] = IGNORE
    pred = sem.copy(); pred[9] = 2
    assert M.semantic_iou(pred, sem)["iou_fluctuating"] == 1.0
    assert M.false_positive_area(np.ones((10, 10), bool), np.zeros((10, 10), int)) == 1.0
    rng = np.random.default_rng(0)
    t = rng.normal(2, 1, 500)
    nm = M.ntraps_metrics(t + rng.normal(0, 0.3, 500), np.full(500, 0.3), t)
    assert nm["spearman"] > 0.9 and 0.6 < nm["within_1sigma"] < 0.76 and 0.85 < nm["z_std"] < 1.15
    corr = np.ones((40, 40), np.float32); corr[:, 18:22] = 0.2           # a 4 hi-res px wide dip = 1 native px
    b = np.zeros((40, 40), bool); b[:, 19] = True
    cm = M.corr_metrics(corr, corr, np.ones((40, 40), bool), b)
    assert cm["psnr"] > 90 and cm["ssim"] > 0.999 and abs(cm["boundary_width_target"] - 1.0) < 0.05


def test_watershed_recovers_instances_from_gt_boundaries(batch):
    for i in range(2):
        inst = batch["instance_hr"][i].numpy().astype(int)
        b = batch["boundary_hr"][i].numpy()
        lab = instances_from_boundary(inst > 0, b)                    # threshold + invert + label (bwlabel)
        assert int(lab[b].max()) == 0 and M.instance_metrics(lab, inst)["ap50"] > 0.9
        m = M.instance_metrics(instances_from_boundary(inst > 0, b, fill=True), inst)
        assert m["ap75"] > 0.9 and m["pq"] > 0.9
    assert corrmap_watershed(np.zeros((16, 16), np.float32)).max() == 0


def test_two_class_semantic_merges_static_into_background():
    tgt = torch.tensor([[[0, 1, 2, IGNORE], [2, 1, 0, 0]]])                 # (1, 2, 4)
    merged = tgt.masked_fill(tgt == 2, 0)
    torch.manual_seed(0)
    lg2 = torch.randn(1, 2, 2, 4)
    # 2 channels: same as a 2-class problem on the merged target
    ce = torch.nn.functional.cross_entropy(lg2, merged, ignore_index=IGNORE)
    p1 = lg2.softmax(1)[:, 1]
    v = (merged != IGNORE).float()
    dice = 1 - (2 * (p1 * (merged == 1) * v).sum() + 1) / ((p1 * v).sum() + ((merged == 1).float() * v).sum() + 1)
    assert torch.allclose(semantic_loss(lg2, tgt), ce + dice)
    # 3 channels: the static class is still a class of its own (unchanged behaviour)
    lg3 = torch.randn(1, 3, 2, 4)
    assert torch.allclose(semantic_loss(lg3, tgt, dice_weight=0.0),
                          torch.nn.functional.cross_entropy(lg3, tgt, ignore_index=IGNORE))
    # metrics: iou_fluctuating identical, static counted as background with n_classes=2
    gt = tgt[0].numpy()
    pred = np.array([[0, 1, 0, 0], [0, 1, 0, 0]])
    r3, r2 = M.semantic_iou(pred, gt), M.semantic_iou(pred, gt, n_classes=2)
    assert r3["iou_fluctuating"] == r2["iou_fluctuating"] == 1.0
    assert r2["iou_background"] == 1.0 and "iou_static" not in r2
