import numpy as np
import pytest
import torch

from clim_dl import metrics as M
from clim_dl.baselines.b0 import b0_instances
from clim_dl.baselines.clim import clim_segment
from clim_dl.baselines.corrmap import neighbour_correlations
from clim_dl.inference.cluster import cluster_embedding
from clim_dl.inference.predict import instances_from_outputs
from clim_dl.losses import MultiTaskLoss
from clim_dl.losses.discriminative import discriminative_loss, neighbour_pairs
from clim_dl.models import ClimNet
from clim_dl.models.corr_frontend import corr_features
from clim_dl.models.normalise import normalise
from clim_dl.sim.api import simulate
from clim_dl.sim.scene import load_config
from clim_dl.data.dataset import collate
from clim_dl.targets import build_targets
from clim_dl.train import compute_loss

TINY = dict(stem_channels=4, hidden=6, width=8, max_steps=8, chunk_steps=3)


def block_movie(T=400, n=4, size=12, noise=0.5, seed=0):
    """n x n square domains with independent traces; returns (video (T, H, W), labels (H, W))."""
    rng = np.random.default_rng(seed)
    lab = (np.arange(n * size)[:, None] // size) * n + (np.arange(n * size)[None, :] // size) + 1
    traces = rng.normal(size=(n * n + 1, T + 4))
    traces = np.stack([np.convolve(t, np.ones(5) / 5, "valid") for t in traces])       # short memory
    traces -= traces.mean(1, keepdims=True)
    v = 1000 + 60 * traces.T[:, lab] / traces.std() + rng.normal(size=(T, n * size, n * size)) * 60 * noise
    return torch.from_numpy(v.astype(np.float32)), lab


def test_normalisation_is_scale_invariant_and_zero_mean():
    v, _ = block_movie(T=120)
    x1, s1 = normalise(v[None])
    x2, s2 = normalise(3.7 * v[None])
    assert torch.allclose(x1, x2, atol=1e-3) and torch.allclose(s1, s2, atol=1e-3)
    assert x1.mean(1).abs().max() < 1e-2
    assert 0.5 < float((x1[:, 1:] - x1[:, :-1]).std()) / 2 ** 0.5 < 2.0          # noise scale close to 1


def test_corr_frontend_matches_classical_corrmap():
    v, _ = block_movie(T=150)
    x, _ = normalise(v[None])
    f = corr_features(x, r=1, bins=(1,), chunk=64)[0]
    ref = torch.nan_to_num(neighbour_correlations(v), nan=0.0)
    assert f.shape == ref.shape and torch.allclose(f, ref, atol=2e-3)
    assert corr_features(x, r=2, bins=(1, 4)).shape == (1, 48, 48, 48)


@pytest.mark.parametrize("kw,keys", [
    (dict(), {"semantic", "boundary", "corr_sr"}),
    (dict(decoder="unet", corr_input=True, semantic_scale=4), {"semantic", "boundary", "corr_sr"}),
    (dict(heads=("semantic", "embedding"), emb_dim=5), {"semantic", "embedding"}),
    (dict(temporal="none", heads=("semantic", "embedding"), emb_scale=4, emb_dim=3), {"semantic", "embedding"}),
])
def test_shapes_for_any_frame_count_and_image_size(kw, keys):
    torch.manual_seed(0)
    m = ClimNet(**TINY, **kw).eval()
    for T, H, W in ((50, 24, 24), (131, 20, 36)):
        with torch.no_grad():
            out = m(torch.rand(2, T, H, W) * 100 + 300)
        assert set(out) == keys
        ss = m.cfg["semantic_scale"]
        assert out["semantic"].shape == (2, 3, ss * H, ss * W)
        if "boundary" in out:
            assert out["boundary"].shape == out["corr_sr"].shape == (2, 1, 4 * H, 4 * W)
            assert 0 <= float(out["corr_sr"].min()) and float(out["corr_sr"].max()) <= 1
        if "embedding" in out:
            s = m.cfg["emb_scale"]
            assert out["embedding"].shape == (2, m.cfg["emb_dim"], s * H, s * W)
        assert all(torch.isfinite(o).all() for o in out.values())


def test_checkpointed_training_pass_equals_plain_pass_and_all_weights_get_gradients():
    torch.manual_seed(0)
    m = ClimNet(**TINY)
    v = torch.rand(1, 70, 16, 16) * 100 + 300
    m.train()
    out = m(v)
    sum(o.mean() for o in out.values()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert float(m.stem[0].weight.grad.abs().sum()) > 0
    m.eval()
    with torch.no_grad():
        ref = m(v)
    assert all(torch.allclose(out[k], ref[k], atol=1e-5) for k in out)
    # (frames per step, steps, frames used): at most max_steps steps, or every 4 frames without a limit
    assert m.step_plan(2000) == (252, 7, 1764) and m.step_plan(2000, 64) == (32, 62, 1984)
    assert m.step_plan(2000, None) == (4, 500, 2000)


def test_save_and_load_round_trip(tmp_path):
    torch.manual_seed(0)
    m = ClimNet(**TINY, decoder="unet").eval()
    v = torch.rand(1, 40, 16, 16) * 100 + 300
    m.save(tmp_path / "m.pt")
    m2 = ClimNet.load(tmp_path / "m.pt").eval()
    with torch.no_grad():
        assert torch.allclose(m(v)["boundary"], m2(v)["boundary"])
    assert m2.cfg["decoder"] == "unet"
    with pytest.raises(ValueError):
        ClimNet(hiden=3)


def test_discriminative_loss_and_neighbour_pairs():
    inst = torch.zeros(1, 8, 12, dtype=torch.long)
    inst[0, :, :4], inst[0, :, 4:8], inst[0, :4, 10:] = 1, 2, 3          # 1|2 touch, 3 is 2 px from 2
    assert neighbour_pairs(inst[0], radius=1).tolist() == [[1, 2]]
    assert neighbour_pairs(inst[0], radius=3).tolist() == [[1, 2], [2, 3]]
    centres = torch.tensor([[0.0, 0], [4, 0], [0, 4], [8, 8]])
    emb = centres[inst[0]].permute(2, 0, 1)[None].clone().requires_grad_()
    loss, parts = discriminative_loss(emb, inst, reg=0.0)
    assert float(loss) == 0 and parts["emb_push"] == 0
    bad = torch.zeros_like(emb).requires_grad_()                             # all instances collapsed
    loss, parts = discriminative_loss(bad, inst)
    assert parts["emb_push"] > 1 and parts["emb_pull"] == 0
    inst[0, 0, 0] = -1                                                       # ignored and empty samples are fine
    empty = torch.zeros(1, 8, 12, dtype=torch.long)
    l2, _ = discriminative_loss(bad, empty)
    l2.backward()
    assert float(l2) == 0


@pytest.mark.parametrize("method", ["meanshift", "graph"])
def test_clustering_recovers_instances_from_an_ideal_embedding(method):
    _, lab = block_movie(T=4, n=3, size=10)
    lab = lab.copy()
    lab[:3] = 0                                                               # background strip
    rng = np.random.default_rng(1)
    centres = rng.normal(size=(10, 6)) * 3
    centres[9] = centres[1]                    # two distant domains share an embedding: split spatially
    emb = torch.from_numpy(centres[lab]).permute(2, 0, 1).float() + 0.05 * torch.randn(6, 30, 30)
    pred = cluster_embedding(emb, torch.from_numpy(lab > 0), bandwidth=0.75, method=method)
    m = M.instance_metrics(pred, lab)
    assert m["n_pred"] == 9 and m["ap75"] == 1.0


def test_classical_clim_port_and_b0_on_block_domains():
    v, lab = block_movie(T=400, n=4, size=12, noise=0.5)
    res = clim_segment(v)
    m = M.instance_metrics(res["mask"], lab)
    assert 0.4 <= res["threshold"] <= 0.7 and m["ari"] > 0.85 and m["ap50"] > 0.8
    assert M.instance_metrics(b0_instances(v), lab)["ari"] > 0.85
    noise = torch.from_numpy(np.random.default_rng(0).normal(1000, 30, (200, 32, 32)).astype(np.float32))
    assert clim_segment(noise)["mask"].max() == 0 and b0_instances(noise).max() == 0


def test_prediction_helpers_from_perfect_outputs():
    cfg = load_config("configs/scenarios.yaml")
    s = simulate(cfg, np.random.default_rng(3), scenario="film_baseline", device="cpu", H=64, T=60)
    batch = collate([s])
    t = build_targets(batch)
    gt = batch["instance_hr"][0].numpy().astype(int)
    b = (batch["boundary_hr"].float()[:, None] - 0.5) * 20
    onehot = lambda x: torch.nn.functional.one_hot(x.clamp(max=1), 3).permute(0, 3, 1, 2).float() * 20
    hi = instances_from_outputs(dict(semantic=onehot(t["semantic_hr"]), boundary=b))[0]      # semantic on x4 grid
    lo = instances_from_outputs(dict(semantic=onehot(t["semantic"]), boundary=b))[0]         # camera grid
    assert M.instance_metrics(hi, gt)["ap50"] > 0.9 and M.instance_metrics(lo, gt)["ap50"] > 0.8


def test_overfit_one_batch_reduces_the_loss():
    torch.manual_seed(0)
    cfg = load_config("configs/scenarios.yaml")
    heads = load_config("configs/heads.yaml")["heads"]
    rng = np.random.default_rng(5)
    batch = collate([simulate(cfg, rng, scenario="film_baseline", device="cpu", H=64, T=60) for _ in range(2)])
    targets = build_targets(batch)
    for kw, emb in ((dict(), None), (dict(heads=("semantic", "embedding"), emb_dim=8), dict(weight=1.0))):
        m = ClimNet(**{**TINY, "hidden": 8, "width": 16}, **kw)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
        losses = []
        for _ in range(25):
            loss, _ = compute_loss(m(batch["video"]), targets, MultiTaskLoss(heads), emb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        assert losses[-1] < 0.8 * losses[0]
