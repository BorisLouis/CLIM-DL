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


# ---- Step 4: training utilities ----------------------------------------------------------------------
def test_seeded_watershed_separates_domains_through_a_gap():
    from clim_dl.inference.watershed import instances_from_boundary
    fg = np.ones((40, 80), bool)
    b = np.zeros((40, 80), np.float32)
    b[:, 40] = 1
    b[18:22, 40] = 0                                             # 4 px gap in the boundary line
    assert instances_from_boundary(fg, b).max() == 1             # threshold + label merges the two halves
    ws = instances_from_boundary(fg, b, fill="seeded")
    assert ws.max() == 2 and ws[5, 10] != ws[5, 70]


def test_ema_follows_the_model_and_curriculum_raises_the_lower_limits():
    from types import SimpleNamespace
    from clim_dl.data.dataset import RenderLoader
    from clim_dl.train import EMA
    m = ClimNet(**TINY)
    ema = EMA(m, 0.9)
    w0 = next(ema.model.parameters()).clone()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    for _ in range(200):
        ema.update(m)
    assert torch.allclose(next(ema.model.parameters()), w0 + 1, atol=1e-3)
    ld = RenderLoader(SimpleNamespace(cfg={}), cfg={})
    sc, rng = SimpleNamespace(meta=dict(fsnr=[0.3, 20], d_fwhm=[0.4, 6])), np.random.default_rng(0)
    assert ld._easy(sc, rng) == {}
    ld.ease = 1.0
    draws = [ld._easy(sc, rng) for _ in range(200)]
    assert min(d["fsnr"] for d in draws) >= 0.3 * (20 / 0.3) ** 0.6 - 1e-6 and max(d["fsnr"] for d in draws) <= 20
    assert min(d["d_fwhm"] for d in draws) >= 0.4 * 15 ** 0.6 - 1e-6


def test_evaluate_rows_is_perfect_for_ideal_outputs():
    from clim_dl.train import evaluate_rows
    cfg = load_config("configs/scenarios.yaml")
    batch = collate([simulate(cfg, np.random.default_rng(3), scenario="film_uniform", device="cpu", H=64, T=40, d_fwhm=4)])
    onehot = lambda x: torch.nn.functional.one_hot(x.long(), 3).permute(0, 3, 1, 2).float()
    out = dict(semantic=onehot(batch["semantic_hr"]), boundary=(batch["boundary_hr"].float().unsqueeze(1) - 0.5) * 20)
    r = evaluate_rows(out, batch)[0]
    assert r["bf1_1"] > 0.95 and r["iou_fluct"] > 0.99 and r["pq"] > 0.6


@pytest.mark.skipif("CLIM_DATA_DIR" not in __import__("os").environ, reason="needs the scene bank")
def test_fit_writes_checkpoints_and_resumes():
    from clim_dl import data_dir
    from clim_dl.train import fit
    cfg = dict(name="_pytest_fit", seed=0, model=dict(TINY),
               train=dict(iters=2, batch_size=1, n_val=0, max_voxels=64 * 64 * 50, amp=False, log_every=1))
    run = fit(cfg, device="cpu")
    assert (run / "best.pt").exists() and len((run / "log.csv").read_text().splitlines()) == 3
    cfg["train"]["iters"] = 3
    fit(cfg, device="cpu", resume=True)
    d = torch.load(run / "last.pt", weights_only=True)
    assert d["iters"] == 3 and len((run / "log.csv").read_text().splitlines()) == 4
    ClimNet.load(run / "best.pt")
    __import__("shutil").rmtree(data_dir() / "runs" / "_pytest_fit")


def test_rescue_keeps_an_emitter_that_the_boundary_covers_completely():
    import numpy as np
    from clim_dl.inference.watershed import instances_from_boundary
    fg = np.zeros((32, 32), bool)
    fg[4:8, 4:8] = True                       # tiny emitter: every pixel is boundary
    fg[14:30, 14:30] = True                   # large domain with a real interior
    b = np.zeros((32, 32), np.float32)
    b[4:8, 4:8] = 1.0
    b[14, 14:30] = b[29, 14:30] = b[14:30, 14] = b[14:30, 29] = 1.0
    assert instances_from_boundary(fg, b).max() == 1
    out = instances_from_boundary(fg, b, fill=True, rescue=True)
    assert out.max() == 2 and out[5, 5] > 0 and out[5, 5] != out[20, 20]
    assert instances_from_boundary(np.zeros((8, 8), bool), np.zeros((8, 8), np.float32), rescue=True).max() == 0


def test_read_spe_v2_and_v3_roundtrip(tmp_path):
    import struct
    import numpy as np
    from clim_dl.io_movie import read_movie, spe_info
    v = np.random.default_rng(0).integers(0, 4000, (7, 12, 10)).astype(np.uint16)
    h = bytearray(4100)
    struct.pack_into("<h", h, 108, 3); struct.pack_into("<H", h, 42, 10); struct.pack_into("<H", h, 656, 12)
    struct.pack_into("<i", h, 1446, 7); struct.pack_into("<f", h, 1992, 2.5)
    (tmp_path / "a.spe").write_bytes(bytes(h) + v.tobytes())
    assert np.array_equal(read_movie(tmp_path / "a.spe"), v) and spe_info(tmp_path / "a.spe")["frames"] == 7
    xml = ('<SpeFormat xmlns="http://www.princetoninstruments.com/spe/2009" version="3"><DataFormat>'
           '<DataBlock type="Frame" count="7" pixelFormat="MonochromeUnsigned16" size="240" stride="240">'
           '<DataBlock type="Region" width="10" height="12" stride="240"/></DataBlock></DataFormat></SpeFormat>')
    h = bytearray(4100)
    struct.pack_into("<f", h, 1992, 3.0); struct.pack_into("<Q", h, 678, 4100 + v.nbytes)
    (tmp_path / "b.spe").write_bytes(bytes(h) + v.tobytes() + xml.encode())
    assert np.array_equal(read_movie(tmp_path / "b.spe"), v)
    assert read_movie(tmp_path / "b.spe", frames=3).shape == (3, 12, 10)
