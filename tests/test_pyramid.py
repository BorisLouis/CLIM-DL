"""Pyramid ConvLSTM (`type: pyramid`) and the movie-only control (`type: climnet_movie`). Fast, CPU."""
import numpy as np
import pytest
import torch

import clim_dl.models.movie as movie_mod
import clim_dl.models.net as net_mod
import clim_dl.models.pyramid as pyr_mod
from clim_dl.data.dataset import collate
from clim_dl.losses import MultiTaskLoss
from clim_dl.models import ClimNet, ClimNetMovie, PyramidNet, build_model, load_model
from clim_dl.models.normalise import compute_stats
from clim_dl.sim.api import simulate
from clim_dl.sim.scene import load_config
from clim_dl.targets import build_targets
from clim_dl.train import compute_loss, evaluate_rows

PYR3 = dict(type="pyramid", levels=3, hidden=6, layers=(2, 1, 1), widths=8, stem_channels=4, max_steps=8,
            chunk_steps=3, chunk_frames=16)
PYR4 = dict(PYR3, levels=4, hidden=(6, 8, 10, 10), layers=(2, 1, 1, 1), widths=(8, 8, 12, 12))
MOVIE = dict(type="climnet_movie", semantic_scale=4, stem_channels=4, hidden=6, width=8, max_steps=8, chunk_steps=3)


def video(B=1, T=40, H=37, W=53, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, T, H, W, generator=g) * 100 + 500


@pytest.mark.parametrize("cfg", [PYR3, PYR4, dict(PYR4, merge_coarsest=True), dict(PYR3, semantic_scale=1),
                                 dict(PYR3, levels=1, hidden=6, layers=2, widths=8), MOVIE])
@pytest.mark.parametrize("T,H,W", [(5, 37, 53), (40, 64, 64), (70, 17, 23), (9, 1, 9)])
def test_shapes_for_odd_sizes(cfg, T, H, W):
    m = build_model(cfg).eval()
    with torch.no_grad():
        out = m(video(2, T, H, W))
    sem_hw = (H * 4, W * 4) if cfg.get("semantic_scale", 4) == 4 else (H, W)
    assert out["semantic"].shape == (2, 2, *sem_hw)                       # 2 classes by default
    assert out["boundary"].shape == out["corr_sr"].shape == (2, 1, 4 * H, 4 * W)
    assert all(torch.isfinite(v).all() for v in out.values())


def test_factory_types_and_unchanged_default():
    assert type(build_model({})) is ClimNet                              # no `type` = ClimNet, as before
    assert type(build_model(PYR3)) is PyramidNet and type(build_model(MOVIE)) is ClimNetMovie
    with pytest.raises(ValueError):
        build_model(dict(PYR3, hiden=3))
    with pytest.raises(ValueError):
        build_model(dict(PYR3, hidden=(6, 6)))                           # one value per level
    assert build_model(dict(PYR3, semantic_classes=3))(video(T=8)).get("semantic").shape[1] == 3
    assert build_model(dict(MOVIE, semantic_classes=3))(video(T=8)).get("semantic").shape[1] == 3


@pytest.mark.parametrize("cfg", [PYR3, MOVIE])
def test_save_and_load_round_trip(cfg, tmp_path):
    torch.manual_seed(0)
    m = build_model(cfg).eval()
    m.save(tmp_path / "m.pt", iters=3)
    m2 = load_model(tmp_path / "m.pt").eval()
    assert type(m2) is type(m) and m2.cfg == m.cfg
    v = video(T=24)
    with torch.no_grad():
        a, b = m(v), m2(v)
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError):
        ClimNet.load(tmp_path / "m.pt")                                  # ClimNet only loads ClimNet checkpoints


@pytest.mark.parametrize("cfg", [PYR4, MOVIE])
def test_movie_only_output_ignores_the_static_maps(cfg, monkeypatch):
    """Changing the static maps (log-mean, log-std) leaves the output identical; for ClimNet it does not."""
    torch.manual_seed(0)
    m = build_model(cfg).eval()
    torch.manual_seed(0)
    ref_net = ClimNet(stem_channels=4, hidden=6, width=8, max_steps=8, chunk_steps=3).eval()
    v = video(T=40)
    with torch.no_grad():
        base, base_ref = m(v), ref_net(v)

    def altered(*a, **k):
        st = compute_stats(*a, **k)
        st["static"] = torch.randn_like(st["static"]) * 5
        return st

    for mod in (movie_mod, pyr_mod, net_mod):
        monkeypatch.setattr(mod, "compute_stats", altered)
    with torch.no_grad():
        new, new_ref = m(v), ref_net(v)
    assert all(torch.equal(base[k], new[k]) for k in base)
    assert not torch.allclose(base_ref["boundary"], new_ref["boundary"])  # the test can detect a change


def test_gradient_reaches_every_level_and_checkpointing_is_exact():
    torch.manual_seed(0)
    m = build_model(PYR4)
    v = video(T=60, H=24, W=24)
    m.train()
    out = m(v)
    sum(o.float().mean() for o in out.values()).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    gn = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters())
    assert gn(m.stem) > 0
    assert all(gn(mod) > 0 for mod in list(m.lstms) + list(m.downs) + list(m.dec)), "a level gets no gradient"
    m.eval()                                                             # no checkpointing in eval mode
    with torch.no_grad():
        ref = m(v)
    assert all(torch.allclose(out[k], ref[k], atol=1e-5) for k in out)


def test_merge_coarsest_halves_the_coarsest_steps():
    m = build_model(dict(PYR3, merge_coarsest=True)).eval()
    seen = []
    m.lstms[-1].register_forward_hook(lambda mod, inp, out: seen.append(inp[0].shape[1]))
    m.lstms[0].register_forward_hook(lambda mod, inp, out: seen.append(inp[0].shape[1]))
    with torch.no_grad():
        m(video(T=32))                                                   # 8 steps
    assert seen == [8, 4]


def test_two_class_training_step_and_evaluation():
    torch.manual_seed(0)
    cfg = load_config("configs/scenarios.yaml")
    heads = load_config("configs/heads.yaml")["heads"]
    rng = np.random.default_rng(5)
    batch = collate([simulate(cfg, rng, scenario="film_baseline", device="cpu", H=48, T=40) for _ in range(2)])
    targets = build_targets(batch)
    for c in (PYR3, MOVIE):
        m = build_model(c)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
        losses = []
        for _ in range(12):
            loss, parts = compute_loss(m(batch["video"]), targets, MultiTaskLoss(heads), None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        assert set(parts) == {"semantic", "boundary", "corr_sr"} and losses[-1] < losses[0]
        with torch.no_grad():
            rows = evaluate_rows(m.eval()(batch["video"]), batch)
        assert len(rows) == 2 and all(0 <= r["iou_fluct"] <= 1 or np.isnan(r["iou_fluct"]) for r in rows)


def test_parameter_counts_of_the_presets(capsys):
    counts = {}
    for f in ("model_a", "model_a_movie_only", "model_a_large_movie_only", "model_pyramid_small",
              "model_pyramid_large"):
        counts[f] = build_model(load_config(f"configs/{f}.yaml")["model"]).n_parameters()
    with capsys.disabled():
        print("\nparameters (M):", {k: round(v / 1e6, 3) for k, v in counts.items()})
    assert abs(counts["model_a"] - 0.578e6) < 2e3                        # the current small ConvLSTM
    assert counts["model_a_movie_only"] < counts["model_a"]              # only the decoder input is narrower
    assert counts["model_pyramid_small"] < counts["model_pyramid_large"]


@pytest.mark.skipif("CLIM_DATA_DIR" not in __import__("os").environ, reason="needs the scene bank")
def test_fit_runs_with_the_pyramid_and_resumes():
    import shutil
    from clim_dl.train import fit
    cfg = dict(name="_pytest_fit_pyramid", seed=0, model=dict(PYR3),
               train=dict(iters=2, batch_size=1, n_val=0, max_voxels=64 * 64 * 50, amp=False, log_every=1))
    run = fit(cfg, device="cpu")
    try:
        cfg["train"]["iters"] = 3
        fit(cfg, device="cpu", resume=True)
        assert torch.load(run / "last.pt", weights_only=True)["iters"] == 3
        assert type(load_model(run / "best.pt")) is PyramidNet
    finally:
        shutil.rmtree(run)
