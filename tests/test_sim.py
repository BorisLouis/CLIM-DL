import copy

import numpy as np
import pytest
import torch

from clim_dl.baselines.corrmap import corr_map
from clim_dl.sim.api import simulate
from clim_dl.sim.render import RenderParams, _blur, render, sample_render_params
from clim_dl.sim.scene import Scene, load_config, make_scene


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["scene"].update(size=256, n_frames=128)
    return c


def hand_scene(S=256, T=128, osf=4, fluct=True, two=False, seed=0):
    """One (or two side-by-side) rectangular domain(s) on a dark background."""
    rng = np.random.default_rng(seed)
    lab = np.zeros((S, S), np.uint16)
    lab[88:152, 72:120] = 1
    K = 1
    if two:
        lab[88:152, 120:168] = 2
        K = 2
    na = rng.integers(0, 20, (K, T * osf)).astype(np.uint16) if fluct else np.zeros((K, T * osf), np.uint16)
    na = np.repeat(na[:, ::16], 16, axis=1)            # slow switching
    one = np.ones(K, np.float32)
    table = dict(kind=np.zeros(K, np.int8) if fluct else np.ones(K, np.int8), is_point=np.zeros(K, bool),
                 n_traps=np.full(K, 20, np.int32) * fluct, eps=0.2 * one, tau_c=10 * one, duty=0.5 * one,
                 I0=one.copy(), env_type=np.zeros(K, np.int8), env_A=0 * one, env_tau=one.copy(),
                 partner=np.full(K, -1, np.int64), mix_w=0 * one, pair_corr=0 * one, q_mean=one.copy(), q_std=one.copy(),
                 instance_id=np.arange(1, K + 1) * fluct, area=np.bincount(lab.ravel(), minlength=K + 1)[1:].astype(np.float32))
    meta = dict(version=1, scenario="hand", seed=seed, size=S, n_frames=T, oversample=osf, geometry="hand",
                geometry_kind="isolated", ref_diameter=56.0, n_domains=K, d_fwhm=[1, 1], fsnr=[5, 5])
    return Scene(lab, np.zeros((0, 2), np.float32), na, table, meta)


def clean_params(**kw):
    p = RenderParams(H=32, T=64, sigma=1.5, zoom=1.0, y0=24.0, x0=24.0, bg_level=0.0, fsnr_target=50.0)
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def test_blur_is_normalised():
    x = torch.zeros(1, 41, 41)
    x[0, 20, 20] = 1.0
    assert abs(float(_blur(x, 2.0, 3.0).sum()) - 1.0) < 1e-4


def test_flux_and_alignment(cfg):
    sc = hand_scene()
    p = clean_params()
    s = render(sc, p, cfg, noise=False)
    d = s.domains
    # footprint integral = domain area in native px (PSF conserves flux)
    img = (s.video.mean(0) - s.meta["offset_used"]) / (s.meta["gain_used"] * s.meta["B"])
    mean_trace = d["trace"][0].mean()
    assert abs(float(img.sum()) / mean_trace - d["area_native"][0] / 16) / (d["area_native"][0] / 16) < 0.02
    # centroid of the fluctuation energy sits on the label centroid
    sd = s.video.std(0)
    ax = torch.arange(32, dtype=torch.float32) + 0.5
    cy = float((sd.sum(1) * ax).sum() / sd.sum())
    cx = float((sd.sum(0) * ax).sum() / sd.sum())
    assert abs(cy - d["cy"][0]) < 0.3 and abs(cx - d["cx"][0]) < 0.3
    # labels: native instance agrees with the hi-res one
    hr = s.gt["instance_hr"].view(32, 4, 32, 4).float().mean((1, 3))
    assert ((hr > 0.5) == (s.gt["instance"] > 0)).float().mean() > 0.97


def test_flip_and_transpose_are_consistent(cfg):
    sc = hand_scene(two=True)
    base = render(sc, clean_params(), cfg, noise=False)
    fy = render(sc, clean_params(flip_y=True), cfg, noise=False)
    tr = render(sc, clean_params(transpose=True), cfg, noise=False)
    assert torch.equal(fy.gt["instance_hr"], torch.flip(base.gt["instance_hr"], (0,)))
    assert torch.allclose(fy.video, torch.flip(base.video, (1,)), rtol=1e-3, atol=1e-2)
    assert torch.equal(tr.gt["instance"], base.gt["instance"].T)
    assert torch.allclose(tr.video, base.video.transpose(1, 2), rtol=1e-3, atol=1e-2)


def test_static_and_empty_have_empty_gt(cfg):
    s = render(hand_scene(fluct=False), clean_params(), cfg)
    assert int(s.gt["instance"].max()) == 0 and not bool(s.gt["fg"].any())
    assert int((s.gt["semantic"] == 2).sum()) > 0            # static emitter class (Q4)
    assert float(s.gt["corr_hr"].abs().max()) == 0.0
    rng = np.random.default_rng(3)
    for name in ("silent", "noise_only"):
        s = simulate(cfg, rng, scenario=name, H=64, T=40)
        assert int(s.gt["instance"].max()) <= 0 and not bool(s.gt["boundary_hr"].any())


def test_determinism_and_variable_T(cfg):
    a = simulate(cfg, np.random.default_rng(7), scenario="film_baseline", H=64, T=50)
    b = simulate(cfg, np.random.default_rng(7), scenario="film_baseline", H=64, T=50)
    c = simulate(cfg, np.random.default_rng(7), scenario="film_baseline", H=64, T=77)
    assert torch.equal(a.video, b.video) and torch.equal(a.gt["instance_hr"], b.gt["instance_hr"])
    assert a.video.shape == (50, 64, 64) and c.video.shape == (77, 64, 64)
    assert a.video.dtype == torch.uint16
    assert a.gt["instance_hr"].shape == (256, 256) and a.gt["corr_hr"].shape == (256, 256)


def test_merge_rule_q5(cfg):
    for w, merged in ((0.9, True), (0.05, False)):
        c = copy.deepcopy(cfg)
        c["blinking"].update(comm_pair_frac_lin=[1.0, 1.0], comm_w_lin=[w, w], hole_frac_lin=[0, 0])
        c["scenarios"]["film_baseline"]["static_prob_lin"] = [0.0, 0.0]
        for seed in range(6):        # communication is switched on in ~half of the film scenes
            sc = make_scene(c, "film_baseline", np.random.default_rng(seed))
            if (sc.table["partner"] >= 0).any():
                break
        assert (sc.table["partner"] >= 0).any()
        if merged:
            assert sc.meta["n_instances"] < sc.meta["n_fluct"]
        else:
            assert sc.meta["n_instances"] == sc.meta["n_fluct"]


def test_corr_maps(cfg):
    sc = hand_scene(two=True)
    s = render(sc, clean_params(T=120, fsnr_target=20.0, bg_level=0.3), cfg)
    cm = corr_map(s.video, detrend=False)
    inst = s.gt["instance"]
    inside = float(cm[inst > 0].mean())
    outside = float(cm[:4, :4].mean())               # far corner: background only
    assert inside > 0.5 and abs(outside) < 0.15
    ch = s.gt["corr_hr"]
    ih = s.gt["instance_hr"]
    assert float(ch.max()) <= 1.0 + 1e-5 and float(ch[ih == 1].median()) > 0.95
    assert float(ch[s.gt["boundary_hr"] & (ih == 1)].mean()) < 0.9      # dips at the boundary
    noise = torch.randn(100, 16, 16)
    assert abs(float(corr_map(noise, detrend=False).mean())) < 0.05


def test_scene_roundtrip(cfg, tmp_path):
    sc = make_scene(cfg, "shaped_emitters", np.random.default_rng(5), seed=5)
    sc.save(tmp_path / "s.npz")
    sc2 = Scene.load(tmp_path / "s.npz")
    assert np.array_equal(sc.labels, sc2.labels) and np.array_equal(sc.n_active, sc2.n_active)
    assert sc2.meta["scenario"] == "shaped_emitters" and np.array_equal(sc.table["eps"], sc2.table["eps"])
    p = sample_render_params(sc, cfg, np.random.default_rng(1), H=64, T=40)
    assert torch.equal(render(sc, p, cfg).video, render(sc2, p, cfg).video)


def test_all_scenarios_run(cfg):
    rng = np.random.default_rng(11)
    for name in cfg["scenarios"]:
        s = simulate(cfg, rng, scenario=name, H=64, T=30, gt="basic")
        assert s.video.shape == (30, 64, 64) and s.gt["instance"].shape == (64, 64)


def test_no_zero_or_saturated_pixels(cfg):
    rng = np.random.default_rng(21)
    for name in ("film_baseline", "low_snr", "noise_only", "single_molecule"):
        for _ in range(3):
            v = simulate(cfg, rng, scenario=name, H=64, T=40, gt="none", hot_rate=0.0).video.int()
            assert int(v.min()) > 0 and int(v.max()) < 65535
