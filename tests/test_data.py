import numpy as np
import pytest
import torch

from clim_dl.data.bank import SceneBank, generate_split, scenario_counts
from clim_dl.data.dataset import PrerenderedDataset, RenderLoader, prerender_split
from clim_dl.sim.scene import load_config


@pytest.fixture(scope="module")
def bank_root(tmp_path_factory):
    cfg = load_config()
    cfg["scene"].update(size=256, n_frames=128)
    cfg["render"].update(crop_sizes=[64], n_frames=[50, 120])
    root = tmp_path_factory.mktemp("bank")
    generate_split(cfg, root, "val", 22, workers=1)
    return root


def test_scenario_counts_match_weights():
    cfg = load_config()
    c = scenario_counts(cfg, 5000)
    assert sum(c.values()) == 5000 and c["film_baseline"] == 1000 and c["noise_only"] == 250


def test_bank_is_seeded_and_protected(bank_root):
    bank = SceneBank(bank_root, "val", stored_render=True)
    assert len(bank) == 22 and set(bank.manifest["scenario"]) == set(bank.cfg["scenarios"])
    with pytest.raises(FileExistsError):                 # fixed splits are never regenerated silently
        generate_split(bank.cfg, bank_root, "val", 22, workers=1)
    a = bank.load(0)
    other = bank_root / "again"
    generate_split(bank.cfg, other, "val", 22, workers=1)
    assert np.array_equal(a.n_active, SceneBank(other, "val").load(0).n_active)


def test_render_loader_variable_T(bank_root):
    bank = SceneBank(bank_root, "val", stored_render=True)
    dl = RenderLoader(bank, batch_size=2, device="cpu", seed=1, batches_per_epoch=3)
    shapes = []
    for b in dl:
        B, T, H, W = b["video"].shape
        assert B == 2 and H == W == 64 and b["video"].dtype == torch.uint16
        assert b["instance"].shape == (2, 64, 64) and b["instance_hr"].shape == (2, 256, 256)
        assert b["corr_hr"].shape == (2, 256, 256) and b["boundary_hr"].dtype == torch.bool
        shapes.append(T)
    assert len(shapes) == 3 and len(set(shapes)) > 1     # frame count changes between batches


def test_prerender_roundtrip(bank_root):
    bank = SceneBank(bank_root, "val", stored_render=True)
    rows = prerender_split(bank, bank_root, device="cpu", limit=3)
    ds = PrerenderedDataset(bank_root, "val")
    s = ds[1]
    assert len(ds) == 3 and s.meta["sample_id"] == "val_00001" == rows[1]["sample_id"]
    assert s.video.shape[0] == rows[1]["T"] and s.gt["instance_hr"].shape[0] == 4 * s.video.shape[1]
