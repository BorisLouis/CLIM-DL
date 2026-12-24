"""Backward compatibility: the existing models give the same outputs as before the pyramid branch.

The reference outputs in tests/fixtures/backcompat.pt were written by THIS file on the unchanged
`DL_agent` code (commit 7bc48ce), before any pyramid change:

    python tests/test_backcompat.py --make      # only ever on the reference commit

Two kinds of cases, same fixed input movie:
  seeded   tiny ClimNet variants (convs, unet, corr input, no LSTM, model B); weights stored in the fixture
  ckpt     the real checkpoints (small ConvLSTM, large_convs, 3D U-Net, local a_4h), skipped when absent
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clim_dl.models import ClimNet  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "backcompat.pt"
COLAB = Path(r"E:/Boris_CLIM/colab/First round")
CKPTS = {
    "convlstm_small": COLAB / "Trained models/2026-12-21_a_small_A100_v1/best.pt",
    "convlstm_large_convs": COLAB / "Trained models/2026-12-20_a_large_convs_A100_v1/best.pt",
    "unet3d": COLAB / "Trained models/2026-12-21_u3d_large_v1/best.pt",
    "convlstm_a4h": Path(r"E:/Boris_CLIM/training_data/runs/model_A/2026-11-17_a_4h/best.pt"),
}
TINY = dict(stem_channels=4, hidden=6, lstm_layers=2, width=8, max_steps=6, chunk_steps=4, chunk_frames=16)
SEEDED = {
    "tiny_convs_hr": dict(semantic_scale=4),
    "tiny_convs": dict(),
    "tiny_unet": dict(decoder="unet", semantic_scale=4),
    "tiny_corr": dict(corr_input=True),
    "tiny_no_lstm": dict(temporal="none"),
    "tiny_model_b": dict(heads=("semantic", "embedding")),
}


def movie() -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.rand(1, 48, 20, 20, generator=g) * 200 + 500      # T = 48 -> 12 stem steps (> max_steps 6)


def load_ckpt(path: Path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d.get("model_type") == "UNet3D":
        sys.dont_write_bytecode = True               # never write __pycache__ into the read-only Colab bundle
        sys.path.insert(0, str(COLAB))
        from clim_colab.unet3d import UNet3D
        return UNet3D.load(path, "cpu").eval()
    return ClimNet.load(path, "cpu").eval()


@torch.no_grad()
def run(model) -> dict:
    torch.manual_seed(0)
    return {k: v.float().clone() for k, v in model.eval()(movie()).items()}


def make() -> None:
    ref = {"seeded": {}, "ckpt": {}}
    for name, kw in SEEDED.items():
        torch.manual_seed(0)
        m = ClimNet(**TINY, **kw)
        ref["seeded"][name] = dict(config=kw, state_dict=m.state_dict(), out=run(m))
    for name, p in CKPTS.items():
        if p.exists():
            ref["ckpt"][name] = run(load_ckpt(p))
    FIXTURE.parent.mkdir(exist_ok=True)
    torch.save(ref, FIXTURE)
    print("wrote", FIXTURE, "seeded:", list(ref["seeded"]), "ckpt:", list(ref["ckpt"]))


def _same(out: dict, ref: dict) -> None:
    assert set(out) == set(ref)
    for k in ref:
        diff = (out[k] - ref[k]).abs().max().item()
        assert out[k].shape == ref[k].shape and diff <= 1e-5 * (1 + ref[k].abs().max().item()), (k, diff)


REF = torch.load(FIXTURE, weights_only=True) if FIXTURE.exists() else None


@pytest.mark.parametrize("name", list(SEEDED))
def test_seeded_climnet_outputs_unchanged(name):
    r = REF["seeded"][name]
    m = ClimNet(**TINY, **r["config"])
    m.load_state_dict(r["state_dict"])
    _same(run(m), r["out"])


@pytest.mark.parametrize("name", list(CKPTS))
def test_existing_checkpoints_give_identical_outputs(name):
    if name not in REF["ckpt"] or not CKPTS[name].exists():
        pytest.skip(f"checkpoint {name} not available on this machine")
    _same(run(load_ckpt(CKPTS[name])), REF["ckpt"][name])


if __name__ == "__main__" and "--make" in sys.argv:
    make()
