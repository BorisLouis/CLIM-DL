# Pyramid ConvLSTM (movie only) — implementation note (branch `DL_pyramid`, 2026-12-24)

Status: code, configs and tests done. **No training was run** (only CPU smoke tests). GPU speed and memory
are still to be measured on Colab with `scripts/bench_pyramid.py`.

## What changed
| File | Change |
|---|---|
| `clim_dl/models/pyramid.py` (new) | `PyramidNet`, `type: pyramid` |
| `clim_dl/models/movie.py` (new) | `ClimNetMovie`, `type: climnet_movie` = ClimNet fed with the movie only (controls A/B) |
| `clim_dl/models/common.py` (new) | step plan + save/load helpers for the new types |
| `clim_dl/models/__init__.py` | `build_model` dispatches on `model.type` (no type = ClimNet, as before); `load_model(path)` loads any clim_dl checkpoint |
| `clim_dl/losses/__init__.py` | `semantic_loss`: a 2-channel head merges static (2) into background (0); 3 channels unchanged |
| `clim_dl/metrics/__init__.py` | `semantic_iou(..., n_classes=2)` (same merge); `iou_fluctuating` identical for both |
| `scripts/evaluate.py`, `try_on_movie.py`, `compareModel.py` | load any model type (`compareModel` still uses clim_colab for the U-Net) |
| `scripts/bench_pyramid.py` (new) | training it/h + peak GPU memory, control A vs pyramid small/large |
| `configs/model_a_movie_only.yaml`, `model_a_large_movie_only.yaml`, `model_pyramid_small.yaml`, `model_pyramid_large.yaml` (new) | reference budget: 6 h, batch 16, max_pixels 3.2e5, max_voxels 1e8, n_val 300, val_every 2000 |
| `tests/test_backcompat.py` + `tests/fixtures/backcompat.pt` (2.8 MB) | outputs of existing models recorded on the unchanged commit 7bc48ce |
| `tests/test_pyramid.py` | tests for the new models |

**Unchanged:** `ClimNet` (`net.py`), `convlstm.py`, `decoders.py`, `normalise.py`, targets, boundary targets, the
other losses, the training loop and the Colab bundle.

**Backward compatibility, tested.** Same weights and same input give the same output as before the change for:
- the real checkpoints: `a_small_A100_v1`, `a_large_convs_A100_v1`, `u3d_large_v1`, local `a_4h`;
- 6 seeded ClimNet variants (convs, unet, corr input, no LSTM, model B).

The checkpoint cases skip on machines without the files. All tests pass, with and without the scene bank.

## Architecture
```
movie -> normalise (unchanged: common-mode subtraction + one noise scale per movie)
      -> stem Conv3d (t/4, 16 ch, <= 64 steps)  -> zero-pad H, W to a multiple of 2^(L-1)
L1 (1)   : BiConvLSTM over all steps ─────────────────── mean+max over t ─> skip1 ─┐
L2 (1/2) : stride-2 conv3x3+GN+GELU per step -> BiConvLSTM ── mean+max ─> skip2 ─┐ │
L3 (1/4) : ... ─────────────────────────────────────────── mean+max ─> skip3 ─┐ │ │
L4 (1/8) : ... (optional: average pairs of steps first) ── mean+max ─> skip4  │ │ │
decoder: block(skip4) -> up x2 + skip3 -> block -> up x2 + skip2 -> block -> up x2 + skip1 -> block
      -> crop -> HiResHead -> semantic (x4, 2 classes) / boundary (x4) / corr_sr (x4)
```
- No static maps and no mean/std-of-stem-features input anywhere. This is tested: the output is bit-identical
  when the static maps are replaced by noise, while ClimNet's output changes.
- `levels`, `hidden`, `layers` and `widths` are set per level; `merge_coarsest` is off by default.
- Each decoder block is (Conv3×3-GN-GELU)×2. Downsampling is learned (no max-pool).

## Presets, parameters, cost
FLOPs = one forward pass at batch 1, T = 256 (64 steps), 128×128 (`FlopCounterMode`). CPU time = mean training
step in the tiny smoke test (crops 24–32 px, T ≤ 40, batch 2). Both are measured.

| Model | Config | Params | GFLOP/fwd | FLOPs vs A | CPU step vs A |
|---|---|---|---|---|---|
| ClimNet small (current, reference 0.665) | `model_a.yaml` | 0.578 M | 715 | 1.00 | — |
| **Control A**: small ConvLSTM, movie only | `model_a_movie_only.yaml` | 0.563 M | 715 | 1.00 | 1.00 |
| Control B: large_convs, movie only | `model_a_large_movie_only.yaml` | 2.854 M | 4 674 | 6.54 | — |
| Pyramid small: 3 lv, hidden 32-32-32, layers 2-1-1, widths 48 | `model_pyramid_small.yaml` | 1.048 M | 824 | 1.15 | 1.36 |
| **Pyramid large** (default): 4 lv, hidden 48-64-96-96, layers 2-1-1-1, widths 48-64-96-96 | `model_pyramid_large.yaml` | 5.696 M | 2 106 | 2.95 | 1.99 |

How this compares with your estimates:
- **Pyramid small (constant width, 3 levels).** FLOPs are 1.15× control A. Your 1.33× estimate assumed the full
  2-layer cost at every level; here levels 2–3 have one layer.
- **Pyramid large (widened).** FLOPs are 2.95× control A, inside your 2–3× range. As you asked, it uses layers
  2-1-1-1 instead of 2-2-1-1, which would be about 3.6×. That puts it at 0.45× control B.
- **Where the cost is.** About 75 % of the large pyramid's ConvLSTM compute is level 1 (hidden 48, 2 layers; analytic count). The 5.7 M
  parameters sit mostly in the coarse levels, which are cheap to run.
- **Why FLOPs alone are not the answer.** The reference A100 runs are not limited by FLOPs:
  - control-A-like small run: about 2 340 it/h at batch 16 (3.2e5 / 1e8);
  - large_convs: about 1 600 it/h at batch 8 (1.6e5 / 4e7), with 6.5× the FLOPs.
  
  Rendering and the sequential ConvLSTM steps set the pace. Each step is 4 cell calls for control A, 8 for pyramid
  small and 10 for pyramid large. My guess for a 6 h A100 run: pyramid small 1.2–1.5× slower than control A
  (about 10k iterations), pyramid large 1.6–2.2× slower (about 6–8k iterations, against about 14k for control A).
  **Not measured on a GPU yet.**

**Memory.** Every level keeps its full output sequence: the next level and the backward pass of the max need it.
At level 1 that is 2 sequences of 96 channels for the large preset, against 1 sequence of 64 channels for
control A. I expect the large pyramid to peak at 1.5–2.5× control A's memory (control A's reference run: 19 GB
reserved on the A100). The bench script reports the real value for the worst batch of each crop size.

## Run on Colab (L4 / A100)
```
python scripts/bench_pyramid.py --flops
python scripts/bench_pyramid.py --configs configs/model_a_movie_only.yaml configs/model_pyramid_small.yaml configs/model_pyramid_large.yaml configs/model_a_large_movie_only.yaml
```
This prints the worst batch per crop size (s/step, peak GB) and the expected it/h over 30 loader-like shapes,
then writes `bench_pyramid.csv` and `bench_pyramid_worst.csv`. Training uses the same `fit` as before:
`scripts/train.py --config configs/model_pyramid_large.yaml` (or through `clim_colab.launch`).

## Open questions (defaults in bold)
1. **Static brightness still reaches the model a little, through the normalisation (kept unchanged).** The
   common-mode term subtracted from each pixel is a(x,y)·g(t), with a proportional to the pixel's mean. A bright
   static pixel therefore gets an inverted copy of the global trend, scaled by its brightness. "Movie only" means
   no explicit static inputs; it does not mean blind to brightness. **Keep as is** (changing it is out of scope).
2. **Large preset: 48-64-96-96, layers 2-1-1-1.** If the Colab bench shows it more than about 2× slower than
   control A, the cheaper option is hidden 32 at level 1 (32-64-96-96): about 1.75× the FLOPs, and level 1 is then
   identical to control A. `merge_coarsest` would save almost nothing, because the coarsest level is 1/64 of
   the pixels.
3. **Control B at the new budget.** large_convs was trained at batch 8 / 1.6e5 / 4e7 and used 27 GB on the A100.
   At batch 16 / 3.2e5 / 1e8 it may not fit in 40 GB. The bench script tells. If it doesn't fit, train it at its
   original budget and say so in the comparison.
4. **Reference scores.** 0.665 / 0.686 / 0.683 came from the 3-class models (val_every 500). The score itself
   (PQ, bF1@0.5) does not depend on the semantic classes, so it compares directly; `iou_fluct` has the same
   definition. **val_every 2000** as you asked.

## Files the Colab bundle needs (for the next notebook; nothing created yet)
- `clim_dl/` (whole package, as now). New or changed: `models/{__init__,common,movie,pyramid}.py`,
  `losses/__init__.py`, `metrics/__init__.py`.
- `configs/` (whole folder, as now). New: the four YAMLs above.
- `scripts/bench_pyramid.py`. `make_colab_bundle.py` does not copy `scripts/` today, so it has to be added.
- `clim_colab/__init__.py::load_model` needs a change in the new bundle: it only knows ClimNet and UNet3D, so
  `evaluate_split`, `show_predictions` and `bench_latency` would fail on the new checkpoints. Delegate to
  `clim_dl.models.load_model` for any type other than UNet3D. Training needs no change: `register()` falls back
  to `clim_dl.models.build_model`, which knows the new types.
- Optional: `tests/test_pyramid.py` and `tests/test_backcompat.py` with `tests/fixtures/backcompat.pt`. On Colab
  the checkpoint cases skip, because the paths are local.
- Data: unchanged (same `clim_scenes_train.tar`, `clim_val300.tar`).
