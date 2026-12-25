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

## Result: small pyramid, 6 h on Colab A100 (2026-12-25)
Run `pyr_small_v1` (config `model_pyramid_small.yaml`, 6 h, batch 16, 3.2e5, 1e8, n_val 300, val_every 2000).
Stopped at iter 13160 (6.0 h). Best = last validation. The run files stay on Drive; they are not in the repo.

| Run | Score at 6 h | Best score | Hours | Classes | Inputs |
|---|---|---|---|---|---|
| **pyramid small** | **0.7016** | **0.7016** | 6 | 2 | movie only |
| a_small_A100_v1 | 0.6654 | 0.6654 | 6 | 3 | movie + static |
| a_large_convs_A100_v1 | 0.6626 | 0.6863 | 10 | 3 | movie + static |
| u3d_large_v1 | 0.6686 | 0.6866 (n_val 48) | 10 | 3 | movie + static |

All runs at their best validation, 300 val movies (u3d: 48):

| Metric | pyramid small | a_small | large_convs | u3d |
|---|---|---|---|---|
| AP50 | 0.728 | 0.679 | 0.701 | 0.707 |
| PQ | 0.696 | 0.661 | 0.680 | 0.692 |
| bF1@0.5px | 0.771 | 0.741 | 0.760 | 0.759 |
| bF1@1px | 0.927 | 0.905 | 0.913 | 0.916 |
| ARI | 0.608 | 0.579 | 0.594 | 0.595 |
| iou_fluct | 0.936 | 0.915 | 0.918 | 0.936 |
| fp_area | 0.022 | 0.042 | 0.044 | 0.048 |

Per scenario, 0.5·(PQ + bF1@0.5px) at best validation; Δ = pyramid minus each reference:

| Scenario | pyramid | a_small | large_convs | u3d | Δ small | Δ large_convs | Δ u3d |
|---|---|---|---|---|---|---|---|
| film_baseline | 0.781 | 0.732 | 0.760 | 0.757 | +0.048 | +0.021 | +0.023 |
| film_uniform | 0.788 | 0.769 | 0.797 | 0.850 | +0.019 | −0.009 | −0.062 |
| film_sparse | 0.760 | 0.730 | 0.743 | 0.644 | +0.030 | +0.017 | +0.116 |
| film_irregular | 0.711 | 0.667 | 0.694 | 0.631 | +0.045 | +0.017 | +0.080 |
| single_crystal | 0.614 | 0.559 | 0.609 | 0.633 | +0.055 | +0.006 | −0.019 |
| shaped_emitters | 0.654 | 0.594 | 0.587 | 0.661 | +0.059 | +0.067 | −0.007 |
| single_molecule | 0.355 | 0.373 | 0.366 | 0.448 | −0.017 | −0.010 | −0.093 |
| high_snr | 0.773 | 0.736 | 0.757 | 0.786 | +0.037 | +0.017 | −0.013 |
| low_snr | 0.728 | 0.689 | 0.723 | 0.621 | +0.040 | +0.006 | +0.107 |

(silent and noise_only are 1.000 for every run. The u3d per-scenario values come from 48 movies, 3–10 per
scenario, so they are noisy.)

Training behaviour:
- **Speed:** 2190 it/h, against 2340 for a_small at the same budget.
- **Peak memory:** 35.2 GB, against 19 GB for a_small. That is close to the 40 GB of an A100, so check the
  large preset with the bench section before training it.
- **Still learning at the end:** the score rose at every validation (0.6987 → 0.7016 over the last 1160 iters),
  and the learning rate had reached zero. A longer run would probably gain a little more.

What this does and does not show:
- **Best model so far.** At the same 6 h budget it is +0.036 over the small ConvLSTM. It also beats large_convs
  and the 3D U-Net at their 10 h finals.
- **Focus scenarios:** single_crystal +0.055, low_snr +0.040, film_sparse +0.030 against a_small.
- **Not yet the planned test.** The difference from a_small mixes three changes: the pyramid, movie-only input,
  and the 2-class head. The success criterion (more than ~0.03 over control A, or clear focus-scenario gains
  over control A) needs control A (`ctrlA_small_movie_v1`), which has not been run.
- **fp_area may be partly the 2-class head.** Static grains count as background in the 2-class model, so part of
  the fp_area drop may come from that, not from the pyramid. Control A (also 2-class) tells.
- **single_molecule got slightly worse** (−0.017). The 3D U-Net stays clearly best there.
- **One run per model:** the run-to-run spread is not known yet.

Next on Colab: control A, then control B, then the large pyramid (bench first, for memory).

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
