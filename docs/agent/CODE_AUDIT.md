# CODE_AUDIT.md — state of `BorisLouis/CLIM-DL@main` (audited 2026-11-09, commit 0b39bb1)

Read this before modifying existing code. Each item is **[BUG]** (wrong/crashes), **[GAP]**
(missing physics/feature), or **[PERF]** (slow). Items marked *(verify)* were found by reading the
code and should be confirmed with a quick test before you rely on them. Fixing these is part of
Steps 1–3; record each fix in `PROGRESS.md`.

## A. Simulation (`simulation/`)

| # | Type | Where | Issue | What to do |
|---|---|---|---|---|
| A1 | BUG | `generate_training_data` | Returns only a **boundary** map. Instance labels exist only through a **monkey-patch defined in `clim_dl_embedding_training.ipynb`** (`generate_training_data_with_labels`), which records every `_get_grain_mask` call. | Make the simulator return a proper `Sample` object (video, instance map, boundary map, hi-res maps, per-domain metadata). Remove the need for monkey-patching. |
| A2 | BUG | monkey-patch (notebook) | It records masks of **static (non-blinking) grains too**, so they get instance IDs even though they carry no correlation signal. In the "silent" scenario every grain is static, so the "expected empty segmentation" actually has full labels. The boundary map, in contrast, only draws non-static grains. Labels are inconsistent between the two target types. | Label only fluctuating domains (default: static → background, 0). Confirm with the human (open question Q4 in MISSION). |
| A3 | BUG | `simulate_data.ipynb` dataset export | Grain scenarios save the **boundary** map as `label.tiff`, while single-molecule saves an **instance** map → mixed label semantics in one dataset. | One schema for all scenarios (see MISSION Step 1 storage format). |
| A4 | BUG | `generate_single_molecule.py` | Not importable (it's a snippet meant to be pasted). It sets `sim_params.base_prob` but not `p_on_to_off`/`p_off_to_on`, which keep their class default `...` (Ellipsis) → `simulate_intensity` raises `TypeError` *(verify)*. Also uses `generate_noise_data` without importing it. `simulate_data.ipynb` fails on this import (saved error output). | Fold into the new simulator as a scenario. |
| A5 | BUG | `generate_training_data` | `random_nums[4]` is used for **both** `hole_chance` and `boundary_dimish` → the two are perfectly correlated. | Use independent draws (a single `np.random.Generator` passed everywhere). |
| A6 | BUG | `generate_training_data` | `blinker_transition` is drawn and never used; `p_on_to_off` and `p_off_to_on` are drawn independently from the same range. | Parametrise explicitly: switching rate k and duty cycle (fraction active), see PHYSICS. |
| A7 | BUG | `TrainingDataSimulationOptions.__repr__`, `generate_training_data_to_file` | Reference non-existent attributes (`seconds`, `output_dir`, `n_data`, `overwrite`) → crash. | Delete or rewrite. |
| A8 | GAP | `generate_simulated_grains` | **No photon shot noise on the signal.** Noise is `Poisson(k·mean) + Gaussian` added independently of the local signal, with `k = noise_level` relative to the movie mean. Real EMCCD/sCMOS data has Poisson(signal+background)·gain + read noise (+ EM excess noise), plus a camera offset. | New camera model (PHYSICS §3). |
| A9 | GAP | `sim_intensity.py` | No **sub-frame integration**. The paper's MATLAB simulation runs at 10× time resolution and bins (exposure averaging). The Python version samples one state per frame, so switching looks harsher than in real data. | Oversample ×5–10 and bin. Vectorise. |
| A10 | GAP | PSF | Fixed Gaussian σ = 2.5 px everywhere. With 200 nm pixels and ~600 nm FWHM (paper), σ ≈ 1.3 px. Domain sizes are given in pixels, not in PSF units, so the model can learn one magnification only. | Sample σ_PSF in px and domain size in **PSF units** independently (MISSION Step 1). Confirm pixel size/NA with the human (Q1). |
| A11 | GAP | Voronoi | Infinite/edge Voronoi regions are skipped, so grains touching the FOV border are probably missing → dark unlabelled band at the edges *(verify visually)*. | Tessellate a padded domain and crop. |
| A12 | GAP | — | No neighbour "communication" (partially correlated grains; the paper reports silhouette 0–0.3 for some grains), no slow global intensity drift / laser fluctuation (CLIM removes it with `deconvolveFromMean`), no lateral sample drift, no out-of-focus background. | Add as optional effects with explicit labelling rules (PHYSICS §4). |
| A13 | PERF | `generate_simulated_grains` | Lloyd relaxation computed twice (first result unused); per-frame `scipy.signal.convolve` in a Python loop; per-frame loop in single-molecule; `_get_line_mask` loops. | GPU renderer: `video = traces(T×K) @ footprints(K×HW)` (MISSION Step 1). |
| A14 | BUG | quench range | `blinker_strength` 0.005–0.08, while the paper's fit uses ε ≈ 0.2 with 30–50 traps and switching p ≈ 0.05/frame. That's fine as part of the range, but the range should include the paper's values. | See PHYSICS §2 for ranges. |

## B. Training / models

| # | Type | Where | Issue |
|---|---|---|---|
| B1 | BUG | `train_model.train_scaling_segmentation_model` | Calls `get_training_data(args.batches, label_scaling=2)`, but the function expects `args`, so it crashes. `label_scaling` is also never forwarded to the options. |
| B2 | BUG | `ModelTrainer.train` | `OneCycleLR` is configured per-batch but stepped **once per epoch** with a loss argument → LR schedule is wrong (stays near the start LR). SGD with `max_lr=0.01`. |
| B3 | BUG | `ModelTrainer` | `batch_size=1`, `shuffle=False`, train and test dataset are **the same object**, no validation loop, no checkpoint-on-best, no seeding. |
| B4 | PERF | `get_loss_function` | Generates `len(dataset)//2` full simulations just to estimate `pos_weight`, which is slow and random every time. |
| B5 | PERF | datasets | Simulation runs inside `__getitem__` with `num_workers=0`, so the GPU is starved. |
| B6 | BUG | `segmentation_upscaling.py` | `assert(cond, "msg")` asserts a tuple, so it always passes. |
| B7 | BUG | normalisation mismatch | Training uses per-pixel temporal z-score (`NormalizeIntensityTrace`); `on_the_fly_testing.ipynb` uses global `ZScoreNorm` → train/inference mismatch. Per-pixel z-score also blows up background pixels to unit variance noise. |
| B8 | GAP | `SkipFrames(3)` | Throws away 2/3 of the photons. Prefer temporal **binning** (sum) or let the model take all frames. |
| B9 | GAP | ConvLSTM models | Use only the **last** hidden state; with BPTT over T frames memory is O(T·H·W·hidden). There's no frame-count-agnostic pooling. |
| B10 | BUG | embedding notebook, `DiscriminativeLoss` | Samples with < 2 instances are skipped, and background (label 0) is **never** in the loss. So silent / single-emitter / pure-noise samples give **zero gradient**, and the model has no way to say "nothing here". Needs a foreground head (BCE/Dice) or a background class. Python double loop over instance pairs (O(C²)) → slow for 100–200 grains. |
| B11 | PERF | inference | sklearn `MeanShift` on all H·W pixels: fine for 128², too slow for on-the-fly 512²+. |
| B12 | GAP | repo hygiene | Colab Drive paths hard-coded; `scikit-image` missing from requirements; no tests; no configs; README describes `train_script.py` (file is `train_model.py`); the student's working checkpoints (`saved_models/default_model_v18.model`, etc.) are gitignored and not in the repo. **Ask the human for them** if you want a pretrained ConvLSTM baseline. |

## C. Things that are fine and worth keeping

- `ConvLSTM`/`ConvLSTMCell` implementation is standard and correct.
- Stern–Volmer blinking model with equilibrium initial state (`sim_intensity.py`) matches the paper's
  Note S9; the bleaching/enhancement envelope is a good idea.
- Shaped emitters (`_make_shape_mask`: point/square/rectangle/hexagon/triangle/arbitrary convex)
  and the 7-scenario design in `simulate_data.ipynb` are good foundations.
- `SaveableModel` (config + state_dict) save/load pattern: keep it, and add a version field.
- `data_utils/silhouette.py` (windowed silhouette with correlation metric) is useful for evaluation
  on experimental data where no GT exists.

## D. Classical CLIM reference (MATLAB, `BorisLouis/CLIM`)

Pipeline in `mainCorrMovie.m`: drift correction → background mask (Otsu-like at 0.1 of max on
mean image) → `deconvolveFromMean` (removes global intensity trend per pixel) →
`getCorrRelation` (Pearson with 8 neighbours, r = 1; pixels whose correlations are all < 0.2 are
dropped) → threshold scan 0.4–0.7 on a central 128×128 ROI (`findOptimalThreshold`) →
`corrClustering` (seeded region growing with a cluster-consistency check) → `cleanCorrMask` +
silhouette map. Outputs: `corrMap` (mean neighbour correlation, continuous) and `corrMask`
(integer cluster map). A **vectorised Python port** of `corrMap` + a simple region-growing/
watershed clustering is your baseline in Steps 3–4 and a sanity tool in Step 1.
