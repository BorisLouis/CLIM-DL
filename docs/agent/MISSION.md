# MISSION.md — CLIM-DL agent mission (5 gated steps)

Owner / scientist: Boris Louis (author of CLIM). A master student wrote the current CLIM-DL code.
You take over on branch `Clim_Agent`. **Every step ends with a gate report and a hard stop.**

## Step 0 — Orientation (≤ 1 short session, no gate report needed)

1. Read `AGENTS.md`, this file, `CODE_AUDIT.md`, `PHYSICS.md`. Skim the paper's Notes SII–SV if
   PDFs are provided in `docs/papers/` (optional).
2. Create `PROGRESS.md`. Check that the branch exists and `CLIM_DATA_DIR` is set and writable.
3. Ask the human the **open questions** below that block Step 1 (Q1–Q3 at minimum), in one message,
   with your proposed defaults. Continue with non-blocked work while waiting.
4. Set up the package skeleton (`pyproject.toml`, `clim_dl/`, `tests/`, `configs/`), with
   `pytest` running and passing on an empty test. Don't delete the student's code yet; move it to
   `legacy/` only once the replacement exists and is tested.

### Open questions for the human (keep the list in PROGRESS.md, mark answers)
- Q1 Experimental setup(s) of the validation data: pixel size at sample, NA/λ (→ PSF FWHM in px),
  camera type (EMCCD/sCMOS), typical frame rate, exposure, number of frames.
- Q2 GPU model/VRAM and disk quota of `CLIM_DATA_DIR`. Training time budget per run.
- Q3 Where the experimental validation data is, and its format: raw `.tif` movies + classical-CLIM
  outputs (`corrMask`, `corrMap`; `.mat` or `.tif`)? Which subset is "dev" (allowed for qualitative
  sanity checks) vs. "test" (final only)?
- Q4 Should non-fluctuating (static) grains be background (default) or a separate class?
- Q5 Partially correlated neighbours ("communicating grains"): at what mixing level are they one
  domain? Default: separate if w < 0.5.
- Q6 Target super-resolution factor for the hi-res outputs: ×2, ×4 (default) or ×8?
- Q7 Can the student's best ConvLSTM checkpoint(s) (`saved_models/default_model_v*.model`) be
  provided as a baseline?

---

## Step 1 — Training dataset  → GATE 1

### 1.1 Rebuild the simulator (`clim_dl/sim/`)
Fix the bugs in CODE_AUDIT §A and implement the model in PHYSICS.md. Requirements:
- Single entry point `simulate(config, rng) -> Sample` with every GT product from PHYSICS §5 plus a
  metadata dict. One `np.random.Generator`/`torch.Generator` passed explicitly (no global RNG).
- **Split "scene" from "rendering"**. A *scene* = hi-res label map + per-domain traces at
  ×oversampled time + per-domain metadata (small: a few MB). *Rendering* = PSF, sub-frame binning,
  background, camera noise, cropping, frame-count selection, done on GPU at load time. This gives
  effectively unlimited, cheap variety: the same scene can be re-rendered with a different PSF width,
  magnification, noise, T, drift.
- Vectorised, GPU-capable rendering: `video = traces(T×K) @ footprints(K×HW)` (+ sparse boxes).
  Target: ≥ 20 rendered 128²×500 samples/s on one GPU; report the number you get.
- Scenario registry in YAML. Start from the student's 7 scenarios (`simulate_data.ipynb`) and the
  types in PHYSICS §1. Proposed mix (show it, let the human edit):

  | Scenario | % | Notes |
  |---|---|---|
  | film_baseline (heterogeneous) | 20 | full ranges |
  | film_uniform (same material) | 15 | narrow per-domain spread |
  | film_sparse (most grains static) | 10 | static_prob 0.5–0.9 |
  | film_irregular / log-normal sizes | 10 | curved boundaries |
  | single_crystal (+ sub-domains) | 7 | large domains |
  | shaped_emitters / nanocrystals | 10 | 0.3–4 FWHM |
  | single_molecule (binary blinking) | 8 | points |
  | high_snr / low_snr extremes | 10 | fSNR tails |
  | silent + noise_only (negatives) | 10 | empty GT |

  Nuisance effects (PHYSICS §4) are applied across all scenarios with their own probabilities.

### 1.2 Dataset bank + loader (`clim_dl/data/`)
- **Storage**: `CLIM_DATA_DIR/scenes/{split}/{scenario}/scene_XXXXX.npz` (or one zarr store per
  split) with labels (hi-res, uint16), traces (float16, K × T_os), metadata JSON; a `manifest.parquet`
  with one row per scene (scenario, seed, n_domains, size stats, fSNR stats, …).
- Sizes (proposal): train 5 000 scenes, val 300, test 300 (fixed seeds, val/test also stored
  **pre-rendered** as uint16 movies so metrics are comparable across runs). Estimate disk usage
  from the smoke test and report it before generating.
- On-the-fly augmentation at render time: PSF σ, pixel-scale (zoom of the hi-res scene before
  rendering), noise model/params, T (crop/stride/bin), flips/rot90 (labels transformed identically),
  intensity scaling, background, drift. Spatial crops 64–192 px.
- **Frame-count agnosticism**: the loader must produce variable T per batch (bucketed) or random
  T per batch, with T ~ log-U[50, 2000] and optional temporal binning ×1–4.

### 1.3 Validation of realism (critical — this is what the human will judge)
- Reimplement the classical **CLIM correlation map** (8-neighbour Pearson, vectorised in torch) as
  `clim_dl/baselines/corrmap.py`. Run it on simulated samples. Domains should be visible where
  fSNR is high and fade where it is low. This shows the signal is there.
- If the human provides experimental movies (dev subset), compute the same summary statistics on
  sim vs. experiment and overlay them: per-pixel mean/std histograms, temporal std/mean ratio,
  trace power spectral density (paper: β ≈ 2) and autocorrelation time, neighbour-correlation
  histogram, boundary profile width in the corrMap. Flag mismatches.
- Unit tests: label/video spatial alignment (centroid of fluctuation energy vs. label centroid),
  PSF normalisation, silent → empty GT, augmentation transforms labels identically, determinism with
  fixed seed, variable-T output.

### GATE 1 report must contain
- Scenario table with realised counts; parameter histograms (domain size in FWHM, σ_PSF, fSNR,
  n_traps, ε, τ_c, T).
- For **each scenario, 2 examples**: GIF of the first ~60 frames (≤ 256 px, ≤ 2 MB), and a panel
  with mean image | temporal std | classical corrMap | GT instances (+ boundaries overlaid) | GT
  hi-res corr target | example traces of 3 domains.
- Sim-vs-experiment statistics plots (if dev data provided).
- Rendering throughput, disk usage, generation time.
- Open questions and the defaults you used. **Stop.**

---

## Step 2 — Output definitions and targets  → GATE 2

Decide and implement the GT + loss + metric for each output head. Recommended set (all heads share a
backbone; each can be switched on/off in config):

| Head | Resolution | Target | Loss | Metric |
|---|---|---|---|---|
| `fg` fluctuating-domain mask | native (+hi-res) | `fg` | BCE + Dice, ignore −1 | IoU, false-positive area on silent samples |
| `boundary` | hi-res ×s | `boundary_hr` (optionally Gaussian-softened by 1 hi-res px) | weighted BCE / focal + Dice | boundary F1 at tolerance 1 and 2 native px |
| `instances` | native + hi-res | `instance(_hr)` | via boundary (watershed on distance) **or** via embedding (Step 3B) | AP@0.5, AP@0.75, PQ, ARI/VI, over/under-segmentation counts |
| `corr_sr` super-resolved correlation map | hi-res ×s | `corr_hr` (PHYSICS §5) | L1 + SSIM / gradient loss | PSNR/SSIM vs target; boundary FWHM (to compare with paper's 500–600 nm) |
| `ntraps` | native | log(1+n_traps) per domain, NaN elsewhere | Gaussian NLL (predict mean + log-variance), masked | Spearman ρ and calibration per fSNR bin |
| (optional) `kinetics` | native | log τ_c, d, ε | NLL | idem |

Notes for Step 2:
- The student's approach predicts boundaries; the inverse (instance masks) follows from it. Keep
  both, since boundaries are what super-resolution sharpens and instances are what CLIM users consume.
- **Trap-count identifiability**: n and ε are partially degenerate (relative amplitude ≈
  ε·√(n·d(1−d)) for small εn). Before training, run a quick identifiability study on simulated
  traces: fit/learn n from an *isolated noise-free* domain trace with a small 1D CNN, and plot
  predicted vs. true as a function of n, ε, fSNR, T. Report where it's learnable. The head
  should output uncertainty so unidentifiable cases show up as wide.
- Hi-res target generation must stay cheap. Precompute in the scene bank where possible.

### GATE 2 report
For 6 samples (mixed scenarios): input mean image, every GT target, overlays; loss definitions;
metric definitions with a worked example; identifiability plot for trap counts; decision table
(what you'll train, what you dropped and why). **Stop.**

---

## Step 3 — Models  → GATE 3

Implement and unit-test (shapes, variable T, variable H/W, overfit-one-batch test) two families,
plus baselines. All models: fully convolutional in space, **frame-count agnostic** in time.

### 3.0 Shared building blocks
- **Input normalisation** (identical in training and inference): subtract per-pixel temporal mean,
  divide by a *global* robust noise scale (MAD of temporal differences), and remove the global
  common-mode trend (equivalent of CLIM's `deconvolveFromMean`). Feed mean image (log-scaled) and
  temporal std as extra static channels. No per-pixel z-score of background pixels (CODE_AUDIT B7).
- **Correlation front-end (recommended, cheap, T-agnostic)**: per pixel, Pearson correlations with all
  neighbours in a (2r+1)² window (r = 2–4 → 24–80 channels) at lags 0 (and optionally ±1), plus
  multi-scale temporal binning (×1, ×2, ×4). Cost O(T·H·W·window), independent of model size, and
  it contains exactly the CLIM signal. Implement with unfold/shifted products on GPU.
- Temporal encoders that consume raw frames: (i) per-pixel 1D temporal CNN + attention/statistics
  pooling over T; (ii) ConvLSTM (below).
- Decoder: UNet (2–4 levels) with a hi-res head (PixelShuffle ×s) for `boundary`/`corr_sr`.

### 3A. ConvLSTM segmentation (improve the student's model)
Keep the student's idea and fix it: 2 ConvLSTM layers (hidden 32–64), temporal binning instead of
skipping, **pooling over all hidden states** (mean + max, or attention) instead of only the last
state, run bidirectionally or on chunks with truncated BPTT + gradient checkpointing for long T,
UNet decoder + multi-head outputs from Step 2. Add the correlation front-end as extra input
channels (ablate with/without). Compare against the student's checkpoint if provided (Q7).

### 3B. Deep pixel embedding + non-DL clustering
- Network outputs an embedding e(x) ∈ R^D (D = 8–32) + `fg` head (+ optional per-pixel seediness/
  bandwidth, as in Neven et al. 2019 "spatial embeddings").
- Loss: discriminative loss (De Brabandere 2017) **fixed**: vectorised with `scatter_mean`;
  push term only between *adjacent or nearby* instances (adjacency from the label map, which also
  fixes O(C²)); background handled by the `fg` head (CODE_AUDIT B10). Optionally a contrastive
  (InfoNCE) variant on sampled pixel pairs.
- Clustering at inference (non-DL): restrict to `fg` pixels; GPU mean-shift **or** HDBSCAN on
  [embedding, λ·xy]; then split spatially disconnected clusters and drop tiny ones. Or seed-based
  clustering (Neven), which is fast enough for on-the-fly use. Report time per 128² and per 512².
- **Required baseline B0**: the z-scored trace *itself* is an embedding whose cosine similarity
  equals Pearson correlation. Use a random projection of it to D dims plus the same clustering. The
  deep model must beat this. It's also a strong, training-free sanity check.

### 3C. Baselines (for all comparisons in Step 4)
- Python port of classical CLIM: corrMap + seeded region growing with threshold (vectorised), or
  corrMap + watershed. If the human can run MATLAB CLIM on the sim test set, use that too.
- Optional extra (only if A and B both struggle): StarDist/Cellpose-style heads on top of the
  correlation front-end. Voronoi grains are star-convex.

### GATE 3 report
Architecture diagrams/tables, parameter counts, memory and speed for T ∈ {100, 500, 2000} at 128²
and 512², unit-test summary, overfit-one-batch curves for each model, and a short plan for Step 4
(compute budget per run). **Stop.**

---

## Step 4 — Training  → GATE 4 (the human must see videos + outputs)

- Optimiser AdamW, cosine/OneCycle stepped **per iteration**, warm-up, AMP, grad clipping, EMA of
  weights. Checkpoint best-on-val (val metric = mean of PQ and boundary-F1, configurable).
- **Curriculum**: start with high fSNR and large domains, then widen to the full mixture.
  Log per-scenario metrics, because averages hide failures on silent/low-SNR/shaped cases.
- Do runs in this order and stop early if something is broken: B0 + classical baseline (no
  training) → 3A small → 3B small → scale up the better one(s). Ablations, only if budget allows:
  correlation front-end on/off; T range; σ_PSF range.
- Evaluate on the fixed sim test set: metric table per scenario × fSNR bin × domain-size bin; speed.
- Experimental check (dev subset only, qualitative unless the human allows quantitative): run
  models + classical-CLIM port, show side by side with the human's CLIM result. Report ARI/IoU vs.
  the human's CLIM masks and the silhouette map of the predicted clusters (`data_utils/silhouette.py`).
  The ntraps head on experimental data: report the distribution and compare with the paper's 30–50
  traps estimate. Don't over-claim.

### GATE 4 report
- Training curves; test metric tables vs. baselines; failure-case gallery.
- **At least 8 simulated examples** (different scenarios) as GIF + panel: input mean | corrMap
  (classical) | model A instances | model B instances | GT | hi-res boundary/corr_sr prediction vs
  target | trap map pred vs GT.
- Experimental dev examples (if allowed) with the same panels minus GT, plus the human's CLIM mask.
- Recommendation: which model(s) to keep and why. **Stop.**

---

## Step 5 — Minimal inference example  → GATE 5

`scripts/run_on_tif.py`:
```
python scripts/run_on_tif.py movie.tif --model ckpt.pt [--model2 ckpt_b.pt] \
    --pixel-size-nm 200 --psf-fwhm-nm 600 [--frames 0:1000] [--clim-mask corrMask.tif|.mat] \
    --out results/
```
- Loads `.tif`/`.ome.tif` (tifffile, memory-mapped), optional drift correction (phase correlation),
  **rescales spatially so σ_PSF in px falls inside the training range** (use pixel size + PSF
  FWHM; warn if outside), normalises exactly as in training, tiles large FOVs with overlap and
  stitches instance IDs consistently.
- Writes: `instances.tif` (uint16), `boundary_hr.tif`, `corr_sr.tif`, `ntraps.tif`, `overlay.png`,
  `per_domain.csv` (area, mean intensity, trace, predicted n_traps ± σ), `timing.json`. If
  `--clim-mask` is given: ARI, mean matched IoU, over/under-segmentation counts, side-by-side PNG.
- Also a tiny notebook `examples/compare_models.ipynb` that calls the script functions. It's for
  the human; you don't execute it.
- README section: install, download checkpoint, one-line run, expected runtime.
- Test: runs end-to-end on a 64×64×100 synthetic tif in CI time.

### GATE 5 report
Command lines used, outputs on 1 simulated tif + (if allowed) 1 experimental dev tif, timings, known
limitations, suggested next steps (e.g. fine-tuning the noise model on experimental noise-only movies,
on-the-fly integration with pycromanager as in `on_the_fly_testing.ipynb`). **Stop.**
