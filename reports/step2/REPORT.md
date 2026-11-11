# Gate 2 — Output definitions and targets   (2026-11-11, base commit 38a3090 + uncommitted work, branch `DL_agent`)

## Verdict
**Met**, with one caveat (updated 2026-11-12 with your answers, see the end). Targets, losses and metrics exist for every head you selected, are tested,
and are shown below on six fixed val samples. Trap counts are learnable from a single domain trace
in simulation. The caveat: the training-free baseline used for the worked example is a crude
stand-in for CLIM and scores poorly, so its numbers are a floor, not a fair picture of classical CLIM.

## What was done
- Renderer: single molecules are now labelled as a disc of 0.5 FWHM (your answer); val/test re-rendered.
- `clim_dl/targets.py`: batch ground truth → training targets. `configs/heads.yaml`: weights and switches.
- `clim_dl/losses/`: one loss per head and `MultiTaskLoss`, all ignore-aware.
- `clim_dl/metrics/`: semantic, boundary, instance, correlation-map and trap-count metrics.
- `clim_dl/inference/watershed.py`: boundaries → instances, and corrMap → instances (baseline).
- `scripts/ntraps_identifiability.py`: trap-count study (68 000 simulated traces, 4 min training).
- 21 tests pass (7 s on CPU). No model was trained on movies in this step.

## Heads: target, loss, metric

| Head | Resolution | Target | Loss | Metrics |
|---|---|---|---|---|
| `semantic` | native | 0 background, 1 fluctuating, 2 static emitter, 255 ignore | cross-entropy + Dice on the fluctuating class | IoU per class; false-positive area on silent / noise-only samples |
| `boundary` | hi-res ×4 | 1-px instance boundary, softened by a Gaussian of 1 hi-res px (peak 1); no supervision within 2 hi-res px of ignored domains | class-balanced BCE (focal option) + Dice | F1 at tolerance 0.5 and 1 native px |
| `instances` | native + ×4 | integer ids, 0 background, −1 ignore; merged pairs (Q5) share an id | none of its own: from `boundary` by watershed (model A) or from embeddings (model B, Step 3) | AP@0.5, AP@0.75, PQ, ARI, VI, over-/under-segmentation counts |
| `corr_sr` | hi-res ×4 | noise-free, blinking-only 8-neighbour correlation seen through a PSF of 0.5 hi-res px | L1 + L1 on spatial gradients | PSNR, SSIM, boundary width |
| `ntraps` | native | log(1 + n_traps) on valid fluctuating domains, NaN elsewhere | Gaussian negative log-likelihood (mean + log-variance) | Spearman ρ, RMSE, calibration |

Every target on six fixed val samples (grey = ignore / no supervision; blue = static emitter):

![targets](targets.png)

## Metric definitions
- **AP@t** = TP / (TP + FP + FN), where a prediction matches a GT domain if IoU > t.
  **PQ** = Σ IoU of matches / (TP + ½FP + ½FN). Predictions lying mostly on ignored domains are dropped.
- **Over-segmented**: GT domains split into ≥ 2 predictions each holding ≥ 25 % of the domain.
  **Under-segmented**: predictions covering ≥ 25 % of two or more GT domains.
- **ARI / VI**: computed on pixels that are foreground in either map.
- **Boundary F1@k**: a boundary pixel counts as correct if the other map has a boundary within k native px.
  It is a score only and is not used in training. Reported at 0.5 and 1 native px (2 and 4 hi-res px).
- **Boundary width**: area where the correlation dip exceeds half its median depth, divided by the
  boundary length (native px).
- **Checkpoint score** for training: mean of PQ and boundary F1@0.5 px.

Hand-checked cases (in the tests): two GT domains merged into one prediction → AP@0.5 = 0, 1 under-segmented.
One GT domain cut in half → TP 1, FP 2, FN 1 → AP@0.5 = 0.25, 1 over-segmented.

## Worked example on the fixed val set
Two references, so every metric has a number next to it before any model exists.

![worked example](worked_example.png)

### Baseline: classical corrMap + watershed on the 300 fixed val samples (mean per scenario)

| scenario           |   AP@0.5 |   AP@0.75 |   PQ |   ARI |   VI |   bF1@0.5px |   bF1@1px |   IoU fluct. |   corr PSNR dB |   corr SSIM |   bnd width px |
|:-------------------|---------:|----------:|-----:|------:|-----:|------------:|----------:|-------------:|---------------:|------------:|---------------:|
| film_baseline      |     0.18 |      0.04 | 0.19 |  0.27 | 2.15 |        0.22 |      0.36 |         0.83 |           9.57 |        0.52 |           3.39 |
| film_uniform       |     0.22 |      0.1  | 0.23 |  0.3  | 2.04 |        0.31 |      0.46 |         0.75 |          10.87 |        0.59 |           3.76 |
| film_sparse        |     0.16 |      0.07 | 0.17 |  0.16 | 2.37 |        0.18 |      0.3  |         0.49 |           9.81 |        0.24 |           4    |
| film_irregular     |     0.1  |      0.02 | 0.12 |  0.24 | 2.24 |        0.17 |      0.28 |         0.81 |           9.74 |        0.58 |           3.4  |
| single_crystal     |     0    |      0    | 0.01 |  0.16 | 3.12 |        0.1  |      0.16 |         0.47 |           7.66 |        0.31 |           4.63 |
| shaped_emitters    |     0.1  |      0.03 | 0.11 |  0.12 | 3.03 |        0.11 |      0.2  |         0.35 |          10.75 |        0.15 |           4.67 |
| single_molecule    |     0.02 |      0    | 0.03 |  0.07 | 2.48 |        0.05 |      0.11 |         0.09 |          16.04 |        0.26 |           6.73 |
| high_snr           |     0.2  |      0.03 | 0.2  |  0.28 | 2.15 |        0.27 |      0.44 |         0.9  |          14.11 |        0.58 |           2.77 |
| low_snr            |     0.1  |      0.04 | 0.12 |  0.09 | 2.07 |        0.09 |      0.17 |         0.27 |           4.47 |        0.71 |           4.08 |
| ALL (with domains) |     0.14 |      0.04 | 0.14 |  0.21 | 2.36 |        0.18 |      0.3  |         0.6  |          10.36 |        0.44 |           3.97 |

### Same baseline by median fluctuation SNR of the sample

| fsnr         |   samples |   AP@0.5 |   PQ |   ARI |   bF1@0.5px |
|:-------------|----------:|---------:|-----:|------:|------------:|
| (0.0, 0.5]   |        28 |     0.07 | 0.09 |  0.07 |        0.09 |
| (0.5, 1.0]   |        35 |     0.13 | 0.15 |  0.18 |        0.18 |
| (1.0, 2.0]   |        48 |     0.2  | 0.2  |  0.28 |        0.23 |
| (2.0, 5.0]   |        82 |     0.12 | 0.13 |  0.22 |        0.18 |
| (5.0, 100.0] |        75 |     0.15 | 0.15 |  0.21 |        0.2  |

### Upper bound of the boundary route: GT boundaries -> watershed (hi-res), samples with domains

AP@0.5 0.990 | AP@0.75 0.973 | PQ 0.966 | ARI 0.977 | bF1@0.5px 1.000

### Negatives (silent + noise-only, 30 samples)

Baseline false-positive area: mean 1.3 % of the image; samples with at least one false instance: 7 %

Boundary width in the `corr_sr` target: median 0.70 native px; in the classical corrMap: median 3.81 native px

## Trap-count identifiability
One small 1D CNN, trained on isolated traces drawn from the full prior (n 1–200, ε 0.01–0.5,
τ_c 2–200 frames, duty 0.1–0.9). It sees the trace divided by its mean, so absolute brightness is
not used. "Prior only" is the error of always predicting the average.

![identifiability](ntraps_identifiability.png)

| Frames T | fSNR ∞ | fSNR 10 | fSNR 3 | fSNR 1 |
|---|---|---|---|---|
| 100 | ρ 0.83, RMSE 0.76 | 0.83, 0.77 | 0.75, 0.91 | 0.48, 1.20 |
| 500 | ρ 0.92, RMSE 0.53 | 0.92, 0.55 | 0.86, 0.70 | 0.64, 1.05 |
| 2000 | ρ 0.95, RMSE 0.43 | 0.95, 0.44 | 0.91, 0.57 | 0.76, 0.89 |

RMSE is on log(1 + n); prior-only RMSE is 1.39. An RMSE of 0.43 is a factor of about 1.5 on n.

- **Learnable** when the trace is long and clean: n = 1–5 is recovered almost exactly, n > 50 within
  a factor of about 2.
- **Degrades** with few frames and noise: at 100 frames and fSNR 1 it is only slightly better than the prior.
- **Uncertainty is usable**: 63–71 % of true values fall within the predicted ±1σ (ideal 68 %).
- The error depends on n far more than on ε (bottom-middle panel).

## Problems / failure cases
1. **The corrMap + watershed baseline is weak** (AP@0.5 0.14 overall) and does not improve with fSNR.
   It mostly merges neighbours: at high SNR the classical corrMap is high everywhere and the dips
   at boundaries are shallow. It is a stand-in, not CLIM's region growing with threshold scan; the
   faithful port is planned for Step 3C.
2. **Identifiability is an upper bound.** The study uses an isolated trace. In a movie, PSF overlap
   mixes neighbouring domains, which will hurt small domains. It is also valid only under the
   simulator's model (identical two-state traps, Stern–Volmer); on experimental data the output is
   a model-dependent estimate.
3. **Boundary route upper bound is 0.97–0.99, not 1.0.** Tiny instances disappear when the
   1-px boundary consumes them (PQ 0.966 from GT boundaries).
4. **`low_snr` baseline SSIM (0.71) is misleading**: most of the target there is ignore/flat.
5. The stored val/test movies changed again in this step (disc labels for single molecules).

## Decisions taken with defaults
| Item | Decision | Why |
|---|---|---|
| Semantic head | 3 classes (background / fluctuating / static) | Q4: static grains as a separate class |
| Boundary target | soft, 1 hi-res px Gaussian | a hard 1-px line is too unforgiving at ×4 |
| Instances | no dedicated loss; via boundary (A) or embedding (B) | as in MISSION; both routes are compared in Step 4 |
| Correlation head | L1 + gradient loss; SSIM as metric only | simpler and stable; SSIM loss can be added if maps come out blurry |
| Trap head | **switched off for now** (weight 0); target and loss stay in the code | your decision; can be switched on later in `configs/heads.yaml` |
| Kinetics head (τ_c, duty, ε) | dropped | your choice |
| Hi-res semantic head | not trained | hi-res foreground follows from boundary + native semantic |
| Checkpoint score | mean of PQ and boundary F1@0.5 px | 2 px was too loose (your comment) |
| Boundary loss weight | 2.0 (other heads 1.0), class-balanced BCE + Dice | missed boundaries merge grains; under-segmentation count is tracked per scenario |
| Integer cluster map | produced after the network: threshold the boundary, invert, label connected pieces (`bwlabel` equivalent) for model A; embedding → clustering for model B | same output format as CLIM's `corrMask`; watershed fill of the boundary pixels is optional |
| Classical CLIM | comparison only, never a training target | training labels come from the simulation masks |

## Answers received (2026-11-12)
1. Model A keeps predicting boundaries; boundaries must be penalised enough that grains do not merge.
   Model B uses an embedding plus classical clustering. The 3-class semantic head stays (static
   emitters separate, as in Q4).
2. Classical CLIM is not used for training and no MATLAB runs are needed; ground truth comes from
   the simulation masks.
3. Trap-count head: skipped for now, may be added later.
4. Boundary tolerance of 2 native px is too loose: now 0.5 and 1 native px.

5. (2026-11-12) Numbered clusters for model A come from threshold + invert + connected-component
   labelling, not watershed. From ground-truth boundaries this route scores AP@0.5 0.989,
   AP@0.75 0.921, PQ 0.922 on a 90-sample val subset (boundary pixels stay unassigned, which costs
   some overlap on small grains); the optional watershed fill gives PQ 0.966 on the full val set.
6. Gate 2 approved; you may run MATLAB CLIM on some movies yourself for comparison.

## Proposed next step (not started)
Step 3: implement and unit-test the two model families (improved ConvLSTM segmentation, pixel
embedding + clustering), the correlation front-end, and the baselines including the faithful CLIM port.
