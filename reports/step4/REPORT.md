# Gate 4 report — Training

2026-11-17, branch `DL_agent`, on top of commit `906bd71` (Step 4 code is not committed yet).

## Verdict
**Met for model A, partly for model B.** After 4 h of training on simulation only, model A beats
the classical CLIM port on every scenario of the fixed test set (PQ 0.71 against 0.35, boundary F1
at 0.5 px 0.82 against 0.27, with watershed fill) and runs in about 0.1 s per test movie. Model B
(embedding + clustering) reaches PQ 0.52 and also beats the classical port, but stays behind model
A everywhere. Not done: any check on experimental data (none available, by agreement). Known
failures: a crystal that fills the whole field of view, and low-SNR small emitters.

## What was done
- **Training loop** (`clim_dl/train.py`): weight averaging (EMA), validation on 48 fixed val
  movies every 500 iterations, best checkpoint by mean of PQ and boundary F1 at 0.5 px, easy-first
  curriculum for the first 30 %, time budget (`--hours`), resume.
- **Six runs** on the RTX 4060, one at a time, about 1.2–1.4 s per iteration, at most 5.9 GB:
  model A 1 h, model B 1 h, two 1 h ablations of model A, then model A 4 h and model B 4 h.
- **Scoring** (`scripts/evaluate.py`): every run scored once, from its best checkpoint, on the 300
  fixed test movies that were never used for model selection. Baselines scored on the same movies.
- **Model A cluster map, two variants.** Main: threshold boundary + invert + label, as you defined.
  Second: the same, then the boundary pixels are given to the neighbouring cluster (watershed fill)
  and an isolated foreground region with no surviving cluster becomes one cluster ("rescue").
- **Model B clustering:** mean-shift bandwidth changed from 0.75 to 1.25 after a sweep on val.
- 40 tests pass. Figures and tables are built by `scripts/make_report.py --step 4`.

## Results

### Fixed test set, 269 movies that contain domains (mean)
| Method | AP@0.5 | PQ | ARI | Boundary F1 @0.5 px | Boundary F1 @1 px | s / movie (median) |
|---|---|---|---|---|---|---|
| Classical CLIM (Python port) | 0.35 | 0.35 | 0.34 | 0.27 | – | 2.5 |
| B0 (trace embedding, no training) | 0.11 | 0.12 | 0.15 | 0.13 | – | 0.19 |
| Model A, 1 h, threshold + label | 0.50 | 0.51 | 0.50 | 0.54 | 0.76 | 0.06 |
| Model A, 4 h, threshold + label | 0.60 | 0.59 | 0.55 | 0.67 | 0.86 | 0.10 |
| **Model A, 4 h, watershed fill + rescue** | **0.69** | **0.71** | **0.79** | **0.82** | **0.89** | – |
| Model B, 1 h | 0.23 | 0.26 | 0.49 | 0.43 | 0.66 | 0.05 |
| Model B, 4 h | 0.48 | 0.52 | 0.67 | 0.63 | 0.80 | 0.09 |

Times are the network only (post-processing not included); test movies are small (64–192 px).
The Step 3 benchmark for a 512 px, 2000-frame movie was 2.1 s.

### Ablations of model A (1 h each, threshold + label)
| Variant | PQ | ARI | Boundary F1 @0.5 px |
|---|---|---|---|
| Raw stack, plain decoder | 0.51 | 0.50 | 0.54 |
| + correlation input | 0.31 | 0.29 | 0.26 |
| + UNet decoder | 0.33 | 0.32 | 0.33 |

Both additions were clearly worse within 1 h, so the final model A is the plain raw-stack model.
I did not test whether they catch up with longer training.

### Model A 4 h per scenario (watershed fill + rescue; classical port in brackets)
| Scenario | PQ | Boundary F1 @0.5 px |
|---|---|---|
| film_baseline | 0.73 (0.46) | 0.86 (0.34) |
| film_uniform | 0.79 (0.48) | 0.89 (0.42) |
| film_sparse | 0.69 (0.39) | 0.82 (0.31) |
| film_irregular | 0.62 (0.37) | 0.75 (0.30) |
| single_crystal | 0.58 (0.30) | 0.77 (0.23) |
| shaped_emitters | 0.75 (0.27) | 0.79 (0.13) |
| single_molecule | 0.61 (0.01) | 0.81 (0.04) |
| high_snr | 0.75 (0.46) | 0.90 (0.39) |
| low_snr | 0.81 (0.11) | 0.67 (0.07) |

- **SNR:** PQ is 0.68–0.80 in every fluctuation-SNR bin; boundary F1 drops from 0.85 above
  fSNR 1 to 0.72–0.74 below.
- **Size:** domains below 1 PSF FWHM are the weakest bin (PQ 0.48, boundary F1 0.52); above
  2 FWHM PQ is 0.69–0.75.
- **Negatives** (30 silent or noise-only movies): both 4 h models predict no cluster at all.
- All tables, including model B and the 1 h runs per bin: [tables.md](tables.md).

### Training curves
![curves](curves.png)

Model A was still improving slowly at 4 h (best val score at iteration 10 000 of 10 662). Model B
was also still rising.

### Examples (median-fSNR test movie of each scenario)
![examples 1](examples_1.png)
![examples 2](examples_2.png)

Input movies, same order:
![](film_baseline.gif) ![](film_uniform.gif) ![](film_sparse.gif) ![](film_irregular.gif)
![](single_crystal.gif) ![](shaped_emitters.gif) ![](single_molecule.gif) ![](high_snr.gif)
![](low_snr.gif) ![](silent.gif)

### Bad examples (low-fSNR test movie of each scenario)
![bad 1](examples_bad_1.png)
![bad 2](examples_bad_2.png)

## Problems / failure cases
![failures](failures.png)

The five lowest PQ of model A among test movies with fSNR above 2.
- **One crystal filling the field of view** (rows 1–2): with no boundary and no background in
  view, the model calls the whole image background. Row 2 has only 64 frames.
- **Small emitters, threshold + label** (rows 3–5): the predicted boundary ring covers the whole
  emitter, so nothing survives. Watershed fill + rescue recovers them (single-molecule PQ 0.04
  becomes 0.61).
- **Thick boundaries on small domains** (film_baseline, first example row): threshold + label
  loses area and drops some small domains; the watershed fill gives the area back.
- **`corr_sr` output** still does not show the thin boundary lines of the target; it mostly
  reproduces the fluctuating/non-fluctuating mask.
- **Model B** over-segments dense films (speckled clusters in the last column) and works at camera
  resolution, so its boundaries are coarser.
- The bias I cannot measure here: everything above is simulation. Real movies may differ.

## Decisions taken with defaults
- Final model A = raw stack, plain decoder, small preset (0.58 M parameters).
- Second reported variant = watershed fill + rescue, replacing the seeded watershed from the plan,
  which was worse on val. The choice was made on val, not on test.
- Model B was given its 4 h run because the 1 h run beat B0 clearly, as the plan stated.
- Checkpoint selection uses threshold + label, not the watershed variant.

## Open questions for the human
1. **Default cluster map of model A:** keep threshold + label as the default output and offer
   watershed fill + rescue as an option, or make the filled map the default? My default: filled map
   as default, threshold + label as option.
2. **Model B:** it is a realistic route (PQ 0.52, still rising) but behind model A. Keep it as a
   second output in the Step 5 script, or drop it? My default: keep it as an optional output.
3. **Full-field single crystal:** should a movie with one fluctuating crystal covering everything
   give one cluster? If yes, I would add such scenes to training before your validation.
4. **Longer training:** both models were still improving at 4 h. Do you want one more 4 h
   continuation of model A (resume) before Step 5?

## Proposed next step (not started)
Step 5: `scripts/run_on_tif.py` (`.tif` in, cluster map / boundary / super-resolved map / overlay
and timing out), using the model A 4 h checkpoint, with tiling for 500 px movies.
