# Gate 3 report — Models

## Verdict
**Met, with caveats.** Both model families and the baselines are implemented, unit-tested (35 tests
pass) and benchmarked. The overfit checks pass their targets (model A boundary F1 0.90, model B
ARI 0.96). Caveats: model A does not fully memorise the lowest-SNR sample, the `corr_sr` output
misses the thin boundary lines, and baseline B0 is weak. No real training was done (that is Step 4).

## What was done
- **Review of the student's ConvLSTM.** Kept: the ConvLSTM cell and the "config + weights"
  checkpoint pattern. Replaced: last-hidden-state readout, frame skipping, per-pixel z-score,
  single boundary output, upscaling before the UNet, and the trainer. Student files are untouched.
- **One network class, `ClimNet`** (`clim_dl/models/`), configured as model A or model B. It takes
  the raw (x, y, t) stack end to end, as you asked. Any frame count and any image size.
- **Model A** (ConvLSTM segmentation): semantic + boundary + `corr_sr`, all on the x4 grid.
- **Model B prototype** (embedding + clustering): 16-D embedding + semantic at camera resolution,
  fixed discriminative loss, GPU mean-shift clustering.
- **Baselines:** Python port of classical CLIM (region growing, threshold scan, silhouette
  cleaning) and B0 (the trace itself as embedding).
- **Training script** `scripts/train.py` (YAML + seed, logs and checkpoint in `CLIM_DATA_DIR/runs/`).

### Architecture (default small preset)
| Stage | What it does | Output |
|---|---|---|
| Normalise | subtract common-mode trend, divide by one noise scale per movie | T x H x W |
| Temporal stem | learned 3D convolution over 4 frames, stride 4 (no frame skipped) | 16 ch, T/4 steps |
| Step limit | if more than 64 steps, average stem features over groups of steps | <= 64 steps |
| ConvLSTM | 2 layers, bidirectional, 32 hidden; **mean + max over all steps** | 128 ch |
| Extra inputs | mean and std of stem features, log-mean image, temporal std; correlation map optional (off) | 34 ch |
| Decoder | `convs` (default) or `unet` | 48 ch |
| Heads A | two learned x2 upsampling stages -> boundary, `corr_sr`, 3-class semantic | 4H x 4W |
| Heads B | embedding (16-D) + 3-class semantic | H x W |

- Memory is bounded by gradient checkpointing over chunks of 8 steps, so training at T = 2000
  needs 1.6 GB. Truncated back-propagation is an option (off).
- **Size is configuration.** `configs/model_a.yaml` holds the small preset and a commented large
  preset for Colab (hidden 64, 3 layers, 256 steps, UNet: 6.9 M parameters). Same code, same
  checkpoint format.
- **Cluster map:** model A = threshold boundary, invert, label (as agreed). Model B = mean-shift,
  then split disconnected pieces.

## Results

![overfit curves](overfit_curves.png)

![overfit outputs](overfit_outputs.png)

Outputs of the overfitted models A (convs) and B on the memorised batch (4 movies, 96 px, 300 frames).

### Overfit-one-batch: scores on the memorised batch after the last iteration

|                      |   s / iteration |   loss |   ap50 |   ap75 |    pq |   ari |   bf1_05 |   iou_fluct |
|:---------------------|----------------:|-------:|-------:|-------:|------:|------:|---------:|------------:|
| A convs (default)    |            0.56 |  1.018 |  0.766 |  0.569 | 0.709 | 0.61  |    0.899 |       0.984 |
| A unet               |            0.56 |  0.988 |  0.745 |  0.545 | 0.701 | 0.592 |    0.916 |       0.986 |
| A convs + corr input |            0.55 |  1.003 |  0.721 |  0.532 | 0.673 | 0.534 |    0.903 |       0.985 |
| B embedding          |            0.64 |  0.006 |  0.721 |  0.666 | 0.807 | 0.963 |    0.863 |       1     |

Model B with the true foreground mask instead of the predicted one: ARI 0.970 (the predicted mask also covers the weak domains that the ground truth marks as 'ignore').

### Parameters, speed and peak GPU memory (NVIDIA GeForce RTX 4060, mixed precision)

Inference: one movie. Training: one step, batch 4 (batch 2 at T = 2000).

| model                                | parameters   | infer 128², T=100   | infer 128², T=500   | infer 128², T=2000   | infer 512², T=100   | infer 512², T=500   | infer 512², T=2000   |
|:-------------------------------------|:-------------|:--------------------|:--------------------|:---------------------|:--------------------|:--------------------|:---------------------|
| A convs (default)                    | 0.58 M       | 0.04 s / 0.1 GB     | 0.08 s / 0.2 GB     | 0.11 s / 0.3 GB      | 0.66 s / 1.9 GB     | 1.49 s / 3.9 GB     | 2.08 s / 4.5 GB      |
| A unet                               | 1.58 M       | 0.03 s / 0.1 GB     | 0.07 s / 0.2 GB     | 0.10 s / 0.3 GB      | 0.63 s / 1.9 GB     | 1.51 s / 3.9 GB     | 2.10 s / 4.5 GB      |
| A convs + corr input                 | 0.60 M       | 0.03 s / 0.1 GB     | 0.08 s / 0.2 GB     | 0.14 s / 0.3 GB      | 0.67 s / 2.0 GB     | 1.76 s / 3.9 GB     | 3.15 s / 4.6 GB      |
| A no ConvLSTM (stem statistics only) | 0.19 M       | 0.01 s / 0.1 GB     | 0.01 s / 0.1 GB     | 0.04 s / 0.2 GB      | 0.10 s / 1.1 GB     | 0.24 s / 1.9 GB     | 1.72 s / 2.7 GB      |
| B embedding                          | 0.47 M       | 0.03 s / 0.1 GB     | 0.07 s / 0.2 GB     | 0.10 s / 0.3 GB      | 0.57 s / 1.9 GB     | 1.46 s / 3.9 GB     | 2.04 s / 4.5 GB      |
| A large preset (Colab)               | 6.90 M       | 0.11 s / 0.4 GB     | 0.52 s / 1.4 GB     | 1.05 s / 2.6 GB      | not run             | not run             | not run              |

| model                                | train 128², T=100   | train 128², T=500   | train 128², T=2000   |
|:-------------------------------------|:--------------------|:--------------------|:---------------------|
| A convs (default)                    | 0.62 s / 1.2 GB     | 1.70 s / 2.7 GB     | 0.99 s / 1.6 GB      |
| A unet                               | 0.63 s / 1.2 GB     | 1.71 s / 2.7 GB     | 1.00 s / 1.6 GB      |
| A convs + corr input                 | 0.64 s / 1.2 GB     | 1.76 s / 2.7 GB     | 1.10 s / 1.6 GB      |
| A no ConvLSTM (stem statistics only) | 0.06 s / 0.7 GB     | 0.14 s / 0.8 GB     | 0.22 s / 0.7 GB      |
| B embedding                          | 0.60 s / 1.2 GB     | 1.68 s / 2.7 GB     | 0.98 s / 1.6 GB      |
| A large preset (Colab)               | 2.56 s / 2.9 GB     | not run             | not run              |

Post-processing and training-free baselines (seconds): meanshift_128 0.012, graph_128 0.002, boundary_label_x4_128 0.006, meanshift_512 0.85, graph_512 0.028, boundary_label_x4_512 0.108

### Training-free baselines on the 300 fixed val samples (mean per scenario)

CLIM = Python port of classical CLIM; B0 = trace as embedding + mean-shift; watershed = crude baseline of Gate 2.

| scenario           |   samples |   CLIM AP@0.5 |   CLIM PQ |   CLIM ARI |   CLIM bF1@0.5px |   B0 AP@0.5 |   B0 PQ |   B0 ARI |   B0 bF1@0.5px |   watershed AP@0.5 |   watershed PQ |
|:-------------------|----------:|--------------:|----------:|-----------:|-----------------:|------------:|--------:|---------:|---------------:|-------------------:|---------------:|
| film_baseline      |        60 |          0.41 |      0.41 |       0.28 |             0.33 |        0.05 |    0.06 |     0.05 |           0.12 |               0.18 |           0.19 |
| film_uniform       |        45 |          0.5  |      0.48 |       0.37 |             0.41 |        0.04 |    0.05 |     0.04 |           0.11 |               0.22 |           0.23 |
| film_sparse        |        30 |          0.37 |      0.37 |       0.43 |             0.25 |        0.14 |    0.15 |     0.18 |           0.17 |               0.16 |           0.17 |
| film_irregular     |        30 |          0.32 |      0.34 |       0.42 |             0.27 |        0.06 |    0.08 |     0.15 |           0.11 |               0.1  |           0.12 |
| single_crystal     |        21 |          0.22 |      0.23 |       0.64 |             0.15 |        0.32 |    0.32 |     0.5  |           0.15 |               0    |           0.01 |
| shaped_emitters    |        30 |          0.27 |      0.26 |       0.33 |             0.14 |        0.23 |    0.22 |     0.34 |           0.14 |               0.1  |           0.11 |
| single_molecule    |        24 |          0.02 |      0.02 |       0.09 |             0.05 |        0    |    0    |     0.09 |           0.04 |               0.02 |           0.03 |
| high_snr           |        15 |          0.5  |      0.46 |       0.36 |             0.4  |        0.05 |    0.06 |     0.01 |           0.08 |               0.2  |           0.2  |
| low_snr            |        15 |          0.12 |      0.14 |       0.08 |             0.09 |        0.16 |    0.18 |     0.15 |           0.16 |               0.1  |           0.12 |
| ALL (with domains) |       270 |          0.33 |      0.33 |       0.34 |             0.26 |        0.1  |    0.11 |     0.15 |           0.12 |               0.14 |           0.14 |

### Same baselines by median fluctuation SNR of the sample

| fsnr         |   samples |   CLIM AP@0.5 |   CLIM PQ |   CLIM ARI |   CLIM bF1@0.5px |   B0 AP@0.5 |   B0 PQ |   B0 ARI |   B0 bF1@0.5px |   watershed AP@0.5 |   watershed PQ |
|:-------------|----------:|--------------:|----------:|-----------:|-----------------:|------------:|--------:|---------:|---------------:|-------------------:|---------------:|
| (0.0, 0.5]   |        28 |          0.08 |      0.1  |       0.07 |             0.08 |        0.11 |    0.14 |     0.15 |           0.13 |               0.07 |           0.09 |
| (0.5, 1.0]   |        35 |          0.23 |      0.26 |       0.28 |             0.22 |        0.25 |    0.24 |     0.22 |           0.26 |               0.13 |           0.15 |
| (1.0, 2.0]   |        48 |          0.37 |      0.38 |       0.38 |             0.3  |        0.08 |    0.08 |     0.14 |           0.16 |               0.2  |           0.2  |
| (2.0, 5.0]   |        82 |          0.4  |      0.39 |       0.4  |             0.29 |        0.09 |    0.1  |     0.15 |           0.08 |               0.12 |           0.13 |
| (5.0, 100.0] |        75 |          0.38 |      0.36 |       0.36 |             0.29 |        0.06 |    0.07 |     0.11 |           0.07 |               0.15 |           0.15 |

Negatives (silent + noise-only, 30 samples): false-positive area CLIM 0.4 %, B0 1.8 %; samples with at least one false cluster: CLIM 7 %, B0 7 %.

Time per movie: CLIM port median 4.4 s (threshold scan of 7 values), B0 median 0.25 s. CLIM threshold chosen: median 0.40.

![baselines](baselines.png)

Reading the numbers:
- **Overfit.** All variants learn. UNet and correlation input give no gain on one batch; this
  says nothing yet about generalisation, which Step 4 measures.
- **Speed.** A 512 px, 2000-frame movie takes about 2 s on the RTX 4060 (plus 0.1 s labelling).
  A 128 px movie takes 0.1 s. Classical CLIM port: 4.4 s per (small) movie.
- **Baselines to beat in Step 4:** classical CLIM port PQ 0.33, ARI 0.34 on samples with domains.

## Problems and limitations
- **Model A, low SNR.** The fSNR 0.7 sample is not memorised in 500 iterations: boundaries leak
  and several grains merge (PQ 0.71, ARI 0.61 on the batch). Threshold + label is sensitive to a
  single gap in a boundary.
- **`corr_sr` is too smooth.** Domains are right, the thin dips at boundaries are missing.
- **Model B.** Small specks at boundaries, and only 72 % of the domains are matched at IoU 0.5
  (small domains). Weak 'ignore' domains are predicted as foreground and can bridge two clusters
  (ARI 0.96, or 0.97 with the true foreground). Clusters are at camera resolution.
- **B0 is weak** (PQ 0.11) and gets worse at high SNR. Not investigated; likely the PSF mixes
  neighbouring domains so mean-shift merges them. It still works as a sanity check on simple data.
- **Classical CLIM port** picks the lowest threshold (0.40) on most movies, and fails on single
  molecules (PQ 0.02). No drift correction or intensity background mask (as in `mainCorrMovie.m`).
- **Step limit.** Above 64 steps the stem features are averaged. On a larger GPU raise `max_steps`.
- **Not done:** comparison with `pre-trained/default.model` (different input normalisation and a
  single output); the large preset was only run at 128 px; StarDist-style head (optional in MISSION).
- The semantic head moved to the x4 grid for model A (config switch): with camera-resolution
  foreground, perfect boundaries gave AP@0.5 of only about 0.87 on a test sample.

## Decisions I made (and defaults)
| Decision | Default | Why |
|---|---|---|
| Input | raw stack, correlation map OFF | your request; switch `corr_input: true` for the ablation |
| Decoder | plain convs | UNet gave no gain so far and has 3x the parameters; switch `decoder: unet` |
| Readout | mean + max over all steps, bidirectional | independent of T and of frame order |
| Long movies | <= 64 ConvLSTM steps, features averaged | 0.6-1.7 s per training step on 8 GB |
| Semantic head (A) | x4 grid | foreground mask must be as fine as the boundaries |
| Embedding (B) | 16-D, camera grid, push only between domains within 3 px | prototype; x4 is a switch |
| Mean-shift | bandwidth 0.75, modes closer than 0.75 merged | best of the settings tried on the overfit batch |
| B0 | 64-D random projection, correlation threshold 0.5 | 32-D was too noisy |

## Open questions: answered by the human (2026-11-16)
1. **Leaky boundaries in model A.** Watershed-filled variant may be added in Step 4, reported next
   to threshold + label. Boundary quality is the priority: the student's model was good at
   boundaries, so model A must match or beat that.
2. **Classical CLIM port.** Threshold 0.40 on most movies matches what MATLAB does. Threshold
   selection is left unchanged for now (possible later improvement, not yet).
3. **Model B resolution.** Stays at camera resolution until model B is shown to be a realistic route.
4. **Student checkpoint.** No comparison. The human validates on his own dataset later.

## Proposed next step (Step 4, only after your "go")
Training on the RTX 4060, about 1 s per iteration including rendering, so about 3 500 iterations
(14 000 movies) per hour.
1. Baselines on the test set (no training): CLIM port, B0. About 45 min.
2. Model A, raw stack, 1 h. Check curves and per-scenario scores.
3. Model B prototype, 1 h.
4. Ablation, 1 h each: A with correlation input; A with UNet.
5. Best of A and of B: one 4 h run each, with the curriculum (high SNR and large domains first).
Total about 12-13 h of GPU, each run within your 4 h limit.
