# PROGRESS.md

**Status:** Step 3 done, Gate 3 report written (2026-11-16), NOT committed. WAITING for the human to approve Gate 3 / commit and to say "go to Step 4". Do NOT start Step 4 before that.

## Environment
- Branch: `DL_agent` (the human created this one; AGENTS.md says `Clim_Agent`; using `DL_agent`).
- `CLIM_DATA_DIR=E:\Boris_CLIM\training_data` (writable, ~947 GB free on E:, quota 200 GB). Not set
  as a system env var: set it in the shell before running scripts.
- Python 3.13 venv in `.venv/`; torch 2.6.0+cu124. GPU RTX 4060 8 GB (note: ~7 GB VRAM was
  already in use by other processes on 2026-11-11, check `nvidia-smi` before long jobs).
- Max wall-clock per training run: 4 h (start with 1–2 h tests).
- Reports/large scratch outputs: `E:\Boris_CLIM\results`.

## Answers to open questions (2026-11-11)
- Q1 Movies 250² or 500² px, exposure 10–50 ms, 30–100 fps, 100–5000 frames, EMCCD (validation)
  and sCMOS (current). NA 0.6–1.4. Pixel size not given → model must be scale-agnostic;
  σ_PSF sampled U[0.9, 3.5] px.
- Q2 RTX 4060 8 GB; data ≤ 200 GB; training tests 1–2 h first.
- Q3 Human runs validation himself; format `.tif`. No experimental data in this repo.
- Q4 Static (non-fluctuating) grains: separate class if possible → GT `semantic` map
  0 = background, 1 = fluctuating, 2 = static emitter. Instances only for fluctuating domains.
- Q5 Partially correlated neighbours are ONE domain if their (noise-free) traces correlate ≥ 0.5.
- Q6 Super-resolution factor 4.
- Q7 Use `pre-trained/default.model` if a baseline is needed; ask later if required.

## Decisions
- No commits until the human approves (kickoff prompt). No push.
- Student code untouched (not moved to `legacy/` yet).

## Audit fixes log (new code in `clim_dl/`; student code untouched)
- A1/A3: `simulate()` returns a `Sample` with one schema (video, instance/semantic/boundary/corr/ntraps maps, domain table).
- A2: static grains are never instances (semantic class 2); silent/noise-only have empty GT (tested).
- A4: single molecules are a scenario (`points` geometry, binary blinking).
- A5/A6: one explicit `np.random.Generator`; switching parametrised by tau_c and duty cycle.
- A8: camera model = Poisson shot noise on signal+background, EM excess noise, read noise, offset, gain, hot pixels.
- A9: 4 sub-steps per frame, averaged at render time (also used for temporal binning).
- A10: sigma_PSF U[0.9, 3.5] px, domain size sampled in FWHM units, magnification via zoom.
- A11: Voronoi on a padded domain, cropped (no missing border grains).
- A12: neighbour communication (Q5 merge rule), global drift, lateral drift, out-of-focus haze.
- A13: GPU renderer `video = traces @ footprints`, no per-frame loops.
- A14: eps log-U[0.01, 0.5], lambda log-U[1, 200] (covers the paper's values).
- Not fixed yet (Step 3): B1-B12 training/model issues. A7: student code left as is.

## Next action
Wait for "go to Step 2". Bank: 5000/300/300 scenes (0.91 GB) + 600 pre-rendered val/test (8.3 GB). Known shortfalls (accepted): domains < 1 FWHM rare; fSNR saturates ~5-15; amplitude broader than real data (human decision).
Report open questions 3-7 (ignore rule, single-molecule labels, corr_hr trends, mix, pixel size) are still unanswered: raise them at Step 2.

## Step 1 smoke test and estimates (2026-11-11)
- Smoke: 22 full-size scenes (1024² labels, 2048 frames ×4 sub-steps) in 5 s with 4 workers, 4 MB total.
- Estimate for the bank (5 000 train + 300 val + 300 test): ~1 GB of scenes, ~25 min generation.
- Rendering throughput at 128²×500 on the RTX 4060: 27 samples/s (GT without corr_hr), 15/s (full GT).
- Pre-rendered val/test: estimated 5–10 GB, ~10 min.

## Gate 1 review round 1 (2026-11-11)
- Black GIF speckles = GIF delta-frame transparency (viewer artefact). Fixed in `clim_dl/viz.py::save_gif`; GIFs rebuilt.
- Renderer: offset floor (>= 6 read-noise sigmas in ADU) so no pixel reads 0. Stored val/test predate it.
- Human: typical (max-min)/median of a grain is 10-20 %; plan for a few % and for larger. Not much sub-FWHM for now.
  Current sim median is 0.50 -> retune amplitude and regenerate bank + val/test AFTER the human confirms.
- Human decision: do NOT retune amplitude or regenerate (keeps sim broader than experiment). Hot pixels reduced:
  rate log-U[1e-5, 3e-4] in 30 % of samples (on-the-fly rendering only; stored val/test keep the old rate and offsets).
- Val/test re-rendered with offset floor + fewer hot pixels (0/600 movies with zero or saturated pixels). `SceneBank` now takes render settings from the current config. Report figures rebuilt. Still WAITING FOR GATE 1 APPROVAL.

## Step 2 (started 2026-11-11, human said "go to step 2")
- Human answers: keep ignore rule; single molecules = disc of 0.5 FWHM (done in renderer, val/test re-rendered);
  corr_hr stays blinking-only; heads = semantic + boundary + instances, corr_sr, ntraps. Kinetics head dropped.
- New: `clim_dl/targets.py`, `clim_dl/losses/`, `clim_dl/metrics/`, `clim_dl/inference/watershed.py`, `configs/heads.yaml`.
- Identifiability study: smoke OK (2000 traces, 7 steps, 7 s). Full run estimate: 68k traces, 4680 steps, < 10 min on GPU.
- Identifiability (4 min train): Spearman 0.95 / RMSE 0.43 at T=2000 noise-free; 0.48 / 1.20 at T=100, fSNR 1 (prior RMSE 1.39).
- Worked example on val: GT-boundary watershed AP50 0.99, PQ 0.97; corrMap+watershed baseline AP50 0.14 (crude stand-in).
- Gate 2 open questions: 3-class semantic head? MATLAB CLIM on sim tifs? keep ntraps head? boundary tolerances?
- Gate 2 answers (2026-11-12): model A = boundary prediction, penalise boundaries (weight 2.0); model B = embedding + clustering;
  classical CLIM only as comparison, never as training target; ntraps head OFF for now (weight 0);
  boundary F1 tolerances 0.5 and 1 native px; checkpoint score = mean(PQ, bF1@0.5px).
- Model A cluster map = threshold boundary + invert + label (bwlabel equivalent), `instances_from_boundary(fill=False)`;
  watershed fill optional. Human may run MATLAB CLIM himself for comparison (not our task).

## Step 3 (2026-11-15/16, human said "go for Step 3")
- Human wishes: raw (x,y,t) stack end to end; correlation input and UNet not required -> both are config switches (off / convs);
  architecture must scale to a bigger GPU (Colab) -> size is YAML only (`configs/model_a.yaml` has a large preset).
- New: `clim_dl/models/` (normalise, corr_frontend, convlstm, decoders, net=ClimNet), `losses/discriminative.py`,
  `inference/cluster.py` + `predict.py`, `baselines/clim.py` (CLIM port) + `b0.py`, `clim_dl/train.py`, `scripts/train.py`,
  `scripts/bench_models.py`, `scripts/eval_baselines.py`, `scripts/report_step3.py`, `tests/test_models.py` (35 tests pass).
- Overfit one batch (500 it, ~5 min each): A convs bF1@0.5 0.90 / PQ 0.71; B ARI 0.96 / PQ 0.81. Runs in `runs/overfit_*`.
- Speed: 0.58 M params; inference 512², T=2000: 2.1 s / 4.5 GB; train step 128²: 0.6-1.7 s, <= 2.7 GB.
- Baselines on val (samples with domains): CLIM port PQ 0.33 / ARI 0.34 (4.4 s per movie); B0 PQ 0.11; crude watershed PQ 0.14.
- Run GPU benchmarks alone: sharing the GPU makes Windows spill VRAM to shared memory (10x slower).
- In Git Bash there is no `python`; use `.venv/Scripts/python.exe`. Heredoc edit scripts: write to scratchpad, then run.
- Gate 3 answers (human, 2026-11-16): watershed-filled variant allowed as 2nd column in Step 4; boundary quality is the
  priority (must match or beat the student's model); CLIM port threshold 0.40 is like MATLAB, leave threshold selection
  unchanged for now; model B stays at camera resolution until proven a realistic route; no student-checkpoint comparison.
- Step 4 plan: baselines on test -> A 1 h -> B 1 h -> ablations (corr input, UNet) 1 h each -> best A and B 4 h each.
