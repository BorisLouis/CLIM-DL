# PROGRESS.md

**Status:** WAITING FOR GATE 4 APPROVAL (2026-11-17). Report in `reports/step4/REPORT.md`. Step 4 code and report are NOT committed (commit only after the human approves). Do NOT start Step 5 before "go to Step 5".
esults\logs\step4_chain.done` when finished). Then: `make_report.py --step 4`, REPORT.md, pytest, STOP for Gate 4 (no commit before approval).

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
## Step 4 (2026-11-16, human said "go to Step 4"; plan approved)
- Human decisions: boundary quality first (match/beat the student's model); watershed variant reported next to
  threshold + label; model B stays at camera resolution; no student comparison; no experimental data.
- New: `clim_dl/train.py` (EMA, val on 48 fixed val samples -> `val.csv`, `best.pt`, curriculum 30 %, `--hours`
  budget, `--resume`), `scripts/evaluate.py` (test CSV; `ws_*` = seeded watershed), `scripts/report_step4.py`,
  `instances_from_boundary(fill="seeded")`, `RenderLoader(max_pixels=...)`. 39 tests pass.
- Baselines on test (300, done): `reports/step4/baselines_test.csv`. CLIM port PQ 0.415 / ARI 0.408, B0 PQ 0.20.
- Speed lesson: varying batch shapes made the CUDA cache grow past 8 GB (4 s/it). Fix = `empty_cache()` on shape
  change + smaller batch for large crops. Now ~1.2 s/it (~3 000 it/h), 4.1 GB.
- Run names (fixed, used by report_step4.py): a_1h, b_1h, a_corr_1h, a_unet_1h, a_fix_1h, a_4h, b_4h.
  Launch: `scripts/train.py --config configs/model_a.yaml --name a_1h --hours 1`; then
  `scripts/evaluate.py --run a_1h --out reports/step4/a_1h_test.csv`. One GPU job at a time.
- 1 h results on test (samples with domains; PQ / ARI / bF1@0.5px): CLIM port 0.35/0.34/0.27, B0 0.12/0.15/0.13,
  a_1h threshold+label 0.51/0.50/0.54, a_1h watershed fill + rescue 0.60/0.71/0.72, b_1h 0.26/0.49/0.43,
  a_corr_1h 0.31/0.29/0.26, a_unet_1h 0.33/0.32/0.33 (both ablations worse at 1 h -> final A = raw stack, convs decoder).
- `ws_*` columns are now watershed fill (`fill=True`) + `rescue=True` (isolated foreground region without a cluster
  becomes one cluster; fixes single molecules, PQ 0.02 -> 0.45). Seeded watershed was worse on val, no longer reported.
- Model B: mean-shift bandwidth 1.25 (val sweep: PQ 0.26 -> 0.34), set in `configs/model_b.yaml`; over-segments films ~4x.
- evaluate.py bug fixed (duplicate `n_gt` key). report_step4.py not yet run on real data (run it when the GPU is free).
- 4 h results on test (PQ / ARI / bF1@0.5px): a_4h threshold+label 0.59/0.55/0.67, a_4h watershed fill + rescue
  0.71/0.79/0.82, b_4h 0.52/0.67/0.63. No false cluster on the 30 negatives. Checkpoints: `runs/a_4h/best.pt`, `runs/b_4h/best.pt`.
- Known failures: single crystal filling the whole field of view (predicted as background), sub-FWHM domains, corr_sr lacks boundary lines.
- Gate 4 open questions: default cluster map (filled vs threshold+label), keep model B?, full-field crystal label, extra 4 h for A?
- 40 tests pass. Report figures: `PYTHONPATH=scripts python scripts/make_report.py --step 4` (needs the GPU free).

## Housekeeping (2026-12-13)
- Commit 1d241cf = end of first training round; model A works well on real data, B over-segments (next: investigate B).
- Runs reorganised: `CLIM_DATA_DIR/runs/<model_A|model_B|ntraps_ident>/<date>_<name>/` (dev/ for smoke + overfit).
  `clim_dl/runs.py` (find_run/new_run_dir); train.py never overwrites (adds _v2); scripts still take short names
  (`--run a_4h` = newest match). See `runs/README.md`.
- `scripts/export_examples.py --n 5`: example training movies (TIF + GIF + GT + panel) per scenario ->
  `CLIM_DATA_DIR/examples/train_<date>/`.
- 2026-12-14 Model B focus: `scripts/inspect_embedding.py` -> `reports/model_b/` (PCA->RGB, embedding edge map, scatter, stats CSV).
  Sim val: embedding is informative (touching-domain centres median 2.9-3.7 apart, <6 % closer than bandwidth;
  spread inside a domain 0.4-0.8 > delta_v 0.5). Mean-shift ~2x over-segments, graph (thr 1.0) merges through leaks.
  Real movie (CellData.tif): edge map shows rings around cells but weak (~1-1.5 vs 2-3 on sim), no separate blobs
  in embedding space -> mean-shift finds one big mode, foreground is connected -> one giant cluster.
- B "edges" post-processing (`cluster_method: edges` in predict.py; embedding edge map = boundary map, threshold +
  label + watershed fill + rescue). Val sweep (`scripts/sweep_b_clustering.py`, 100 samples): plateau thr 0.5-0.7.
  Test (300, samples with domains) PQ/ARI/bF1@0.5: mean-shift 0.52/0.67/0.63, edges 0.6 ws 0.68/0.71/0.65,
  edges 0.6 x4 ws 0.67/0.71/0.67; A ws 0.71/0.79/0.82. B now matches A on films, still behind on single molecules
  (0.30 vs 0.61) and boundary F1. Human approved: now the default in configs/model_b.yaml and try_on_movie.py (stored run b_4h/config.yaml still says meanshift).
- Inference timing (`scripts/bench_inference.py`, RTX 4060 alone, AMP): network 256²: 0.06/0.12/0.33 s at T=50/100/1000;
  512²: 0.32/0.60/2.56 s (4.7 GB at T=1000). Boundary/edge map only adds ~1 ms; B edges clustering <0.04 s,
  A watershed 0.06-0.6 s. CSV: reports/model_b/bench_inference.csv.
- Known sim limitation (2026-12-14, no retraining for now, human decision): realised film d_fwhm median 3.1 FWHM in val
  (config log-U[0.4, 6], intended median ~1.5); none < 0.7. Cause: zoom clamp (scene size + max_domains 600).
  Fix later: more domains per scene / periodic tiling / higher cap, then regenerate bank + val/test.
- Full-field crystal missed because normalise() subtracts the frame-mean trend (= the crystal's own signal).

## Model comparison, first Colab round (2026-12-22)
- Task: comparable evaluation of convlstm_small / convlstm_large (convs) / unet3d_medium on the 300 val movies; read-only on checkpoints, no training.
- Code: `clim_dl/metrics/compare.py` (new file, approved), `scripts/compareModel.py` (infer | eval | report), `scripts/compare_report.py`, `tests/test_metrics_compare.py`.
- Outputs: `E:/Boris_CLIM/results/compare_round1/` (cache 1.5 GB, eval CSVs, report/val/REPORT.md + PNGs).
- Validation decoder was the default (thr 0.5, no fill, min_size 4 hr px, no rescue). U-Net val.csv used n_val=48, not 300.
- Science choices (human, 2026-12-22): SM = true pixel covered + centroid error + domain size vs GT; shaped = det F1@IoU0.5 + matched IoU + HD95; error rules = 25 % coverage rule.

## Pyramid ConvLSTM (branch DL_pyramid, from DL_agent 7bc48ce, 2026-12-24)
- Human decisions: separate model types, ClimNet untouched; 2-class semantic (static = background) approved;
  zero-pad + crop for odd sizes; large preset cheaper (layers 2-1-1-1). No local training (smoke tests only).
- New: `type: pyramid` (`models/pyramid.py`), `type: climnet_movie` (controls A/B, `models/movie.py`),
  `models.build_model` dispatches on `type`, `models.load_model(path)`. Configs `model_a_movie_only`,
  `model_a_large_movie_only`, `model_pyramid_small`, `model_pyramid_large` (6 h, batch 16, 3.2e5, 1e8, n_val 300, val_every 2000).
- Backcompat: `tests/test_backcompat.py` + fixture (outputs of real checkpoints small/large_convs/u3d/a_4h recorded at 7bc48ce).
- Params: control A 0.563 M, control B 2.854 M, pyramid small 1.048 M, large 5.696 M. FLOPs vs control A: 1.15x / 2.95x (B 6.5x).
- Report: `reports/pyramid/REPORT.md`. Next: human runs `scripts/bench_pyramid.py` on Colab, then asks for a new notebook
  (bundle needs scripts/bench_pyramid.py and a clim_colab.load_model that knows the new types).
- 2026-12-24 Colab second round built in `E:\Boris_CLIM\colab\secondRound\` (same layout as First round): notebooks
  `Deep_CLIM_pyramid_colab` (PRESET small/large), `Deep_CLIM_controlA_colab`, `Deep_CLIM_controlB_colab` (generated by
  `make_notebooks.py`), `clim_colab/` (load_model for all types, first-round reference curves, `scenario_table`,
  `success_check`), `make_colab_bundle.py` -> `upload/clim_code_round2.zip` (code only; data = first-round tars on Drive).
  Checked locally on CPU (config cells, helpers, evaluate_split, 2-iteration fit); not run on Colab yet.
- 2026-12-25 Colab result, small pyramid (6 h, A100): best 0.7016 @ 13160 (a_small 0.6654 at 6 h; large_convs 0.6863
  and u3d 0.6866 at 10 h). Focus scenarios vs a_small: single_crystal +0.055, low_snr +0.040, film_sparse +0.030.
  Peak 35.2 GB, 2190 it/h, still rising at the end. Not yet compared with control A (not run). Details in the report.
  Next: control A, control B, large pyramid (bench first).

## To consider if the training data is ever remade (noted 2026-12-25, not changed)
- **Q5 merge rule vs what CLIM sees.** Sub-domains whose expected trace correlation is ≥ 0.5 (`merge_corr`, w ≥ 0.37)
  share one instance. The classical corrMap still shows a clear line between them, so the GT has no boundary where
  CLIM draws one (example: val_00180, single_crystal, designed corr 0.58, realised 0.48 over its 235 frames).
  Val set: 103/300 movies have a merged instance; single_crystal 16/76 instances in 11/21 movies. Options: raise
  `merge_corr` (e.g. 0.8) or never merge. Human chose to keep 0.5 for now.
- **Chained merges (bug).** `_union_find` in `clim_dl/sim/scene.py` chains A–B and B–C into one instance even when
  A and C are unrelated. In ≥ 3-domain merged instances, 57 % of domain pairs correlate < 0.5 (32 % < 0.2).
  Fix: merge only if every pair in the instance passes the threshold.
- **Analytic vs realised correlation.** The merge uses the analytic correlation; over the rendered frames 21 % of
  2-domain merged pairs fall below 0.5.
- Any change means regenerating the scene-bank instance ids and the val/test GT; scores are then not comparable
  with earlier runs.
