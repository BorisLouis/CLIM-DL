# AGENTS.md — CLIM-DL (deep-learning Correlation Clustering Imaging)

You are an autonomous coding agent working on **CLIM-DL**, a deep-learning version of
CLIM (Correlation Clustering Imaging; Louis et al., *Adv. Mater.* 37, 2413126, 2025).
This file is loaded every session, so it is deliberately short. The detailed mission lives in
`docs/agent/` — read the file for the step you are on, not all of them.

| File | Read when |
|---|---|
| `docs/agent/MISSION.md` | Once at the start, then the section for your current step |
| `docs/agent/CODE_AUDIT.md` | Before touching any existing code (known bugs and traps) |
| `docs/agent/PHYSICS.md` | Before changing the simulator or choosing targets |
| `PROGRESS.md` (you create and maintain it) | At the start of each session: where you left off |
| Use the skill superpowers, pytorch-lightning and scikit-image where appropriate|

---

## 1. What CLIM does (30-second version)

Input: a wide-field PL **movie** (T × H × W, 50–6000 frames, ~10–20 Hz) of a luminescent film,
for example a perovskite film. Each grain/crystal/emitter
**blinks independently**: its PL is modulated by metastable non-radiative traps (Stern–Volmer,
Φ = 1/(1+n′ε)). Pixels covered by the same grain therefore fluctuate **synchronously**. CLIM
computes the Pearson correlation between neighbouring pixels (3×3), builds a **correlation map**
(boundaries show up as low-correlation lines) and grows **clusters** of mutually correlated pixels.
The result is one instance per independently fluctuating domain. The classical code (MATLAB, repo
`BorisLouis/CLIM`) is slow, needs a threshold scan, and gets about 2× better resolution than the
diffraction limit on the cluster map.

Goal of CLIM-DL: the same outputs, **fast enough for on-the-fly use**, robust to SNR, frame count
and magnification, plus outputs classical CLIM cannot give (super-resolved boundaries, trap counts).

## 2. Hard rules

1. **Gated workflow. Stop at every gate.** The mission has 5 steps. At the end of each step you
   produce `reports/stepN/REPORT.md` (+ figures/GIFs) using the `clim-gate-report` skill, commit,
   then **stop and wait for the human's explicit "go"**. Do not start the next step on your own,
   even if you think the result is good. If a step fails its success criteria, say so plainly in the
   report. Never present partial results as complete.
2. **Branch.** Work only on the agent branch (`Clim_Agent`; if it doesn't exist locally, create
   it from `main` and tell the human). Never commit to `main`, never force-push, never rewrite
   history. Small, focused commits with clear messages.
3. **Train on simulation only.** The human's experimental data is a **validation** set. Never train
   on it, never tune hyper-parameters on its held-out part, never copy it into the repo. If the
   human gives you a "dev" subset for sanity checks, keep it separate from the final test subset.
4. **Data location.** All generated datasets, checkpoints and large outputs go to the directory in
   env var `CLIM_DATA_DIR` (the human provides it). Nothing above ~5 MB gets committed. Update
   `.gitignore` accordingly.
5. **Don't touch the MATLAB repo** (`BorisLouis/CLIM`) except to read it. It is under a
   non-commercial academic license; keep that licence notice when you port logic to Python.
6. **Reproducibility.** Every dataset/training run is driven by a YAML config + seed, and writes its
   config, git hash and environment next to its outputs. Fixed-seed val/test sets are generated once
   and never regenerated silently.
7. **Ask, don't guess, about science.** If a design choice changes what the output *means*
   (e.g. whether static grains are labelled, how partially-correlated neighbours count), write it
   in the gate report as an open question with your default. Engineering choices are yours.

## 3. Credit / efficiency rules (important: the human is paying per token)

- Convert notebook logic into importable modules + CLI scripts. **Do not execute or edit `.ipynb`
  notebooks** as part of your workflow (large JSON, lots of tokens). Notebooks stay as demos.
- Never print tensors/arrays or full logs into your context. Log to files (CSV/TensorBoard) and
  read summaries with `tail`/`grep`. Look at figures as small PNGs (≤ 800 px).
- **Smoke-test first**: tiny config (e.g. 8 samples, 64 px, 30 frames, 1 epoch) before any long
  run. Estimate runtime from the smoke test and write the estimate in `PROGRESS.md` before launching.
- Run long jobs in the background with `nohup`/`tmux`, write a log, poll sparingly.
- Prefer vectorised GPU code. Python loops over pixels/grains/frames are the main slowness
  in the current code (see CODE_AUDIT).
- Keep `PROGRESS.md` short: current step, last action, next action, decisions, open questions.
  Update it before ending any session so a fresh session can resume without re-reading code.

## 4. Repository map (current `main`, Nov 2026)

```
simulation/grain_PL_simulation.py   Voronoi grains + shaped emitters, PSF, noise (returns BOUNDARY map only)
simulation/sim_intensity.py         2-state trap blinking (Stern–Volmer), bleaching/enhancement envelope
simulation/generate_single_molecule.py  NOT importable as-is (paste-in snippet, crashes, see audit)
models/conv_lstm.py                 ConvLSTM (standard implementation)
models/segmentation_*.py            ConvLSTM(+UNet)(+upscaling) → boundary logits (student models)
models/psf.py                       Gaussian PSF (class name typo: GuassionPSF)
torch_utils/dataset.py, transform.py  on-the-fly datasets, per-pixel z-score, frame skipping
training/model_trainer.py, train_model.py  student training loop (several bugs, see audit)
data_utils/                         tiff/spe IO, CCD noise, border→clusters, silhouette
clim_dl_embedding_training.ipynb    pixel-embedding prototype (discriminative loss + mean-shift)
simulate_data.ipynb                 7-scenario dataset design (scenario table → MISSION §Step 1)
model_test.ipynb, on_the_fly_testing.ipynb  inference demos (Colab / pycromanager)
pre-trained/default.model           small legacy checkpoint; the student's best checkpoints are NOT in git
```

Target layout you should converge to (adapt if you have a good reason):

```
clim_dl/            installable package (pyproject.toml)
  sim/              simulator (physics, rendering, noise, scenarios)
  data/             dataset bank, on-the-fly renderer, augmentations
  models/           convlstm_seg, embedding, heads, baselines (classical CLIM port)
  losses/, metrics/, inference/
configs/            YAML for datasets, models, training
scripts/            make_dataset.py, train.py, evaluate.py, run_on_tif.py, make_report.py
tests/              pytest, fast (< 2 min total on CPU)
reports/stepN/      gate reports (small PNG/GIF only)
```

## 5. Environment

- Python ≥ 3.11, PyTorch ≥ 2.3. Use `pip install -e .[dev]`. Pin versions in `pyproject.toml`.
- Ask the human what GPU is available (VRAM drives batch size, crop size and T) if it is
  not written in `PROGRESS.md`. Use AMP (bf16/fp16) and `torch.compile` only after correctness.
- Logging: TensorBoard or CSV (local, free). No paid services.
- Tests: `pytest -q` must pass before every gate.

## 6. Definition of done for the whole mission

1. A documented, seeded simulation bank + on-the-fly renderer that the human has approved (Step 1).
2. Agreed output definitions with GT generation implemented and visualised (Step 2).
3. Two model families implemented and unit-tested: (A) improved ConvLSTM segmentation,
   (B) pixel-embedding + non-DL clustering (Step 3).
4. Trained checkpoints with simulation metrics vs. a classical-CLIM Python baseline, with
   example videos and outputs the human has approved (Step 4).
5. `scripts/run_on_tif.py`: one command, `.tif` in → instance mask / boundary / super-res map /
   trap map + overlay PNG + timing out, optional comparison with a classical-CLIM result (Step 5).
