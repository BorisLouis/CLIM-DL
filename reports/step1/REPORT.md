# Gate 1 — Training dataset   (2026-11-11, base commit 0b39bb1 + uncommitted work, branch `DL_agent`)

## Verdict
**Partly met.** The simulator, scene bank, GPU renderer, loader, corrMap baseline and tests are in
place and the bank is generated. Three things fall short of the brief: domains smaller than ~1 PSF
FWHM are almost absent, realised fluctuation SNR saturates around 5–15 instead of reaching 20–40,
and rendering with the full hi-res targets runs at 17.5 samples/s (target 20). There is no
sim-vs-experiment comparison because no experimental data was provided.

## Update after first review (2026-11-11)
- **Black speckles in the GIFs were an encoding artefact, not data.** The GIF writer stored unchanged
  pixels as transparent; some viewers draw them black. All 22 GIFs are rewritten as full frames
  (verified: no transparent frames, frames decode identical to the source).
- Raw movies: none of the 600 val/test movies has a saturated pixel (max 49 247 ADU). 14 have a few
  pixels at 0, from a low camera offset combined with high read noise. The renderer now keeps the
  offset at least 6 read-noise sigmas above zero (tested); the stored val/test movies predate this fix.
- Fluctuation amplitude: (max−min)/median per domain has a median of 0.50 (5–95 %: 0.10–1.50), above
  the 10–20 % typical of real data. **Decision (human): keep as is**, so the simulation stays broader
  than the experiment; no regeneration.
- Hot pixels reduced to a rate of 1e-5–3e-4 in 30 % of samples (was up to 4e-3 in 50 %).
- Rendering settings are now always read from the current `configs/scenarios.yaml` (the bank only
  fixes the scenes). Val/test were re-rendered with the fixes: 600 movies, 0 with a zero pixel,
  0 with a saturated pixel (min 31 ADU, max 49 247 ADU), 34 % with a few hot pixels.

## What was done
- `clim_dl/sim/`: `geometry.py` (padded Voronoi / power diagram, warped irregular films, crystals
  with sub-domains, shaped emitters, point emitters), `blinking.py` (Stern–Volmer, exact
  birth–death chain of active traps, 4 sub-steps per frame), `scene.py`, `render.py` (GPU),
  `api.py` (`simulate(config, rng) -> Sample`). Config: `configs/scenarios.yaml`.
- `clim_dl/data/`: seeded scene bank with manifest, on-the-fly `RenderLoader` (variable T per
  batch), fixed pre-rendered val/test sets.
- `clim_dl/baselines/corrmap.py`: vectorised port of the classical 8-neighbour corrMap.
- `scripts/make_dataset.py`, `scripts/make_report.py`, `scripts/smoke_sim.py`; 14 tests, all pass (6 s on CPU).
- CODE_AUDIT A1–A6 and A8–A14 are addressed in the new code (list in `PROGRESS.md`). The student's
  code is untouched.

## Results

| Item | Value |
|---|---|
| Scene bank | 5 000 train + 300 val + 300 test scenes, 0.91 GB, 5.7 min to generate (6 workers) |
| Pre-rendered val + test | 600 movies (uint16) with all GT, 8.3 GB, 10.9 min |
| Rendering, 128²×500, RTX 4060 | 30 samples/s (video only), 26/s (GT without `corr_hr`), **17.5/s (full GT)**; peak VRAM 0.7 GB |
| Scene content | 1024² hi-res labels, 2048 frames × 4 sub-steps of trap counts, per-domain table |
| Rendered ranges (5 / 50 / 95 %) | σ_PSF 1.04 / 2.24 / 3.36 px; T 61 / 333 / 1708; film domain size 1.17 / 3.15 / 6.46 FWHM; per-domain fSNR 0.14 / 2.1 / 13.1 |
| Camera | 50 % EMCCD, 50 % sCMOS; crops 64–192 px |

![histograms](histograms.png)

GT per sample: `instance`, `instance_hr` (×4; 0 background, −1 ignore), `semantic` (0 background,
1 fluctuating, 2 static emitter), `boundary_hr`, `fg`, `corr_hr`, `ntraps_map`, plus a per-domain
table (n_traps, ε, τ_c, duty, fSNR, size, centroid, noise-free trace).

Panel columns: mean | temporal std | classical corrMap | GT instances + boundaries (grey = ignore,
dark blue = static) | GT hi-res correlation target | noise-free traces.

### Scenario table (realised counts; last four columns from the 600 rendered val+test samples)

| scenario        |   train |   val |   test |   instances / sample |   ignored domains % |   empty-GT samples % |   median fSNR |
|:----------------|--------:|------:|-------:|---------------------:|--------------------:|---------------------:|--------------:|
| film_baseline   |    1000 |    60 |     60 |                 87.2 |                11.1 |                    0 |          2.63 |
| film_uniform    |     750 |    45 |     45 |                 74.4 |                13.8 |                    1 |          2.26 |
| film_sparse     |     500 |    30 |     30 |                 24.2 |                13.9 |                    2 |          2.06 |
| film_irregular  |     500 |    30 |     30 |                 49.3 |                22.5 |                    0 |          1.97 |
| single_crystal  |     350 |    21 |     21 |                  3.9 |                 9.8 |                    0 |          3.02 |
| shaped_emitters |     500 |    30 |     30 |                 21.6 |                11.3 |                    0 |          2.86 |
| single_molecule |     400 |    24 |     24 |                 11.8 |                 6.3 |                    2 |          2.63 |
| high_snr        |     250 |    15 |     15 |                131.9 |                 2.4 |                    0 |          7.64 |
| low_snr         |     250 |    15 |     15 |                 16.8 |                83.6 |                    0 |          0.25 |
| silent          |     250 |    15 |     15 |                  0   |                 0   |                  100 |          0    |
| noise_only      |     250 |    15 |     15 |                  0   |                 0   |                  100 |          0    |
| TOTAL           |    5000 |   300 |    300 |                nan   |               nan   |                  nan |        nan    |

### Examples (fixed val samples: median-fSNR and low-fSNR example per scenario)

**film_baseline**

![film_baseline](panel_film_baseline.png)

![film_baseline_median.gif](film_baseline_median.gif) ![film_baseline_bad.gif](film_baseline_bad.gif)

**film_uniform**

![film_uniform](panel_film_uniform.png)

![film_uniform_median.gif](film_uniform_median.gif) ![film_uniform_bad.gif](film_uniform_bad.gif)

**film_sparse**

![film_sparse](panel_film_sparse.png)

![film_sparse_median.gif](film_sparse_median.gif) ![film_sparse_bad.gif](film_sparse_bad.gif)

**film_irregular**

![film_irregular](panel_film_irregular.png)

![film_irregular_median.gif](film_irregular_median.gif) ![film_irregular_bad.gif](film_irregular_bad.gif)

**single_crystal**

![single_crystal](panel_single_crystal.png)

![single_crystal_median.gif](single_crystal_median.gif) ![single_crystal_bad.gif](single_crystal_bad.gif)

**shaped_emitters**

![shaped_emitters](panel_shaped_emitters.png)

![shaped_emitters_median.gif](shaped_emitters_median.gif) ![shaped_emitters_bad.gif](shaped_emitters_bad.gif)

**single_molecule**

![single_molecule](panel_single_molecule.png)

![single_molecule_median.gif](single_molecule_median.gif) ![single_molecule_bad.gif](single_molecule_bad.gif)

**high_snr**

![high_snr](panel_high_snr.png)

![high_snr_median.gif](high_snr_median.gif) ![high_snr_bad.gif](high_snr_bad.gif)

**low_snr**

![low_snr](panel_low_snr.png)

![low_snr_median.gif](low_snr_median.gif) ![low_snr_bad.gif](low_snr_bad.gif)

**silent**

![silent](panel_silent.png)

![silent_median.gif](silent_median.gif) ![silent_bad.gif](silent_bad.gif)

**noise_only**

![noise_only](panel_noise_only.png)

![noise_only_median.gif](noise_only_median.gif) ![noise_only_bad.gif](noise_only_bad.gif)

## Problems / failure cases
1. **Small domains are under-represented.** Only ~5 % of film samples have domains below 1.2 FWHM
   and almost none below 0.6 (PHYSICS asks for ~10 % in 0.3–0.5). A crop must fit inside the scene
   and hold at most 600 domains, which pushes the magnification up. Fix: denser scenes (up to
   ~2 000 grains) rendered on small crops.
2. **High fSNR is not reached.** Above a target of ~5 the realised median falls below the target
   (top-right histogram). With a 30 000 e⁻ full well and PL fluctuations of a few % to ~25 % of the
   mean, shot noise caps the fSNR. `high_snr` has a median of 7.8, not 8–40.
3. **Amplitude floor (my addition).** Without it most domains had fluctuations below 2 % and could
   not reach fSNR 1 at any brightness. Each scene now draws a floor of 2–20 % on std(PL)/mean(PL)
   (12–25 % for `high_snr`), and 15 % of domains are exempt. This biases towards few traps and
   large ε.
4. **`low_snr`: 84 % of domains are labelled ignore**, so these samples are mostly "don't care"
   rather than hard positives.
5. **Classical corrMap on sparse fields of view.** Subtracting the global mean trace (as
   `deconvolveFromMean` does) imprints the dominant domain on the background, so the background of
   sparse samples can show spurious correlation.
6. Rendering with full GT is 17.5 samples/s; the analytic `corr_hr` costs about 40 % of the time.
7. Bank metadata records the git hash as `0b39bb1-dirty` because nothing is committed yet.

Not implemented from PHYSICS.md: Airy/Born–Wolf PSF (a Gaussian plus a wide Gaussian component is
used instead), "mixed" samples composing two types, power-law on/off times for single molecules,
1/f laser noise (slow random walk only).

## Decisions taken with defaults
- **Q4** static grains: own semantic class (2), never an instance. Dark holes are background.
- **Q5** communicating neighbours: mixing acts on standardised fluctuations, so the pair
  correlation is w/√((1−w)²+w²); pairs with correlation ≥ 0.5 (w ≥ 0.37) become one instance.
- **Q6** hi-res factor 4.
- **Ignore rule**: a fluctuating domain is −1 when its expected pixel correlation
  fSNR²/(1+fSNR²) is below max(0.05, 3/√T), or (films only) its diameter is below 0.3 FWHM.
- **`corr_hr`** uses the blinking part of the traces only (no bleaching envelope, no global drift),
  seen through a PSF of σ = 0.5 hi-res px. Otherwise two bleaching neighbours would look like one domain.
- **Single molecules**: instance = 1 hi-res pixel (enlarged in the panels for visibility).
- **Temporal binning ×1/2/4** is rendered as a longer exposure. T is capped at 2 000 frames (scenes hold 2 048).
- **Scale**: pixel size was not given, so σ_PSF is U[0.9, 3.5] px and sizes are in FWHM units.
- Noise approximations: Gaussian shot noise above 64 photons, Wilson–Hilferty for the EM register,
  first-order lateral drift.
- corrMap trend removal scales the global trace by mean(x)/mean(m) instead of MATLAB's first-frame ratio.

## Open questions for the human
1. Typical relative PL fluctuation (std/mean) of a grain in your data, and typical photons per pixel
   per frame? These two numbers decide whether the amplitude floor and the fSNR ceiling are realistic.
2. Do you want the sub-FWHM regime (0.3–1 FWHM) filled in before training (problem 1)?
3. Is the ignore rule acceptable, in particular the T-dependent floor 3/√T?
4. Single molecules as 1-pixel instances, or a small disc (e.g. 0.5 FWHM)?
5. Should `corr_hr` exclude bleaching trends as it does now?
6. Is the scenario mix (table above) right, and is 2 000 frames a sufficient upper limit for training?
7. Pixel size at the sample for your setups, to narrow the σ_PSF range if useful.

## Proposed next step (not started)
After your corrections to the points above: regenerate the bank if ranges change, then Step 2
(output heads, losses, metrics, trap-count identifiability study).
