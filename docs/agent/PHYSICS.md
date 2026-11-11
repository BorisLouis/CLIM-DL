# PHYSICS.md — simulation model and parameter ranges

The ranges below are **starting proposals**. Show the realised distributions in the Step 1 report
and let the human adjust them. Prefer sampling in physically meaningful, dimensionless units
(PSF units, fluctuation-SNR) over raw pixel/count values, so the model can't learn shortcuts tied to
one microscope.

## 1. Geometry (what is fluctuating, and where)

Sample types (each sample = one type, except "mixed" which composes two):

| Type | Description | GT instance |
|---|---|---|
| `film_voronoi` | Space-filling polycrystalline film: Lloyd-relaxed Voronoi on a **padded** domain, then cropped (no missing border grains) | each fluctuating grain |
| `film_irregular` | Voronoi with perturbed/curved boundaries (e.g. random elastic warp of the label map) and a log-normal size distribution, so the model does not only learn straight polygon edges | idem |
| `single_crystal` | 1–5 large domains (≥ 5 FWHM), possibly with internal sub-domains that fluctuate partly together | each independent domain |
| `shaped_emitters` | Isolated nanocrystals (point/square/rectangle/hexagon/triangle/convex polygon), 0.3–4 FWHM, random positions, min separation optional | pre-PSF footprint |
| `single_molecule` | Point emitters, binary blinking (1 trap, ε large or power-law on/off) | footprint = 1 hi-res pixel; also store sub-pixel coordinates |
| `silent` / `noise_only` | All static, or camera noise only | empty |

Scale parameters:
- `psf_sigma_px` ~ U[0.9, 3.5]. The experimental reference is ~200 nm pixels and ~600 nm FWHM →
  σ ≈ 1.3 px. The current code uses 2.5 px. **Confirm the human's setup (Q1)**.
- `domain_size_fwhm` (equivalent diameter / PSF FWHM) ~ log-U[0.4, 6]. Keep ~10 % of samples in
  [0.3, 0.5] as "hard / unresolvable" cases. Optionally mark domains below a resolvability threshold
  as `ignore` (see §5).
- Field of view: render crops of 64–256 px. The model must be **fully convolutional**, so inference
  works at any size.

## 2. Blinking (per fluctuating domain)

Stern–Volmer, as in the paper (Note S9): `I(t) = I0 · env(t) / (1 + ε · n_active(t))`.
Each of the `n` traps is a two-state Markov chain.

- `n_traps` ~ Poisson(λ), λ ~ log-U[1, 200] (paper fit: 30–50 traps at ε = 0.2). Optional
  "concentration" mode: λ = c · area (mimics `BlinkingModellingVol.m`).
- `ε` ~ log-U[0.01, 0.5].
- Parametrise switching by **correlation time** τ_c (in frames) and **duty cycle** d instead of two raw
  probabilities: `p_act + p_deact = 1/τ_c`, `p_act/(p_act + p_deact) = d`. τ_c ~ log-U[2, 200]
  frames, d ~ U[0.1, 0.9]. Paper: p ≈ 0.05/frame each → τ_c = 10 frames, d = 0.5.
- **Sub-frame integration**: simulate at ×10 time resolution and average to frames (exposure).
- Per-scenario heterogeneity: "uniform" scenarios draw per-domain parameters from a narrow band
  around a sample-level value; "heterogeneous" scenarios draw independently per domain.
- Envelope (keep existing): none 75 %, bleaching or enhancement 25 %, applied to 60 % of domains.
- Static domains: constant `I0` (still blurred and shot-noise-corrupted). Label = background.

Vectorise: all traps of all domains as one boolean array (n_total_traps × T·oversample) generated with
geometric dwell times or a vectorised Markov step. No Python loop over frames × domains.

## 3. Optics and camera

Rendering (fast, GPU, differentiable not needed):
1. Build hi-res label map at `s_hr` × native resolution (s_hr = 4 or 8).
2. Per domain k: footprint `F_k = downsample(PSF_hr * (mask_k · boundary_attenuation))` → (K, H, W).
   Store as sparse/cropped boxes; most footprints are small.
3. `photons(t) = Σ_k trace_k(t) · F_k + background(t, x, y)`.
4. Camera: `ADU = offset + gain · Poisson(photons) [· EM excess] + N(0, read_noise)`, then clip to uint16.
   - offset ~ U[50, 600] ADU; gain ~ log-U[0.3, 5] ADU/e⁻; read noise ~ U[1, 30] e⁻;
     EMCCD mode (p = 0.5): Gamma-distributed EM gain → √2 excess noise;
     hot/cold pixels: rate log-U[1e-5, 4e-3].
   - Background: constant + low-order spatial polynomial + optional out-of-focus blur of the signal
     (10–30 % of the signal through a wide Gaussian).
5. PSF model: Gaussian by default; with p = 0.3 use an Airy/Born–Wolf PSF (or a Gaussian plus a
   faint wide ring) and small ellipticity, so the model does not overfit an exact Gaussian. A
   vectorial PSF is not needed at this NA/sampling unless Step 4 shows a sim-to-real gap at the
   boundaries.

Control signal level with **fluctuation SNR** per domain:
`fSNR = std_t(trace_k) · peak(F_k) / sqrt(gain²·(mean photons) + read_noise²)` (or the photon-domain
equivalent). Sample the sample-level target fSNR ~ log-U[0.3, 20] and set brightness so it is
reached; record realised per-domain fSNR. The paper says CLIM works down to fluctuations ≈ 2× noise std.

## 4. Nuisance effects (all optional, logged in metadata)

| Effect | Range | Label rule |
|---|---|---|
| Neighbour "communication": domain trace = (1-w)·own + w·neighbour | w ~ U[0, 0.6] on 0–30 % of adjacent pairs | separate instances if w < 0.5, otherwise merged (confirm Q5) |
| Global intensity drift / laser noise (multiplicative, common to all pixels) | ±2–20 %, slow random walk + 1/f | invariant (no label change) |
| Lateral drift | ≤ 0.5 px total, sub-pixel shift per frame | GT in the frame-0 reference |
| Frame count T | log-U[50, 2000] | — |
| Dead/dark holes (no emission) | 0–5 % of domains | background |

## 5. Ground-truth products per sample

- `instance_hr` (int32, H·s_hr × W·s_hr): 0 = background, k = fluctuating domain, −1 = ignore.
- `instance` (native res, majority vote of hi-res), `boundary_hr` (1 hi-res px thick, between
  different instances and between instance and background), `fg` (fluctuating-domain mask).
- `corr_hr` (the "super-resolved correlation map" target): local Pearson correlation of the
  **noise-free** movie rendered at hi-res with a narrow PSF (σ_hr ≈ 0.5 hi-res px), using the
  same 8-neighbour definition as classical CLIM. It's the CLIM correlation map you would get with a
  perfect microscope. A cheaper alternative is an analytic soft-boundary map; keep the definition
  switchable.
- Per-domain table: `n_traps`, ε, τ_c, d, I0, fSNR, area, envelope, static flag, centroid.
- `ntraps_map` (float, native and hi-res): log(1 + n_traps) painted on the domain, NaN elsewhere.
- **Ignore rule**: domains whose expected neighbour correlation over the movie is below a floor
  (e.g. fSNR·√T-based estimate → ρ < 0.05), or that are smaller than ~0.3 FWHM, get label −1 and are
  excluded from losses and metrics. This keeps the model from being trained to hallucinate grains it
  physically cannot see. Report the fraction of ignored domains per scenario.
