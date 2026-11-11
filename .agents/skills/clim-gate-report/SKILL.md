---
name: clim-gate-report
description: Build the end-of-step gate report for the CLIM-DL mission (reports/stepN/REPORT.md with small PNG panels and GIFs of simulated or experimental PL movies, GT and predictions), then stop and wait for human approval. Use at the end of every mission step or when asked for a progress/gate report.
---

# CLIM-DL gate report

A gate report is how the human decides whether you may continue. It must be **visual,
honest and small**. The human looks at it on GitHub or locally.

## Procedure

1. Make sure `pytest -q` passes and the working tree is committed (except the report itself).
2. Create `reports/stepN/` (N = current step). Generate figures with a script
   (`scripts/make_report.py --step N --config ...`), not by hand, so they're reproducible.
3. Figure rules:
   - PNG ≤ 1600 px wide, ≤ 500 KB each; GIF ≤ 256 px, ≤ 60 frames, ≤ 2 MB each.
     Total report folder ≤ 25 MB.
   - Standard sample panel (one row per sample), columns in this order when available:
     `mean image | temporal std | classical corrMap | GT instances (+boundaries) | prediction(s) |
     hi-res target vs prediction | 3 example traces`.
   - Instance maps: random-permuted colormap with background black; overlay boundaries in white on
     the mean image. Always print sample ID, scenario, σ_PSF (px), domain size (FWHM), fSNR, T.
   - Use the **fixed val/test samples** (by ID) so reports are comparable across steps.
4. `REPORT.md` structure (keep it to 1–2 screens of text, figures carry the rest):
   ```
   # Gate N — <title>   (date, git hash, branch)
   ## Verdict          (1–3 sentences: success criteria met? yes/partly/no)
   ## What was done    (bullets, link to configs/commits)
   ## Results          (tables + figures)
   ## Problems / failure cases   (be specific, show examples)
   ## Decisions taken with defaults  (and why)
   ## Open questions for the human
   ## Proposed next step (only a proposal, not started)
   ```
5. Commit `reports/stepN/` with message `gate N report`, update `PROGRESS.md`
   (`status: WAITING FOR GATE N APPROVAL`), then **stop**. Don't start the next step, don't
   launch new training runs. Answer questions about the report if asked.

## Don'ts
- No cherry-picking: include at least one median and one bad example per scenario.
- No metrics without the baseline next to them.
- Don't embed raw arrays or long logs in the markdown.
