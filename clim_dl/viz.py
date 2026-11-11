"""Small plotting helpers for gate reports (matplotlib, Agg backend)."""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .baselines.corrmap import corr_map  # noqa: E402

N_COLS = 6


def instance_rgb(inst: np.ndarray, seed: int = 0) -> np.ndarray:
    """Random-permuted colours, background black, ignore (-1) dark grey."""
    inst = np.asarray(inst).astype(np.int64)
    n = int(max(inst.max(), 0))
    rng = np.random.default_rng(seed)
    lut = np.zeros((n + 2, 3), np.float32)
    lut[1:n + 1] = 0.25 + 0.75 * rng.random((n, 3))
    lut[n + 1] = 0.3
    return lut[np.where(inst < 0, n + 1, inst)]


def _stretch(img: np.ndarray, lo=1, hi=99.5) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-9), 0, 1)


def sample_title(s) -> str:
    m = s.meta
    return (f"{m.get('sample_id', '')}  {m['scene_scenario']}  σ_PSF={m['sigma']:.2f}px  "
            f"size={m['d_fwhm']:.2f} FWHM  fSNR={m['fsnr_median']:.2f} (target {m['fsnr_target']:.1f})  "
            f"T={m['T']}  bin×{m['time_bin']}  {'EMCCD' if m['emccd'] else 'sCMOS'}  "
            f"inst={m['n_instances']} ign={m['n_ignored']} static={m['n_static']}")


def panel_row(axs, s, title: bool = True) -> None:
    """mean | temporal std | classical corrMap | GT instances (+boundaries) | GT hi-res corr | 3 traces."""
    v = s.video.float()
    mean, std = v.mean(0).cpu().numpy(), v.std(0).cpu().numpy()
    cm = corr_map(s.video).cpu().numpy()
    inst_hr = s.gt["instance_hr"].cpu().numpy()
    bnd = s.gt["boundary_hr"].cpu().numpy()
    hr = inst_hr.shape[0] // mean.shape[0]
    axs[0].imshow(_stretch(mean), cmap="gray"); axs[0].set_title("mean", fontsize=8)
    axs[1].imshow(_stretch(std), cmap="magma"); axs[1].set_title("temporal std", fontsize=8)
    axs[2].imshow(cm, cmap="viridis", vmin=0, vmax=1); axs[2].set_title("classical corrMap", fontsize=8)
    if s.meta.get("scene_geometry_kind") == "points":          # 1-px instances: enlarge for display only
        from scipy.ndimage import maximum_filter
        inst_hr = maximum_filter(inst_hr, size=9)
    rgb = instance_rgb(inst_hr)
    sem = s.gt["semantic_hr"].cpu().numpy()
    rgb[(sem == 2)] = (0.12, 0.12, 0.25)                       # static emitters: dark blue
    rgb[bnd] = 1.0
    axs[3].imshow(rgb); axs[3].set_title("GT instances + boundaries (×%d)" % hr, fontsize=8)
    axs[4].imshow(s.gt["corr_hr"].float().cpu().numpy(), cmap="viridis", vmin=0, vmax=1)
    axs[4].set_title("GT hi-res corr target", fontsize=8)
    for a in axs[:5]:
        a.set_xticks([]); a.set_yticks([])
    d = s.domains
    ok = np.nonzero((d["kind"] == 0) & (d["instance"] > 0))[0]
    if len(ok) == 0:
        ok = np.nonzero(d["kind"] == 0)[0]
    pick = ok[np.argsort(-d["fsnr"][ok])][np.linspace(0, len(ok) - 1, min(3, len(ok))).astype(int)] if len(ok) else []
    for j in pick:
        tr = d["trace"][j]
        axs[5].plot(tr / tr.mean(), lw=0.7, label=f"n={d['n_traps'][j]} ε={d['eps'][j]:.2f} fSNR={d['fsnr'][j]:.1f}")
    axs[5].set_title("noise-free domain traces (norm.)", fontsize=8)
    axs[5].tick_params(labelsize=6)
    if len(pick):
        axs[5].legend(fontsize=5, loc="upper right")
    if title:
        axs[0].text(0, 1.18, sample_title(s), transform=axs[0].transAxes, fontsize=7.5, ha="left")


def save_panel(samples, path, dpi: int = 110) -> None:
    n = len(samples)
    fig, axs = plt.subplots(n, N_COLS, figsize=(14, 2.55 * n), squeeze=False,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 1.5]))
    for r, s in enumerate(samples):
        panel_row(axs[r], s)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.22 / n / 1.2, bottom=0.04, wspace=0.06, hspace=0.3)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def save_gif(video, path, n_frames: int = 40, max_px: int = 192, fps: int = 12) -> None:
    """Greyscale GIF of the first frames, linear stretch between the 0.05 and 99.99 percentiles.

    Every frame is written in full (disposal=2). Pillow's default stores only the pixels that
    changed and marks the rest transparent, which some viewers draw as black speckles.
    """
    from PIL import Image
    v = video[:n_frames].float().cpu().numpy()
    a, b = np.percentile(v, [0.05, 99.99])
    v = (np.clip((v - a) / max(b - a, 1e-9), 0, 1) * 255).astype(np.uint8)
    k = max(1, max_px // v.shape[1])
    if k > 1:
        v = v.repeat(k, 1).repeat(k, 2)
    ims = [Image.fromarray(f, mode="L") for f in v]
    ims[0].save(path, format="GIF", save_all=True, append_images=ims[1:], duration=int(1000 / fps),
                loop=0, disposal=2, optimize=False)
