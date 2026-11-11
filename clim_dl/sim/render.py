"""GPU renderer: Scene -> camera movie + ground truth.

    labels (zoom / crop / flip) -> per-domain footprints F_k (PSF blur at 2x, binned to native)
    video = traces(T x K) @ F(K x HW)  + background, drift  -> photons -> camera (uint16 ADU)

All randomness comes from `RenderParams` (sampled with a numpy Generator) and one seeded
torch.Generator for the camera noise.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .scene import FLUCT, HOLE, STATIC, Scene, log_uniform

FWHM = 2.3548
PROFILE: dict | None = None        # set to {} to accumulate per-stage wall time (debugging)
_last = [0.0]


def _tick(name: str, dev) -> None:
    if PROFILE is None:
        return
    import time
    if dev.type == "cuda":
        torch.cuda.synchronize()
    now = time.perf_counter()
    if name != "start":
        PROFILE[name] = PROFILE.get(name, 0.0) + now - _last[0]
    _last[0] = now


@dataclass
class RenderParams:
    H: int = 128
    T: int = 500
    time_bin: int = 1
    t0: int = 0
    sigma: float = 1.3                 # PSF sigma, native px
    ellipticity: float = 0.0
    ring_frac: float = 0.0             # weight of a wide (2.5 sigma) Gaussian component
    zoom: float = 1.0                  # render hi-res px per scene px
    y0: float = 0.0
    x0: float = 0.0
    flip_y: bool = False
    flip_x: bool = False
    transpose: bool = False
    fsnr_target: float = 5.0
    photon_level: float = 100.0        # mean photons / px / frame when nothing fluctuates
    emccd: bool = False
    offset: float = 100.0
    gain: float = 1.0
    read_noise: float = 2.0
    hot_rate: float = 0.0
    full_well: float = 30000.0
    bg_level: float = 0.1
    bg_poly: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)
    oof_frac: float = 0.0
    oof_sigma: float = 6.0             # in units of sigma
    global_drift: float = 0.0
    lateral_drift: float = 0.0
    boundary_dim: float = 0.0
    ignore_rho: float = 0.05
    ignore_min_fwhm: float = 0.3
    point_label_fwhm: float = 0.5      # diameter of the label disc of a point emitter, in FWHM
    noise_seed: int = 0

    @property
    def margin(self) -> int:
        return int(math.ceil(3.0 * self.sigma * (1 + self.ellipticity))) + 2


@dataclass
class Sample:
    video: torch.Tensor                # (T, H, W) uint16 (float32 if rendered without noise)
    gt: dict                           # instance, instance_hr, semantic, semantic_hr, boundary_hr,
    #                                    fg, corr_hr, ntraps_map, ntraps_map_hr
    domains: dict                      # per-domain arrays (domains inside the crop)
    meta: dict = field(default_factory=dict)


def sample_render_params(scene: Scene, cfg: dict, rng: np.random.Generator, **overrides) -> RenderParams:
    rc, cam, hr = cfg["render"], cfg["render"]["camera"], cfg["hr_factor"]
    m, S = scene.meta, scene.meta["size"]
    p = RenderParams()
    p.H = int(overrides.pop("H", rng.choice(rc["crop_sizes"])))
    p.T = int(overrides.pop("T", round(log_uniform(rng, *rc["n_frames"]))))
    p.time_bin = int(overrides.pop("time_bin", rng.choice(rc["time_bin"])))
    while p.T * p.time_bin > m["n_frames"] and p.time_bin > 1:
        p.time_bin //= 2
    p.T = min(p.T, m["n_frames"] // p.time_bin)
    p.t0 = int(rng.integers(0, m["n_frames"] - p.T * p.time_bin + 1))
    p.sigma = float(overrides.pop("sigma", rng.uniform(*rc["psf_sigma_lin"])))
    p.ellipticity = float(rng.uniform(*rc["psf_ellipticity_lin"]) * rng.choice([-1, 1]))
    p.ring_frac = float(rng.uniform(0.05, 0.15)) if rng.random() < rc["psf_ring_prob"] else 0.0
    # magnification: domain diameter in PSF FWHM -> zoom
    d = float(overrides.pop("d_fwhm", log_uniform(rng, *m["d_fwhm"])))
    R = (p.H + 2 * p.margin) * hr
    z = d * FWHM * p.sigma * hr / m["ref_diameter"]
    z_min = max(R / S, R / S * math.sqrt(m["n_domains"] / rc["max_domains"]))
    p.zoom = float(max(z, z_min * 1.001))
    span = R / p.zoom
    p.y0, p.x0 = (float(v) for v in rng.uniform(0, S - span, 2))
    if m["geometry_kind"] in ("isolated", "points") and scene.n_domains > 0:
        # sparse scenes: make sure the crop contains at least one emitter
        if len(scene.points):
            ay, ax = scene.points[int(rng.integers(len(scene.points)))]
        else:
            ys, xs = np.nonzero(scene.labels[::4, ::4])
            j = int(rng.integers(len(ys))) if len(ys) else 0
            ay, ax = (ys[j] * 4, xs[j] * 4) if len(ys) else (S / 2, S / 2)
        core = p.H * hr / p.zoom                      # crop size without margin, scene px
        off = p.margin * hr / p.zoom
        p.y0 = float(np.clip(ay - off - rng.uniform(0.1, 0.9) * core, 0, S - span))
        p.x0 = float(np.clip(ax - off - rng.uniform(0.1, 0.9) * core, 0, S - span))
    p.flip_y, p.flip_x, p.transpose = (bool(v) for v in rng.random(3) < 0.5)
    p.fsnr_target = float(overrides.pop("fsnr", log_uniform(rng, *m["fsnr"])))
    p.photon_level = float(log_uniform(rng, 5, 2000))
    p.emccd = bool(rng.random() < cam["emccd_prob"])
    p.offset = float(rng.uniform(*cam["offset_lin"]))
    p.gain = float(log_uniform(rng, *cam["gain"]))
    p.read_noise = float(rng.uniform(0.05, 1.0) if p.emccd else rng.uniform(*cam["read_noise_lin"]))
    p.hot_rate = float(log_uniform(rng, *cam["hot_pixel_rate"])) if rng.random() < 0.3 else 0.0
    p.full_well = float(cam["full_well"])
    p.bg_level = float(rng.uniform(*rc["background_lin"]))
    p.bg_poly = tuple(float(v) for v in rng.normal(0, 0.15, 5))
    if rng.random() < rc["oof_prob"]:
        p.oof_frac, p.oof_sigma = float(rng.uniform(*rc["oof_frac_lin"])), float(rng.uniform(4, 8))
    if rng.random() < rc["global_drift_prob"]:
        p.global_drift = float(rng.uniform(*rc["global_drift_lin"]))
    if rng.random() < rc["lateral_drift_prob"]:
        p.lateral_drift = float(rng.uniform(*rc["lateral_drift_lin"]))
    if m["geometry_kind"] == "film":
        p.boundary_dim = float(rng.uniform(*rc["boundary_dim_lin"]))
    p.ignore_rho, p.ignore_min_fwhm = rc["ignore_rho"], rc["ignore_min_fwhm"]
    p.point_label_fwhm = rc.get("point_label_fwhm", 0.5)
    p.noise_seed = int(rng.integers(0, 2 ** 31 - 1))
    for k, v in overrides.items():
        setattr(p, k, v)
    return p


# ---------------------------------------------------------------------------------------------
def _gauss_kernel(sigma: float, device) -> torch.Tensor:
    r = max(1, int(math.ceil(3.5 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(x: torch.Tensor, sy: float, sx: float) -> torch.Tensor:
    """Separable Gaussian blur of (K, H, W), zero padding, kernels normalised to 1."""
    ky, kx = _gauss_kernel(sy, x.device), _gauss_kernel(sx, x.device)
    x = x.unsqueeze(1)
    x = F.conv2d(x, ky.view(1, 1, -1, 1), padding=(len(ky) // 2, 0))
    x = F.conv2d(x, kx.view(1, 1, 1, -1), padding=(0, len(kx) // 2))
    return x.squeeze(1)


def _smooth_walk(rng: np.random.Generator, T: int, dims: int = 1) -> np.ndarray:
    """Slow random walk, zero-mean, max |value| = 1, shape (T, dims)."""
    w = np.cumsum(rng.standard_normal((T, dims)), 0)
    k = max(1, T // 20)
    ker = np.ones(k) / k
    w = np.stack([np.convolve(np.pad(w[:, i], (k, k), mode="edge"), ker, mode="same")[k:-k]
                  for i in range(dims)], 1)
    w = w - w.mean(0)
    return w / (np.abs(w).max() + 1e-9)


def _scene_labels(scene: Scene, device) -> torch.Tensor:
    cache = scene.__dict__.setdefault("_lab_cache", {})
    key = str(device)
    if key not in cache:
        cache.clear()
        cache[key] = torch.as_tensor(scene.labels.astype(np.int64), device=device)
    return cache[key]


def _corr_hr(lab: torch.Tensor, pad: int, corr_idx: torch.Tensor, C: torch.Tensor,
             strip: int = 96) -> torch.Tensor:
    """Analytic 8-neighbour Pearson map of the noise-free movie seen with a narrow PSF.

    lab       (Hp, Wp) local labels of the padded hi-res crop (0 = background)
    corr_idx  (K+1,) row of C for each local label, -1 if the domain does not fluctuate
    C         (Kf, Kf) covariance of the (blinking-only) domain traces
    """
    Hp, Wp = lab.shape
    dev = lab.device
    out = torch.zeros(Hp, Wp, device=dev)
    k1 = _gauss_kernel(0.5, dev)
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    ext = 2
    for a in range(pad, Hp - pad, strip):
        b = min(a + strip, Hp - pad)
        ra, rb = a - ext, b + ext
        sub = corr_idx[lab[ra:rb]]                                  # (h, Wp) rows of C or -1
        ids = torch.unique(sub)
        ids = ids[ids >= 0]
        if len(ids) == 0:
            continue
        loc = torch.full((C.shape[0],), -1, device=dev, dtype=torch.long)
        loc[ids] = torch.arange(len(ids), device=dev)
        sl = torch.where(sub >= 0, loc[sub.clamp(min=0)], torch.full_like(sub, -1))
        oh = torch.zeros(len(ids) + 1, rb - ra, Wp, device=dev)
        oh.scatter_(0, (sl + 1).unsqueeze(0), 1.0)
        f = oh[1:].unsqueeze(1)
        f = F.conv2d(f, k1.view(1, 1, -1, 1), padding=(len(k1) // 2, 0))
        f = F.conv2d(f, k1.view(1, 1, 1, -1), padding=(0, len(k1) // 2)).squeeze(1)
        g = torch.einsum("kl,lhw->khw", C[ids][:, ids], f)
        var = (f * g).sum(0)
        acc = torch.zeros_like(var)
        for dy, dx in shifts:
            cov = (f * torch.roll(g, (dy, dx), (1, 2))).sum(0)
            den = torch.sqrt(var * torch.roll(var, (dy, dx), (0, 1)))
            acc += torch.where(den > 1e-12, cov / den.clamp(min=1e-12), torch.zeros_like(cov))
        out[a:b] = (acc / 8.0)[ext:ext + (b - a)]
    return out[pad:-pad, pad:-pad].clamp(-1, 1)


@torch.no_grad()
def render(scene: Scene, p: RenderParams, cfg: dict, device: str | torch.device = "cpu",
           noise: bool = True, gt: str = "full") -> Sample:
    """Render one sample. gt: 'full' | 'basic' (no corr_hr) | 'none'."""
    dev = torch.device(device)
    hr = int(cfg["hr_factor"])
    f2 = hr // 2                                   # hi-res -> 2x grid pooling factor
    tb, m, H, T = scene.table, p.margin, p.H, p.T
    S, osf = scene.meta["size"], scene.meta["oversample"]
    R = (H + 2 * m) * hr
    rng = np.random.default_rng(p.noise_seed)
    gen = torch.Generator(device=dev).manual_seed(p.noise_seed)

    _tick("start", dev)
    # ---- labels of the rendered region (hi-res) ------------------------------------------------
    u = torch.arange(R, device=dev, dtype=torch.float32)
    sy = torch.floor(p.y0 + ((R - 1 - u if p.flip_y else u) + 0.5) / p.zoom).long().clamp(0, S - 1)
    sx = torch.floor(p.x0 + ((R - 1 - u if p.flip_x else u) + 0.5) / p.zoom).long().clamp(0, S - 1)
    lab_g = _scene_labels(scene, dev)[sy[:, None], sx[None, :]]
    if p.transpose:
        lab_g = lab_g.T
    present = torch.unique(lab_g)
    present = present[present > 0]
    n_lab = len(present)
    lut = torch.zeros(int(scene.labels.max()) + 1, dtype=torch.long, device=dev)
    lut[present] = torch.arange(1, n_lab + 1, device=dev)
    lab = lut[lab_g]                               # local labels 0..n_lab

    # point emitters inside the region
    n_lab_scene = scene.n_domains - len(scene.points)
    if len(scene.points):
        py = (torch.as_tensor(scene.points[:, 0], device=dev) - p.y0) * p.zoom
        px = (torch.as_tensor(scene.points[:, 1], device=dev) - p.x0) * p.zoom
        if p.flip_y:
            py = R - py
        if p.flip_x:
            px = R - px
        if p.transpose:
            py, px = px, py
        inside = (py >= 0) & (py < R) & (px >= 0) & (px < R)
        pidx = torch.nonzero(inside).squeeze(1)
        py, px = py[pidx], px[pidx]
    else:
        pidx = torch.zeros(0, dtype=torch.long, device=dev)
        py = px = torch.zeros(0, device=dev)
    n_pt = len(pidx)
    K = n_lab + n_pt
    dom = torch.cat([present - 1, pidx + n_lab_scene]).cpu().numpy()     # scene table rows

    kind = torch.as_tensor(tb["kind"][dom].astype(np.int64), device=dev)
    is_point = torch.as_tensor(tb["is_point"][dom], device=dev)

    _tick("labels", dev)
    # ---- footprints ------------------------------------------------------------------------------
    R2 = R // f2
    Hm = H + 2 * m
    if K > 0:
        cov = torch.zeros(K * R2 * R2, device=dev)
        if n_lab:
            w = torch.ones(R, R, device=dev)
            if p.boundary_dim > 0:
                b = torch.zeros(R, R, dtype=torch.bool, device=dev)
                dv, dh = lab[:-1] != lab[1:], lab[:, :-1] != lab[:, 1:]
                b[:-1] |= dv; b[1:] |= dv; b[:, :-1] |= dh; b[:, 1:] |= dh
                w = w - p.boundary_dim * b
            r2 = torch.arange(R, device=dev) // f2
            pix = r2[:, None] * R2 + r2[None, :]
            sel = lab > 0
            cov.scatter_add_(0, ((lab[sel] - 1) * (R2 * R2) + pix[sel]), w[sel] / (f2 * f2))
        if n_pt:
            e_pt = 2 * math.pi * p.sigma ** 2 * (hr / f2) ** 2            # peak ~ 1 after the PSF
            ty, tx = py / f2 - 0.5, px / f2 - 0.5
            iy, ix = torch.floor(ty), torch.floor(tx)
            fy, fx = ty - iy, tx - ix
            kk = torch.arange(n_lab, K, device=dev)
            for oy, wy in ((0, 1 - fy), (1, fy)):
                for ox, wx in ((0, 1 - fx), (1, fx)):
                    yy = (iy + oy).long().clamp(0, R2 - 1)
                    xx = (ix + ox).long().clamp(0, R2 - 1)
                    cov.scatter_add_(0, kk * (R2 * R2) + yy * R2 + xx, wy * wx * e_pt)
        cov = cov.view(K, R2, R2)
        # PSF blur: on the 2x grid for narrow PSFs, on the native grid otherwise (8x cheaper,
        # and accurate once sigma >= 1.6 native px). The wide ring component is always native.
        pool = hr // f2
        ey, ex = 1 + p.ellipticity, 1 - p.ellipticity
        if p.sigma < 1.6:
            Fn = F.avg_pool2d(_blur(cov, p.sigma * pool * ey, p.sigma * pool * ex).unsqueeze(1), pool).squeeze(1)
            cov = F.avg_pool2d(cov.unsqueeze(1), pool).squeeze(1) if p.ring_frac > 0 else None
        else:
            cov = F.avg_pool2d(cov.unsqueeze(1), pool).squeeze(1)
            Fn = _blur(cov, p.sigma * ey, p.sigma * ex)
        if p.ring_frac > 0:
            Fn = (1 - p.ring_frac) * Fn + p.ring_frac * _blur(cov, 2.5 * p.sigma, 2.5 * p.sigma)
        del cov
    else:
        Fn = torch.zeros(0, Hm, Hm, device=dev)
    Fc = Fn[:, m:m + H, m:m + H]

    _tick("footprints", dev)
    # ---- traces ------------------------------------------------------------------------------------
    n_sub = p.time_bin * osf
    s0, s1 = p.t0 * osf, p.t0 * osf + T * n_sub

    def q_of(rows: np.ndarray) -> torch.Tensor:
        na = torch.from_numpy(scene.n_active[rows, s0:s1].astype(np.int16)).to(dev).float()
        eps = torch.as_tensor(tb["eps"][rows], device=dev)[:, None]
        return (1.0 / (1.0 + eps * na)).view(len(rows), T, n_sub).mean(-1)

    q = q_of(dom) if K else torch.zeros(0, T, device=dev)
    partner = tb["partner"][dom] if K else np.zeros(0, np.int64)
    has = partner >= 0
    if has.any():       # neighbour communication on standardised fluctuations (see scene.py)
        col = lambda name, rows: torch.as_tensor(tb[name][rows], device=dev)[:, None]
        wmix = col("mix_w", dom[has])
        hs = torch.as_tensor(has, device=dev)
        za = (q[hs] - col("q_mean", dom[has])) / col("q_std", dom[has])
        zb = (q_of(partner[has]) - col("q_mean", partner[has])) / col("q_std", partner[has])
        zm = ((1 - wmix) * za + wmix * zb) / torch.sqrt((1 - wmix) ** 2 + wmix ** 2)
        q[hs] = (col("q_mean", dom[has]) + col("q_std", dom[has]) * zm).clamp(min=0.01)
    tt = torch.linspace(0, 1, T, device=dev)[None, :]
    if K:
        env = 1 + torch.as_tensor(tb["env_type"][dom].astype(np.float32) * tb["env_A"][dom], device=dev)[:, None] \
            * (1 - torch.exp(-tt / torch.as_tensor(tb["env_tau"][dom], device=dev)[:, None]))
        trace = torch.as_tensor(tb["I0"][dom], device=dev)[:, None] * env * q      # (K, T)
    else:
        trace = torch.zeros(0, T, device=dev)
    g_t = torch.ones(T, device=dev)
    if p.global_drift > 0:
        g_t = 1 + p.global_drift * torch.as_tensor(_smooth_walk(rng, T)[:, 0], device=dev, dtype=torch.float32)

    _tick("traces", dev)
    # ---- noise-free movie ----------------------------------------------------------------------------
    tr_g = trace * g_t[None, :]
    V = (tr_g.T @ Fc.reshape(K, -1)).view(T, H, H) if K else torch.zeros(T, H, H, device=dev)
    if p.lateral_drift > 0 and K:
        d_t = torch.as_tensor(_smooth_walk(rng, T, 2) * (p.lateral_drift / 2), device=dev, dtype=torch.float32)
        gy, gx = torch.gradient(Fn, dim=(1, 2))
        gy, gx = gy[:, m:m + H, m:m + H].reshape(K, -1), gx[:, m:m + H, m:m + H].reshape(K, -1)
        V = V - ((tr_g * d_t[None, :, 0]).T @ gy).view(T, H, H) - ((tr_g * d_t[None, :, 1]).T @ gx).view(T, H, H)
        V.clamp_(min=0)
    if p.oof_frac > 0 and K:
        sw = min(p.oof_sigma * p.sigma, H / 4)
        r = int(math.ceil(3 * sw))
        haze = F.pad(V.unsqueeze(1), (r, r, r, r), mode="replicate")
        kw = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev, dtype=torch.float32) / sw) ** 2)
        kw /= kw.sum()
        haze = F.conv2d(F.conv2d(haze, kw.view(1, 1, -1, 1)), kw.view(1, 1, 1, -1)).squeeze(1)
        V = (1 - p.oof_frac) * V + p.oof_frac * haze
    sig_level = float(V.mean()) if K and float(V.mean()) > 0 else 1.0
    ax = torch.linspace(-1, 1, H, device=dev)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    c = p.bg_poly
    bg = (p.bg_level if K else 1.0) * sig_level * \
        (1 + c[0] * yy + c[1] * xx + c[2] * yy * xx + c[3] * yy ** 2 + c[4] * xx ** 2).clamp(min=0.2)
    total = V + bg[None] * g_t[:, None, None]

    _tick("movie", dev)
    # ---- brightness from the target fluctuation SNR -----------------------------------------------------
    excess = 2.0 if p.emccd else 1.0
    fl = (kind == FLUCT)
    mean_img = total.mean(0)
    fsnr = torch.zeros(K, device=dev)
    if K:
        peak, ppos = Fc.reshape(K, -1).max(1)
        sig = trace.std(1) * peak
        mloc = mean_img.reshape(-1)[ppos]
        use = fl & (peak > 0.05 * peak.max()) & (sig > 0)
    else:
        use = torch.zeros(0, dtype=torch.bool, device=dev)
    b_cap = p.full_well / float(total.max())
    if K and use.any():
        su, mu = sig[use].double(), mloc[use].double()
        lo, hi = math.log(1e-4), math.log(1e9)
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            B = math.exp(mid)
            med = float(torch.median(B * su / torch.sqrt(excess * B * mu + p.read_noise ** 2)))
            lo, hi = (mid, hi) if med < p.fsnr_target else (lo, mid)
        B = min(math.exp(hi), b_cap)
        fsnr = (B * sig / torch.sqrt(excess * B * mloc + p.read_noise ** 2)).float() * fl
    else:
        B = min(p.photon_level / float(total.mean()), b_cap)
    gain = min(p.gain, (60000.0 - p.offset) / (B * float(total.max()) * 1.3 + 6 * p.read_noise + 1))
    # real cameras never read 0: keep the offset at least 6 read-noise sigmas (in ADU) above zero
    offset = max(p.offset, 6.0 * p.read_noise * gain + 20.0)

    _tick("brightness", dev)
    # ---- camera ---------------------------------------------------------------------------------------------
    lam = total * B
    if noise:
        # shot noise: exact Poisson where lam is small, Gaussian approximation above 64 photons
        e = (lam + torch.sqrt(lam) * torch.randn(lam.shape, generator=gen, device=dev)).round()
        small = lam < 64
        if small.any():
            e[small] = torch.poisson(lam[small], generator=gen)
        if p.emccd:      # EM register: Gamma(n, 1) via Wilson-Hilferty -> excess noise factor sqrt(2)
            n = e.clamp(min=1)
            z = torch.randn(e.shape, generator=gen, device=dev)
            e = torch.where(e > 0, n * (1 - 1 / (9 * n) + z / (3 * torch.sqrt(n))) ** 3, e).clamp(min=0)
        adu = offset + gain * (e + p.read_noise * torch.randn(e.shape, generator=gen, device=dev))
        if p.hot_rate > 0:
            hot = torch.rand(H, H, generator=gen, device=dev) < p.hot_rate
            adu = adu + hot[None] * (200 + 4000 * torch.rand(H, H, generator=gen, device=dev))[None]
        video = adu.round().clamp(0, 65535).to(torch.uint16)
    else:
        video = (offset + gain * lam).float()

    _tick("camera", dev)
    meta = dict(asdict(p), **{f"scene_{k}": v for k, v in scene.meta.items()})
    meta.update(B=float(B), gain_used=float(gain), offset_used=float(offset), mean_photons=float(lam.mean()), n_local_domains=int(K),
                d_fwhm=float(p.zoom * scene.meta["ref_diameter"] / (hr * FWHM * p.sigma)), hr_factor=hr)
    if gt == "none":
        return Sample(video, {}, {}, meta)

    # ---- ground truth ---------------------------------------------------------------------------------------
    lab_all = lab.clone()
    if n_pt:        # point emitters are labelled as a disc of diameter `point_label_fwhm` x FWHM
        r_pt = 0.5 * p.point_label_fwhm * FWHM * p.sigma * hr
        o = torch.arange(-int(math.ceil(r_pt)), int(math.ceil(r_pt)) + 1, device=dev)
        oy, ox = (v.reshape(-1) for v in torch.meshgrid(o, o, indexing="ij"))
        yy, xx = py.long()[:, None] + oy[None, :], px.long()[:, None] + ox[None, :]
        ok = ((yy + 0.5 - py[:, None]) ** 2 + (xx + 0.5 - px[:, None]) ** 2 <= max(r_pt, 0.75) ** 2)             & (yy >= 0) & (yy < R) & (xx >= 0) & (xx < R)
        ids = torch.arange(n_lab + 1, K + 1, device=dev)[:, None].expand_as(yy)
        lab_all[yy[ok], xx[ok]] = ids[ok]
    c0, c1 = m * hr, (m + H) * hr
    lab_c = lab_all[c0:c1, c0:c1]

    rho = fsnr ** 2 / (1 + fsnr ** 2)
    area_nat = torch.as_tensor(tb["area"][dom], device=dev) * (p.zoom / hr) ** 2
    diam_fwhm = torch.sqrt(4 * area_nat / math.pi) / (FWHM * p.sigma)
    film = scene.meta["geometry_kind"] == "film"
    ignore = fl & ((rho < max(p.ignore_rho, 3.0 / math.sqrt(T))) |
                   ((diam_fwhm < p.ignore_min_fwhm) & ~is_point & film))
    visible = torch.zeros(K + 1, dtype=torch.bool, device=dev)
    visible[torch.unique(lab_c)] = True
    visible = visible[1:]

    inst_scene = torch.as_tensor(tb["instance_id"][dom], device=dev)
    good = fl & ~ignore & visible
    inst_local = torch.zeros(K, dtype=torch.long, device=dev)
    if good.any():
        _, inv = torch.unique(inst_scene[good], return_inverse=True)
        inst_local[good] = inv + 1
    inst_local[fl & ignore] = -1
    zero = torch.zeros(1, dtype=torch.long, device=dev)
    lut_inst = torch.cat([zero, inst_local])
    sem = torch.where(kind == FLUCT, 1, torch.where(kind == STATIC, 2, 0))
    sem[fl & ignore] = 255
    lut_sem = torch.cat([zero, sem])
    ntr = torch.log1p(torch.as_tensor(tb["n_traps"][dom].astype(np.float32), device=dev))
    ntr[~(fl & ~ignore)] = float("nan")
    lut_ntr = torch.cat([torch.full((1,), float("nan"), device=dev), ntr])

    # native maps by majority vote of the hi-res labels
    rr = torch.arange(H * hr, device=dev) // hr
    pixn = rr[:, None] * H + rr[None, :]
    counts = torch.zeros((K + 1) * H * H, device=dev)
    counts.scatter_add_(0, (lab_c * (H * H) + pixn).reshape(-1), torch.ones(lab_c.numel(), device=dev))
    counts = counts.view(K + 1, H, H)
    if n_pt:        # small discs must survive the majority vote: boost them and pin the centre pixel
        counts[n_lab + 1:] *= 2
        cyn, cxn = (py.long() - c0) // hr, (px.long() - c0) // hr
        inn = (cyn >= 0) & (cyn < H) & (cxn >= 0) & (cxn < H)
        counts[n_lab + 1 + torch.nonzero(inn).squeeze(1), cyn[inn], cxn[inn]] += hr * hr
    dom_nat = counts.argmax(0)
    ys = torch.arange(H, device=dev, dtype=torch.float32) + 0.5
    area_c = counts[1:].sum((1, 2))
    cy = (counts[1:].sum(2) * ys).sum(1) / area_c.clamp(min=1)
    cx = (counts[1:].sum(1) * ys).sum(1) / area_c.clamp(min=1)

    inst_hr = lut_inst[lab_c]
    a = inst_hr
    bnd = torch.zeros_like(a, dtype=torch.bool)
    dh = (a[:, :-1] != a[:, 1:]) & (torch.maximum(a[:, :-1], a[:, 1:]) > 0)
    dv = (a[:-1] != a[1:]) & (torch.maximum(a[:-1], a[1:]) > 0)
    bnd[:, :-1] |= dh
    bnd[:-1] |= dv
    instance = lut_inst[dom_nat]
    gtd = dict(instance=instance.to(torch.int16), instance_hr=inst_hr.to(torch.int16),
               semantic=lut_sem[dom_nat].to(torch.uint8), semantic_hr=lut_sem[lab_c].to(torch.uint8),
               boundary_hr=bnd, fg=instance > 0,
               ntraps_map=lut_ntr[dom_nat], ntraps_map_hr=lut_ntr[lab_c])

    _tick("gt_basic", dev)
    if gt == "full":
        cf = fl & visible
        if cf.any() and T > 2:
            corr_idx = torch.full((K + 1,), -1, dtype=torch.long, device=dev)
            corr_idx[1:][cf] = torch.arange(int(cf.sum()), device=dev)
            C = torch.cov(q[cf]).reshape(int(cf.sum()), -1)
            pad = 2
            gtd["corr_hr"] = _corr_hr(lab_all[c0 - pad:c1 + pad, c0 - pad:c1 + pad], pad, corr_idx, C)
        else:
            gtd["corr_hr"] = torch.zeros(H * hr, H * hr, device=dev)

    _tick("gt_corr", dev)
    v = visible.cpu().numpy()
    tn = lambda x: x.cpu().numpy()[v]
    domains = dict(scene_row=dom[v], kind=tn(kind), is_point=tn(is_point), instance=tn(inst_local),
                   ignore=tn(ignore), fsnr=tn(fsnr), rho=tn(rho), diam_fwhm=tn(diam_fwhm),
                   area_native=tn(area_c), cy=tn(cy), cx=tn(cx),
                   **{k: tb[k][dom][v] for k in ("n_traps", "eps", "tau_c", "duty", "I0", "mix_w", "pair_corr")})
    domains["trace"] = trace.cpu().numpy()[v] if K else np.zeros((0, T), np.float32)
    f_ok = domains["fsnr"][(domains["kind"] == FLUCT)]
    meta.update(n_instances=int(inst_local.max().clamp(min=0)) if K else 0,
                n_ignored=int((fl & ignore & visible).sum()) if K else 0,
                n_static=int(((kind == STATIC) & visible).sum()) if K else 0,
                fsnr_median=float(np.median(f_ok)) if len(f_ok) else 0.0)
    return Sample(video, gtd, domains, meta)
