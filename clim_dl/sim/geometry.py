"""Hi-res scene geometry: label maps for films, crystals, shaped emitters and point emitters.

Every generator returns a `Geometry`: an integer label map (0 = background, 1..K = domains),
optional point emitters (sub-pixel scene coordinates, labelled K+1..K+Kp), a reference domain
diameter in scene pixels and an optional group id per domain (domains of one crystal).
Shapes are a port of the student's `_make_shape_mask` (simulation/grain_PL_simulation.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, zoom, binary_dilation
from scipy.spatial import cKDTree
from skimage.draw import polygon as draw_polygon


@dataclass
class Geometry:
    labels: np.ndarray                       # (S, S) uint16
    ref_diameter: float                      # typical domain diameter / spacing, scene px
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))  # (Kp, 2) y, x
    group: np.ndarray | None = None          # (K + Kp,) int, -1 = no group
    kind: str = "film"                       # film | isolated | points | empty

    @property
    def n_domains(self) -> int:
        return int(self.labels.max()) + len(self.points)


def _relabel(lab: np.ndarray) -> np.ndarray:
    u, inv = np.unique(lab, return_inverse=True)
    inv = inv.reshape(lab.shape)
    if u[0] != 0:
        inv = inv + 1
    return inv.astype(np.uint16)


def _smooth_field(S: int, corr_len: float, rng: np.random.Generator) -> np.ndarray:
    """Two smooth unit-variance random fields (2, S, S) with the given correlation length (px)."""
    n = max(8, int(np.ceil(S / max(corr_len, 4.0) * 4)))
    f = gaussian_filter(rng.standard_normal((2, n, n)), sigma=(0, 2, 2), mode="wrap")
    f /= f.std() + 1e-9
    return np.stack([zoom(f[i], S / n, order=1, mode="nearest")[:S, :S] for i in range(2)])


def voronoi_labels(S: int, n_domains: int, rng: np.random.Generator, lloyd_iters: int = 2,
                   size_sigma: float = 0.0, warp: float = 0.0, pad: float = 0.2) -> np.ndarray:
    """Space-filling Voronoi (or power diagram) tessellated on a padded domain, then cropped.

    lloyd_iters  Lloyd relaxations (0 = Poisson-Voronoi, broad sizes; 2-3 = regular grains).
    size_sigma   log-normal spread of grain radii (> 0 -> power diagram, CODE_AUDIT A11-safe).
    warp         amplitude of a smooth coordinate warp in units of the domain diameter
                 (curved boundaries).
    """
    n_tot = max(2, int(round(n_domains * (1 + 2 * pad) ** 2)))
    lo, hi = -pad * S, (1 + pad) * S
    seeds = rng.uniform(lo, hi, size=(n_tot, 2))
    d_ref = S / np.sqrt(max(n_domains, 1))

    if lloyd_iters > 0:
        g = 192
        ax = np.linspace(lo, hi, g)
        gy, gx = np.meshgrid(ax, ax, indexing="ij")
        gp = np.column_stack([gy.ravel(), gx.ravel()])
        for _ in range(lloyd_iters):
            _, idx = cKDTree(seeds).query(gp)
            cnt = np.bincount(idx, minlength=n_tot)
            cy = np.bincount(idx, weights=gp[:, 0], minlength=n_tot)
            cx = np.bincount(idx, weights=gp[:, 1], minlength=n_tot)
            ok = cnt > 0
            seeds[ok] = np.column_stack([cy[ok] / cnt[ok], cx[ok] / cnt[ok]])

    ax = np.arange(S, dtype=np.float64) + 0.5
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    if warp > 0:
        f = _smooth_field(S, 1.5 * d_ref, rng) * (warp * d_ref)
        yy, xx = yy + f[0], xx + f[1]
    q = np.column_stack([yy.ravel(), xx.ravel()])

    if size_sigma > 0:
        # power diagram through a 3-D lift: |x-s|^2 - w = |(x,0) - (s, sqrt(C-w))|^2 - C
        r = 0.5 * d_ref * rng.lognormal(0.0, size_sigma, n_tot)
        w = r ** 2
        z = np.sqrt(w.max() - w)
        tree = cKDTree(np.column_stack([seeds, z]))
        _, idx = tree.query(np.column_stack([q, np.zeros(len(q))]), workers=-1)
    else:
        _, idx = cKDTree(seeds).query(q, workers=-1)
    return _relabel(idx.reshape(S, S) + 1)


def film(S: int, n_domains: int, rng: np.random.Generator, irregular: bool = False) -> Geometry:
    if irregular:
        lab = voronoi_labels(S, n_domains, rng, lloyd_iters=int(rng.integers(0, 2)),
                             size_sigma=rng.uniform(0.25, 0.6), warp=rng.uniform(0.15, 0.4))
    else:
        lab = voronoi_labels(S, n_domains, rng, lloyd_iters=int(rng.integers(1, 4)),
                             warp=rng.uniform(0.0, 0.08))
    k = int(lab.max())
    return Geometry(lab, ref_diameter=S / np.sqrt(k), kind="film")


# ---------------------------------------------------------------------------------------------
# isolated emitters
# ---------------------------------------------------------------------------------------------
SHAPES = ("disc", "square", "rectangle", "hexagon", "triangle", "arbitrary")


def shape_vertices(shape: str, size: float, angle: float, rng: np.random.Generator) -> np.ndarray:
    """(N, 2) polygon vertices (dy, dx) around the origin; `size` is the radius / half-width."""
    if shape == "square":
        v = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * size
    elif shape == "rectangle":
        a = rng.uniform(2.0, 4.0)
        v = np.array([[-1, -a], [1, -a], [1, a], [-1, a]], float) * size / np.sqrt(a)
    elif shape == "hexagon":
        t = np.linspace(0, 2 * np.pi, 7)[:-1]
        v = size * np.column_stack([np.cos(t), np.sin(t)])
    elif shape == "triangle":
        t = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3])
        v = size * 1.3 * np.column_stack([np.cos(t), np.sin(t)])
    elif shape == "arbitrary":
        t = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(4, 8))))
        v = size * rng.uniform(0.6, 1.2, len(t))[:, None] * np.column_stack([np.cos(t), np.sin(t)])
    else:  # disc
        t = np.linspace(0, 2 * np.pi, 33)[:-1]
        v = size * np.column_stack([np.cos(t), np.sin(t)])
    c, s = np.cos(angle), np.sin(angle)
    return v @ np.array([[c, -s], [s, c]]).T


def shaped_emitters(S: int, n_emitters: int, rng: np.random.Generator, fill: float = 0.3,
                    size_spread: float = 0.25) -> Geometry:
    """Isolated nanocrystals with random shapes; `fill` = emitter diameter / mean spacing."""
    spacing = S / np.sqrt(n_emitters)
    r0 = 0.5 * fill * spacing
    lab = np.zeros((S, S), np.uint16)
    occ = np.zeros((S, S), bool)
    shapes = list(SHAPES) if rng.random() < 0.6 else [SHAPES[int(rng.integers(len(SHAPES)))]]
    k = 0
    for _ in range(n_emitters * 4):
        if k >= n_emitters:
            break
        r = max(1.0, r0 * rng.lognormal(0, size_spread))
        cy, cx = rng.uniform(0, S, 2)
        v = shape_vertices(shapes[int(rng.integers(len(shapes)))], r, rng.uniform(0, 2 * np.pi), rng)
        rr, cc = draw_polygon(cy + v[:, 0], cx + v[:, 1], shape=(S, S))
        if len(rr) == 0 or occ[rr, cc].any():
            continue
        k += 1
        lab[rr, cc] = k
        gap = max(1, int(0.15 * spacing))
        y0, y1, x0, x1 = max(rr.min() - gap, 0), rr.max() + gap + 1, max(cc.min() - gap, 0), cc.max() + gap + 1
        sub = lab[y0:y1, x0:x1] == k
        occ[y0:y1, x0:x1] |= binary_dilation(sub, iterations=gap)
    return Geometry(lab, ref_diameter=2 * r0, kind="isolated")


def point_emitters(S: int, n_points: int, rng: np.random.Generator) -> Geometry:
    pts = rng.uniform(0, S, size=(n_points, 2)).astype(np.float32)
    return Geometry(np.zeros((S, S), np.uint16), ref_diameter=S / np.sqrt(n_points), points=pts,
                    kind="points")


def single_crystal(S: int, n_crystals: int, rng: np.random.Generator) -> Geometry:
    """1-5 large domains, each optionally split into 2-4 sub-domains (same `group`)."""
    if n_crystals > 1 and rng.random() < 0.35:       # space-filling large grains
        lab = voronoi_labels(S, n_crystals, rng, lloyd_iters=1, warp=rng.uniform(0.05, 0.3), pad=0.5)
        base_group = np.arange(int(lab.max()))
        d_ref = S / np.sqrt(int(lab.max()))
        crystal = lab.copy()
    else:                                            # islands on a dark background
        crystal = np.zeros((S, S), np.uint16)
        cells = voronoi_labels(S, n_crystals, rng, lloyd_iters=2, pad=0.5) if n_crystals > 1 \
            else np.ones((S, S), np.uint16)
        yy, xx = np.mgrid[0:S, 0:S]
        d_ref = 0.0
        k = 0
        for c in range(1, int(cells.max()) + 1):
            m = cells == c
            if m.sum() < 0.02 * S * S:
                continue
            cy, cx = yy[m].mean(), xx[m].mean()
            r = 0.5 * np.sqrt(m.sum()) * rng.uniform(0.55, 0.9)
            t = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(5, 12))))
            rad = r * rng.uniform(0.7, 1.15, len(t))
            rr, cc = draw_polygon(cy + rad * np.sin(t), cx + rad * np.cos(t), shape=(S, S))
            keep = m[rr, cc]
            if keep.sum() == 0:
                continue
            k += 1
            crystal[rr[keep], cc[keep]] = k
            d_ref += 2 * r
        d_ref = d_ref / max(k, 1) if k else S / 2
        base_group = np.arange(int(crystal.max()))
        lab = crystal.copy()

    # sub-domains
    out = np.zeros_like(lab)
    groups = []
    nxt = 0
    for c in range(1, int(crystal.max()) + 1):
        m = crystal == c
        n_sub = int(rng.integers(2, 5)) if rng.random() < 0.5 else 1
        if n_sub == 1:
            nxt += 1
            out[m] = nxt
            groups.append(base_group[c - 1])
            continue
        ys, xs = np.nonzero(m)
        pick = rng.choice(len(ys), n_sub, replace=False)
        seeds = np.column_stack([ys[pick], xs[pick]]).astype(float)
        _, idx = cKDTree(seeds).query(np.column_stack([ys, xs]))
        for s in range(n_sub):
            sel = idx == s
            if sel.any():
                nxt += 1
                out[ys[sel], xs[sel]] = nxt
                groups.append(base_group[c - 1])
    return Geometry(out, ref_diameter=float(d_ref), group=np.array(groups, int), kind="isolated")


def empty(S: int) -> Geometry:
    return Geometry(np.zeros((S, S), np.uint16), ref_diameter=S / 8, kind="empty")


def adjacency_pairs(lab: np.ndarray) -> np.ndarray:
    """Unique (a, b), a < b, of 4-connected touching domains (labels > 0)."""
    pairs = []
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        if m.any():
            p = np.column_stack([a[m], b[m]]).astype(np.int64)
            p.sort(axis=1)
            pairs.append(np.unique(p, axis=0))
    if not pairs:
        return np.zeros((0, 2), np.int64)
    return np.unique(np.concatenate(pairs), axis=0)
