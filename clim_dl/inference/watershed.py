"""Non-learned post-processing: boundaries (or a correlation map) -> instance map."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label
from skimage.feature import peak_local_max
from skimage.morphology import h_maxima
from skimage.segmentation import watershed


def instances_from_boundary(fg: np.ndarray, boundary: np.ndarray, thr: float = 0.5, min_size: int = 4,
                            fill: bool | str = False, h_min: float = 2.0, rescue: bool = False) -> np.ndarray:
    """Numbered cluster map from a boundary map, like CLIM's `corrMask`.

    Default (fill=False): threshold the boundary, invert it inside the foreground and label the
    connected pieces (scipy's `label` is MATLAB's `bwlabel`, 4-connected). Boundary pixels stay 0.
    fill=True additionally assigns the boundary pixels to the neighbouring cluster by a watershed.
    fill="seeded": seeds are the maxima of the distance to the nearest boundary that stand out by
    at least `h_min` px, then a watershed on that distance. This still separates two domains
    when the boundary between them has a gap. Boundary pixels stay 0, as in the default.
    rescue=True: a connected foreground region in which no cluster survives (an isolated emitter so
    small that the boundary covers it completely) becomes one cluster.
    fg: bool mask, boundary: probability (or bool) on the same grid.
    """
    b = boundary.astype(np.float32)
    inside = fg & (b < thr)
    seeds, n = label(inside)
    if n == 0 and not rescue:
        return np.zeros(fg.shape, np.int32)
    if fill == "seeded" and n:
        dist = distance_transform_edt(inside).astype(np.float32)
        mk = label(h_maxima(dist, h_min))[0]                    # one seed per maximum that stands out by h_min px
        seeds = watershed(-dist, markers=mk, mask=inside)
        fill = False
    if min_size > 1:
        area = np.bincount(seeds.ravel())
        seeds[np.isin(seeds, np.nonzero(area < min_size)[0])] = 0
    out = watershed(b, markers=seeds, mask=fg) if (fill is True and n) else seeds
    if rescue:
        comp, nc = label(fg)
        if nc:
            area = np.bincount(comp.ravel(), minlength=nc + 1)
            used = np.zeros(nc + 1, bool)
            used[np.unique(comp[out > 0])] = True
            new = ~used & (area >= min_size)
            new[0] = False
            out = np.where(new[comp] & (out == 0), comp + out.max(), out)
    u, inv = np.unique(out, return_inverse=True)
    inv = inv.reshape(out.shape)
    return (inv if u[0] == 0 else inv + 1).astype(np.int32)


def corrmap_watershed(corr: np.ndarray, fg_thr: float = 0.3, smooth: float = 1.0, min_distance: int = 2) -> np.ndarray:
    """Training-free baseline: threshold the classical corrMap, seed at its local maxima, watershed.

    A simple stand-in for CLIM's seeded region growing (the faithful port is part of Step 3C).
    """
    c = gaussian_filter(np.nan_to_num(corr.astype(np.float32)), smooth)
    fg = c > fg_thr
    if not fg.any():
        return np.zeros(corr.shape, np.int32)
    peaks = peak_local_max(c, min_distance=min_distance, threshold_abs=fg_thr, labels=fg.astype(np.int32))
    markers = np.zeros(corr.shape, np.int32)
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)
    return watershed(-c, markers=markers, mask=fg).astype(np.int32)
