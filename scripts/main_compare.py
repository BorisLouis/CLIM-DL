# Compare two model-A checkpoints on experimental movies (no ground truth). Spyder cells, like main.py.
#
# For every movie: run both models once, decode each with its own decoder settings, then
#   1. label-free quality of each cluster map (clim_dl.inference.quality.cluster_quality): pixel silhouette,
#      correlation of a cluster with its own mean trace (r_own) and with touching clusters (neigh_corr).
#      Better segmentation = higher silhouette / r_own, lower neighbour correlation.
#   2. agreement between the two maps (clim_dl.metrics.compare.compare_cluster_maps), clusters of the OLD
#      model as reference: matched fraction, centroid shift, area ratio new / old, split / merged / missed / extra.
# Outputs in OUT: <movie>_compare.png, <movie>_quality_<model>.csv, <movie>_match.csv, summary.csv.
# Inference only: nothing here trains or tunes on the experimental data (decoders were chosen on simulation).

# %% Settings (edit here)
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CLIM_DATA_DIR", r"E:\Boris_CLIM\training_data")
sys.path.insert(0, str(Path(r"E:\Boris_CLIM\CLIM-DL\scripts")))

FOLDER = r"E:\Boris_CLIM\Perovskite film data\MAPI"    # all .tif / .spe movies in this folder are processed
CROP = None                                            # e.g. (0, 256, 0, 256)
FRAMES = None                                          # e.g. 500 = first 500 frames only
OUT = r"E:\Boris_CLIM\results\real_data\compare_a4h_vs_large_convs"

CKPT = {"a_4h": r"E:\Boris_CLIM\training_data\runs\model_A\2026-11-17_a_4h\best.pt",
        "large_convs": r"E:\Boris_CLIM\colab\First round\Trained models\2026-12-20_a_large_convs_A100_v1\best.pt"}
SWEEP_BEST = Path(r"E:\Boris_CLIM\results\compare_round1\eval\val\best_settings.json")


def decoder_from_sweep(model_key: str) -> dict:
    """Best decoder of a model on the simulated validation set (scripts/compareModel.py)."""
    s = json.loads(SWEEP_BEST.read_text())[model_key]
    return dict(thr=s["thr"], fill={"none": False, "watershed": True, "seeded": "seeded"}[s["fill"]],
                min_size=int(s["min_size"]), rescue=False)


OLD_DECODER = dict(thr=0.5, fill=True, min_size=4, rescue=True)     # = "A_ws" of main.py (what you looked at before)
# (label, model, decoder). The FIRST one is the reference that the others are matched against.
VARIANTS = [("a_4h", "a_4h", OLD_DECODER),
            ("large_convs_old_decoder", "large_convs", OLD_DECODER),                         # same decoder: model effect only
            ("large_convs_sim_best", "large_convs", decoder_from_sweep("convlstm_large"))]   # thr 0.15 + watershed
for v_ in VARIANTS:
    print(v_[0], v_[2])

MOVIES = sorted(str(p) for p in Path(FOLDER).iterdir() if p.suffix.lower() in (".tif", ".tiff", ".spe"))
print(len(MOVIES), "movies:", [Path(m).name for m in MOVIES])

# %% Load both models (once)
import numpy as np
import pandas as pd
import tifffile
import torch

from clim_dl.models import ClimNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"
models = {k: ClimNet.load(p, DEV).eval() for k, p in CKPT.items()}
print({k: f"{sum(p.numel() for p in m.parameters()) / 1e6:.2f} M params" for k, m in models.items()})

# %% Run on every movie
import matplotlib.pyplot as plt

from clim_dl.inference.quality import cluster_quality
from clim_dl.io_movie import read_movie
from clim_dl.metrics import boundaries_from_instances
from clim_dl.metrics.compare import compare_cluster_maps, decode, foreground
from clim_dl.viz import _stretch, instance_rgb
from try_on_movie import _run

Path(OUT).mkdir(parents=True, exist_ok=True)
summary = []
for MOVIE in MOVIES:
    name = Path(MOVIE).stem
    print("\n###", name)
    v = read_movie(MOVIE, FRAMES)
    if CROP:
        y0, y1, x0, x1 = CROP
        v = v[:, y0:y1, x0:x1]
    vt = torch.from_numpy(np.ascontiguousarray(v))
    maps, row = {}, dict(movie=name, T=v.shape[0], H=v.shape[1], W=v.shape[2])
    outs = {}
    for k in {m for _, m, _ in VARIANTS}:                    # each network runs once
        o, dt = _run(models[k], vt, DEV)
        prob = torch.sigmoid(o["boundary"][0, 0]).cpu().numpy()
        outs[k] = (foreground(o["semantic"][0].cpu().numpy(), prob.shape), prob)
        row[f"{k}_time_s"] = round(dt, 2)
        row[f"{k}_boundary_p50_on_fg"] = float(np.median(prob[outs[k][0]])) if outs[k][0].any() else np.nan
        tifffile.imwrite(Path(OUT) / f"{name}_{k}_boundary.tif", prob.astype(np.float32))
    for lbl, k, dec in VARIANTS:
        maps[lbl] = lab = decode(*outs[k], **dec)
        tifffile.imwrite(Path(OUT) / f"{name}_{lbl}.tif", lab.astype(np.int32))
        q = cluster_quality(v, lab, neighbour_labels=lab)     # same rule for every map (filled maps: touching = adjacent)
        c = q["clusters"]
        c.to_csv(Path(OUT) / f"{name}_quality_{lbl}.csv", index=False)
        area = np.bincount(lab.ravel())[1:] / 16
        row.update({f"{lbl}_{q_}": x for q_, x in dict(
            n_clusters=int(lab.max()), silhouette=c["silhouette"].median(), r_own=c["r_own"].median(),
            neigh_corr=c["neigh_corr_mean"].median(), median_area_px2=float(np.median(area)) if len(area) else np.nan,
            largest_cluster_frac=float(area.max() / max(area.sum(), 1e-9)) if len(area) else np.nan).items()})
    ref = VARIANTS[0][0]
    agrees = {}
    for lbl, _, _ in VARIANTS[1:]:
        s_, df = compare_cluster_maps(maps[ref], maps[lbl])
        df.to_csv(Path(OUT) / f"{name}_match_{ref}_vs_{lbl}.csv", index=False)
        row.update({f"agree_{lbl}_{q_}": x for q_, x in s_.items()})
        agrees[lbl] = s_
    summary.append(row)
    print(pd.Series({k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()}).to_string())

    # figure: mean | every variant | boundaries of the reference (red) and each other variant (cyan) on the mean
    mean = _stretch(v.mean(0))
    hr = maps[ref].shape[0] // v.shape[1]
    big = np.kron(mean, np.ones((hr, hr)))
    panels = [(mean, dict(cmap="gray"), "mean image")]
    panels += [(instance_rgb(maps[l]), {}, f"{l} ({int(maps[l].max())})") for l, _, _ in VARIANTS]
    for lbl, _, _ in VARIANTS[1:]:
        ov = np.dstack([big] * 3)
        ov[boundaries_from_instances(maps[ref])] = (1, 0.2, 0.2)
        ov[boundaries_from_instances(maps[lbl])] = (0.2, 0.9, 1)
        panels.append((ov, {}, f"red {ref} / cyan {lbl}\nmatched {agrees[lbl]['frac_matched']:.0%}, "
                               f"merged {agrees[lbl]['frac_merged']:.0%}, split {agrees[lbl]['frac_split']:.0%}"))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8))
    for a, (im, kw, t) in zip(ax, panels):
        a.imshow(im, **kw); a.set_title(t, fontsize=7); a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(Path(OUT) / f"{name}_compare.png", dpi=90)
    plt.show()

summary = pd.DataFrame(summary)
summary.to_csv(Path(OUT) / "summary.csv", index=False)
print(summary.T.to_string())
