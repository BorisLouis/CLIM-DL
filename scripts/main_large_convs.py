# %% Settings (edit here)
import os
import sys
from pathlib import Path

os.environ.setdefault("CLIM_DATA_DIR", r"E:\Boris_CLIM\training_data")
sys.path.insert(0, str(Path(r"E:\Boris_CLIM\CLIM-DL\scripts")))

FOLDER = r"E:\Boris_CLIM\Perovskite film data\TCMH"# all .tif / .spe movies in this folder are processed
CROP = None                               # e.g. (0, 256, 0, 256) = rows 0-256, cols 0-256 (None = whole field)
FRAMES = 500                             # e.g. 500 = first 500 frames only
OUT = r"E:\Boris_CLIM\results\real_data\large_convs_A100"   # new folder: the a_4h results are not overwritten

testFrames = False

MOVIES = sorted(str(p) for p in Path(FOLDER).iterdir() if p.suffix.lower() in (".tif", ".tiff", ".spe"))
print(len(MOVIES), "movies:", [Path(m).name for m in MOVIES])

# %% Load the trained models (once; re-run only if you change the model names)
from try_on_movie import analyse, load_models

models = load_models(a=r"E:\Boris_CLIM\colab\First round\Trained models\2026-12-20_a_large_convs_A100_v1", b="a_4h")   # A = large_convs (A100); "none" skips a model

# %% Run on every movie in FOLDER
from clim_dl.io_movie import read_movie
from clim_dl.inference.quality import cluster_quality, plot_quality

for MOVIE in MOVIES:
    print("\n###", Path(MOVIE).name)
    res = analyse(MOVIE, models, OUT, CROP, FRAMES, classical=True, show=True)
    print(res["info"])

    # Cluster-map quality without ground truth (model A, threshold + label clusters)
    v = read_movie(MOVIE, FRAMES)
    if CROP:
        y0, y1, x0, x1 = CROP
        v = v[:, y0:y1, x0:x1]
    q = cluster_quality(v, res["A"], neighbour_labels=res["A_ws"])         # options: gap=6 (touching distance, x4 px), detrend=200 (frames)
    plot_quality(q, Path(MOVIE).stem, path=Path(OUT) / f"{Path(MOVIE).stem}_quality.png", show=True)
    q["clusters"].to_csv(Path(OUT) / f"{Path(MOVIE).stem}_quality_clusters.csv", index=False)
    print(q["clusters"][["silhouette", "r_own", "neigh_corr_mean", "neigh_corr_max"]].describe().round(2))

    if testFrames:
        # Frame-count test: model A on the first N frames, one row per N
        import matplotlib.pyplot as plt
        from clim_dl.viz import _stretch, instance_rgb

        N_FRAMES = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 6000]   # values above the movie length just use the whole movie
        models_A = dict(models, B=None)                    # model A only

        fig, ax = plt.subplots(len(N_FRAMES), 4, figsize=(13, 3.3 * len(N_FRAMES)), squeeze=False)
        for r, n in enumerate(N_FRAMES):
            res_n = analyse(MOVIE, models_A, None, CROP, n, classical=False, show=False)   # out_dir=None: saves nothing
            print(n, res_n["info"])
            panels = [(_stretch(res_n["mean"]), dict(cmap="gray"), f"mean, first {n} frames"),
                      (res_n["boundary"], dict(cmap="gray", vmin=0, vmax=1), "A boundary (x4)"),
                      (instance_rgb(res_n["A"]), {}, f"A threshold + label ({int(res_n['A'].max())})"),
                      (instance_rgb(res_n["A_ws"]), {}, f"A + watershed ({int(res_n['A_ws'].max())})")]
            for c, (im, kw, t) in enumerate(panels):
                ax[r, c].imshow(im, **kw); ax[r, c].set_title(t, fontsize=9)
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        fig.tight_layout()
        out_png = Path(OUT) / f"{Path(MOVIE).stem}_frames_test.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=90)
        plt.show()
        print("saved", out_png)