# %% Settings (edit here)
import os
import sys
from pathlib import Path

os.environ.setdefault("CLIM_DATA_DIR", r"E:\Boris_CLIM\training_data")
sys.path.insert(0, str(Path(r"E:\Boris_CLIM\CLIM-DL\scripts")))

MOVIE = r"C:\Users\u0109615\OneDrive - KU Leuven\ToShare\Arne\Smallest grain\place2 485nm 50ms excod3.3 emod0 6000 frms air no enhancement mv3.spe"    # .spe or .tif, shape (T, H, W)
CROP = None                               # e.g. (0, 256, 0, 256) = rows 0-256, cols 0-256 (None = whole field)
FRAMES = None                             # e.g. 500 = first 500 frames only
OUT = r"E:\Boris_CLIM\results\real_data"  # panel PNG and cluster maps are written here

# %% Load the trained models (once; re-run only if you change the model names)
from try_on_movie import analyse, load_models

models = load_models(a="a_4h", b="b_4h")          # use "none" to skip a model

# %% Run on the movie and show the result in the Plots pane
res = analyse(MOVIE, models, OUT, CROP, FRAMES, classical=True, show=True)
print(res["info"])

# res["A"], res["A_ws"] (x4 grid), res["B"] (camera grid) are integer cluster maps, res["boundary"] is the
# boundary probability, res["classical_corrmap"] the classical CLIM correlation map.
