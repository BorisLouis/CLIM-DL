"""CLIM-DL: deep-learning Correlation Clustering Imaging.

Based on CLIM (Louis et al., Adv. Mater. 37, 2413126, 2025). The classical CLIM
code is under a non-commercial academic licence; logic ported from it keeps that notice.
"""
import os
from pathlib import Path

__version__ = "0.1.0"


def data_dir() -> Path:
    """Root for datasets/checkpoints, taken from the CLIM_DATA_DIR environment variable."""
    d = os.environ.get("CLIM_DATA_DIR")
    if not d:
        raise RuntimeError("Set the CLIM_DATA_DIR environment variable (datasets/checkpoints root).")
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p
