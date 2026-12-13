"""Read a (T, H, W) movie from .spe (Princeton / Teledyne, version 2.x and 3.0) or .tif.

  from clim_dl.io_movie import read_movie
  v = read_movie("film.spe")            # float32 array (T, H, W), raw counts

Own minimal reader (the student's data_utils/spe.py is for spectra). SPE layout: 4100-byte header, then the
frames; v2 stores size / data type / frame count in the header, v3 in an XML footer.
"""
from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HEADER = 4100
V2_TYPES = {0: np.float32, 1: np.int32, 2: np.int16, 3: np.uint16, 5: np.float64, 6: np.uint8, 7: np.int8, 8: np.uint32}
V3_TYPES = {"MonochromeUnsigned16": np.uint16, "MonochromeUnsigned32": np.uint32, "MonochromeFloating32": np.float32,
            "MonochromeUnsigned8": np.uint8}


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def spe_info(path) -> dict:
    """dict(width, height, frames, dtype, stride, version) of an .spe file."""
    with open(path, "rb") as f:
        head = f.read(HEADER)
        version = struct.unpack_from("<f", head, 1992)[0]
        if version >= 3.0:
            foot = struct.unpack_from("<Q", head, 678)[0]
            f.seek(foot)
            root = ET.fromstring(f.read())
            block = frame = region = None
            for el in root.iter():
                if _local(el.tag) == "DataBlock":
                    if el.get("type") == "Frame":
                        frame = el
                    elif el.get("type") == "Region":
                        region = el
            if frame is None or region is None:
                raise ValueError(f"{path}: no Frame/Region block in the SPE footer")
            dt = V3_TYPES.get(frame.get("pixelFormat"))
            if dt is None:
                raise ValueError(f"{path}: pixel format {frame.get('pixelFormat')} not supported")
            w, h = int(region.get("width")), int(region.get("height"))
            stride = int(frame.get("stride") or w * h * np.dtype(dt).itemsize)
            return dict(width=w, height=h, frames=int(frame.get("count")), dtype=np.dtype(dt), stride=stride, version=version)
        dtype = struct.unpack_from("<h", head, 108)[0]
        w, h = struct.unpack_from("<H", head, 42)[0], struct.unpack_from("<H", head, 656)[0]
        n = struct.unpack_from("<i", head, 1446)[0]
        if dtype not in V2_TYPES:
            raise ValueError(f"{path}: SPE data type {dtype} not supported")
        dt = np.dtype(V2_TYPES[dtype])
        return dict(width=w, height=h, frames=n, dtype=dt, stride=w * h * dt.itemsize, version=version)


def read_spe(path, frames: int | None = None) -> np.ndarray:
    i = spe_info(path)
    n = i["frames"] if frames is None else min(frames, i["frames"])
    w, h, dt, stride = i["width"], i["height"], i["dtype"], i["stride"]
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=HEADER, shape=(n, stride))
    out = np.empty((n, h, w), np.float32)
    for k in range(0, n, 256):                                      # chunks: no full-size temporary copies
        blk = np.ascontiguousarray(raw[k:k + 256, : w * h * dt.itemsize])
        out[k:k + 256] = blk.view(dt).reshape(-1, h, w)
    del raw
    return out


def read_movie(path, frames: int | None = None) -> np.ndarray:
    """(T, H, W) float32 from .spe or .tif/.tiff."""
    p = Path(path)
    if p.suffix.lower() == ".spe":
        return read_spe(p, frames)
    if re.match(r"\.tiff?$", p.suffix.lower()):
        import tifffile
        v = tifffile.imread(p)
        if v.ndim != 3:
            raise ValueError(f"{p.name}: expected a (T, H, W) stack, got shape {v.shape}")
        return (v[:frames] if frames else v).astype(np.float32)
    raise ValueError(f"{p.name}: only .spe and .tif files are supported")
