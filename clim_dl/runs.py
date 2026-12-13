"""Training-run folders.

Layout: CLIM_DATA_DIR/runs/<group>/<YYYY-MM-DD>_<name>/
  group = model_A | model_B (model B = has an embedding head); overfit runs go to <group>/dev;
  other studies use their own group (e.g. ntraps_ident).
A new run never overwrites an older one: a second run with the same name on the same day gets _v2, _v3, ...
Scripts take the short run name (e.g. "a_4h") and find the newest folder that ends with it;
a dated name ("2026-11-17_a_4h") or a path relative to runs/ ("model_A/2026-11-17_a_4h") picks one exactly.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from . import data_dir


def runs_root() -> Path:
    return data_dir() / "runs"


def model_group(cfg: dict) -> str:
    return "model_B" if "embedding" in cfg.get("model", {}).get("heads", []) else "model_A"


def new_run_dir(name: str, group: str, date: str | None = None) -> Path:
    """Fresh folder runs/<group>/<date>_<name>[_vN] (not created)."""
    base = runs_root() / group / f"{date or time.strftime('%Y-%m-%d')}_{name}"
    p, k = base, 2
    while p.exists():
        p, k = base.with_name(f"{base.name}_v{k}"), k + 1
    return p


def _is_run(p: Path) -> bool:
    return p.is_dir() and any(f.is_file() for f in p.iterdir())


def find_run(name: str | Path) -> Path | None:
    """Folder of run `name` (newest match), or None."""
    p = Path(name)
    if p.is_absolute():
        return p if _is_run(p) else None
    root = runs_root()
    if _is_run(root / p):
        return root / p
    pat = re.compile(rf"^(\d{{4}}-\d{{2}}-\d{{2}}_)?{re.escape(p.name)}(_v\d+)?$")
    hits = [d for d in root.rglob(f"*{p.name}*") if pat.match(d.name) and _is_run(d)
            and (len(p.parts) == 1 or d.relative_to(root).as_posix().endswith(p.as_posix()))]
    vnum = lambda d: int(m.group(1)) if (m := re.search(r"_v(\d+)$", d.name)) else 1
    return max(hits, key=lambda d: (d.name[:10], vnum(d))) if hits else None


def run_dir(name: str | Path) -> Path:
    d = find_run(name)
    if d is None:
        raise FileNotFoundError(f"no run '{name}' under {runs_root()}")
    return d
