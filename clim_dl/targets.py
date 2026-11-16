"""Training targets per output head, built from the ground truth of a rendered batch.

Head        Resolution   Target
semantic    native       0 background, 1 fluctuating domain, 2 static emitter, 255 ignore
boundary    hi-res       1-px instance boundaries softened by a Gaussian (peak 1), + validity mask
corr_sr     hi-res       noise-free, blinking-only 8-neighbour correlation map, + validity mask
ntraps      native       log(1 + n_traps) on valid fluctuating domains, NaN elsewhere
instance    both         integer ids (0 background, -1 ignore); used by metrics and embeddings
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = 255


def _gauss2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    return F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))


def soft_boundary(boundary_hr: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """(B, Hh, Wh) bool -> (B, 1, Hh, Wh) float in [0, 1], equal to 1 on the boundary line."""
    b = boundary_hr.float().unsqueeze(1)
    if sigma <= 0:
        return b
    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
    peak = float(k[r] / k.sum())             # response of a straight 1-px line at its centre
    return torch.maximum((_gauss2d(b, sigma) / peak).clamp(0, 1), b)


def build_targets(batch: dict, boundary_sigma: float = 1.0, ignore_band: int = 2) -> dict:
    """batch: output of `clim_dl.data.dataset.collate` (tensors with a leading batch dimension)."""
    inst_hr = batch["instance_hr"].long()
    ign = (inst_hr < 0).float().unsqueeze(1)
    if ignore_band > 0:          # no boundary supervision on and right next to ignored domains
        ign = F.max_pool2d(ign, 2 * ignore_band + 1, stride=1, padding=ignore_band)
    t = dict(semantic=batch["semantic"].long(), semantic_hr=batch["semantic_hr"].long(),
             boundary=soft_boundary(batch["boundary_hr"], boundary_sigma),
             boundary_mask=(ign < 0.5),
             ntraps=batch["ntraps_map"].float(),
             instance=batch["instance"].long(), instance_hr=inst_hr)
    if "corr_hr" in batch:
        t["corr_sr"] = batch["corr_hr"].float().unsqueeze(1)
        t["corr_mask"] = (batch["semantic_hr"] != IGNORE).unsqueeze(1)
    return t
