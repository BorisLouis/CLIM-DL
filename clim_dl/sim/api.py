"""Single entry point: simulate(config, rng) -> Sample."""
from __future__ import annotations

import numpy as np

from .render import Sample, render, sample_render_params
from .scene import choose_scenario, load_config, make_scene


def simulate(config: dict | None = None, rng: np.random.Generator | None = None,
             scenario: str | None = None, device: str = "cpu", noise: bool = True,
             gt: str = "full", **render_overrides) -> Sample:
    """Draw a scenario, build a scene, sample rendering parameters and render it.

    All randomness comes from `rng` (no global RNG). `render_overrides` fixes rendering
    parameters, e.g. H=64, T=30, sigma=1.3, fsnr=10.
    """
    config = config or load_config()
    rng = rng or np.random.default_rng()
    scenario = scenario or choose_scenario(config, rng)
    scene = make_scene(config, scenario, rng)
    params = sample_render_params(scene, config, rng, **render_overrides)
    return render(scene, params, config, device=device, noise=noise, gt=gt)
