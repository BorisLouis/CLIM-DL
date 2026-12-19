"""
Add this function to simulation/grain_PL_simulation.py
Place it after generate_noise_data() — all imports it needs are already
present at the top of that file.
"""

def generate_single_molecule_data(
    sim_options,          # TrainingDataSimulationOptions
    n_emitters: int = None,
    min_separation: float = 4.0,
):
    """
    Simulate isolated point-source emitters (single-molecule / sparse regime).

    Each emitter is a delta function at a random pixel position, convolved
    with the PSF. There are no grain boundaries or Voronoi tessellation.
    This covers:
      - Single-molecule imaging
      - Very sparse nanocrystal films where emitters don't touch
      - Any case where you want PSF-shaped blinking spots as the label unit

    The instance label map marks a 1-pixel disk around each emitter centre
    (the true sub-diffraction location, before PSF broadening).

    Parameters
    ----------
    sim_options    : TrainingDataSimulationOptions
                     Reuses noise, counts, blinker, PSF fields from the
                     existing options — no new class needed.
    n_emitters     : int or None
                     Number of emitters to place. If None, drawn uniformly
                     from [1, 15].
    min_separation : float
                     Minimum pixel distance between emitter centres.

    Returns
    -------
    video        : (T, H, W) torch.Tensor float32
    instance_map : (H, W)    torch.Tensor int64
                   0 = background, 1..N = emitter ID (3x3 disk at centre)
    """
    import random as _random
    import numpy as _np
    import torch as _torch
    from simulation.sim_intensity import SimulationParameters, simulate_intensity
    from data_utils.ccd_noise import simulate_ccd_noise

    grid_size   = sim_options.grid_size
    sample_rate = sim_options.sample_rate
    seconds     = _random.randint(sim_options.min_seconds, sim_options.max_seconds)
    n_frames    = seconds * sample_rate
    psf         = sim_options.psf

    if n_emitters is None:
        n_emitters = _random.randint(1, 15)

    noise_level = sim_options.min_noise + _random.random() * (
        sim_options.max_noise - sim_options.min_noise)
    blinker_transition = sim_options.min_blinker_transition + _random.random() * (
        sim_options.max_blinker_transition - sim_options.min_blinker_transition)
    av_blinkers = _random.randint(
        sim_options.min_blinkers_average, sim_options.max_blinkers_average)
    blinker_strength = sim_options.min_blinker_strength + _random.random() * (
        sim_options.max_blinker_strength - sim_options.min_blinker_strength)

    # --- Place emitters with a minimum separation constraint -----------------
    margin = int(3 * 2.5) + 2          # keep away from edges (PSF radius)
    positions = []
    max_attempts = 5000
    attempts = 0
    while len(positions) < n_emitters and attempts < max_attempts:
        attempts += 1
        x = _random.randint(margin, grid_size - margin - 1)
        y = _random.randint(margin, grid_size - margin - 1)
        if all(((x - px) ** 2 + (y - py) ** 2) ** 0.5 >= min_separation
               for px, py in positions):
            positions.append((x, y))

    n_placed = len(positions)
    if n_placed == 0:
        # Fallback: pure noise with empty label
        video, _ = generate_noise_data(sim_options)
        return video, _torch.zeros((grid_size, grid_size), dtype=_torch.long)

    # --- Simulate intensity traces ------------------------------------------
    base_intensities = _np.array([
        sim_options.min_base_counts + _random.random() * (
            sim_options.max_base_counts - sim_options.min_base_counts)
        for _ in range(n_placed)
    ])
    blinker_counts = _np.random.poisson(av_blinkers, n_placed)

    sim_params = SimulationParameters()
    sim_params.base_counts      = int(_np.mean(base_intensities))
    sim_params.int_mod          = 1.25
    sim_params.base_prob        = blinker_transition
    sim_params.n_frames         = n_frames
    sim_params.n_particles      = n_placed
    sim_params.quencher_strength = blinker_strength
    sim_params.sd_counts        = 0
    sim_params.sd_prob          = 0

    intensity_traces = simulate_intensity(sim_params, base_intensities, blinker_counts)
    # shape: (n_placed, n_frames)

    # --- Build video ---------------------------------------------------------
    simulated_video = _torch.zeros((n_frames, grid_size, grid_size))
    for t in range(n_frames):
        frame = _torch.zeros((grid_size, grid_size))
        for i, (x, y) in enumerate(positions):
            frame[x, y] += float(intensity_traces[i, t])
        simulated_video[t] = _torch.from_numpy(psf(frame))

    # --- CCD noise -----------------------------------------------------------
    hot_mult   = int(_random.random() * 15)
    hot_prob   = _random.random() * 0.004
    noise_abs  = noise_level * _torch.mean(simulated_video)
    simulated_video += simulate_ccd_noise(
        simulated_video.shape,
        mean_dark_current    = noise_abs,
        hot_pixel_multiplier = hot_mult,
        hot_pixel_prob       = hot_prob,
        use_torch            = True,
    )

    # --- Instance label map (3x3 disk around each emitter centre) -----------
    instance_map = _torch.zeros((grid_size, grid_size), dtype=_torch.long)
    for emitter_id, (x, y) in enumerate(positions, start=1):
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                nx, ny = x + dx, y + dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    instance_map[nx, ny] = emitter_id

    return simulated_video, instance_map
