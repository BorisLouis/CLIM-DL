import numpy as np
from enum import Enum

class SimulationType(Enum):
    BLINKING = 1

class SimulationParameters:
    base_counts = ...
    sd_counts = ...
    int_mod = ...
    sd_int_mod  = ...
    sd_prob   = ...
    n_particles = ...
    n_frames: int = ...
    n_blinkers: int = ...
    n_blinkers_av: int = None
    ### Constant in the PLQY function
    quencher_strength: float = ...
    max_envelope_amplitude: float = 0.0   # 0 = disabled
    envelope_type: np.ndarray = None
    p_on_to_off: float = ...   # probability trap deactivates (ON → OFF, stops quenching)
    p_off_to_on: float = ...   # probability trap activates (OFF → ON, starts quenching)
    
from scipy import signal

def bandpass(data, sample_rate, low=None, high=None):
    nyquist_f = sample_rate / 2

    filter_axis = len(data.shape) - 1

    if high:
        high_normal = high / nyquist_f

        b, a = signal.butter(5, high_normal, 'low', analog=False)
        filtered = signal.filtfilt(b, a, data, axis=filter_axis)

    if low:
        low_normal = low / nyquist_f

        b, a = signal.butter(5, low_normal, 'high', analog=False)
        filtered = signal.filtfilt(b, a, filtered, axis=filter_axis)

    return filtered



def simulate_intensity(parameters: SimulationParameters, base_intensity: np.ndarray | None = None, blinker_counts: list[int] | None = None):
        ## Check if the user gave a list of blinker counts
        if not blinker_counts is None:
            assert len(blinker_counts) == parameters.n_particles, "Length of blinker counts array must be the same as the number of particles"
            max_blinker_count = np.max(blinker_counts)
            blinker_mask = np.zeros((parameters.n_particles, max_blinker_count), dtype=np.int32)
            for i in range(parameters.n_particles):
                blinker_mask[i, :blinker_counts[i]] = 1

            
        else:
            max_blinker_count = parameters.n_blinkers    
            blinker_mask = np.ones((parameters.n_particles, max_blinker_count), dtype=np.int32)

        #transition_prob = parameters.base_prob 
        ### Intensity array for all frames and particles, initially filled with a random number < 1
        #blinkers = (np.random.random((parameters.n_particles, max_blinker_count, parameters.n_frames)) <= transition_prob) * 1 

        ## Initial 50/50 chance of starting off as ON or OFF ==> This consider both switching rate to be equal
        #blinkers[:, :, 0] = ((np.random.random((parameters.n_particles, max_blinker_count)) > 0.5 ) * 1).astype(dtype=np.uint32)    
        
        p_on  = parameters.p_on_to_off   # trap deactivates
        p_off = parameters.p_off_to_on   # trap activates

        # Initial state drawn from equilibrium distribution
        p_active_eq = p_off / (p_on + p_off)
        blinkers = np.zeros((parameters.n_particles, max_blinker_count, parameters.n_frames), dtype=np.int32)
        blinkers[:, :, 0] = (np.random.random((parameters.n_particles, max_blinker_count)) < p_active_eq).astype(np.int32)

        
        # Each frame: switch probability depends on current state
        for f in range(1, parameters.n_frames):
            current = blinkers[:, :, f - 1]
            roll = np.random.random((parameters.n_particles, max_blinker_count))
            switch = np.where(current == 1, roll < p_on, roll < p_off)
            blinkers[:, :, f] = np.where(switch, 1 - current, current)


        if not base_intensity is None:
            assert len(base_intensity) == parameters.n_particles, "Length of intensity array must be the same as the number of particles"
            I0 = base_intensity.astype(np.uint32)
        else:
            I0 = np.uint32(parameters.base_counts)


        # apply mask across all frames — excess slots become 0 regardless of their state
        blinkers = blinkers * blinker_mask[:, :, None]
        ## Convert blinker ON/OFF array that contains only 0, 1 to actual counts
        ## In this representation:
        ## 0: means that the trap is ON and less PL counts will be produced
        ## 1: means thats the trap is   OFF and more PL counts will be produced
        active_blinkers = np.sum(blinkers, axis=1)
        intensity = I0.repeat(parameters.n_frames).reshape((parameters.n_particles, parameters.n_frames)) / (1 + parameters.quencher_strength * active_blinkers)
        

        if parameters.envelope_type is None or parameters.max_envelope_amplitude == 0.0:
            return np.astype(intensity, np.float32)

        # Multiplicative envelope per grain (bleaching or enhancement)
        # envelope_type: -1 = bleaching, 0 = none, 1 = enhancement, per particle
        t = np.arange(parameters.n_frames) / parameters.n_frames  # normalized time 0→1
        envelope_A = np.random.uniform(0, parameters.max_envelope_amplitude, parameters.n_particles)
        envelope_A = np.where(parameters.envelope_type == 0, 0.0, envelope_A)  # no envelope for type=0
        envelope_tau = np.random.uniform(0.1, 1.0, parameters.n_particles)
        envelope_sign = np.where(parameters.envelope_type == 1, 1, -1)[:, None]
        envelope = 1 + envelope_sign * envelope_A[:, None] * (1 - np.exp(-t[None, :] / envelope_tau[:, None]))

        intensity = intensity * envelope

        return np.astype(intensity, np.float32)