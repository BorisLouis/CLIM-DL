"""Stern-Volmer blinking: I(t) = I0 * env(t) / (1 + eps * n_active(t))   (paper Note S9).

Each domain has n identical, independent two-state traps. The number of active traps is then an
exact birth-death chain, so we never simulate single traps:
    n_active(t+1) = n_active(t) - Binomial(n_active, p_deact) + Binomial(n - n_active, p_act)
The chain runs at `oversample` sub-steps per frame (sub-frame integration is done at render time).
Switching is parametrised by correlation time tau_c (frames) and duty cycle d (fraction active):
    p_act + p_deact = 1 / tau_c,   p_act / (p_act + p_deact) = d
"""
from __future__ import annotations

import numpy as np


def switching_probabilities(tau_c: np.ndarray, duty: np.ndarray, oversample: int):
    rate = 1.0 - np.exp(-1.0 / (np.asarray(tau_c, float) * oversample))   # per sub-step
    return rate * duty, rate * (1.0 - duty)                                # p_act, p_deact


def simulate_n_active(n_traps: np.ndarray, tau_c: np.ndarray, duty: np.ndarray, n_steps: int,
                      oversample: int, rng: np.random.Generator) -> np.ndarray:
    """(K, n_steps) uint16 number of active (quenching) traps, started at equilibrium."""
    n = np.asarray(n_traps, np.int64)
    p_act, p_deact = switching_probabilities(tau_c, duty, oversample)
    out = np.zeros((len(n), n_steps), np.uint16)
    cur = rng.binomial(n, duty)
    out[:, 0] = cur
    for t in range(1, n_steps):
        cur = cur - rng.binomial(cur, p_deact) + rng.binomial(n - cur, p_act)
        out[:, t] = cur
    return out


def quantum_yield(n_active: np.ndarray, eps: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.asarray(eps, np.float32)[:, None] * n_active.astype(np.float32))


def bin_frames(x: np.ndarray, factor: int) -> np.ndarray:
    k, t = x.shape
    t2 = t // factor
    return x[:, : t2 * factor].reshape(k, t2, factor).mean(-1)
