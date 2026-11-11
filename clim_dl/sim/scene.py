"""Scene = hi-res label map + per-domain trap traces + per-domain table (small, stored on disk).

Everything that depends on the microscope (PSF, magnification, noise, frame count) is applied
later by `clim_dl.sim.render`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from . import geometry as geo
from .blinking import bin_frames, quantum_yield, simulate_n_active

FLUCT, STATIC, HOLE = 0, 1, 2
SCENE_VERSION = 1
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "scenarios.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_uniform(rng, lo, hi, size=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


@dataclass
class Scene:
    labels: np.ndarray      # (S, S) uint16, 0 = background, k = domain k (table row k-1)
    points: np.ndarray      # (Kp, 2) float32 scene coords (y, x) of point emitters (last Kp rows)
    n_active: np.ndarray    # (K, n_frames * oversample) uint16 active traps
    table: dict             # per-domain arrays, length K
    meta: dict

    @property
    def n_domains(self) -> int:
        return self.n_active.shape[0]

    def save(self, path: str | Path) -> None:
        arrs = {f"t_{k}": v for k, v in self.table.items()}
        np.savez_compressed(path, labels=self.labels, points=self.points, n_active=self.n_active,
                            meta=np.array(json.dumps(self.meta)), **arrs)

    @staticmethod
    def load(path: str | Path) -> "Scene":
        with np.load(path, allow_pickle=False) as z:
            table = {k[2:]: z[k] for k in z.files if k.startswith("t_")}
            return Scene(z["labels"], z["points"], z["n_active"], table, json.loads(str(z["meta"])))


def choose_scenario(cfg: dict, rng: np.random.Generator) -> str:
    names = list(cfg["scenarios"])
    w = np.array([cfg["scenarios"][n]["weight"] for n in names], float)
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def _union_find(n: int, pairs) -> np.ndarray:
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def make_scene(cfg: dict, scenario: str, rng: np.random.Generator, seed: int | None = None) -> Scene:
    sc, bl = cfg["scenarios"][scenario], cfg["blinking"]
    S, T, osf = cfg["scene"]["size"], cfg["scene"]["n_frames"], cfg["scene"]["oversample"]
    n_target = int(round(log_uniform(rng, *sc["n_domains"])))
    gtype = sc["geometry"]
    if gtype == "film":
        g = geo.film(S, n_target, rng)
    elif gtype == "film_irregular":
        g = geo.film(S, n_target, rng, irregular=True)
    elif gtype == "single_crystal":
        g = geo.single_crystal(S, n_target, rng)
    elif gtype == "shaped":
        g = geo.shaped_emitters(S, n_target, rng, fill=rng.uniform(0.15, 0.6))
    elif gtype == "points":
        g = geo.point_emitters(S, n_target, rng)
    elif gtype == "empty":
        g = geo.empty(S)
    else:
        raise ValueError(f"unknown geometry {gtype}")

    K = g.n_domains
    n_lab = int(g.labels.max())
    area = np.zeros(K, np.float32)
    area[:n_lab] = np.bincount(g.labels.ravel(), minlength=n_lab + 1)[1:]
    is_point = np.zeros(K, bool)
    is_point[n_lab:] = True

    # --- which domains fluctuate --------------------------------------------------------------
    kind = np.full(K, FLUCT, np.int8)
    p_static = rng.uniform(*sc["static_prob_lin"])
    kind[rng.random(K) < p_static] = STATIC
    if g.kind == "film":
        kind[rng.random(K) < rng.uniform(*bl["hole_frac_lin"])] = HOLE
    fl = kind == FLUCT

    # --- blinking parameters --------------------------------------------------------------------
    hetero = bool(sc.get("hetero", True))
    n_draw = K if hetero else 1
    conc_mode = bool(hetero and g.kind == "film" and n_lab > 0 and rng.random() < 0.3)

    def draw(n):
        return (log_uniform(rng, *bl["lambda_traps"], n), log_uniform(rng, *bl["eps"], n),
                rng.uniform(*bl["duty_lin"], n))

    lam, eps, duty = draw(n_draw)
    if conc_mode:                    # trap number proportional to domain area
        lam = np.clip(float(log_uniform(rng, 3, 100)) * area / max(area[area > 0].mean(), 1.0), 1, 400)
    # amplitude floor: resample domains whose relative PL fluctuation would be below a_min
    # (they could never reach a useful fluctuation SNR); a fraction of "weak" domains is kept.
    a_min = float(log_uniform(rng, *sc.get("rel_amplitude_floor", bl["rel_amplitude_floor"])))
    weak = rng.random(n_draw) < (bl["weak_frac"] if hetero else 0.0)
    for _ in range(60):
        amp = eps * np.sqrt(lam * duty * (1 - duty)) / (1 + eps * lam * duty)
        bad = (amp < a_min) & ~weak
        if not bad.any():
            break
        l2, e2, d2 = draw(n_draw)
        if not conc_mode:
            lam = np.where(bad, l2, lam)
        eps, duty = np.where(bad, e2, eps), np.where(bad, d2, duty)
    tau = log_uniform(rng, *bl["tau_c"], n_draw)
    if not hetero:
        jit = lambda v, s: v * rng.lognormal(0, s, K)
        lam, eps, tau = jit(lam, 0.1), jit(eps, 0.1), jit(tau, 0.1)
        duty = np.clip(duty + rng.normal(0, 0.03, K), 0.05, 0.95)
    if sc.get("binary", False):      # single molecules: one strong quencher -> on/off
        n_traps = np.ones(K, np.int64)
        eps = log_uniform(rng, 3, 50, K)
    else:
        n_traps = np.maximum(rng.poisson(lam, K), 1)
    n_traps = np.where(fl, n_traps, 0)

    n_active = np.zeros((K, T * osf), np.uint16)
    if fl.any():
        n_active[fl] = simulate_n_active(n_traps[fl], tau[fl], duty[fl], T * osf, osf, rng)

    # --- neighbour communication and instance merging (Q5) --------------------------------------
    partner = np.full(K, -1, np.int64)
    mix_w = np.zeros(K, np.float32)
    cand = []
    if g.kind == "film" and n_lab > 1:
        pairs = geo.adjacency_pairs(g.labels) - 1
        frac = rng.uniform(*bl["comm_pair_frac_lin"]) if rng.random() < 0.5 else 0.0
        cand = [tuple(p) for p in pairs[rng.random(len(pairs)) < frac]]
        w_rng = bl["comm_w_lin"]
    elif g.group is not None and n_lab > 1:
        pairs = geo.adjacency_pairs(g.labels) - 1
        cand = [tuple(p) for p in pairs if g.group[p[0]] == g.group[p[1]] and rng.random() < 0.7]
        w_rng = [0.2, 0.7]
    for a, b in cand:
        if rng.random() < 0.5:
            a, b = b, a
        if fl[a] and fl[b] and partner[a] < 0 and partner[b] != a:
            partner[a], mix_w[a] = b, rng.uniform(*w_rng)

    instance_id = np.zeros(K, np.int64)
    pair_corr = np.zeros(K, np.float32)
    q_mean, q_std = np.ones(K, np.float32), np.ones(K, np.float32)
    if fl.any():
        # mixing acts on standardised fluctuations, so corr(a', b) = w / sqrt((1-w)^2 + w^2)
        q = bin_frames(quantum_yield(n_active, np.where(fl, eps, 0.0)), osf)
        q_mean, q_std = q.mean(1), np.maximum(q.std(1), 1e-6)
        has = partner >= 0
        zq = (q - q_mean[:, None]) / q_std[:, None]
        qm = zq.copy()
        w_ = mix_w[has, None]
        qm[has] = ((1 - w_) * zq[has] + w_ * zq[partner[has]]) / np.sqrt((1 - w_) ** 2 + w_ ** 2)
        merges = []
        for a in np.nonzero(has)[0]:
            # expected correlation of the pair; analytic, so slow traces cannot merge by chance
            c = float(mix_w[a] / np.sqrt((1 - mix_w[a]) ** 2 + mix_w[a] ** 2))
            pair_corr[a] = c
            if c >= bl["merge_corr"]:
                merges.append((a, partner[a]))
        root = _union_find(K, merges)
        _, inv = np.unique(root[fl], return_inverse=True)
        instance_id[fl] = inv + 1

    # --- brightness and slow envelopes ----------------------------------------------------------
    I0 = rng.lognormal(0, 0.4 if hetero else 0.1, K).astype(np.float32)
    I0[kind == HOLE] = 0.0
    env_type = np.zeros(K, np.int8)
    if rng.random() < bl["envelope_prob"]:
        sel = rng.random(K) < bl["envelope_domain_frac"]
        env_type[sel] = rng.choice([-1, 1], size=int(sel.sum()))
    env_A = rng.uniform(0, 0.5, K).astype(np.float32) * (env_type != 0)
    env_tau = rng.uniform(0.1, 1.0, K).astype(np.float32)

    table = dict(kind=kind, is_point=is_point, n_traps=n_traps.astype(np.int32),
                 eps=np.asarray(eps, np.float32) * np.ones(K, np.float32),
                 tau_c=np.asarray(tau, np.float32) * np.ones(K, np.float32),
                 duty=np.asarray(duty, np.float32) * np.ones(K, np.float32),
                 I0=I0, env_type=env_type, env_A=env_A, env_tau=env_tau, partner=partner,
                 mix_w=mix_w, pair_corr=pair_corr, q_mean=q_mean.astype(np.float32), q_std=q_std.astype(np.float32), instance_id=instance_id, area=area)
    meta = dict(version=SCENE_VERSION, scenario=scenario, seed=seed, size=S, n_frames=T,
                oversample=osf, geometry=gtype, geometry_kind=g.kind,
                ref_diameter=float(g.ref_diameter), n_domains=int(K), n_fluct=int(fl.sum()),
                n_instances=int(instance_id.max()) if K else 0, rel_amplitude_floor=a_min, hetero=hetero, conc_mode=conc_mode,
                p_static=float(p_static), d_fwhm=list(sc["d_fwhm"]), fsnr=list(sc["fsnr"]))
    return Scene(g.labels, g.points.astype(np.float32), n_active, table, meta)
