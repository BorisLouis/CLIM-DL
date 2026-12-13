"""Can the number of traps n be learned from a single domain trace?  (MISSION Step 2)

Isolated domain traces (Stern-Volmer, `clim_dl.sim.blinking`) with the full prior of PHYSICS.md:
n ~ log-U[1, 200], eps ~ log-U[0.01, 0.5], tau_c ~ log-U[2, 200] frames, duty ~ U[0.1, 0.9].
A small 1D CNN sees the trace divided by its mean (absolute brightness is unknown in practice) and
predicts log(1 + n) with an uncertainty (Gaussian NLL). One network is trained on random frame
counts T in {100, 500, 2000} and noise levels fSNR in {inf, 10, 3, 1}, then evaluated per condition.

  python scripts/ntraps_identifiability.py [--smoke]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from clim_dl import data_dir
from clim_dl.runs import new_run_dir
from clim_dl.metrics import ntraps_metrics
from clim_dl.sim.blinking import bin_frames, quantum_yield, simulate_n_active
from clim_dl.sim.scene import log_uniform
from clim_dl.viz import plt

TS, FSNRS, OSF, TMAX = (100, 500, 2000), (float("inf"), 10.0, 3.0, 1.0), 4, 2000


def make_traces(n_traces: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ps = [], []
    for a in range(0, n_traces, 10000):
        k = min(10000, n_traces - a)
        n = np.maximum(np.round(log_uniform(rng, 1, 200, k)), 1).astype(np.int64)
        eps, tau, duty = log_uniform(rng, 0.01, 0.5, k), log_uniform(rng, 2, 200, k), rng.uniform(0.1, 0.9, k)
        q = bin_frames(quantum_yield(simulate_n_active(n, tau, duty, TMAX * OSF, OSF, rng), eps), OSF)
        xs.append((q / q.mean(1, keepdims=True) - 1).astype(np.float32))
        ps.append(np.column_stack([n, eps, tau, duty]))
    return np.concatenate(xs), np.concatenate(ps)


class TraceNet(nn.Module):
    def __init__(self, c: int = 48):
        super().__init__()
        chans, layers = [1, c, c, 2 * c, 2 * c, 2 * c], []
        for i, (a, b) in enumerate(zip(chans[:-1], chans[1:])):
            layers += [nn.Conv1d(a, b, 7 if i == 0 else 5, stride=1 if i == 0 else 2, padding=3 if i == 0 else 2), nn.SiLU()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(6 * c + 2, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x):                                    # x: (B, T) relative trace
        s = x.std(1, keepdim=True).clamp(min=1e-6)
        f = self.conv((x / s).unsqueeze(1))                  # shape of the fluctuation
        feat = torch.cat([f.mean(2), f.amax(2), f.std(2), torch.log(s),
                          torch.full_like(s, np.log(x.shape[1]))], 1)   # + its amplitude and length
        out = self.head(feat)
        return out[:, 0], out[:, 1].clamp(-8, 6)


def condition(x: torch.Tensor, T: int, fsnr: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    t0 = int(torch.randint(0, x.shape[1] - T + 1, (1,), generator=gen, device=x.device))
    x = x[:, t0:t0 + T]
    x = x - x.mean(1, keepdim=True)
    noise = x.std(1, keepdim=True) / fsnr[:, None]            # fSNR = std(signal) / std(noise)
    return x + noise * torch.randn(x.shape, generator=gen, device=x.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--n-test", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "step2"))
    a = ap.parse_args()
    if a.smoke:
        a.n_train, a.n_test, a.epochs = 2000, 500, 1
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = new_run_dir("ntraps_ident_smoke" if a.smoke else "ntraps_ident", "ntraps_ident")
    run.mkdir(parents=True, exist_ok=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    gen = torch.Generator(device=dev).manual_seed(0)

    t0 = time.time()
    xtr, ptr = make_traces(a.n_train, 1)
    xte, pte = make_traces(a.n_test, 2)
    t_gen = time.time() - t0
    xtr, xte = torch.from_numpy(xtr).to(dev), torch.from_numpy(xte).to(dev)
    ytr = torch.log1p(torch.from_numpy(ptr[:, 0]).float()).to(dev)
    yte = np.log1p(pte[:, 0])
    fs_all = torch.tensor(FSNRS, device=dev)

    net = TraceNet().to(dev)
    bs = 256
    steps = a.epochs * (a.n_train // bs)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    log = open(run / "train_log.csv", "w")
    log.write("step,loss\n")
    t0 = time.time()
    for it in range(steps):
        idx = torch.randint(0, a.n_train, (bs,), generator=gen, device=dev)
        T = TS[int(torch.randint(0, len(TS), (1,), generator=gen, device=dev))]
        fs = fs_all[torch.randint(0, len(FSNRS), (bs,), generator=gen, device=dev)]
        mean, lv = net(condition(xtr[idx], T, fs, gen))
        loss = (0.5 * (lv + (mean - ytr[idx]) ** 2 * torch.exp(-lv))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if it % 50 == 0:
            log.write(f"{it},{float(loss):.4f}\n")
    log.close()
    t_train = time.time() - t0
    torch.save(net.state_dict(), run / "tracenet.pt")

    # ---- evaluation per condition ---------------------------------------------------------------
    net.eval()
    res, preds = {}, {}
    with torch.no_grad():
        for T in TS:
            for f in FSNRS:
                g2 = torch.Generator(device=dev).manual_seed(123)
                ms, ss = [], []
                for i in range(0, len(xte), 1000):
                    xb = xte[i:i + 1000]
                    m, lv = net(condition(xb, T, torch.full((len(xb),), f, device=dev), g2))
                    ms.append(m.cpu().numpy()); ss.append(np.exp(0.5 * lv.cpu().numpy()))
                m, s = np.concatenate(ms), np.concatenate(ss)
                key = f"T{T}_fsnr{'inf' if np.isinf(f) else int(f)}"
                res[key] = dict(T=T, fsnr=None if np.isinf(f) else f, **ntraps_metrics(m, s, yte),
                                mean_sigma=float(s.mean()))
                preds[key] = (m, s)
    prior_rmse = float(yte.std())
    summary = dict(prior_rmse=prior_rmse, n_train=a.n_train, n_test=a.n_test, epochs=a.epochs,
                   seconds_generate=round(t_gen), seconds_train=round(t_train), conditions=res)
    (run / "results.json").write_text(json.dumps(summary, indent=1))
    if a.smoke:
        print("smoke ok:", json.dumps({k: round(v["rmse"], 2) for k, v in res.items()}), "prior", round(prior_rmse, 2),
              f"gen {t_gen:.0f}s train {t_train:.0f}s")
        return
    (out / "ntraps_identifiability.json").write_text(json.dumps(summary, indent=1))

    # ---- figure ---------------------------------------------------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    n_true = pte[:, 0]
    for j, key in enumerate(("T2000_fsnrinf", "T500_fsnr3")):
        m, s = preds[key]
        sc = ax[0, j].scatter(n_true * np.random.default_rng(0).uniform(0.93, 1.07, len(n_true)), np.expm1(m).clip(0.5),
                              c=np.log10(pte[:, 1]), s=3, cmap="viridis", alpha=0.6)
        ax[0, j].plot([1, 200], [1, 200], "k--", lw=0.8)
        ax[0, j].set(xscale="log", yscale="log", xlabel="true n_traps", ylabel="predicted n_traps",
                     title=f"{key.replace('_', ', ')}: Spearman {res[key]['spearman']:.2f}, RMSE(log) {res[key]['rmse']:.2f}")
        fig.colorbar(sc, ax=ax[0, j], label="log10 ε")
    for f in FSNRS:
        lab = "inf" if np.isinf(f) else int(f)
        ax[0, 2].plot(TS, [res[f"T{T}_fsnr{lab}"]["spearman"] for T in TS], "o-", label=f"fSNR {lab}")
        ax[1, 0].plot(TS, [res[f"T{T}_fsnr{lab}"]["rmse"] for T in TS], "o-", label=f"fSNR {lab}")
        ax[1, 2].plot(TS, [res[f"T{T}_fsnr{lab}"]["within_1sigma"] for T in TS], "o-", label=f"fSNR {lab}")
    ax[0, 2].set(xscale="log", xlabel="frames T", ylabel="Spearman ρ (pred vs true)", title="rank correlation", ylim=(0, 1))
    ax[1, 0].axhline(prior_rmse, color="k", ls="--", lw=0.8, label="prior only (no information)")
    ax[1, 0].set(xscale="log", xlabel="frames T", ylabel="RMSE of log(1+n)", title="error vs frames and noise")
    ax[1, 2].axhline(0.683, color="k", ls="--", lw=0.8, label="ideal")
    ax[1, 2].set(xscale="log", xlabel="frames T", ylabel="fraction within predicted ±1σ", title="calibration", ylim=(0.4, 0.9))
    for a_ in (ax[0, 2], ax[1, 0], ax[1, 2]):
        a_.legend(fontsize=7)
    # error map over (n, eps) for the best condition: where is n identifiable?
    m, s = preds["T2000_fsnrinf"]
    nb, eb = np.logspace(0, np.log10(200), 9), np.logspace(-2, np.log10(0.5), 8)
    err = np.full((len(eb) - 1, len(nb) - 1), np.nan)
    for i in range(len(eb) - 1):
        for j in range(len(nb) - 1):
            sel = (pte[:, 1] >= eb[i]) & (pte[:, 1] < eb[i + 1]) & (n_true >= nb[j]) & (n_true < nb[j + 1])
            if sel.sum() >= 10:
                err[i, j] = np.sqrt(((m[sel] - yte[sel]) ** 2).mean())
    im = ax[1, 1].pcolormesh(nb, eb, err, cmap="magma_r", vmin=0, vmax=prior_rmse)
    ax[1, 1].set(xscale="log", yscale="log", xlabel="true n_traps", ylabel="ε", title="RMSE of log(1+n), T=2000, noise-free")
    fig.colorbar(im, ax=ax[1, 1])
    fig.tight_layout()
    fig.savefig(out / "ntraps_identifiability.png", dpi=95)
    print(json.dumps({k: [round(v["spearman"], 2), round(v["rmse"], 2), round(v["within_1sigma"], 2)] for k, v in res.items()}))
    print("prior rmse", round(prior_rmse, 2), f"gen {t_gen:.0f}s train {t_train:.0f}s")


if __name__ == "__main__":
    main()
