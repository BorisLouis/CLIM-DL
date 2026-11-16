"""Parameter counts, memory and speed of the model variants (Gate 3).

  python scripts/bench_models.py --out reports/step3/bench.json
Inference: batch 1, AMP, T in {100, 500, 2000} at 128^2 and 512^2.
Training step (forward + backward, AMP): 128^2, batch 4 (batch 2 at T = 2000).
"""
import argparse
import json
import time

import numpy as np
import torch

from clim_dl.inference.cluster import cluster_embedding
from clim_dl.inference.watershed import instances_from_boundary
from clim_dl.models import ClimNet

LARGE = dict(stem_channels=32, hidden=64, lstm_layers=3, max_steps=256, width=96, decoder="unet")
VARIANTS = {
    "A convs (default)": dict(semantic_scale=4),
    "A unet": dict(semantic_scale=4, decoder="unet"),
    "A convs + corr input": dict(semantic_scale=4, corr_input=True),
    "A no ConvLSTM (stem statistics only)": dict(semantic_scale=4, temporal="none"),
    "B embedding": dict(heads=("semantic", "embedding")),
    "A large preset (Colab)": dict(semantic_scale=4, **LARGE),
}


def video(B, T, H, dev):
    return (torch.rand(B, T, H, H, device=dev) * 500 + 300).to(torch.int16)


def timed(fn, dev):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        fn()
        torch.cuda.synchronize()
        return round(time.time() - t0, 3), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    except torch.OutOfMemoryError:
        return None, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    res = dict(gpu=torch.cuda.get_device_name(0), models={}, post={})
    for name, kw in VARIANTS.items():
        m = ClimNet(**kw).to(dev)
        r = dict(params=m.n_parameters(), infer={}, train={})
        large = "large" in name

        def infer(v):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                m(v)

        def train(v):
            with torch.autocast("cuda", dtype=torch.float16):
                out = m(v)
            sum(o.float().mean() for o in out.values()).backward()
            m.zero_grad()

        m.eval()
        infer(video(1, 100, 64, dev))                                  # warm-up
        for H in (128, 512):
            for T in (100, 500, 2000):
                if large and H == 512:
                    continue
                v = video(1, T, H, dev)
                r["infer"][f"{H}_{T}"] = timed(lambda: infer(v), dev)
                del v
        m.train()
        for T in (100, 500, 2000):
            if large and T > 100:
                continue
            v = video(2 if T == 2000 else 4, T, 128, dev)
            train(v)
            r["train"][f"128_{T}"] = timed(lambda: train(v), dev)
            del v
        res["models"][name] = r
        print(name, json.dumps(r))
        del m

    # ---- post-processing and training-free baselines ---------------------------------------------
    for H in (128, 512):
        n = H // 16
        lab = (np.arange(H)[:, None] // 16) * n + np.arange(H)[None, :] // 16
        rng = np.random.default_rng(0)
        emb = torch.from_numpy(rng.normal(size=(n * n, 16))[lab] * 3).permute(2, 0, 1).float().to(dev)
        emb += 0.1 * torch.randn_like(emb)
        fg = torch.ones(H, H, dtype=torch.bool, device=dev)
        bh = np.zeros((4 * H, 4 * H), np.float32)
        bh[::64], bh[:, ::64] = 1, 1
        for nm, fn in (("meanshift", lambda: cluster_embedding(emb, fg, 0.75, "meanshift")),
                       ("graph", lambda: cluster_embedding(emb, fg, 0.75, "graph")),
                       ("boundary_label_x4", lambda: instances_from_boundary(np.ones_like(bh, bool), bh))):
            fn()
            t0 = time.time()
            fn()
            torch.cuda.synchronize()
            res["post"][f"{nm}_{H}"] = round(time.time() - t0, 3)
    print(json.dumps(res["post"]))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
