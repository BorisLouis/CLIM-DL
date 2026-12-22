"""Orchestration for scripts/compareModel.py: per-movie evaluation from the cache (parallel), then tables + PNGs.
The metric functions themselves are in clim_dl/metrics/compare.py."""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

GT_KEYS = ("gt_instance_hr", "gt_boundary_hr", "gt_semantic", "gt_semantic_hr")
DOM_KEYS = ("dom_is_point", "dom_ignore", "dom_instance", "dom_cy", "dom_cx")
DEFAULT = dict(thr=0.5, fill="none", min_size=4)                 # what validation used (config predict: {})
SWEEP = [dict(thr=t, fill=f, min_size=m) for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
         for f in ("none", "watershed", "seeded") for m in (1, 4, 16, 64, 128)]
SWEEP += [dict(thr=t, fill="watershed", min_size=m) for t in (0.05, 0.1, 0.15) for m in (1, 4, 16, 64)]   # low end
FILL = {"none": False, "watershed": True, "seeded": "seeded"}
SHAPE_SCEN = ("shaped_emitters",)


def _key(s: dict) -> str:
    return f"thr={s['thr']}|fill={s['fill']}|min={s['min_size']}"


def load_gt(path: Path):
    with np.load(path, allow_pickle=False) as z:
        gt = {k[3:]: z[k] for k in GT_KEYS}
        dom = {k[4:]: z[k] for k in DOM_KEYS}
        meta = json.loads(str(z["meta"]))
    return gt, dom, meta


def eval_movie(task: tuple) -> dict:
    """task = (cache_file, gt_file, model, idx, settings, detail, want_pr). Returns rows (+ boundary PR counts)."""
    import torch
    torch.set_num_threads(1)
    from clim_dl.metrics import compare as C
    cache, gt_file, model, idx, settings, detail, want_pr = task
    gt, dom, meta = load_gt(Path(gt_file))
    with np.load(cache) as z:
        sem, blog = z["semantic"].astype(np.float32), z["boundary"].astype(np.float32)
    prob = C.sigmoid(blog)
    fg = C.foreground(sem, prob.shape)
    gth = gt["instance_hr"].astype(int)
    scen = meta["scene_scenario"]
    base = dict(model=model, idx=idx, scenario=scen, n_gt=int(meta["n_instances"]), sigma=meta["sigma"],
                fsnr=meta["fsnr_median"], T=meta["T"], H=meta["H"])
    rows, points = [], []
    for s in settings:
        pred = C.decode(fg, prob, s["thr"], FILL[s["fill"]], s["min_size"])
        r = {**base, **s, **{k: v for k, v in C.standard_scores(pred, gt, sem).items() if np.isscalar(v)}}
        r.update(C.error_decomposition(pred, gth))
        if detail or scen in SHAPE_SCEN:
            r.update(C.object_shape_metrics(pred, gth))
        if detail:                                                   # foreground vs separation errors
            gfg = gt["semantic_hr"] == C.FLUCT
            po = C.decode(gfg, prob, s["thr"], FILL[s["fill"]], s["min_size"])
            r["pq_oracle_fg"] = C.instance_metrics(po, gth)["pq"]
        pts = C.point_metrics(pred, gth, dom) if dom["is_point"].any() else []
        if pts:
            r["pt_hit_native"] = float(np.mean([p["hit_native"] for p in pts]))
        if detail:
            points += [{**base, **s, **p} for p in pts]
        rows.append(r)
    out = dict(rows=rows, points=points)
    if want_pr:
        out["pr"] = C.boundary_pr_counts(prob, gt["boundary_hr"], gth >= 0)
    return out


def _tasks(out: Path, data: Path, split: str, models: list[str], limit, settings_of, detail: bool, want_pr: bool = False):
    idx = json.loads((data / "rendered" / split / "index.json").read_text())
    n = len(idx) if limit is None else min(limit, len(idx))
    return [(str(out / "cache" / split / m / f"{i:05d}.npz"), str(data / "rendered" / split / idx[i]["file"]), m, i,
             settings_of(m), detail, want_pr) for m in models for i in range(n)]


def _run(tasks, workers: int, log: Path):
    res = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(eval_movie, tasks, chunksize=2)):
            res.append(r)
            if (k + 1) % 50 == 0:
                with open(log, "a") as f:
                    f.write(f"{k + 1}/{len(tasks)} {time.time() - t0:.0f} s\n")
    return res


def val_score(df: pd.DataFrame) -> float:
    d = df[df["n_gt"] > 0]
    return 0.5 * (d["pq"].mean() + d["bf1_05"].mean())


def run_eval(out: Path, data: Path, split: str, models: list[str], workers: int = 6, limit=None) -> None:
    ev = out / "eval" / split
    ev.mkdir(parents=True, exist_ok=True)
    log = ev / "eval.log"
    # pass 1: decoder sweep + decoder-free boundary counts (incremental per model: only (model, setting) pairs
    # not in sweep.csv yet; boundary PR counts only for models not in pr_counts.npz yet)
    done = pd.read_csv(ev / "sweep.csv") if (ev / "sweep.csv").exists() else pd.DataFrame(columns=["model"])
    have = {m: {_key(dict(thr=r.thr, fill=r.fill, min_size=int(r.min_size)))
                for r in d[["thr", "fill", "min_size"]].drop_duplicates().itertuples()} for m, d in done.groupby("model")}
    todo = {m: [s for s in SWEEP if _key(s) not in have.get(m, set())] for m in models}
    pr_old = dict(np.load(ev / "pr_counts.npz")) if (ev / "pr_counts.npz").exists() else {}
    pr_models = {k.split("|")[0] for k in pr_old}
    sweep = done
    for want_pr in (True, False):                   # models that also need PR counts, then the others
        ms = [m for m in models if (m not in pr_models) == want_pr and (todo[m] or want_pr)]
        if not ms:
            continue
        tasks = _tasks(out, data, split, ms, limit, lambda m: todo[m], False, want_pr)
        res = _run(tasks, workers, log)
        sweep = pd.concat([sweep, pd.DataFrame([r for x in res for r in x["rows"]])], ignore_index=True)
        sweep.to_csv(ev / "sweep.csv", index=False)
        if want_pr:
            pr_old.update({f"{t[2]}|{t[3]}|{tol}": c for t, x in zip(tasks, res) for tol, c in x["pr"].items()})
            np.savez_compressed(ev / "pr_counts.npz", **pr_old)
    # best decoder setting per model (one global setting, chosen on this split: optimistic, see report)
    best = {}
    for m, d in sweep.groupby("model"):
        if m not in models and (ev / "best_settings.json").exists():
            continue
        sc = {k: val_score(g) for k, g in d.groupby(["thr", "fill", "min_size"])}
        b = max(sc, key=sc.get)
        best[m] = dict(thr=b[0], fill=b[1], min_size=int(b[2]))
    if (ev / "best_settings.json").exists():
        best = {**json.loads((ev / "best_settings.json").read_text()), **best}
    (ev / "best_settings.json").write_text(json.dumps(best, indent=1))
    # pass 2: detail (oracle foreground, shape metrics, per-molecule rows) for default + best setting
    settings_of = lambda m: [DEFAULT] + ([best[m]] if best[m] != DEFAULT else [])
    res = _run(_tasks(out, data, split, models, limit, settings_of, True), workers, log)
    for name, key in (("detail.csv", "rows"), ("points.csv", "points")):     # replace the rows of these models only
        new = pd.DataFrame([r for x in res for r in x[key]])
        p = ev / name
        old = pd.read_csv(p) if p.exists() and p.stat().st_size > 5 else pd.DataFrame(columns=["model"])
        pd.concat([old[~old.model.isin(models)], new], ignore_index=True).to_csv(p, index=False)
    with open(log, "a") as f:
        f.write("done\n")


# ---- report ---------------------------------------------------------------------------------------------------
EMPTY = ("silent", "noise_only")


def se(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def pm(x, d: int = 3) -> str:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return f"{x.mean():.{d}f} ± {se(x):.{d}f}" if len(x) else "–"


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def _sel(df, s):
    return df[(df.thr == s["thr"]) & (df.fill == s["fill"]) & (df.min_size == s["min_size"])]


def _score_rows(d: pd.DataFrame) -> pd.Series:
    """Per-movie score (mean of PQ and bF1@0.5 px), movies with domains only."""
    d = d[d.n_gt > 0]
    return 0.5 * (d.pq + d.bf1_05)


def run_report(out: Path, split: str, models: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from clim_dl.metrics import compare as C
    ev = out / "eval" / split
    rep = out / "report" / split
    rep.mkdir(parents=True, exist_ok=True)
    sweep = pd.read_csv(ev / "sweep.csv")
    detail = pd.read_csv(ev / "detail.csv")
    points = pd.read_csv(ev / "points.csv") if (ev / "points.csv").stat().st_size > 5 else pd.DataFrame()
    best = json.loads((ev / "best_settings.json").read_text())
    pr = np.load(ev / "pr_counts.npz")
    info = {m: json.loads((out / "cache" / split / m / "model.json").read_text()) for m in models}
    scen = [s for s in sweep.scenario.drop_duplicates().sort_values() if s not in EMPTY] + list(EMPTY)
    md = [f"# Model comparison on the {split} set ({sweep.idx.nunique()} movies)", "",
          "All numbers: mean ± standard error over movies (SE = std / sqrt(n)). Movies are the unit: per-domain or",
          "per-molecule numbers are first averaged within each movie. `score` = mean of PQ and bF1@0.5 px over movies",
          "with domains (the validation score of clim_dl/train.py).", ""]

    # 0. setup and reproduction of the validation score
    rows = []
    for m in models:
        run = Path(info[m]["run"])
        v = pd.read_csv(run / "val.csv")
        vb = v[v.scenario == "ALL"].sort_values("score").iloc[-1]
        sc = _score_rows(_sel(sweep[sweep.model == m], DEFAULT))
        rows.append(dict(model=m, run=run.name, params_M=round(info[m]["params"] / 1e6, 2),
                         val_csv_best=f"{vb.score:.4f} (n={int(vb.n)}, iter {int(vb.iter)})",
                         default_decoder_300=pm(sc, 4)))
    md += ["## 0. Models and the validation decoder", "",
           "Validation (config `predict: {}`) used the defaults of `inference.predict.instances_from_outputs` and",
           "`inference.watershed.instances_from_boundary`: boundary threshold 0.5, no fill (boundary pixels stay 0),",
           "min_size 4 hi-res px (= 0.25 native px²), no rescue; foreground = argmax of the semantic head upsampled",
           "bilinearly to the hi-res grid. The table recomputes that score from the cached outputs.", "",
           md_table(pd.DataFrame(rows)), ""]

    # 1. decoder sweep
    rows = []
    for m in models:
        d = sweep[sweep.model == m]
        for name, s in (("default", DEFAULT), ("best", best[m])):
            x = _sel(d, s)
            xg = x[x.n_gt > 0]
            rows.append(dict(model=m, decoder=name, setting=_key(s), score=pm(_score_rows(x)), pq=pm(xg.pq),
                             bf1_05=pm(xg.bf1_05), ap50=pm(xg.ap50)))
    md += ["## 1. Decoder sweep", "",
           f"Grid: threshold {sorted(sweep.thr.unique().tolist())}, fill none / watershed / seeded, min_size "
           f"{sorted(sweep.min_size.unique().tolist())} hi-res px (thresholds < 0.2: watershed only). 'best' = the one setting per model with the highest score on",
           "this same split, so it is optimistically biased; confirm it once on the test set.", "",
           md_table(pd.DataFrame(rows)), ""]
    # paired gain best - default
    md += ["Paired gain of the best setting over the default (same movies):", ""]
    rows = []
    for m in models:
        d = sweep[sweep.model == m]
        a = _sel(d, DEFAULT).set_index("idx")
        b = _sel(d, best[m]).set_index("idx")
        g = a.n_gt > 0
        rows.append(dict(model=m, d_score=pm((_score_rows(b.reset_index()).values - _score_rows(a.reset_index()).values)),
                         d_pq=pm((b.pq - a.pq)[g]), d_bf1=pm((b.bf1_05 - a.bf1_05)[g])))
    md += [md_table(pd.DataFrame(rows)), ""]
    # PQ per scenario per model
    for name in ("default", "best"):
        t = pd.DataFrame(index=scen)
        for m in models:
            x = _sel(sweep[sweep.model == m], DEFAULT if name == "default" else best[m])
            t[m] = [pm(x[x.scenario == s].pq) for s in scen]
        t.insert(0, "n", [int(_sel(sweep[sweep.model == models[0]], DEFAULT).scenario.eq(s).sum()) for s in scen])
        md += [f"PQ per scenario, {name} decoder (silent / noise_only have no domains: PQ = 1 if nothing is predicted):", "",
               md_table(t.reset_index(names="scenario")), ""]
    # best setting per scenario (diagnostic only)
    t = []
    for m in models:
        d = sweep[(sweep.model == m) & (sweep.n_gt > 0)]
        for s in scen:
            x = d[d.scenario == s]
            if not len(x):
                continue
            g = x.groupby(["thr", "fill", "min_size"]).pq.mean()
            t.append(dict(model=m, scenario=s, best_setting="|".join(map(str, g.idxmax())), pq_best=round(g.max(), 3),
                          pq_global_best=round(_sel(x, best[m]).pq.mean(), 3)))
    t = pd.DataFrame(t).pivot(index="scenario", columns="model", values="best_setting").reset_index()
    md += ["Best setting per scenario (thr|fill|min_size; diagnostic, tuned per scenario on val):", "", md_table(t), ""]
    # sweep figure
    fig, axs = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), models):
        d = sweep[sweep.model == m]
        for f, c in zip(("none", "watershed", "seeded"), ("C0", "C1", "C2")):
            for ms, ls in ((4, "-"), (best[m]["min_size"], "--")):
                y = [val_score(_sel(d, dict(thr=t, fill=f, min_size=ms))) for t in sorted(d.thr.unique())]
                ax.plot(sorted(d.thr.unique()), y, ls, color=c, label=f"{f}, min {ms}")
        ax.set_title(m, fontsize=9)
        ax.set_xlabel("boundary threshold")
    np.atleast_1d(axs)[0].set_ylabel("score")
    np.atleast_1d(axs)[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(rep / "sweep_score.png", dpi=110)
    plt.close(fig)
    md += ["![sweep](sweep_score.png)", ""]

    # 2. decoder-free boundary metric
    md += ["## 2. Decoder-free boundary metric", "",
           "Boundary probability (sigmoid of the boundary head) thresholded at 0.05…0.95, thinned to 1 px",
           "(skimage `thin`), compared with the GT boundary within 0.5 native px (2 hi-res px) on valid pixels.",
           "AP = area under the pooled precision-recall curve of a scenario (SE by bootstrap over movies, 200 draws);",
           "ODS = best F1 of the pooled curve (one threshold per scenario); OIS = mean over movies of each movie's best F1.", ""]
    rng = np.random.default_rng(0)
    rows, curves = [], {}
    for m in models:
        for s in [x for x in scen if x not in EMPTY] + ["ALL"]:
            ids = sorted(sweep[(sweep.model == m) & ((sweep.scenario == s) | (s == "ALL")) & ~sweep.scenario.isin(EMPTY)].idx.unique())
            cs = np.stack([pr[f"{m}|{i}|2.0"] for i in ids])
            cs = cs[cs[:, 0, 2] > 0]
            p, r, f1 = C.pr_from_counts(cs.sum(0))
            ap = C.average_precision(p, r)
            boots = [C.average_precision(*C.pr_from_counts(cs[rng.integers(0, len(cs), len(cs))].sum(0))[:2]) for _ in range(200)]
            ois = [np.nanmax(C.pr_from_counts(c)[2]) for c in cs]
            k = int(np.nanargmax(f1))
            ods_movie = [C.pr_from_counts(c)[2][k] for c in cs]
            rows.append(dict(model=m, scenario=s, AP=f"{ap:.3f} ± {np.std(boots):.3f}", ODS_F1=f"{f1[k]:.3f}",
                             ODS_thr=C.PR_THRESHOLDS[k], ODS_F1_per_movie=pm(ods_movie), OIS_F1=pm(ois)))
            curves[(m, s)] = (p, r)
    t = pd.DataFrame(rows)
    md += [md_table(t[t.scenario == "ALL"]), "", "Per scenario (AP):", "",
           md_table(t.pivot(index="scenario", columns="model", values="AP").reset_index()), "",
           "Per scenario (OIS F1, decoder-free upper bound for bF1):", "",
           md_table(t.pivot(index="scenario", columns="model", values="OIS_F1").reset_index()), ""]
    ss = [x for x in scen if x not in EMPTY] + ["ALL"]
    nc = 5
    fig, axs = plt.subplots(int(np.ceil(len(ss) / nc)), nc, figsize=(2.6 * nc, 2.4 * np.ceil(len(ss) / nc)), sharex=True, sharey=True)
    for ax, s in zip(axs.ravel(), ss):
        for m in models:
            p, r = curves[(m, s)]
            ax.plot(r, p, ".-", ms=2, label=m)
        ax.set_title(s, fontsize=8)
    for ax in axs.ravel()[len(ss):]:
        ax.axis("off")
    axs.ravel()[0].legend(fontsize=6)
    fig.supxlabel("recall")
    fig.supylabel("precision")
    fig.tight_layout()
    fig.savefig(rep / "boundary_pr.png", dpi=100)
    plt.close(fig)
    md += ["![PR](boundary_pr.png)", ""]

    # 3. single molecules and shaped emitters
    md += ["## 3. Single molecules and shaped emitters", "",
           "Single molecules (one row per true point emitter, averaged per movie first). hit_hr: the hi-res pixel",
           "of the true position lies in a predicted domain; hit_native: the native pixel containing it is touched by",
           "one. loc_err: distance from that domain's centroid to the true position (native px). area: that domain's",
           "area (native px²); area_ratio: area / GT disc area (1 = same size as the GT label, smaller is tighter).",
           "Lower area with hit_native ≈ 1 is what distinguishes a point from a sub-diffraction shaped object.", ""]
    if len(points):
        rows = []
        for m in models:
            for name, s in (("default", DEFAULT), ("best", best[m])):
                x = _sel(points[(points.model == m) & (points.scenario == "single_molecule")], s)
                g = x.groupby("idx")
                rows.append(dict(model=m, decoder=name, n_mol=len(x), hit_hr=pm(g.hit_hr.mean()), hit_native=pm(g.hit_native.mean()),
                                 loc_err=pm(g.loc_err.mean()), area=pm(g.area.mean(), 2), gt_area=pm(g.gt_area.mean(), 2),
                                 area_ratio=pm(g.area_ratio.median(), 2)))
        md += [md_table(pd.DataFrame(rows)), "", "(area_ratio: per-movie median, then mean ± SE over movies.)", ""]
    rows = []
    for m in models:
        for name, s in (("default", DEFAULT), ("best", best[m])):
            x = _sel(detail[(detail.model == m) & (detail.scenario == "shaped_emitters")], s)
            rows.append(dict(model=m, decoder=name, det_f1=pm(x.det_f1), matched_iou=pm(x.matched_iou), hd95_px=pm(x.hd95),
                             pq=pm(x.pq)))
    md += ["Shaped emitters: detection F1 at IoU > 0.5, mean IoU of matched objects, HD95 contour distance of matched",
           "objects (native px).", "", md_table(pd.DataFrame(rows)), ""]

    # 4. error decomposition
    md += ["## 4. Error decomposition", "",
           "Per movie, as a fraction of GT domains: matched (IoU > 0.5), split (≥ 2 predictions each cover ≥ 25 %),",
           "merged (inside a prediction that covers ≥ 25 % of ≥ 2 GT domains), missed (none of these). extra: predictions",
           "with < 50 % of their area on GT foreground, per predicted domain. Foreground vs separation: PQ when the",
           "predicted foreground is replaced by the GT foreground (same boundary map and decoder) = pq_oracle_fg;",
           "fg_loss = pq_oracle_fg − pq (PQ lost to the foreground), sep_loss = 1 − pq_oracle_fg (lost to separation).", ""]
    d = detail[detail.n_gt_dom > 0].copy()
    for k in ("matched", "split", "missed"):
        d[k] = d[f"n_{k}"] / d.n_gt_dom
    d["merged"] = d.n_merged_gt / d.n_gt_dom
    d["extra"] = d.n_extra / d.n_pred_dom.clip(lower=1)
    d["fg_loss"] = d.pq_oracle_fg - d.pq
    d["sep_loss"] = 1 - d.pq_oracle_fg
    ecols = ["matched", "missed", "split", "merged", "extra", "fg_loss", "sep_loss"]
    for name in ("default", "best"):
        rows = []
        for m in models:
            x = _sel(d[d.model == m], DEFAULT if name == "default" else best[m])
            for s in [y for y in scen if y not in EMPTY] + ["ALL"]:
                y = x if s == "ALL" else x[x.scenario == s]
                rows.append(dict(model=m, scenario=s, **{k: pm(y[k], 2) for k in ecols}))
        md += [f"{name} decoder:", "", md_table(pd.DataFrame(rows)), ""]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, name in zip(axs, ("default", "best")):
        ss = [y for y in scen if y not in EMPTY]
        w = 0.8 / len(models)
        for j, m in enumerate(models):
            x = _sel(d[d.model == m], DEFAULT if name == "default" else best[m]).groupby("scenario")[["fg_loss", "sep_loss"]].mean().reindex(ss)
            pos = np.arange(len(ss)) + j * w
            ax.bar(pos, x.sep_loss, w, color=f"C{j}", label=f"{m} separation")
            ax.bar(pos, x.fg_loss, w, bottom=x.sep_loss, color=f"C{j}", alpha=0.4, label=f"{m} foreground")
        ax.set_xticks(np.arange(len(ss)) + 0.4 - w / 2, ss, rotation=45, ha="right", fontsize=7)
        ax.set_title(f"PQ lost ({name} decoder)", fontsize=9)
    axs[0].set_ylabel("1 − PQ split into parts")
    axs[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(rep / "pq_loss.png", dpi=110)
    plt.close(fig)
    md += ["![loss](pq_loss.png)", ""]
    # empty movies
    rows = []
    for m in models:
        for name, s in (("default", DEFAULT), ("best", best[m])):
            x = _sel(sweep[(sweep.model == m) & sweep.scenario.isin(EMPTY)], s)
            rows.append(dict(model=m, decoder=name, n_pred=pm(x.n_pred, 2), fp_area=pm(x.fp_area, 4)))
    md += ["Empty movies (silent + noise_only): predicted domains and false-positive area fraction.", "", md_table(pd.DataFrame(rows)), ""]

    # 5. summary + paired model differences
    md += ["## 5. Summary (best decoder of each model unless stated)", ""]
    rows = []
    for m in models:
        x = _sel(sweep[sweep.model == m], best[m])
        x0 = _sel(sweep[sweep.model == m], DEFAULT)
        r = dict(model=m, params_M=round(info[m]["params"] / 1e6, 2), score_default=pm(_score_rows(x0)), score_best=pm(_score_rows(x)),
                 pq=pm(x[x.n_gt > 0].pq), bf1_05=pm(x[x.n_gt > 0].bf1_05))
        rows.append(r)
    md_sum = pd.DataFrame(rows)
    ap_all = {q.model: q.AP for q in t[t.scenario == "ALL"].itertuples()}
    md_sum["boundary_AP"] = md_sum.model.map(ap_all)
    if len(points):
        g = {m: _sel(points[(points.model == m) & (points.scenario == "single_molecule")], best[m]).groupby("idx") for m in models}
        md_sum["sm_hit_native"] = [pm(g[m].hit_native.mean(), 2) for m in models]
        md_sum["sm_loc_err_px"] = [pm(g[m].loc_err.mean(), 2) for m in models]
        md_sum["sm_area_ratio"] = [pm(g[m].area_ratio.median(), 2) for m in models]
    md_sum["shaped_det_f1"] = [pm(_sel(detail[(detail.model == m) & (detail.scenario == "shaped_emitters")], best[m]).det_f1) for m in models]
    md_sum["fg_loss"] = [pm(_sel(d[d.model == m], best[m]).fg_loss) for m in models]
    md_sum["sep_loss"] = [pm(_sel(d[d.model == m], best[m]).sep_loss) for m in models]
    md += [md_table(md_sum), ""]
    md += ["Paired differences of the per-movie score (row model − column model, best decoders, same movies);",
           "|diff| > 2 SE is a reasonably clear difference:", ""]
    sc = {m: _score_rows(_sel(sweep[sweep.model == m], best[m]).sort_values("idx")).values for m in models}
    t2 = pd.DataFrame(index=models, columns=models, dtype=object)
    for a_ in models:
        for b_ in models:
            t2.loc[a_, b_] = "" if a_ == b_ else pm(sc[a_] - sc[b_], 4)
    md += [md_table(t2.reset_index(names="model")), "", "Same per scenario (PQ, best decoders):", ""]
    rows = []
    for s in [y for y in scen if y not in EMPTY]:
        q = {m: _sel(sweep[(sweep.model == m) & (sweep.scenario == s)], best[m]).sort_values("idx").pq.values for m in models}
        r = dict(scenario=s)
        for i_, a_ in enumerate(models):
            for b_ in models[i_ + 1:]:
                r[f"{a_} − {b_}"] = pm(q[a_] - q[b_])
        rows.append(r)
    md += [md_table(pd.DataFrame(rows)), ""]
    (rep / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"report: {rep / 'REPORT.md'}")
