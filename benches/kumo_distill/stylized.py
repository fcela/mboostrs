"""A short distributional model, its specification found with Kumo and its
parameters fitted to the real outcomes.

    python benches/kumo_distill/stylized.py TASK_ID SEED   (repository venv) -> stylized.json

1. Family: each candidate family is fitted to Kumo's 99 cross-fitted
   quantiles of every training row by least squares on the quantile function
   (the 2-Wasserstein projection of Kumo's predictive distribution onto the
   family); the family with the smallest median misfit, relative to the
   row's interquartile range, is used. Normal and logistic are the location-
   scale candidates mboostrs fits below.
2. Selection: two students are fitted to Kumo's labels on the designed
   points, the family's location and its log scale. They never see a real
   outcome (every Kumo label was predicted without the fold its point was
   built from), so the training rows' real outcomes are held out from them
   and score the selection. Each round adds the term, to either parameter,
   that lowers the training-row CRPS most; selection stops when the relative
   gain is below 1% or at 10 terms. Candidates are those Kumo's effect
   estimates support (at least 0.5% of the parameter's variance): a smooth
   main effect on the variable's scale (level effects for at most 8 values),
   a single step where the ALE curve jumps, active-subspace indices, and
   smooth pair surfaces (centered tensor, or one curve per level). No trees.
3. Fit to the real outcomes: the selected location and scale formulas,
   (a) boosted with gamboostLSS (non-cyclic; step count by CRPS on a 20%
   hold-out of the training rows, then refitted on all of them), and
   (b) refitted by penalized likelihood with REML smoothing parameters
   (gamlss_refit, every term of the formula).
CRPS everywhere is twice the mean pinball loss over the 99 levels, the same
estimator applied to Kumo's own quantiles.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from scipy import stats

from common import P, RESULTS, col, crps_quantiles, derive, out_dir, scales

Z = {"normal": stats.norm.ppf(P), "logistic": stats.logistic.ppf(P), "t5": stats.t.ppf(P, 5),
     "laplace": stats.laplace.ppf(P)}
FITTABLE = ("normal", "logistic")
SHARE = 0.005
MIN_GAIN = 0.01
MAX_TERMS = 15
#: Pair surfaces with the largest effect also get a finer (20-knot) version.
DENSE_PAIRS = 3
ROWS = int(os.environ.get("KUMO_DISTILL_ROWS", 30000))
NU = 0.3
STEPS = int(os.environ.get("KUMO_DISTILL_STEPS", 20000))
#: Candidate fits run in parallel processes, each with this many Rayon threads.
WORKERS = 5
THREADS = 2
_W = {}


def family_misfit(Q):
    iqr = Q[:, 74] - Q[:, 24]
    iqr = np.where(iqr > 0, iqr, np.nan)
    out = {}
    for name, z in Z.items():
        A = np.column_stack([np.ones_like(z), z])
        coef, *_ = np.linalg.lstsq(A, Q.T, rcond=None)
        out[name] = float(np.nanmedian(np.sqrt(((Q - (A @ coef).T) ** 2).mean(1)) / iqr))
    return out


def crps(loc, logscale, y, family):
    return crps_quantiles(loc[:, None] + np.exp(logscale)[:, None] * Z[family][None, :], y)


def candidates(meta, curves, surfaces, frame, feats, scale, n_index, param):
    key = "sd" if param == "loc" else "sd_logscale"
    var = meta["teacher_var_train"] if param == "loc" else meta["logscale_var_train"]
    out = []
    for j in feats:
        c = curves[j]
        if c[key] ** 2 / max(var, 1e-300) < SHARE:
            continue
        cj = col(j, scale[j])
        if scale[j] == "level":
            out.append((f"main:{j}", [f"bols({cj})" if frame[j].n_unique() > 2 else f"bols({j})"]))
            continue
        out.append((f"main:{j}", [f"bols({cj})", f"bbs({cj}, center=TRUE, df=1)"]))
        a = np.asarray(c["ale" if param == "loc" else "ale_logscale"])
        jumps = np.abs(np.diff(a))
        if jumps.size > 2 and jumps.max() >= 0.4 * (a.max() - a.min()):
            out.append((f"step:{j}", [f"bols(step_{j})"]))
    out += [(f"index:s{i + 1}", [f"bbs(s{i + 1}, knot_placement='quantile', knots=20)"]) for i in range(n_index)]
    if n_index == 2:
        out.append(("index:s1xs2", ["bbs(s1, knots=12, knot_placement='quantile', center=TRUE) %X% "
                                    "bbs(s2, knots=12, knot_placement='quantile', center=TRUE)"]))
    dense = sorted((n for n in surfaces if all(scale[v] != "level" for v in n.split("|"))),
                   key=lambda n: -surfaces[n][key])[:DENSE_PAIRS]
    for name, s in surfaces.items():
        if s[key] ** 2 / max(var, 1e-300) < SHARE:
            continue
        j, k = name.split("|")
        lj, lk = scale[j] == "level", scale[k] == "level"
        if lj and lk:
            t = f"bols({col(j, 'level')}, by={col(k, 'level')})"
        elif lj or lk:
            d, c_ = (j, k) if lj else (k, j)
            t = f"bbs({col(c_, scale[c_])}, by={col(d, 'level')}, df={2 * (frame[d].n_unique() - 1) + 2})"
        else:
            t = (f"bbs({col(j, scale[j])}, knots=10, knot_placement='quantile', center=TRUE) %X% "
                 f"bbs({col(k, scale[k])}, knots=10, knot_placement='quantile', center=TRUE)")
        out.append((f"pair:{j}x{k}", [t]))
        if name in dense:
            out.append((f"pair20:{j}x{k}", [t.replace("knots=10", "knots=20")]))
    return out


def fit_label(terms, label, D, frames):
    """Fit `label` on D; step count by squared error on the MUNGE validation
    points (frames[0]); predictions on every frame."""
    import mboostrs as mb
    if not terms:
        return [np.full(f.height, float(D[label].mean())) for f in frames], 0
    m = mb.gamboost(f"{label} ~ " + " + ".join(terms), D, family=mb.Gaussian(),
                    control=mb.boost_control(mstop=STEPS, nu=NU))
    V = frames[0]
    grid = sorted({int(g) for g in np.geomspace(20, STEPS, 20)})
    pr = lambda X, g: np.asarray(m.predict(X, mstop=g, extrapolation="clip", unseen_levels="average")).ravel()  # noqa: E731
    g = grid[int(np.argmin([np.mean((pr(V, g) - V[label].to_numpy()) ** 2) for g in grid]))]
    return [pr(f, g) for f in frames], g


def _init(folder):
    os.environ["RAYON_NUM_THREADS"] = str(THREADS)
    _W["D"] = pl.read_parquet(folder / "sel_D.parquet")
    _W["frames"] = [pl.read_parquet(folder / f"sel_F{i}.parquet") for i in range(3)]


def _job(args):
    terms, label = args
    try:
        return fit_label(terms, label, _W["D"], _W["frames"]), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:160]


def lss_crps(m, X, y, family, mstop=None):
    kw = {"mstop": mstop} if mstop is not None else {}
    pr = m.predict(X, type="response", extrapolation="clip", unseen_levels="average", **kw)
    return crps(np.asarray(pr["mu"]).ravel(), np.log(np.asarray(pr["sigma"]).ravel()), y, family)


def _log(msg, t0):
    print(f"real: {msg} at {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)


def fit_real(chosen, family, TR, TE, ytr, yte, seed, max_steps=20000, nu=None):
    import mboostrs as mb
    t0 = time.perf_counter()
    lss = mb.LogisticLSS() if family == "logistic" else mb.GaussianLSS()
    # Each parameter gets an intercept learner: a centered term cannot move a
    # parameter's overall level away from its offset, which gamboostLSS sets
    # from the marginal distribution of y.
    TR, TE = TR.with_columns(one=pl.lit(1.0)), TE.with_columns(one=pl.lit(1.0))
    forms = {p: " + ".join(["y ~ bols(one, intercept=FALSE)"] + [t for _, ts in chosen[k] for t in ts])
             for p, k in (("mu", "loc"), ("sigma", "scale"))}
    hold = np.random.default_rng(seed + 11).random(TR.height) < 0.2
    res = {"formulas": forms}
    try:
        _log("start boosted", t0)
        m = mb.gamboostLSS(forms, TR.filter(pl.Series(~hold)), families=lss, mstop=max_steps, method="noncyclic", nu=nu)
        _log("boosted on 80%", t0)
        grid = sorted({int(g) for g in np.geomspace(20, max_steps, 20)})
        g = grid[int(np.argmin([lss_crps(m, TR.filter(pl.Series(hold)), ytr[hold], family, g) for g in grid]))]
        _log(f"step count {g} chosen", t0)
        full = mb.gamboostLSS(forms, TR, families=lss, mstop=g, method="noncyclic", nu=nu)
        _log("boosted on all rows", t0)
        res.update({"boosted_steps": g, "boosted_crps_test": lss_crps(full, TE, yte, family)})
    except Exception as exc:  # noqa: BLE001
        res["boosted_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        return res
    if os.environ.get("KUMO_DISTILL_REML", "1") == "0":
        return res
    try:
        res["reml_crps_test"] = lss_crps(mb.gamlss_refit(full, which="all"), TE, yte, family)
        _log("reml done", t0)
    except Exception as exc:  # noqa: BLE001
        res["reml_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return res


def load(tid, seed):
    """Everything selection needs for one table: the family, the designed
    points D with Kumo's labels, the frames [MUNGE validation, train, test]
    and the candidate pools of both parameters."""
    out = out_dir(tid, seed)
    meta = json.loads((out / "meta.json").read_text())
    curves = json.loads((out / "ale1.json").read_text())
    surfaces = json.loads((out / "ale2.json").read_text())
    pts = pl.read_parquet(out / "points.parquet")
    test = pl.read_parquet(out / "test.parquet")
    tq = pl.read_parquet(out / "train_quantiles.parquet")
    qcols = [c for c in test.columns if c.startswith("q0")]
    misfit = family_misfit(np.sort(tq.select(qcols).to_numpy(), 1))
    family = min(FITTABLE, key=misfit.get)
    train = pts.filter(pl.col("kind") == "train")
    feats = [c for c in tq.columns if c not in qcols + ["y"]]
    scale = scales(train, feats)

    active = json.loads((out / "active.json").read_text()) if (out / "active.json").exists() else None
    n_index = min(2, int(np.searchsorted(np.cumsum(active["share"]), 0.8)) + 1) if active else 0
    steps = {}
    for j in feats:
        a = np.asarray(curves[j]["ale"])
        if scale[j] != "level" and a.size > 3:
            steps[f"step_{j}"] = (j, float(np.asarray(curves[j]["edges"])[int(np.argmax(np.abs(np.diff(a))))]))

    def prep(f):
        f = derive(f, scale, steps)
        cols = [sum((pl.col(j).clip(lower_bound=1e-12).log() if active["scale"][j] == "log"
                     else pl.col(j) / active["sd"][j]) * float(w)
                    for j, w in zip(active["features"], active["vectors"][i], strict=True)).alias(f"s{i + 1}")
                for i in range(n_index)]
        return f.with_columns(cols) if cols else f

    loc_l, ls_l = f"loc_{family}", f"logscale_{family}"
    rng = np.random.default_rng(seed)
    D = pts.filter(pl.col("kind") != "munge_valid")
    if D.height > ROWS:
        D = D[np.sort(rng.choice(D.height, ROWS, replace=False)).tolist()]
    D, V = prep(D), prep(pts.filter(pl.col("kind") == "munge_valid"))
    TR, TE = prep(train), prep(test)
    ytr, yte = train["y"].to_numpy(), test["y"].to_numpy()
    frames = [V, TR, TE]

    pools = {p: candidates(meta, curves, surfaces, train, feats, scale, n_index, p) for p in ("loc", "scale")}
    return dict(out=out, meta=meta, misfit=misfit, family=family, active=active, n_index=n_index,
                test=test, qcols=qcols, loc_l=loc_l, ls_l=ls_l, D=D, frames=frames, TR=TR, TE=TE,
                ytr=ytr, yte=yte, pools=pools)


def main(tid, seed):
    L = load(tid, seed)
    out, meta, misfit, family, active, n_index = (L[k] for k in ("out", "meta", "misfit", "family", "active", "n_index"))
    test, qcols, loc_l, ls_l, D, frames = (L[k] for k in ("test", "qcols", "loc_l", "ls_l", "D", "frames"))
    TR, TE, ytr, yte, pools = (L[k] for k in ("TR", "TE", "ytr", "yte", "pools"))
    chosen = {"loc": [], "scale": []}
    preds = {p: fit_label([], lab, D, frames)[0] for p, lab in (("loc", loc_l), ("scale", ls_l))}
    current = crps(preds["loc"][1], preds["scale"][1], ytr, family)
    frontier = [{"terms": 0, "added": None, "crps_train": current,
                 "crps_test": crps(preds["loc"][2], preds["scale"][2], yte, family)}]
    D.write_parquet(out / "sel_D.parquet")
    for i, f in enumerate(frames):
        f.write_parquet(out / f"sel_F{i}.parquet")
    t0 = time.perf_counter()
    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(out,)) as pool:
        while sum(map(len, chosen.values())) < MAX_TERMS:
            jobs = [(p, label, name, terms) for p, label in (("loc", loc_l), ("scale", ls_l))
                    for name, terms in pools[p]
                    if name.replace("pair20:", "pair:") not in {n.replace("pair20:", "pair:") for n, _ in chosen[p]}]
            base = {p: [t for _, ts in chosen[p] for t in ts] for p in chosen}
            best = None
            for (p, _label, name, terms), (fit, err) in zip(
                    jobs, pool.map(_job, [(base[p] + terms, label) for p, label, _, terms in jobs]), strict=True):
                if fit is None:
                    print(f"skip {p} {name}: {err}", file=sys.stderr)
                    continue
                pr, g = fit
                other = preds["scale" if p == "loc" else "loc"]
                score = crps(pr[1], other[1], ytr, family) if p == "loc" else crps(other[1], pr[1], ytr, family)
                if best is None or score < best[0]:
                    best = (score, p, name, terms, pr, g)
            if best is None or (current - best[0]) / current < MIN_GAIN:
                break
            score, p, name, terms, pr, g = best
            chosen[p].append((name, terms))
            preds[p], current = pr, score
            frontier.append({"terms": frontier[-1]["terms"] + 1, "added": f"{p}:{name}", "steps": g,
                             "crps_train": score,
                             "crps_test": crps(preds["loc"][2], preds["scale"][2], yte, family),
                             "candidates": len(jobs), "seconds": round(time.perf_counter() - t0)})
            print(json.dumps(frontier[-1]), file=sys.stderr, flush=True)

    (out / "selection.json").write_text(json.dumps({"family": family, "frontier": frontier,
                                                    "chosen": chosen}, indent=1))
    res = {"task": tid, "seed": seed, "family": family, "family_misfit": misfit,
           "kumo_crps_test": crps_quantiles(test.select(qcols).to_numpy(), yte),
           "kumo_mse_test": meta["kumo_test_mse"],
           "index": [dict(zip(active["features"], np.round(active["vectors"][i], 3).tolist(), strict=True))
                     for i in range(n_index)] if active else [],
           "frontier": frontier,
           "model": {p: [n for n, _ in chosen[p]] for p in chosen},
           "real": fit_real(chosen, family, TR, TE, ytr, yte, seed)}
    (out / "stylized.json").write_text(json.dumps(res, indent=1))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"stylized_{tid}__{seed}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
