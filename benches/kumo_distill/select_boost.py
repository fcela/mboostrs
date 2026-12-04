"""Term selection by boosting: one fit per distribution parameter.

    python benches/kumo_distill/select_boost.py TASK_ID SEED SELECTION
        SELECTION: inbag | oob | cv   (boost_control(selection=...))
    -> results/boost_<tid>__<seed>__<selection>.json

The candidate pool of stylized.py goes into a single gamboost per parameter,
fitted to Kumo's labels on the designed points (location, and log scale of
the chosen family). Boosting picks a term at each step; with selection="oob"
or "cv" the pick is made on held-out folds, so a flexible surface is chosen
only when it predicts rows it was not fitted to. The step count is chosen by
squared error on the MUNGE validation points.

Terms are ranked by their share of the risk reduction. The frontier refits
the top k location terms and the top j scale terms for a grid of (k, j) and
scores each by CRPS on the training rows' real outcomes (held out from every
Kumo label by cross-fitting) and on the test rows. The model kept is the
smallest one whose training CRPS is within 1% of the best on the grid; it is
then fitted to the real outcomes (stylized.fit_real).
"""
import json
import os
import sys
import time

import numpy as np

from common import RESULTS
from stylized import NU, STEPS, crps, fit_label, fit_real, load

K_LOC = [1, 2, 3, 4, 6, 8, 10, 12, 15]
K_SCALE = [0, 1, 2, 4]
TOL = 0.01


def ranked_terms(pool, label, D, V, selection):
    """Candidates of `pool` ordered by their share of the risk reduction in
    one boosted fit; candidates never selected are dropped."""
    import mboostrs as mb
    terms = [t for _, ts in pool for t in ts]
    owner = [i for i, (_, ts) in enumerate(pool) for _ in ts]
    ctrl = {"mstop": STEPS, "nu": NU}
    if selection != "inbag":
        ctrl["selection"] = selection
    m = mb.gamboost(f"{label} ~ " + " + ".join(terms), D, family=mb.Gaussian(),
                    control=mb.boost_control(**ctrl))
    grid = sorted({int(g) for g in np.geomspace(20, STEPS, 20)})
    err = [np.mean((np.asarray(m.predict(V, mstop=g, extrapolation="clip", unseen_levels="average")).ravel()
                    - V[label].to_numpy()) ** 2) for g in grid]
    g = grid[int(np.argmin(err))]
    red = list(m.with_mstop(g).varimp(percent=True)["reduction"].values())
    share = np.zeros(len(pool))
    for i, r in zip(owner, red, strict=True):
        share[i] += r
    order = [i for i in np.argsort(-share) if share[i] > 0]
    return [(pool[i][0], pool[i][1], float(share[i])) for i in order], g


def main(tid, seed, selection):
    t0 = time.perf_counter()
    L = load(tid, seed)
    D, frames, family = L["D"], L["frames"], L["family"]
    ranked = {p: ranked_terms(L["pools"][p], lab, D, frames[0], selection)
              for p, lab in (("loc", L["loc_l"]), ("scale", L["ls_l"]))}
    print(f"ranked at {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)
    fits = {}
    for p, lab, ks in (("loc", L["loc_l"], K_LOC), ("scale", L["ls_l"], K_SCALE)):
        terms = ranked[p][0]
        for k in sorted({min(k, len(terms)) for k in ks}):
            fits[p, k] = fit_label([t for _, ts, _ in terms[:k] for t in ts], lab, D, frames)[0]
    frontier = []
    for (_, kl), loc in ((key, v) for key, v in fits.items() if key[0] == "loc"):
        for (_, ks), sc in ((key, v) for key, v in fits.items() if key[0] == "scale"):
            frontier.append({"loc_terms": kl, "scale_terms": ks,
                             "crps_train": crps(loc[1], sc[1], L["ytr"], family),
                             "crps_test": crps(loc[2], sc[2], L["yte"], family)})
    best = min(f["crps_train"] for f in frontier)
    keep = min((f for f in frontier if f["crps_train"] <= best * (1 + TOL)),
               key=lambda f: (f["loc_terms"] + f["scale_terms"], f["crps_train"]))
    chosen = {p: [(n, ts) for n, ts, _ in ranked[p][0][:keep[k]]]
              for p, k in (("loc", "loc_terms"), ("scale", "scale_terms"))}
    from common import crps_quantiles
    res = {"task": tid, "seed": seed, "selection": selection, "family": family,
           "kumo_crps_test": crps_quantiles(L["test"].select(L["qcols"]).to_numpy(), L["yte"]),
           "ranking": {p: {"steps": ranked[p][1], "terms": [(n, s) for n, _, s in ranked[p][0]]} for p in ranked},
           "frontier": frontier, "kept": keep, "model": {p: [n for n, _ in chosen[p]] for p in chosen},
           "real": fit_real(chosen, family, L["TR"], L["TE"], L["ytr"], L["yte"], seed),
           "seconds": round(time.perf_counter() - t0)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"boost_{tid}__{seed}__{selection}{os.environ.get('KUMO_DISTILL_TAG', '')}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("task", "selection", "kumo_crps_test", "kept", "model", "seconds")}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
