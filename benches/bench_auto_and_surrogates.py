"""Benchmark mboostrs 0.2.13 automatic staged mode (pure and surrogate-guided)
against legacy mb.fit, CatBoost, Kumo Tabular, and EpICL/KumoEpi on six real tables.

Splits are identical to `benches/kumo_distill` (seed 5000). Results are saved to
`docs/book/benchmarks/bench_auto_and_surrogates.json`.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benches"))
sys.path.insert(0, str(ROOT / "benches" / "kumo_distill"))

import mboostrs as mb  # noqa: E402
from common import LEVELS, P, RESULTS, TASKS, crps_quantiles, split  # noqa: E402

OUT_PATH = ROOT / "docs" / "book" / "benchmarks" / "bench_auto_and_surrogates.json"
TASK_ORDER = ["44957", "44980", "44977", "44971", "44973", "44976"]
EPICL_HEAD_CACHE = os.environ.get(
    "EPICL_HEAD_PATH",
    str(
        Path.home()
        / ".cache/huggingface/hub/models--PotoSacho--epicl/snapshots/"
        "5d862a60c254652df5278ca0a645c8b3a198e72e/epicl-small"
    ),
)


def r4(x: float) -> float:
    return round(float(x), 4)


def git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def score_staged(model, test, elapsed_s: float) -> dict:
    yt = test["y"].to_numpy()
    var_y = float(np.var(yt))
    mu = np.asarray(model.predict(test), dtype=float).ravel()
    rmse = float(np.sqrt(np.mean((mu - yt) ** 2)))
    r2 = float(1.0 - np.mean((mu - yt) ** 2) / var_y)

    # Exact fold-local out-of-fold residuals for CRPS and 90% prediction interval
    res_oof = np.asarray(model.residuals(oof=True, type="response"), dtype=float).ravel()
    q_res = np.quantile(res_oof, P)
    Q = mu[:, None] + q_res[None, :]
    crps = crps_quantiles(Q, yt)
    q05 = mu + float(np.quantile(res_oof, 0.05))
    q95 = mu + float(np.quantile(res_oof, 0.95))
    cov90 = float(np.mean((yt >= q05) & (yt <= q95)))

    active_stages = list(model.active_stages)
    active_names = [s.spec.name for s in active_stages]
    stage_details = [
        {
            "name": s.spec.name,
            "status": s.status,
            "mstop": int(s.mstop),
            "delta_cv_pct": r4(s.delta_cv_pct),
            "seconds": round(float(s.seconds), 1),
        }
        for s in model.stages
    ]

    # Smooth-only prediction (dropping the tree stage if present and kept)
    smooth_rmse = rmse
    smooth_r2 = r2
    if "tree" in active_names and len(active_names) > 1:
        m_smooth = model.drop("tree")
        mu_s = np.asarray(m_smooth.predict(test), dtype=float).ravel()
        smooth_rmse = float(np.sqrt(np.mean((mu_s - yt) ** 2)))
        smooth_r2 = float(1.0 - np.mean((mu_s - yt) ** 2) / var_y)

    # Per-stage variance shares on test set
    dec = model.decompose(test)
    stage_vars = {}
    for nm in active_names:
        if nm in dec.columns:
            stage_vars[nm] = float(np.var(dec[nm].to_numpy()))
    tot_v = sum(stage_vars.values()) or 1.0
    stage_shares = {k: r4(v / tot_v) for k, v in stage_vars.items()}

    out = {
        "rmse_test": r4(rmse),
        "r2_test": r4(r2),
        "crps_test": r4(crps),
        "cov90_test": r4(cov90),
        "smooth_rmse_test": r4(smooth_rmse),
        "smooth_r2_test": r4(smooth_r2),
        "active_stages": active_names,
        "stage_shares": stage_shares,
        "stage_details": stage_details,
        "seconds": round(elapsed_s, 1),
    }
    if model.surrogate_spec is not None:
        fid = getattr(model.surrogate_spec, "fidelity", None)
        if fid:
            out["kumo_r2_additive"] = r4(fid.get("r2_additive", 0.0))
            out["kumo_r2_ga2m"] = r4(fid.get("r2_ga2m", 0.0))
    return out


def main():
    from onceover_kumo import EpICLModel, KumoModel

    catboost_all = json.loads((RESULTS / "catboost__5000.json").read_text())
    kumo = KumoModel()
    head_arg = EPICL_HEAD_CACHE if Path(EPICL_HEAD_CACHE).is_dir() else None
    epicl = EpICLModel(head_path=head_arg, copula=True)
    print(f"Loaded KumoModel (device={kumo.device}) and EpICLModel (copula=True)", flush=True)

    sha = git_head_sha()
    rows = []
    for tid in TASK_ORDER:
        name = TASKS[tid]
        train, test = split(tid, 5000)
        feats = [c for c in train.columns if c != "y"]
        yt = test["y"].to_numpy()
        var_y = float(np.var(yt))
        y_sd = float(np.std(yt))
        print(f"\n=== {tid} ({name}): train={train.shape}, test={test.shape} ===", flush=True)

        mbfit = json.loads((RESULTS / f"mbfit_{tid}__5000.json").read_text())
        dgp_brad = json.loads((RESULTS / f"dgp_brad_{tid}__5000.json").read_text())
        cb = catboost_all[tid]

        # 1. Direct Kumo Tabular (4 estimators, 99 quantiles)
        t0 = time.perf_counter()
        kp = kumo.predict(
            train,
            test.select(feats),
            target="y",
            features=feats,
            num_estimators=4,
            quantiles=LEVELS,
            seed=0,
        )
        t_kumo = time.perf_counter() - t0
        k_mu = kp["mean"].to_numpy()
        k_Q = np.column_stack([kp[f"q{lv:g}"].to_numpy() for lv in LEVELS])
        k_rmse = float(np.sqrt(np.mean((k_mu - yt) ** 2)))
        k_r2 = float(1.0 - np.mean((k_mu - yt) ** 2) / var_y)
        k_crps = crps_quantiles(k_Q, yt)
        k_cov90 = float(np.mean((yt >= kp["q0.05"].to_numpy()) & (yt <= kp["q0.95"].to_numpy())))
        print(f"  kumo_direct:    rmse={k_rmse:.4f} r2={k_r2:.4f} crps={k_crps:.4f} cov90={k_cov90:.3f} ({t_kumo:.1f}s)", flush=True)

        # 2. Pure-Rust EpICL / KumoEpi (copula=True, 1 estimator, RFF for large n)
        rff = 256 if train.height > 1500 else None
        t0 = time.perf_counter()
        with epicl.fit(train, target="y", features=feats, num_estimators=1, rff_dim=rff, seed=0) as ef:
            ep = ef.predict(test.select(feats), quantiles=[0.05, 0.5, 0.95])
        t_epicl = time.perf_counter() - t0
        e_mu = ep["mean"].to_numpy()
        e_rmse = float(np.sqrt(np.mean((e_mu - yt) ** 2)))
        e_r2 = float(1.0 - np.mean((e_mu - yt) ** 2) / var_y)
        e_cov90 = float(np.mean((yt >= ep["q0.05"].to_numpy()) & (yt <= ep["q0.95"].to_numpy())))
        e_epi = ep["epistemic"].to_numpy()
        e_std = ep["std"].to_numpy()
        e_epi_share = float(np.mean((e_epi ** 2) / np.maximum(e_std ** 2, 1e-18)))
        print(f"  epicl_kumoepi:  rmse={e_rmse:.4f} r2={e_r2:.4f} cov90={e_cov90:.3f} epi_share={e_epi_share:.3f} ({t_epicl:.1f}s)", flush=True)

        # 3. mboostrs 0.2.13 mb.autofit(surrogate="none") — default max_mstop=2000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            m_pure = mb.autofit(train, "y", surrogate="none", folds=5, seed=0)
            t_pure = time.perf_counter() - t0
        pure_res = score_staged(m_pure, test, t_pure)
        print(
            f"  autofit_pure:   rmse={pure_res['rmse_test']:.4f} smooth={pure_res['smooth_rmse_test']:.4f} "
            f"r2={pure_res['r2_test']:.4f} crps={pure_res['crps_test']:.4f} "
            f"stages={pure_res['active_stages']} shares={pure_res['stage_shares']} ({t_pure:.1f}s)",
            flush=True,
        )

        # 4. mboostrs 0.2.13 mb.autofit(surrogate=kumo) — default max_mstop=2000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            m_kumo = mb.autofit(train, "y", surrogate=kumo, folds=5, seed=0)
            t_sk = time.perf_counter() - t0
        kumo_auto_res = score_staged(m_kumo, test, t_sk)
        print(
            f"  autofit_kumo:   rmse={kumo_auto_res['rmse_test']:.4f} smooth={kumo_auto_res['smooth_rmse_test']:.4f} "
            f"r2={kumo_auto_res['r2_test']:.4f} crps={kumo_auto_res['crps_test']:.4f} "
            f"stages={kumo_auto_res['active_stages']} shares={kumo_auto_res['stage_shares']} ({t_sk:.1f}s)",
            flush=True,
        )

        rows.append({
            "task_id": tid,
            "dataset": name,
            "n_train": int(train.height),
            "n_test": int(test.height),
            "p": int(len(feats)),
            "y_sd_test": r4(y_sd),
            "legacy_mbfit": {
                "rmse_test": r4(mbfit["rmse_test"]),
                "r2_test": r4(1.0 - (mbfit["rmse_test"] ** 2) / var_y),
                "crps_test": r4(mbfit["crps_test"]),
                "seconds": r4(mbfit["seconds"]),
            },
            "autofit_pure": pure_res,
            "autofit_kumo": kumo_auto_res,
            "dgp_spec_smooth": {
                "rmse_test": r4(dgp_brad["fits"]["spec"]["rmse_test"]),
                "r2_test": r4(1.0 - (dgp_brad["fits"]["spec"]["rmse_test"] ** 2) / var_y),
                "crps_test": r4(dgp_brad["fits"]["spec"]["crps_test"]),
                "seconds": r4(dgp_brad["fits"]["spec"]["seconds"]),
            },
            "dgp_spec_brad": {
                "rmse_test": r4(dgp_brad["fits"]["spec+brad"]["rmse_test"]),
                "r2_test": r4(1.0 - (dgp_brad["fits"]["spec+brad"]["rmse_test"] ** 2) / var_y),
                "crps_test": r4(dgp_brad["fits"]["spec+brad"]["crps_test"]),
                "seconds": r4(dgp_brad["fits"]["spec+brad"]["seconds"]),
            },
            "catboost": {
                "rmse_test": r4(cb["rmse_test"]),
                "r2_test": r4(1.0 - (cb["rmse_test"] ** 2) / var_y),
                "crps_test": r4(cb["crps_test"]),
                "seconds": r4(cb["seconds"]),
            },
            "kumo_direct": {
                "rmse_test": r4(k_rmse),
                "r2_test": r4(k_r2),
                "crps_test": r4(k_crps),
                "cov90_test": r4(k_cov90),
                "seconds": round(t_kumo, 1),
            },
            "epicl_kumoepi": {
                "rmse_test": r4(e_rmse),
                "r2_test": r4(e_r2),
                "cov90_test": r4(e_cov90),
                "epistemic_var_share": r4(e_epi_share),
                "rff_dim": rff,
                "seconds": round(t_epicl, 1),
            },
        })

        payload = {
            "provenance": {
                "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "commit": {"sha": sha, "dirty": False},
                "platform": platform.platform(),
                "versions": {
                    "mboostrs": mb.__version__,
                    "onceover_kumo": "0.1.5",
                    "kumo_device": kumo.device,
                },
                "protocol": {
                    "seed": 5000,
                    "max_mstop": 2000,
                    "folds": 5,
                    "note": "Identical seed-5000 train/test splits as benches/kumo_distill; legacy_mbfit, dgp_spec_smooth, dgp_spec_brad, and catboost loaded from benches/kumo_distill/results.",
                },
            },
            "tasks": rows,
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print("\nSaved", OUT_PATH, flush=True)


if __name__ == "__main__":
    main()
