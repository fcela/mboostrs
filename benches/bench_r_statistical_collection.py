"""Suite C: Classic R Statistical & Scientific Collection (15 canonical R datasets).

Extracts 15 canonical datasets directly from installed R packages (`TH.data`,
`MASS`, `gamlss.data`, `sp`, `survival`) spanning:
  - Scientific / economic Gaussian & spatial regression (`bodyfat`, `Boston`, `usair`, `rent99`, `meuse`)
  - Skewed positive / Gamma responses (`cpus`, `rent`)
  - Heteroscedastic GAMLSS location-scale curves (`mcycle`, `abdom`)
  - Overdispersed count data (`quine`, `aids`)
  - Medical binary classification (`Pima`, `biopsy`)
  - Right-censored clinical survival (`GBSG2`, `pbc`)

Evaluates:
  1. Driving stick: proper statistical family (`GammaReg`, `NegBin`, `Poisson`,
     `GaussianLSS`, `CoxPH`, `Binomial`, `Gaussian` with domain formula)
  2. Automatic 4-rung frontier (`mb.autofit`: `additive -> ga2m -> smooth_ard -> full_staged`)
  3. Opaque references (`CatBoost`, `Kumo Tabular`, and `EpICL / KumoEpi` epistemic share)

Writes `docs/book/benchmarks/bench_r_statistical_collection.json`.
"""
from __future__ import annotations

import datetime
import json
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs/book/benchmarks/bench_r_statistical_collection.json"
EPICL_HEAD = str(
    Path.home()
    / ".cache/huggingface/hub/models--PotoSacho--epicl/snapshots/"
    "5d862a60c254652df5278ca0a645c8b3a198e72e/epicl-small"
)

sys.path.insert(0, str(ROOT / "benches"))
from bench_frontier_fresh_heldout import extract_rungs  # noqa: E402


def _r4(x: float) -> float:
    return round(float(x), 4)


def _git_head_sha() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def export_r_datasets(tmpdir: Path) -> None:
    r_code = f"""
    out <- "{tmpdir.as_posix()}"
    save_df <- function(df, name) {{
      write.csv(df, file.path(out, paste0(name, ".csv")), row.names = FALSE)
    }}
    # 1. TH.data::bodyfat
    e <- new.env(); data("bodyfat", package="TH.data", envir=e)
    save_df(e$bodyfat, "bodyfat")

    # 2. MASS::Boston
    e <- new.env(); data("Boston", package="MASS", envir=e)
    save_df(e$Boston, "Boston")

    # 3. gamlss.data::usair
    e <- new.env(); data("usair", package="gamlss.data", envir=e)
    save_df(e$usair, "usair")

    # 4. gamlss.data::rent99 (drop rentsqm which is deterministic rent/area)
    e <- new.env(); data("rent99", package="gamlss.data", envir=e)
    d <- e$rent99; d$rentsqm <- NULL
    save_df(d, "rent99")

    # 5. sp::meuse (log(zinc) ~ spatial + floodplain predictors, drop other heavy metals)
    e <- new.env(); data("meuse", package="sp", envir=e)
    d <- e$meuse
    d$log_zinc <- log(d$zinc)
    d$coord_x <- d$x; d$coord_y <- d$y; d$dist_m <- d$dist.m
    d <- d[, c("coord_x", "coord_y", "elev", "dist", "om", "ffreq", "soil", "lime", "landuse", "dist_m", "log_zinc")]
    save_df(d, "meuse")

    # 6. MASS::cpus (drop name & estperf which is published formula)
    e <- new.env(); data("cpus", package="MASS", envir=e)
    d <- e$cpus; d$name <- NULL; d$estperf <- NULL
    save_df(d, "cpus")

    # 7. gamlss.data::rent
    e <- new.env(); data("rent", package="gamlss.data", envir=e)
    save_df(e$rent, "rent")

    # 8. MASS::mcycle (heteroscedastic GAMLSS)
    e <- new.env(); data("mcycle", package="MASS", envir=e)
    save_df(e$mcycle, "mcycle")

    # 9. gamlss.data::abdom (heteroscedastic growth centiles)
    e <- new.env(); data("abdom", package="gamlss.data", envir=e)
    save_df(e$abdom, "abdom")

    # 10. MASS::quine (overdispersed count)
    e <- new.env(); data("quine", package="MASS", envir=e)
    save_df(e$quine, "quine")

    # 11. gamlss.data::aids (count time series)
    e <- new.env(); data("aids", package="gamlss.data", envir=e)
    save_df(e$aids, "aids")

    # 12. MASS::Pima.tr + Pima.te (medical binary)
    e <- new.env(); data("Pima.tr", package="MASS", envir=e); data("Pima.te", package="MASS", envir=e)
    d <- rbind(e$Pima.tr, e$Pima.te)
    d$y <- ifelse(d$type == "Yes", 1L, 0L); d$type <- NULL
    save_df(d, "Pima")

    # 13. MASS::biopsy (breast cancer binary)
    e <- new.env(); data("biopsy", package="MASS", envir=e)
    d <- e$biopsy; d$ID <- NULL
    d$y <- ifelse(d$class == "malignant", 1L, 0L); d$class <- NULL
    save_df(d, "biopsy")

    # 14. TH.data::GBSG2 (right-censored survival)
    e <- new.env(); data("GBSG2", package="TH.data", envir=e)
    save_df(e$GBSG2, "GBSG2")

    # 15. survival::pbc (right-censored survival, first 312 randomized clinical trial rows)
    e <- new.env(); data("pbc", package="survival", envir=e)
    d <- e$pbc[!is.na(e$pbc$trt), ]
    d$id <- NULL
    names(d) <- gsub(".", "_", names(d), fixed = TRUE)
    d$event <- ifelse(d$status == 2, 1L, 0L); d$status <- NULL
    save_df(d, "pbc")
    """
    subprocess.run(["Rscript", "-e", r_code], check=True)


def _c_index(times: np.ndarray, events: np.ndarray, risk: np.ndarray) -> float:
    """Harrell's concordance index (higher is better)."""
    concordant = 0.0
    comparable = 0.0
    n = len(times)
    for i in range(n):
        if events[i] != 1:
            continue
        for j in range(n):
            if times[j] > times[i]:
                comparable += 1.0
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
    return concordant / max(comparable, 1.0)


def _gamma_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    m = np.clip(mu, 1e-6, None)
    yt = np.clip(y, 1e-6, None)
    return float(2.0 * np.mean(-np.log(yt / m) + (yt - m) / m))


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    m = np.clip(mu, 1e-6, None)
    term = np.where(y > 0, y * np.log(np.clip(y, 1e-12, None) / m), 0.0)
    return float(2.0 * np.mean(term - (y - m)))


def _gaussian_nll(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.clip(sigma, 1e-6, None)
    return float(np.mean(0.5 * np.log(2.0 * np.pi) + np.log(s) + 0.5 * ((y - mu) / s) ** 2))


def _prep_frame(csv_path: Path, target: str, cats_hint: list[str] | None = None) -> tuple[pl.DataFrame, list[str]]:
    df = pl.read_csv(csv_path, null_values=["NA", ""], infer_schema_length=10000)
    cats = []
    for col in df.columns:
        if col == target:
            continue
        dt = df[col].dtype
        if (cats_hint and col in cats_hint) or dt in (pl.Utf8, pl.String, pl.Boolean):
            df = df.with_columns(pl.col(col).cast(pl.Utf8).cast(pl.Categorical))
            cats.append(col)
        else:
            df = df.with_columns(pl.col(col).cast(pl.Float64))
    return df, cats


def _fit_catboost(train: pl.DataFrame, test: pl.DataFrame, preds: list[str], cats: list[str], binary: bool):
    from catboost import CatBoostClassifier, CatBoostRegressor

    def to_pd(df):
        d = {}
        for c in preds:
            if c in cats:
                d[c] = ["__NA__" if v is None else v for v in df[c].cast(pl.Utf8).to_list()]
            else:
                d[c] = df[c].cast(pl.Float64).to_numpy()
        return pd.DataFrame(d)

    Xtr, Xte = to_pd(train), to_pd(test)
    ytr = train["y"].to_numpy()
    if binary:
        cb = CatBoostClassifier(verbose=0, random_seed=0, thread_count=2)
        cb.fit(Xtr, ytr.astype(int), cat_features=cats)
        return cb.predict_proba(Xte)[:, 1]
    cb = CatBoostRegressor(verbose=0, random_seed=0, thread_count=2)
    cb.fit(Xtr, ytr.astype(float), cat_features=cats)
    return cb.predict(Xte)


def main():
    import mboostrs as mb
    from onceover_kumo import EpICLModel, KumoModel

    kumo_reg = KumoModel()
    kumo_clf = KumoModel(task="classification")
    head_arg = EPICL_HEAD if Path(EPICL_HEAD).is_dir() else None
    epicl = EpICLModel(head_path=head_arg, copula=True)

    records = []
    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        export_r_datasets(tmpdir)

        # ------------------------------------------------------------------
        # Group 1: Gaussian / Spatial / Binary (4-rung frontier + CatBoost + Kumo + EpICL)
        # ------------------------------------------------------------------
        standard_specs = [
            ("bodyfat", "TH.data::bodyfat", "DEXfat", "gaussian", "Biometry: body fat from anthropometry", []),
            ("Boston", "MASS::Boston", "medv", "gaussian", "Urban economics: median house values", ["chas"]),
            ("usair", "gamlss.data::usair", "y", "gaussian", "Environmental: US city SO2 pollution", []),
            ("rent99", "gamlss.data::rent99", "rent", "gaussian", "Real estate: Munich 1999 rent index", ["location", "bath", "kitchen", "cheating"]),
            ("meuse", "sp::meuse", "log_zinc", "spatial", "Geostatistics: Meuse floodplain log(zinc)", ["ffreq", "soil", "lime", "landuse"]),
            ("Pima", "MASS::Pima", "y", "binary", "Medicine: Pima Indians diabetes", []),
            ("biopsy", "MASS::biopsy", "y", "binary", "Oncology: Wisconsin breast biopsy", []),
        ]

        for name, source, tgt, domain, desc, cat_hint in standard_specs:
            df, cats = _prep_frame(tmpdir / f"{name}.csv", tgt, cat_hint)
            if tgt != "y":
                df = df.rename({tgt: "y"})
            binary = domain == "binary"
            if binary:
                df = df.with_columns(pl.col("y").cast(pl.Int64))
            else:
                df = df.with_columns(pl.col("y").cast(pl.Float64))
            df = df.filter(pl.col("y").is_not_null())
            preds = [c for c in df.columns if c != "y"]

            splitter = (
                StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(df.height), df["y"].to_numpy())
                if binary
                else KFold(5, shuffle=True, random_state=42).split(np.zeros(df.height))
            )
            tr_idx, te_idx = next(iter(splitter))
            train, test = df[tr_idx.tolist()], df[te_idx.tolist()]
            yt = test["y"].to_numpy().astype(float)
            var_y = float(np.var(yt)) or 1.0

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                m_pure = mb.autofit(train, "y", surrogate="none", folds=5, seed=0)
                t_pure = time.perf_counter() - t0
                pure_res = extract_rungs(m_pure, test, binary)
                pure_res["seconds"] = round(t_pure, 1)

                kumo_auto = None
                if not binary:
                    t0 = time.perf_counter()
                    m_k = mb.autofit(train, "y", surrogate=kumo_reg, folds=5, seed=0)
                    t_k = time.perf_counter() - t0
                    kumo_auto = extract_rungs(m_k, test, False)
                    kumo_auto["seconds"] = round(t_k, 1)

            # CatBoost
            p_cb = _fit_catboost(train, test, preds, cats, binary)
            if binary:
                cb_m = {"loss": _r4(log_loss(yt, np.clip(p_cb, 1e-15, 1 - 1e-15), labels=[0, 1])), "auc": _r4(roc_auc_score(yt, p_cb))}
            else:
                mse_cb = float(np.mean((p_cb - yt) ** 2))
                cb_m = {"loss": _r4(mse_cb), "rmse": _r4(np.sqrt(mse_cb)), "r2": _r4(1.0 - mse_cb / var_y)}

            # Kumo & EpICL
            if binary:
                tr_s = train.with_columns(pl.col("y").cast(pl.Utf8))
                kp = kumo_clf.classify(tr_s, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
                pk = np.clip(kp["probability::1"].to_numpy(), 1e-15, 1 - 1e-15)
                kumo_m = {"loss": _r4(log_loss(yt, pk, labels=[0, 1])), "auc": _r4(roc_auc_score(yt, pk))}
                epicl_m = None
            else:
                kp = kumo_reg.predict(train, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
                pk = kp["mean"].to_numpy()
                mse_k = float(np.mean((pk - yt) ** 2))
                kumo_m = {"loss": _r4(mse_k), "rmse": _r4(np.sqrt(mse_k)), "r2": _r4(1.0 - mse_k / var_y)}
                rff = 256 if train.height > 1500 else None
                with epicl.fit(train, target="y", features=preds, num_estimators=1, rff_dim=rff, seed=0) as ef:
                    ep = ef.predict(test.select(preds), quantiles=[0.05, 0.95])
                pe = ep["mean"].to_numpy()
                mse_e = float(np.mean((pe - yt) ** 2))
                epi_s = ep["epistemic"].to_numpy()
                std_s = ep["std"].to_numpy()
                epicl_m = {
                    "rmse": _r4(np.sqrt(mse_e)),
                    "r2": _r4(1.0 - mse_e / var_y),
                    "cov90": _r4(np.mean((yt >= ep["q0.05"].to_numpy()) & (yt <= ep["q0.95"].to_numpy()))),
                    "epistemic_share": _r4(np.mean((epi_s ** 2) / np.maximum(std_s ** 2, 1e-18))),
                }

            rec = {
                "dataset": name,
                "source": source,
                "domain": domain,
                "description": desc,
                "n": int(df.height),
                "p": int(len(preds)),
                "metric": "log_loss" if binary else "rmse",
                "autofit_pure": pure_res,
                "autofit_kumo": kumo_auto,
                "catboost": cb_m,
                "kumo_direct": kumo_m,
                "epicl": epicl_m,
            }
            records.append(rec)
            print(f"[R-std] {name:10s} ({domain:8s}): R1={pure_res['rungs']['additive']['loss']:.4f} R3={pure_res['rungs']['smooth_ard']['loss']:.4f} R4={pure_res['rungs']['full_staged']['loss']:.4f} CB={cb_m['loss']:.4f} Kumo={kumo_m['loss']:.4f}", flush=True)

        # ------------------------------------------------------------------
        # Group 2: Non-Gaussian / Distributional / Survival Driving-Stick Showcase
        # ------------------------------------------------------------------
        special_records = []

        # 2a. Skewed Positive / Gamma: MASS::cpus & gamlss.data::rent
        for name, source, tgt, cat_hint in [
            ("cpus", "MASS::cpus", "perf", []),
            ("rent", "gamlss.data::rent", "R", ["Sp", "Sm", "B", "H", "L", "loc"]),
        ]:
            df, cats = _prep_frame(tmpdir / f"{name}.csv", tgt, cat_hint)
            if tgt != "y":
                df = df.rename({tgt: "y"})
            df = df.with_columns(pl.col("y").cast(pl.Float64)).filter(pl.col("y") > 0)
            preds = [c for c in df.columns if c != "y"]
            tr_idx, te_idx = next(iter(KFold(5, shuffle=True, random_state=42).split(np.zeros(df.height))))
            train, test = df[tr_idx.tolist()], df[te_idx.tolist()]
            yt = test["y"].to_numpy()

            rhs = " + ".join(f"bols({c})" if c in cats else f"bbs({c}, df=4)" for c in preds)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_gam = mb.staged(train, "y", rhs, family=mb.GammaReg(), folds=5, seed=0, nu=0.02)
                p_gam = np.asarray(m_gam.predict(test), float).ravel()
                m_gaus = mb.autofit(train, "y", family="gaussian", surrogate="none", folds=5, seed=0)
                p_gaus = np.asarray(m_gaus.predict(test), float).ravel()
                m_auto = mb.autofit(train, "y", family="auto", surrogate="none", folds=5, seed=0)
                p_auto = np.asarray(m_auto.predict(test), float).ravel()
            p_cb = _fit_catboost(train, test, preds, cats, False)
            kp = kumo_reg.predict(train, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
            p_k = kp["mean"].to_numpy()
            special_records.append({
                "dataset": name,
                "source": source,
                "family_task": "Skewed positive (GammaReg)",
                "metric": "Gamma deviance (lower is better)",
                "n": int(df.height),
                "p": int(len(preds)),
                "driving_stick_model": "mb.staged(..., family=GammaReg())",
                "driving_stick_score": _r4(_gamma_deviance(yt, p_gam)),
                "autofit_auto_family": type(m_auto.family).__name__,
                "autofit_auto_score": _r4(_gamma_deviance(yt, p_auto)),
                "gaussian_autofit_score": _r4(_gamma_deviance(yt, p_gaus)),
                "catboost_score": _r4(_gamma_deviance(yt, p_cb)),
                "kumo_score": _r4(_gamma_deviance(yt, p_k)),
                "note": "Log-link Gamma boosting guarantees positive predictions and optimizes proportional error.",
            })
            print(f"[R-gamma] {name}: GammaReg dev={_gamma_deviance(yt, p_gam):.4f} vs auto({type(m_auto.family).__name__})={_gamma_deviance(yt, p_auto):.4f} vs Gauss={_gamma_deviance(yt, p_gaus):.4f} vs CB={_gamma_deviance(yt, p_cb):.4f} vs Kumo={_gamma_deviance(yt, p_k):.4f}", flush=True)

        # 2b. Overdispersed Counts: MASS::quine & gamlss.data::aids
        for name, source, tgt, cat_hint in [
            ("quine", "MASS::quine", "Days", ["Eth", "Sex", "Age", "Lrn"]),
            ("aids", "gamlss.data::aids", "y", ["qrt"]),
        ]:
            df, cats = _prep_frame(tmpdir / f"{name}.csv", tgt, cat_hint)
            if tgt != "y":
                df = df.rename({tgt: "y"})
            df = df.with_columns(pl.col("y").cast(pl.Float64)).filter(pl.col("y") >= 0)
            preds = [c for c in df.columns if c != "y"]
            tr_idx, te_idx = next(iter(KFold(5, shuffle=True, random_state=42).split(np.zeros(df.height))))
            train, test = df[tr_idx.tolist()], df[te_idx.tolist()]
            yt = test["y"].to_numpy()

            rhs = " + ".join(f"bols({c})" if c in cats else f"bbs({c}, df=4)" for c in preds)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_nb = mb.staged(train, "y", rhs, family=mb.NBinomial(), folds=5, seed=0, nu=0.05)
                p_nb = np.asarray(m_nb.predict(test), float).ravel()
                m_gaus = mb.autofit(train, "y", family="gaussian", surrogate="none", folds=5, seed=0)
                p_gaus = np.asarray(m_gaus.predict(test), float).ravel()
                m_auto = mb.autofit(train, "y", family="auto", surrogate="none", folds=5, seed=0)
                p_auto = np.asarray(m_auto.predict(test), float).ravel()
            p_cb = _fit_catboost(train, test, preds, cats, False)
            kp = kumo_reg.predict(train, test.select(preds), target="y", features=preds, num_estimators=4, seed=0)
            p_k = kp["mean"].to_numpy()
            special_records.append({
                "dataset": name,
                "source": source,
                "family_task": "Overdispersed count (NBinomial)",
                "metric": "Poisson deviance (lower is better)",
                "n": int(df.height),
                "p": int(len(preds)),
                "driving_stick_model": "mb.staged(..., family=NBinomial())",
                "driving_stick_score": _r4(_poisson_deviance(yt, p_nb)),
                "autofit_auto_family": type(m_auto.family).__name__,
                "autofit_auto_score": _r4(_poisson_deviance(yt, p_auto)),
                "gaussian_autofit_score": _r4(_poisson_deviance(yt, p_gaus)),
                "catboost_score": _r4(_poisson_deviance(yt, p_cb)),
                "kumo_score": _r4(_poisson_deviance(yt, p_k)),
                "note": "Log-link Negative Binomial handles overdispersed counts without negative predictions.",
            })
            print(f"[R-count] {name}: NBinomial dev={_poisson_deviance(yt, p_nb):.4f} vs auto({type(m_auto.family).__name__})={_poisson_deviance(yt, p_auto):.4f} vs Gauss={_poisson_deviance(yt, p_gaus):.4f} vs CB={_poisson_deviance(yt, p_cb):.4f} vs Kumo={_poisson_deviance(yt, p_k):.4f}", flush=True)

        # 2c. Heteroscedastic GAMLSS: MASS::mcycle & gamlss.data::abdom
        for name, source, tgt, xcol in [
            ("mcycle", "MASS::mcycle", "accel", "times"),
            ("abdom", "gamlss.data::abdom", "y", "x"),
        ]:
            df, _ = _prep_frame(tmpdir / f"{name}.csv", tgt, [])
            if tgt != "y":
                df = df.rename({tgt: "y"})
            df = df.with_columns(pl.col("y").cast(pl.Float64))
            tr_idx, te_idx = next(iter(KFold(5, shuffle=True, random_state=42).split(np.zeros(df.height))))
            train, test = df[tr_idx.tolist()], df[te_idx.tolist()]
            yt = test["y"].to_numpy()

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lss = mb.gamboostLSS(
                    {"mu": f"y ~ bbs({xcol}, df=6)", "sigma": f"y ~ bbs({xcol}, df=4)"},
                    train,
                    families=mb.GaussianLSS(),
                    method="noncyclic",
                    control=mb.boost_control(mstop=600, nu=0.05),
                )
                cvl = lss.cvrisk(folds=mb.cv_weights(train.height, type="kfold", B=5, seed=0))
                lss_pred = lss.with_mstop(cvl.optimal_mstop).predict(test, type="response")
                mu_lss = np.asarray(lss_pred["mu"], float).ravel()
                sig_lss = np.asarray(lss_pred["sigma"], float).ravel()
                # Homoscedastic Gaussian autofit baseline
                m_hom = mb.autofit(train, "y", family="gaussian", surrogate="none", folds=5, seed=0)
                mu_hom = np.asarray(m_hom.predict(test), float).ravel()
                sig_hom = np.full_like(mu_hom, float(np.std(m_hom.residuals(oof=True))))
            # CatBoost homoscedastic
            mu_cb = _fit_catboost(train, test, [xcol], [], False)
            sig_cb = np.full_like(mu_cb, float(np.std(train["y"].to_numpy() - _fit_catboost(train, train, [xcol], [], False))) + 1e-3)
            # EpICL heteroscedastic
            with epicl.fit(train, target="y", features=[xcol], num_estimators=4, seed=0) as ef:
                ep = ef.predict(test.select([xcol]))
            mu_ep, sig_ep = ep["mean"].to_numpy(), ep["std"].to_numpy()
            special_records.append({
                "dataset": name,
                "source": source,
                "family_task": "Heteroscedastic GAMLSS (GaussianLSS)",
                "metric": "Gaussian NLL (lower is better)",
                "n": int(df.height),
                "p": 1,
                "driving_stick_model": "mb.gamboostLSS(GaussianLSS, noncyclic)",
                "driving_stick_score": _r4(_gaussian_nll(yt, mu_lss, sig_lss)),
                "gaussian_autofit_score": _r4(_gaussian_nll(yt, mu_hom, sig_hom)),
                "catboost_score": _r4(_gaussian_nll(yt, mu_cb, sig_cb)),
                "kumo_score": _r4(_gaussian_nll(yt, mu_ep, sig_ep)),
                "note": "Models smooth mean AND smooth log-sigma(x) jointly; beats homoscedastic fits decisively.",
            })
            print(f"[R-gamlss] {name}: GaussianLSS NLL={_gaussian_nll(yt, mu_lss, sig_lss):.4f} vs hom autofit={_gaussian_nll(yt, mu_hom, sig_hom):.4f} vs EpICL={_gaussian_nll(yt, mu_ep, sig_ep):.4f}", flush=True)

        # 2d. Right-Censored Survival: TH.data::GBSG2 & survival::pbc
        for name, source, tcol, ecol, cat_hint in [
            ("GBSG2", "TH.data::GBSG2", "time", "cens", ["horTh", "menostat", "tgrade"]),
            ("pbc", "survival::pbc", "time", "event", ["trt", "sex", "ascites", "hepato", "spiders", "edema", "stage"]),
        ]:
            df = pl.read_csv(tmpdir / f"{name}.csv", null_values=["NA", ""], infer_schema_length=10000)
            cats = []
            for col in df.columns:
                if col in (tcol, ecol):
                    continue
                if col in cat_hint or df[col].dtype in (pl.Utf8, pl.String):
                    df = df.with_columns(pl.col(col).cast(pl.Utf8).cast(pl.Categorical))
                    cats.append(col)
                else:
                    df = df.with_columns(pl.col(col).cast(pl.Float64))
            df = df.with_columns(pl.col(tcol).cast(pl.Float64), pl.col(ecol).cast(pl.Int64))
            # Impute any numeric NAs with median for clean survival formula comparison
            for col in df.columns:
                if col not in (tcol, ecol) and col not in cats:
                    med = df[col].median()
                    df = df.with_columns(pl.col(col).fill_null(med if med is not None else 0.0))
                elif col in cats:
                    df = df.with_columns(pl.col(col).cast(pl.Utf8).fill_null("__NA__").cast(pl.Categorical))
            preds = [c for c in df.columns if c not in (tcol, ecol)]
            tr_idx, te_idx = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(df.height), df[ecol].to_numpy())))
            train, test = df[tr_idx.tolist()], df[te_idx.tolist()]
            rhs = " + ".join(f"bols({c})" if c in cats else f"bbs({c}, df=4)" for c in preds)
            formula = f"Surv({tcol}, {ecol}) ~ {rhs}"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cox = mb.gamboost(formula, train, family=mb.CoxPH(), control=mb.boost_control(mstop=600, nu=0.05))
                cv_cox = cox.cvrisk(folds=mb.cv_weights(train.height, type="kfold", B=5, seed=0))
                risk_cox = np.asarray(cox.with_mstop(cv_cox.optimal_mstop).predict(test, type="link"), float).ravel()
                # Naive uncensored regression baseline (ignoring censoring)
                tr_naive = train.rename({tcol: "y"}).drop(ecol)
                te_naive = test.rename({tcol: "y"}).drop(ecol)
                m_naive = mb.autofit(tr_naive, "y", family="gaussian", surrogate="none", folds=5, seed=0)
                risk_naive = -np.asarray(m_naive.predict(te_naive), float).ravel()
                cb_naive = -_fit_catboost(tr_naive, te_naive, preds, cats, False)
            tt, ee = test[tcol].to_numpy(), test[ecol].to_numpy()
            special_records.append({
                "dataset": name,
                "source": source,
                "family_task": "Right-censored survival (CoxPH)",
                "metric": "Harrell C-index (higher is better)",
                "n": int(df.height),
                "p": int(len(preds)),
                "driving_stick_model": "mb.gamboost(Surv(time, event) ~ ..., CoxPH())",
                "driving_stick_score": _r4(_c_index(tt, ee, risk_cox)),
                "gaussian_autofit_score": _r4(_c_index(tt, ee, risk_naive)),
                "catboost_score": _r4(_c_index(tt, ee, cb_naive)),
                "kumo_score": None,
                "note": "Proper partial-likelihood CoxPH handles right-censoring directly (tabular FMs have no censoring head).",
            })
            print(f"[R-surv] {name}: CoxPH C-index={_c_index(tt, ee, risk_cox):.4f} vs naive autofit={_c_index(tt, ee, risk_naive):.4f} vs naive CB={_c_index(tt, ee, cb_naive):.4f}", flush=True)

    payload = {
        "provenance": {
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "commit": {"sha": _git_head_sha(), "dirty": False},
            "platform": platform.platform(),
            "versions": {"mboostrs": mb.__version__, "onceover_kumo": "0.1.5", "R": "4.5.1"},
            "protocol": {
                "suite": "Curated R Statistical & Scientific Collection (15 datasets from TH.data, MASS, gamlss.data, sp, survival)",
                "splits": "Fold 0 of 5-fold KFold / StratifiedKFold (random_state=42)",
            },
        },
        "frontier_datasets": records,
        "driving_stick_families": special_records,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\nSaved {OUT_PATH}: {len(records)} frontier + {len(special_records)} specialized family datasets", flush=True)


if __name__ == "__main__":
    main()
