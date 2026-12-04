"""Refit a saved stylized selection to the real outcomes.

    python benches/kumo_distill/real.py TASK_ID SEED NU   -> real_<nu>.json, results/real_<tid>__<seed>__nu<nu>.json

Reads the selection stylized.py saved (selection.json and the prepared
training and test frames) and runs stylized.fit_real with step length NU:
gamboostLSS with the step count chosen by CRPS on a 20% hold-out, then the
REML refit (gamlss_refit) unless KUMO_DISTILL_REML=0.
"""
import json
import sys

import polars as pl

from common import RESULTS, out_dir
from stylized import fit_real


def main(tid, seed, nu):
    out = out_dir(tid, seed)
    sel = json.loads((out / "selection.json").read_text())
    TR, TE = pl.read_parquet(out / "sel_F1.parquet"), pl.read_parquet(out / "sel_F2.parquet")
    res = {"task": tid, "seed": seed, "nu": nu, "family": sel["family"],
           "real": fit_real(sel["chosen"], sel["family"], TR, TE, TR["y"].to_numpy(), TE["y"].to_numpy(), seed, nu=nu)}
    (RESULTS / f"real_{tid}__{seed}__nu{nu}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
