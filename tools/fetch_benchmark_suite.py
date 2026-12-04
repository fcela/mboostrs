#!/usr/bin/env python3
"""Fetch the benchmark dataset suite into a shared directory outside the repository.

    python tools/fetch_benchmark_suite.py [--root PATH] [--only tabarena,R,beyondarena]

Collections written under ROOT (default ~/src/datasets/benchmarks):

    tabarena/     the 51 TabArena v0.1 tasks (data parquet and official splits) from OpenML
    R/<package>/  every dataset shipped by mboost, TH.data, gamlss, gamlss.data, gamlss.dist
                  and gamboostLSS, as .rds, and where tabular as .parquet plus .schema.json
    beyondarena/  the Hugging Face dataset repository TabArena/BeyondArena, same layout as the repo

Each collection gets manifest.json and manifest.csv; ROOT gets README.md. Downloads go to
<file>.part and are renamed on completion; an existing file of the expected size is skipped and
an interrupted .part file is resumed with an HTTP Range request. The data is never committed;
only this script and tools/benchmark_suite/ are.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SUITE = HERE / "benchmark_suite"
USER_AGENT = "benchmark-suite-fetch/1.0 (python-urllib)"
HF_REPO = "TabArena/BeyondArena"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main?recursive=true"
HF_FILE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/"
R_PACKAGES = ["mboost", "TH.data", "gamlss", "gamlss.data", "gamlss.dist", "gamboostLSS"]
WORKERS = 4
RETRIES = 6
GIB = 2**30

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# --------------------------------------------------------------------------- downloads


class TransientError(Exception):
    pass


def _open(url: str, headers: dict[str, str] | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def http_json(url: str) -> tuple[object, str | None]:
    """GET a JSON document with retries; return it with the rel=next link, if any."""
    for attempt in range(RETRIES):
        try:
            with _open(url) as r:
                link = r.headers.get("Link") or ""
                m = re.search(r'<([^>]+)>;\s*rel="next"', link)
                return json.load(r), (m.group(1) if m else None)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                raise
            if attempt == RETRIES - 1:
                raise
            time.sleep(min(2**attempt, 60))
    raise AssertionError("unreachable")


def download(url: str, dest: Path, expected: int | None = None) -> str:
    """Download url to dest through dest.part. Returns "skipped" or "downloaded"."""
    if dest.exists() and (expected is None or dest.stat().st_size == expected) and dest.stat().st_size > 0:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            _fetch_into(url, part, expected)
            size = part.stat().st_size
            if dest.suffix == ".arff" and b"@relation" not in part.read_bytes()[:4096].lower():
                head = part.read_bytes()[:80]
                part.unlink()
                raise TransientError(f"not an ARFF file (server returned {head!r})")
            if expected is not None and size != expected:
                part.unlink()
                raise TransientError(f"size {size} != expected {expected}")
            os.replace(part, dest)
            return "downloaded"
        except (urllib.error.URLError, TimeoutError, ConnectionError, TransientError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code not in (429, 416):
                raise
            last = e
            time.sleep(min(2**attempt, 60))
    raise RuntimeError(f"giving up on {url}: {last}")


def _fetch_into(url: str, part: Path, expected: int | None) -> None:
    have = part.stat().st_size if part.exists() else 0
    if expected is not None and have > expected:
        part.unlink()
        have = 0
    if expected is not None and have == expected:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        resp = _open(url, headers)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # the part file does not fit the remote file; restart
            part.unlink(missing_ok=True)
            raise TransientError("range not satisfiable") from e
        raise
    with resp:
        mode = "ab" if (have and resp.status == 206) else "wb"
        with open(part, mode) as f:
            shutil.copyfileobj(resp, f, 1 << 20)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


class Hasher:
    """sha256 with a cache keyed by (relative path, size, mtime) so reruns do not rehash 10 GiB."""

    def __init__(self, root: Path):
        self.root = root
        self.cache_path = root / ".sha256_cache.json"
        try:
            self.cache = json.loads(self.cache_path.read_text())
        except (OSError, ValueError):
            self.cache = {}
        self.lock = threading.Lock()

    def __call__(self, path: Path) -> str:
        st = path.stat()
        key = str(path.relative_to(self.root))
        stamp = [st.st_size, int(st.st_mtime)]
        with self.lock:
            hit = self.cache.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
        digest = sha256_of(path)
        with self.lock:
            self.cache[key] = [stamp, digest]
        return digest

    def save(self) -> None:
        self.cache_path.write_text(json.dumps(self.cache))


def run_downloads(jobs: list[tuple[str, Path, int | None]], label: str, failures: list[str]) -> dict[str, int]:
    """Run (url, dest, expected_size) jobs on WORKERS threads, one progress line per file."""
    counts = {"downloaded": 0, "skipped": 0, "failed": 0, "bytes": 0}
    total = len(jobs)
    done = 0

    def one(job):
        url, dest, expected = job
        return job, download(url, dest, expected)

    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(one, j): j for j in jobs}
        for fut in as_completed(futs):
            url, dest, _ = futs[fut]
            done += 1
            try:
                _, status = fut.result()
                counts[status] += 1
                size = dest.stat().st_size
                if status == "downloaded":
                    counts["bytes"] += size
                log(f"[{label} {done}/{total}] {status} {dest.name} ({size:,} bytes)")
            except Exception as e:  # noqa: BLE001 - report every failure and continue
                counts["failed"] += 1
                failures.append(f"{label}: {url}: {e}")
                log(f"[{label} {done}/{total}] FAILED {dest.name}: {e}")
    return counts


# --------------------------------------------------------------------------- manifests


def file_entry(root: Path, path: Path, hasher: Hasher) -> dict:
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": hasher(path)}


def write_manifest(coll_dir: Path, rows: list[dict]) -> None:
    (coll_dir / "manifest.json").write_text(json.dumps(rows, indent=1) + "\n")
    cols = [
        "name", "collection", "package_or_task_id", "problem_type", "target", "n_rows", "n_columns",
        "file_paths", "file_bytes", "total_bytes", "file_sha256", "source_url", "license",
    ]  # fmt: skip
    with open(coll_dir / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            fl = r["files"]
            w.writerow([
                r["name"], r["collection"], r["package_or_task_id"], r["problem_type"], r["target"] or "",
                "" if r["n_rows"] is None else r["n_rows"], "" if r["n_columns"] is None else r["n_columns"],
                ";".join(x["path"] for x in fl), ";".join(str(x["bytes"]) for x in fl),
                sum(x["bytes"] for x in fl), ";".join(x["sha256"] for x in fl),
                r["source_url"], r["license"] or "",
            ])  # fmt: skip


def parquet_shape(path: Path) -> tuple[int | None, int | None]:
    try:
        md = pq.ParquetFile(path).metadata
        return md.num_rows, md.num_columns
    except Exception:  # noqa: BLE001
        return None, None


# --------------------------------------------------------------------------- TabArena


def fetch_tabarena(root: Path, hasher: Hasher, failures: list[str]) -> dict:
    out = root / "tabarena"
    out.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((SUITE / "tabarena_tasks.json").read_text())
    for name in ("tabarena_tasks.json", "tabarena_v0.1.csv"):
        shutil.copyfile(SUITE / name, out / name)
    pq_jobs = [(t["parquet_url"], out / f"{t['task_id']}.parquet", t.get("parquet_bytes")) for t in tasks]
    split_jobs = [(t["splits_url"], out / f"{t['task_id']}_splits.arff", None) for t in tasks]
    counts = run_downloads(pq_jobs, "tabarena", failures)
    # The OpenML split endpoint can answer HTTP 200 with an error text for every task. Probe one file with
    # the full retry schedule; if it fails, report every missing split file without retrying each of them.
    pending = [j for j in split_jobs if not j[1].exists()]
    if pending:
        probe = pending[0]
        try:
            download(*probe)
        except Exception as e:  # noqa: BLE001
            log(f"[tabarena] split endpoint unavailable ({e}); skipping {len(pending)} split files")
            for url, _dest, _ in pending:
                failures.append(f"tabarena: {url}: split endpoint unavailable: {e}")
            counts["failed"] += len(pending)
            split_jobs = []
    if split_jobs:
        more = run_downloads(split_jobs, "tabarena-splits", failures)
        for k in ("downloaded", "skipped", "failed", "bytes"):
            counts[k] += more[k]

    meta: dict[str, dict] = {}
    with open(SUITE / "tabarena_v0.1.csv", newline="") as f:
        for r in csv.DictReader(f):
            meta.setdefault(r["task_id_str"], r)
    rows = []
    for t in tasks:
        pqf, spl = out / f"{t['task_id']}.parquet", out / f"{t['task_id']}_splits.arff"
        if not pqf.exists():
            continue
        m = meta.get(str(t["task_id"]), {})
        n_rows, n_cols = parquet_shape(pqf)
        rows.append({
            "name": t["name"], "collection": "tabarena", "package_or_task_id": str(t["task_id"]),
            "problem_type": m.get("problem_type") or t["type"], "target": t["target"],
            "n_rows": n_rows, "n_columns": n_cols,
            "files": [file_entry(root, f, hasher) for f in (pqf, spl) if f.exists()],
            "splits_available": spl.exists(),
            "source_url": t["parquet_url"], "license": None,
        })  # fmt: skip
    write_manifest(out, rows)
    return {"datasets": len(rows), "files": sum(len(r["files"]) for r in rows), **counts}


# --------------------------------------------------------------------------- R

R_SCRIPT = r"""
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
pkgs <- args[-1]
safe <- function(x) gsub("[^A-Za-z0-9._-]", "_", x)

col_info <- function(x) {
  cls <- class(x)
  type <- if (is.factor(x)) "factor"
          else if (inherits(x, "POSIXct")) "POSIXct"
          else if (inherits(x, "Date")) "Date"
          else if (is.logical(x)) "logical"
          else if (is.integer(x)) "integer"
          else if (is.numeric(x)) "double"
          else if (is.character(x)) "character"
          else "other"
  info <- list(class = as.list(cls), type = type)
  if (is.factor(x)) {
    info$levels <- as.list(levels(x))
    info$ordered <- is.ordered(x)
  }
  info
}

flatten_matrix_cols <- function(tab) {
  cols <- list()
  for (nm in names(tab)) {
    x <- tab[[nm]]
    if (is.matrix(x)) {
      cn <- colnames(x)
      if (is.null(cn)) cn <- seq_len(ncol(x))
      for (j in seq_len(ncol(x))) cols[[paste0(nm, ".", cn[j])]] <- as.vector(unclass(x)[, j])
    } else cols[[nm]] <- x
  }
  as.data.frame(cols, check.names = FALSE, stringsAsFactors = FALSE)
}

as_table <- function(obj) {
  if (is.data.frame(obj)) return(obj)
  if (inherits(obj, "ts") || inherits(obj, "mts")) {
    tt <- as.numeric(stats::time(obj))
    if (is.matrix(obj)) {
      d <- data.frame(time = tt, as.data.frame(unclass(obj)), check.names = FALSE)
    } else d <- data.frame(time = tt, value = as.numeric(obj))
    return(d)
  }
  if (is.table(obj)) return(as.data.frame(obj, stringsAsFactors = TRUE))
  if (is.matrix(obj) && (is.atomic(obj))) return(as.data.frame(obj, stringsAsFactors = FALSE))
  NULL
}

index <- list()
for (pkg in pkgs) {
  ver <- as.character(packageVersion(pkg))
  lic <- tryCatch(as.character(packageDescription(pkg)$License), error = function(e) NA_character_)
  res <- data(package = pkg)$results
  items <- if (nrow(res) == 0) character(0) else res[, "Item"]
  items <- unique(sub(" .*$", "", items))
  dir.create(file.path(root, pkg), recursive = TRUE, showWarnings = FALSE)
  for (it in items) {
    e <- new.env()
    loaded <- tryCatch(suppressWarnings(data(list = it, package = pkg, envir = e)),
                       error = function(err) structure(character(0), msg = conditionMessage(err)))
    if (length(loaded) == 0) {
      index[[length(index) + 1]] <- list(package = pkg, item = it, name = it, kind = "error",
        error = paste("data() loaded nothing", attr(loaded, "msg")), version = ver, license = lic)
      next
    }
    for (nm in loaded) {
      obj <- get(nm, envir = e)
      base <- file.path(root, pkg, safe(nm))
      saveRDS(obj, paste0(base, ".rds"))
      entry <- list(package = pkg, item = it, name = nm, base = safe(nm), kind = "other",
        class = as.list(class(obj)), version = ver, license = lic)
      tab <- tryCatch(as_table(obj), error = function(err) NULL)
      if (!is.null(tab)) {
        ok <- tryCatch({
          if (any(vapply(tab, function(c) is.matrix(c) || is.list(c) && !is.data.frame(c), logical(1)))) {
            if (any(vapply(tab, is.list, logical(1)))) stop("list column")
            tab <- flatten_matrix_cols(tab)
          }
          rn_auto <- is.integer(attr(tab, "row.names")) || identical(rownames(tab), as.character(seq_len(nrow(tab))))
          out <- tab
          if (!rn_auto) out <- cbind(.row_names = rownames(tab), tab)
          utils::write.csv(out, paste0(base, ".csv"), row.names = FALSE, na = "", fileEncoding = "UTF-8")
          cols <- lapply(out, col_info)
          schema <- list(name = nm, package = pkg, object_class = as.list(class(obj)),
                         n_rows = nrow(out), n_columns = ncol(out), row_names_column = !rn_auto,
                         columns = lapply(seq_along(cols), function(i) c(list(name = names(out)[i]), cols[[i]])))
          write_json(schema, paste0(base, ".schema.json"), auto_unbox = TRUE, pretty = TRUE, null = "null")
          TRUE
        }, error = function(err) { entry$error <<- conditionMessage(err); FALSE })
        if (ok) entry$kind <- "table"
      }
      index[[length(index) + 1]] <- entry
    }
  }
}
write_json(index, file.path(root, "_index.json"), auto_unbox = TRUE, pretty = TRUE)
"""


POLARS_BY_TYPE = {"integer": pl.Int32, "double": pl.Float64, "character": pl.String, "other": pl.String}


def csv_to_parquet(csv_path: Path, schema_path: Path, out_path: Path) -> tuple[int, int]:
    schema = json.loads(schema_path.read_text())
    cols = schema["columns"]
    df = pl.read_csv(
        csv_path, infer_schema=False, null_values=[""], encoding="utf8", truncate_ragged_lines=False,
    )  # fmt: skip
    exprs = []
    for c, name in zip(cols, df.columns, strict=True):
        s = pl.col(name)
        t = c["type"]
        if t == "factor":
            levels = [str(x) for x in c["levels"]]
            exprs.append(s.cast(pl.Enum(levels)).alias(name))
        elif t == "logical":
            exprs.append(pl.when(s.is_null()).then(None).otherwise(s == "TRUE").alias(name))
        elif t == "Date":
            exprs.append(s.str.to_date("%Y-%m-%d", strict=False).alias(name))
        elif t == "POSIXct":
            exprs.append(s.str.to_datetime(strict=False).alias(name))
        elif t == "integer":
            exprs.append(s.cast(pl.Int32).alias(name))
        elif t == "double":
            exprs.append(s.cast(pl.Float64).alias(name))
        else:
            exprs.append(s.cast(pl.String).alias(name))
    df = df.select(exprs)
    df.write_parquet(out_path)
    return df.height, df.width


def fetch_r(root: Path, hasher: Hasher, failures: list[str]) -> dict:
    out = root / "R"
    out.mkdir(parents=True, exist_ok=True)
    rscript = shutil.which("Rscript") or "/usr/local/bin/Rscript"
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "export_r_datasets.R"
        script.write_text(R_SCRIPT)
        log(f"[R] exporting datasets of {', '.join(R_PACKAGES)} with {rscript}")
        proc = subprocess.run([rscript, "--vanilla", str(script), str(out), *R_PACKAGES], capture_output=True, text=True)
    if proc.returncode != 0:
        failures.append(f"R: Rscript failed: {proc.stderr[-2000:]}")
        log(proc.stderr[-2000:])
        return {"datasets": 0, "files": 0}
    index = json.loads((out / "_index.json").read_text())
    rows, n_tab, n_other, n_files = [], 0, 0, 0
    for e in index:
        pkg, nm = e["package"], e["name"]
        if e["kind"] == "error":
            failures.append(f"R: {pkg}::{e['item']}: {e.get('error')}")
            log(f"[R] FAILED {pkg}::{e['item']}: {e.get('error')}")
            continue
        base = out / pkg / e["base"]
        sfx = lambda ext, base=base: base.parent / (base.name + ext)  # noqa: E731
        files = [sfx(".rds")]
        n_rows = n_cols = None
        ptype = "unknown"
        note = e.get("error")
        if e["kind"] == "table":
            try:
                n_rows, n_cols = csv_to_parquet(sfx(".csv"), sfx(".schema.json"),
                                                sfx(".parquet"))  # fmt: skip
                sfx(".csv").unlink()
                files += [sfx(".parquet"), sfx(".schema.json")]
                n_tab += 1
                log(f"[R] {pkg}::{nm} table {n_rows}x{n_cols} -> parquet")
            except Exception as ex:  # noqa: BLE001
                failures.append(f"R: {pkg}::{nm}: parquet conversion: {ex}")
                log(f"[R] FAILED {pkg}::{nm} parquet conversion: {ex}")
                sfx(".parquet").unlink(missing_ok=True)
                files += [sfx(".csv"), sfx(".schema.json")]
        else:
            n_other += 1
            log(f"[R] {pkg}::{nm} not tabular ({'/'.join(e['class'])}); .rds only" + (f" [{note}]" if note else ""))
        n_files += len(files)
        rows.append({
            "name": nm, "collection": "R", "package_or_task_id": pkg, "problem_type": ptype, "target": None,
            "n_rows": n_rows, "n_columns": n_cols, "files": [file_entry(root, f, hasher) for f in files],
            "source_url": f"https://CRAN.R-project.org/package={pkg}", "license": e.get("license"),
            "r_class": "/".join(e["class"]), "kind": e["kind"], "package_version": e["version"],
        })  # fmt: skip
    (out / "_index.json").unlink(missing_ok=True)
    write_manifest(out, rows)
    return {"datasets": len(rows), "tabular": n_tab, "not_tabular": n_other, "files": n_files}


# --------------------------------------------------------------------------- BeyondArena


def list_beyondarena() -> list[dict]:
    files: dict[str, dict] = {}
    url: str | None = HF_TREE
    while url:
        page, url = http_json(url)
        for x in page:  # type: ignore[union-attr]
            if x["type"] == "file":
                files[x["path"]] = x
    return sorted(files.values(), key=lambda x: x["path"])


def check_disk(root: Path, files: list[dict], min_free_gib: float) -> None:
    need = 0
    for x in files:
        dest = root / "beyondarena" / x["path"]
        if dest.exists() and dest.stat().st_size == x["size"]:
            continue
        part = dest.with_name(dest.name + ".part")
        need += x["size"] - (part.stat().st_size if part.exists() else 0)
    free = shutil.disk_usage(root).free
    remaining = free - need
    log(f"[beyondarena] to download {need / GIB:.2f} GiB; free {free / GIB:.2f} GiB; "
        f"would remain {remaining / GIB:.2f} GiB (minimum {min_free_gib:g} GiB)")  # fmt: skip
    if remaining < min_free_gib * GIB:
        raise SystemExit(
            f"ABORT: downloading BeyondArena needs {need / GIB:.2f} GiB and only {free / GIB:.2f} GiB is free; "
            f"{remaining / GIB:.2f} GiB would remain, below the required {min_free_gib:g} GiB. "
            "Free disk space, or lower the limit with --min-free-gib."
        )


def fetch_beyondarena(root: Path, hasher: Hasher, failures: list[str], min_free_gib: float) -> dict:
    out = root / "beyondarena"
    out.mkdir(parents=True, exist_ok=True)
    files = list_beyondarena()
    log(f"[beyondarena] listing: {len(files)} files, {sum(x['size'] for x in files) / GIB:.2f} GiB")
    check_disk(root, files, min_free_gib)
    jobs = [(HF_FILE + x["path"], out / x["path"], x["size"]) for x in files]
    counts = run_downloads(jobs, "beyondarena", failures)

    # group files by the directory that holds a task_metadata file; every other file is its own row
    present = [x for x in files if (out / x["path"]).exists() and (out / x["path"]).stat().st_size == x["size"]]
    task_dirs = {x["path"].rsplit("/", 1)[0] for x in present if "/task_metadata." in x["path"]}
    by_dir: dict[str, list[dict]] = {}
    singles: list[dict] = []
    for x in present:
        d = x["path"].rsplit("/", 1)[0] if "/" in x["path"] else ""
        (by_dir.setdefault(d, []) if d in task_dirs else singles).append(x)
    rows = []
    for d in sorted(by_dir):
        members = by_dir[d]
        ds = next((x for x in members if x["path"].endswith("/dataset.parquet")), None)
        tm = next(x for x in members if "/task_metadata." in x["path"])
        meta = json.loads((out / tm["path"]).read_text())
        n_rows = n_cols = None
        if ds:
            n_rows, n_cols = parquet_shape(out / ds["path"])
        container = next((x for x in members if x["path"].endswith("/container_metadata.json")), None)
        uuid = json.loads((out / container["path"]).read_text()).get("uuid") if container else d.rsplit("/", 1)[-1]
        rows.append({
            "name": d.split("/")[0], "collection": "beyondarena", "package_or_task_id": uuid or "",
            "problem_type": meta.get("problem_type") or "unknown", "target": meta.get("target_column_name"),
            "n_rows": n_rows, "n_columns": n_cols,
            "files": [file_entry(root, out / x["path"], hasher) for x in members],
            "source_url": f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{d}",
            "license": "other: copyright at the original authors (see LICENSE)",
        })  # fmt: skip
    for x in singles:
        p = out / x["path"]
        is_cache = "text_cache" in x["path"]
        n_rows, n_cols = parquet_shape(p) if p.suffix == ".parquet" else (None, None)
        rows.append({
            "name": x["path"], "collection": "beyondarena", "package_or_task_id": "",
            "problem_type": "other", "target": None, "n_rows": n_rows, "n_columns": n_cols,
            "files": [file_entry(root, p, hasher)],
            "source_url": HF_FILE + x["path"],
            "license": "other: copyright at the original authors (see LICENSE)",
            "kind": "text_embedding_cache" if is_cache else "repository_file",
        })  # fmt: skip
    write_manifest(out, rows)
    missing = len(files) - len(present)
    return {"datasets": len(by_dir), "files": len(present), "listed": len(files), "missing": missing, **counts}


# --------------------------------------------------------------------------- README / main


def tree_stats(path: Path) -> tuple[int, int]:
    n = b = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".part"):
            n += 1
            b += p.stat().st_size
    return n, b


def write_readme(root: Path, stats: dict, command: str) -> None:
    today = dt.date.today().isoformat()
    lines = [
        "# Benchmark dataset suite",
        "",
        f"Fetched on {today} by `tools/fetch_benchmark_suite.py` from the mboostrs repository.",
        "This directory is outside the repository and is never committed.",
        "",
        "Rebuild (idempotent; files already present with the expected size are skipped, interrupted",
        "downloads resume):",
        "",
        "    " + command,
        "",
        "Each collection has `manifest.json` and `manifest.csv` with one row per dataset: name, collection,",
        "package or task id, problem type, target column, row and column counts, relative file paths, bytes,",
        "sha256 of each file, source URL and license.",
        "",
        "## tabarena/",
        "",
        "The 51 TabArena v0.1 tasks. For each task id `<id>`: `<id>.parquet` is the OpenML dataset file and",
        "`<id>_splits.arff` is the official OpenML split file (10 repeats x 3 folds, or as the task defines).",
        "`tabarena_tasks.json` lists the tasks (OpenML task id, dataset id, target, URLs) and",
        "`tabarena_v0.1.csv` is the TabArena metadata table (problem type, metric, sizes, domain, source).",
        "If the OpenML split endpoint was unavailable when fetched, the split files are absent and the manifest",
        "rows carry `splits_available: false`; rerunning the command fetches them once the endpoint answers.",
        "Source: https://openml.org (datasets and splits); task list from https://github.com/autogluon/tabarena.",
        "Licenses are those of the individual OpenML datasets and are not restated here.",
        "",
        "## R/",
        "",
        "Every dataset reported by `data(package=...)` for mboost, TH.data, gamlss, gamlss.data, gamlss.dist",
        "and gamboostLSS, under `R/<package>/`. `<name>.rds` is the exact R object. Objects that are data",
        "frames, matrices, time series or tables also have `<name>.parquet` and `<name>.schema.json`. The",
        "schema records each column's R class and, for factors, the levels in order and whether the factor",
        "is ordered; the parquet file stores factors as polars Enum columns in that level order. Time series",
        "become `time` plus value columns. Non-tabular objects (lists, fitted models, functions) have only",
        "the `.rds`. Doubles pass through CSV with R's default 15 significant digits; use the `.rds` for",
        "exact values. Empty strings and NA are both null in the parquet files. mboost and gamlss.dist ship",
        "no datasets of their own, and gamlss ships none beyond gamlss.data. Datasets that the mboost and",
        "gamboostLSS documentation load from other packages (for example MASS or mlbench) are not included.",
        "Source: CRAN packages as installed in the local R; each manifest row records the package version.",
        "",
        "## beyondarena/",
        "",
        f"A mirror of the Hugging Face dataset repository https://huggingface.co/datasets/{HF_REPO}, with the",
        "repository's directory structure. Each task directory holds `dataset.parquet`, `dtypes.json`,",
        "`task_metadata.*.json` (target, problem type, metric), the split definitions, and for text tasks",
        "a text-embedding cache parquet. The repository's `LICENSE`, `README.md` and `dataset_references.bib`",
        "are included. The repository states `license: other` (copyright remains with the original authors).",
        "",
        "## Current contents",
        "",
    ]
    for name in ("tabarena", "R", "beyondarena"):
        d = root / name
        if d.exists():
            n, b = tree_stats(d)
            lines.append(f"- `{name}/`: {n} files, {b / GIB:.2f} GiB")
    (root / "README.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="~/src/datasets/benchmarks", help="target directory")
    ap.add_argument("--only", default="tabarena,R,beyondarena", help="comma-separated subset of collections")
    ap.add_argument("--min-free-gib", type=float, default=12.0, help="abort BeyondArena if less would remain free")
    args = ap.parse_args()
    root = Path(args.root).expanduser().resolve()
    only = [s.strip() for s in args.only.split(",") if s.strip()]
    valid = {"tabarena": "tabarena", "r": "R", "beyondarena": "beyondarena"}
    chosen = []
    for s in only:
        if s.lower() not in valid:
            ap.error(f"unknown collection {s!r}; choose from tabarena, R, beyondarena")
        chosen.append(valid[s.lower()])
    repo = HERE.parent.resolve()
    if root == repo or repo in root.parents:
        ap.error("--root must be outside the repository")
    root.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    stats: dict[str, dict] = {}
    hasher = Hasher(root)
    t0 = time.time()
    for coll in chosen:
        log(f"== {coll} ==")
        if coll == "tabarena":
            stats[coll] = fetch_tabarena(root, hasher, failures)
        elif coll == "R":
            stats[coll] = fetch_r(root, hasher, failures)
        else:
            try:
                stats[coll] = fetch_beyondarena(root, hasher, failures, args.min_free_gib)
            except SystemExit as e:
                failures.append(str(e))
                log(str(e))
        hasher.save()
    command = "python tools/fetch_benchmark_suite.py" + (
        "" if args.root == "~/src/datasets/benchmarks" else f" --root {args.root}"
    )
    write_readme(root, stats, command)
    hasher.save()

    elapsed = time.time() - t0
    log("== summary ==")
    for coll, s in stats.items():
        n, b = tree_stats(root / coll)
        log(f"{coll}: {s}; on disk {n} files, {b:,} bytes")
    log(f"elapsed {elapsed:.0f} s; failures {len(failures)}")
    for f in failures:
        log(f"  FAILED: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
