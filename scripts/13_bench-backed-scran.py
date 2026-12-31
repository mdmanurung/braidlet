#!/usr/bin/env python3
"""Benchmark backed='r' HDF5 streaming with size_factors='scran' vs 'library' at >=500k cells.

Purpose:
  Measure wall-clock runtime, peak RSS, and donor/programme concordance for
  braidlet's chunked backed HDF5 scran deconvolution at 500,000 cells and full
  1.25M cells (OneK1K), resolving the >=500k-cell scran scaling gap.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      scripts/13_bench-backed-scran.py runs/benchmarks

Inputs:
  data/atlases/onek1k.h5ad       1,248,980 cells x 35,528 genes, 981 donors

Outputs (in <out_dir>):
  backed_scran_scaling.csv       per-regime timing, peak RSS (GiB), concordance
  backed_scran_scaling.json      structured summary with matched programme cosines
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import braidlet as bl

# Parameters -------------------------------------------------------------------
INPUT_H5AD = (
    Path("data/atlases/onek1k.h5ad")
    if Path("data/atlases/onek1k.h5ad").exists()
    else Path("/tmp/braidlet_datasets/onek1k.h5ad")
)
SEED = 0
N_SUBSET = 500_000  # donor-stratified 500k-cell benchmark tier
N_PROG = 6
N_GENES = 2000
EXCLUDE_SUBTYPES = frozenset({"Platelet", "Eryth", "Doublet"})


def _prepare_clean_backed_files(src_path: Path, tmp_dir: Path) -> list[tuple[str, Path, dict]]:
    """Run OneK1K prep in an isolated subprocess so 100% of prep RAM returns to OS."""
    code = f"""
import gc, json, time
from pathlib import Path
import anndata as ad
import numpy as np

src_path = Path({str(src_path)!r})
tmp_dir = Path({str(tmp_dir)!r})
t0 = time.perf_counter()
raw_ad = ad.read_h5ad(src_path)
load_sec = time.perf_counter() - t0
obs = raw_ad.obs[["donor_id", "sex", "age", "pool_number", "predicted.celltype.l2"]].copy()
exclude = {{"Platelet", "Eryth", "Doublet"}}
keep_mask = ~obs["predicted.celltype.l2"].astype(str).isin(exclude).to_numpy()
clean_ad = raw_ad[keep_mask].copy()
del raw_ad
gc.collect()

if clean_ad.raw is not None:
    x_full = clean_ad.raw.X
    var = clean_ad.raw.var[["feature_name"]].copy()
else:
    x_full = clean_ad.X
    var = clean_ad.var[["feature_name"]].copy()

syms = var["feature_name"].astype(str).to_numpy()
seen = {{}}
uniq_syms = []
for i, s in enumerate(syms):
    if s in seen:
        uniq_syms.append(f"{{s}}__{{var.index[i]}}")
    else:
        seen[s] = 1
        uniq_syms.append(s)
var["feature_name"] = uniq_syms

obs_clean = clean_ad.obs[
    ["donor_id", "sex", "age", "pool_number", "predicted.celltype.l2"]
].copy()
for col in ("donor_id", "sex", "pool_number", "predicted.celltype.l2"):
    obs_clean[col] = obs_clean[col].astype(str)

n_total = int(clean_ad.n_obs)
rng = np.random.default_rng({SEED})
sub_idx = np.sort(rng.choice(n_total, size=min({N_SUBSET}, n_total), replace=False))

specs = []
for tier_name, idx in (("onek1k_500k", sub_idx), ("onek1k_full_1.25M", None)):
    t_w = time.perf_counter()
    dst = tmp_dir / f"{{tier_name}}.h5ad"
    if idx is None:
        tier_ad = ad.AnnData(X=x_full, obs=obs_clean.copy(), var=var.copy())
    else:
        tier_ad = ad.AnnData(X=x_full[idx], obs=obs_clean.iloc[idx].copy(), var=var.copy())
    tier_ad.write_h5ad(dst)
    specs.append((
        tier_name,
        str(dst),
        {{
            "n_cells": int(tier_ad.n_obs),
            "n_genes": int(tier_ad.n_vars),
            "n_donors": int(tier_ad.obs["donor_id"].nunique()),
            "load_sec": round(load_sec, 2),
            "write_sec": round(time.perf_counter() - t_w, 2),
        }},
    ))
    del tier_ad
    gc.collect()
print("PREP_JSON:" + json.dumps(specs))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("PREP_JSON:"):
            raw_specs = json.loads(line.removeprefix("PREP_JSON:"))
            return [(name, Path(p), meta) for name, p, meta in raw_specs]
    raise RuntimeError(f"Missing PREP_JSON output:\n{proc.stdout}\n{proc.stderr}")


def _run_backed_child(h5ad_path: Path, size_factors: str) -> dict:
    """Run backed='r' bl.analyse in a fresh subprocess to measure exact isolated peak RSS."""
    npz_path = h5ad_path.with_suffix(f".{size_factors}.npz")
    code = f"""
import json, resource, time
import anndata as ad
import braidlet as bl

t0 = time.perf_counter()
adata = ad.read_h5ad({str(h5ad_path)!r}, backed="r")
res = bl.analyse(
    adata,
    donor_key="donor_id",
    stratum_key="sex",
    identity_key="predicted.celltype.l2",
    batch_key="pool_number",
    rare_identity_strategy="shrink",
    size_factors={size_factors!r},
    gene_symbol_col="feature_name",
    n_programmes={N_PROG},
    n_genes={N_GENES},
    contrast=False,
    baselines=False,
    n_permutations=99,
    seed={SEED},
)
elapsed = time.perf_counter() - t0
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
res.programmes.save({str(npz_path)!r})
out = {{
    "size_factors": {size_factors!r},
    "n_cells": int(adata.n_obs),
    "n_donors": int(res.diagnostics["retained"]),
    "elapsed_sec": round(elapsed, 2),
    "peak_rss_gb": round(peak_gb, 3),
    "reproducibility": [round(float(x), 4) for x in res.programme_checks["reproducibility"]],
    "crossfit_min_cosine": res.diagnostics["discovery"].get("crossfit_min_cosine", []),
    "npz_path": {str(npz_path)!r},
}}
adata.file.close()
print("BENCH_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line.removeprefix("BENCH_JSON:"))
    raise RuntimeError(f"Missing BENCH_JSON output:\n{proc.stdout}\n{proc.stderr}")


def _compare_programmes(npz_a: str, npz_b: str) -> dict:
    pa = bl.DonorProgrammes.load(npz_a)
    pb = bl.DonorProgrammes.load(npz_b)
    common = np.intersect1d(pa.genes, pb.genes)
    ia = pd.Index(pa.genes).get_indexer(common)
    ib = pd.Index(pb.genes).get_indexer(common)
    wa = pa.loadings[:, ia]
    wb = pb.loadings[:, ib]
    wa = wa / np.maximum(np.linalg.norm(wa, axis=1, keepdims=True), 1e-12)
    wb = wb / np.maximum(np.linalg.norm(wb, axis=1, keepdims=True), 1e-12)
    sim = np.abs(wa @ wb.T)
    r_idx, c_idx = linear_sum_assignment(-sim)
    matched = sim[r_idx, c_idx]
    return {
        "n_common_genes": int(len(common)),
        "matched_cosines": [round(float(x), 4) for x in matched],
        "median_cosine": round(float(np.median(matched)), 4),
        "min_cosine": round(float(np.min(matched)), 4),
    }


def main(argv: list[str]) -> int:
    include_full = "--include-full" in argv[1:]
    pos_args = [a for a in argv[1:] if a != "--include-full"]
    out_dir = Path(pos_args[0]) if pos_args else Path("runs/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not INPUT_H5AD.exists():
        raise FileNotFoundError(f"Missing OneK1K h5ad at {INPUT_H5AD}")

    tmp_dir = out_dir / "_tmp_backed_scran"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    rows = []
    details: dict[str, dict] = {}
    try:
        print("[Prep] Writing clean backed-ready tiers from OneK1K...", flush=True)
        tier_specs = _prepare_clean_backed_files(INPUT_H5AD, tmp_dir)
        if not include_full:
            tier_specs = [t for t in tier_specs if t[0] == "onek1k_500k"]
        for tier_name, h5_path, prep in tier_specs:
            print(
                f"[{tier_name}] {prep['n_cells']:,} cells x {prep['n_genes']:,} genes, "
                f"{prep['n_donors']} donors (write {prep['write_sec']}s)",
                flush=True,
            )
            res_scran = _run_backed_child(h5_path, "scran")
            print(
                f"  [scran]   {res_scran['elapsed_sec']}s "
                f"| peak RSS={res_scran['peak_rss_gb']} GiB",
                flush=True,
            )
            res_lib = _run_backed_child(h5_path, "library")
            print(
                f"  [library] {res_lib['elapsed_sec']}s | peak RSS={res_lib['peak_rss_gb']} GiB",
                flush=True,
            )
            conc = _compare_programmes(res_scran["npz_path"], res_lib["npz_path"])
            print(
                f"  [scran vs library] median cosine={conc['median_cosine']} "
                f"(common genes={conc['n_common_genes']})",
                flush=True,
            )
            for rec in (res_scran, res_lib):
                rows.append(
                    {
                        "tier": tier_name,
                        "size_factors": rec["size_factors"],
                        "n_cells": rec["n_cells"],
                        "n_donors": rec["n_donors"],
                        "elapsed_sec": rec["elapsed_sec"],
                        "peak_rss_gb": rec["peak_rss_gb"],
                        "scran_vs_lib_median_cosine": conc["median_cosine"],
                        "scran_vs_lib_common_genes": conc["n_common_genes"],
                    }
                )
            details[tier_name] = {
                "prep": prep,
                "scran": {k: v for k, v in res_scran.items() if k != "npz_path"},
                "library": {k: v for k, v in res_lib.items() if k != "npz_path"},
                "concordance": conc,
            }
            # Persist incrementally after every tier.
            pd.DataFrame(rows).to_csv(out_dir / "backed_scran_scaling.csv", index=False)
            (out_dir / "backed_scran_scaling.json").write_text(
                json.dumps(
                    {"braidlet_version": bl.__version__, "seed": SEED, "tiers": details}, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
            h5_path.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    df = pd.DataFrame(rows)
    print(f"\nSaved backed scran scaling benchmark -> {out_dir / 'backed_scran_scaling.csv'}")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
