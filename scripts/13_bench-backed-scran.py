#!/usr/bin/env python3
"""Benchmark braidlet v1.0.0 backed='r' scran vs library streaming at 500k and 1.25M cells.

Purpose:
  Measure isolated wall-clock runtime, true peak RSS (GiB), and donor/programme
  concordance for braidlet v1.0.0 ``bl.fit(..., size_factors='scran')`` vs
  ``size_factors='library'`` on 500,000-cell and full 1.25M-cell OneK1K PBMCs
  (981 donors, 6 -> 28 tree).

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/13_bench-backed-scran.py runs/v1_validation/backed_scran

Inputs:
  data/atlases/onek1k.h5ad   1,248,980 cells x 35,528 genes, 981 donors

Outputs (in <out_dir>):
  backed_scran_scaling.csv   per-regime timing, peak RSS (GiB), concordance
  backed_scran_scaling.json  structured summary with matched programme cosines
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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

COARSE_MAP_6 = {
    "CD4 Naive": "CD4_T",
    "CD4 TCM": "CD4_T",
    "CD4 TEM": "CD4_T",
    "CD4 CTL": "CD4_T",
    "CD4 Proliferating": "CD4_T",
    "Treg": "CD4_T",
    "CD8 Naive": "CD8_T",
    "CD8 TCM": "CD8_T",
    "CD8 TEM": "CD8_T",
    "CD8 Proliferating": "CD8_T",
    "NK": "NK",
    "NK_CD56bright": "NK",
    "NK Proliferating": "NK",
    "B naive": "B_lineage",
    "B intermediate": "B_lineage",
    "B memory": "B_lineage",
    "Plasmablast": "B_lineage",
    "CD14 Mono": "Myeloid",
    "CD16 Mono": "Myeloid",
    "cDC1": "Myeloid",
    "cDC2": "Myeloid",
    "pDC": "Myeloid",
    "ASDC": "Myeloid",
    "gdT": "Other_T_HSPC",
    "MAIT": "Other_T_HSPC",
    "dnT": "Other_T_HSPC",
    "ILC": "Other_T_HSPC",
    "HSPC": "Other_T_HSPC",
}


def _prepare_clean_backed_files(src_path: Path, tmp_dir: Path) -> list[tuple[str, Path, dict]]:
    """Prepare bare raw-count backed .h5ad tiers (no 1.5 GB obsm) in an isolated subprocess."""
    code = f"""
import gc, json, time
from pathlib import Path
import anndata as ad
import numpy as np

src_path = Path({str(src_path)!r})
tmp_dir = Path({str(tmp_dir)!r})
coarse_map = {COARSE_MAP_6!r}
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
obs_clean["coarse_lineage"] = obs_clean["predicted.celltype.l2"].map(coarse_map).astype(str)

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
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Prep child failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("PREP_JSON:"):
            raw_specs = json.loads(line.removeprefix("PREP_JSON:"))
            return [(name, Path(p), meta) for name, p, meta in raw_specs]
    raise RuntimeError(f"Missing PREP_JSON output:\n{proc.stdout}\n{proc.stderr}")


def _run_backed_child(h5ad_path: Path, size_factors: str) -> dict:
    """Run backed='r' bl.fit in a fresh subprocess to measure exact isolated peak RSS."""
    npz_path = h5ad_path.with_suffix(f".{size_factors}.npz")
    code = f"""
import json, resource, time
import braidlet as bl

t0 = time.perf_counter()
m = bl.fit(
    {str(h5ad_path)!r},
    donor_key="donor_id",
    identity_key=["coarse_lineage", "predicted.celltype.l2"],
    batch_key="pool_number",
    gene_symbol_col="feature_name",
    programmes={N_PROG},
    n_genes_screen={N_GENES},
    size_factors={size_factors!r},
    chunk_size=16_384,
    seed={SEED},
)
dt_fit = time.perf_counter() - t0
t_v = time.perf_counter()
vdf = m.variance(
    tier="all",
    batch_mode="unadjusted",
    n_permutations=0,
    max_exact_loo=0,
    n_delete_d_folds=0,
    seed={SEED},
)
dt_var = time.perf_counter() - t_v
peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
assert m.programmes is not None
m.programmes.save({str(npz_path)!r})
tier_diff = max(
    abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
    for _, sub in vdf.groupby("feature")
)
out = {{
    "size_factors": {size_factors!r},
    "n_cells": int(m.stats.diagnostics.get("n_cells", 0)),
    "n_donors": int(m.n_donors),
    "n_leaves": int(m.tree.n_leaves),
    "fit_sec": round(dt_fit, 2),
    "variance_sec": round(dt_var, 2),
    "elapsed_sec": round(dt_fit + dt_var, 2),
    "peak_rss_gib": round(peak_gb, 3),
    "max_tier_v_obs_diff": float(tier_diff),
    "npz_path": {str(npz_path)!r},
}}
print("CHILD_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Prep child failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("CHILD_JSON:"):
            return json.loads(line.removeprefix("CHILD_JSON:"))
    raise RuntimeError(f"Missing CHILD_JSON output:\n{proc.stdout}\n{proc.stderr}")


def _compare_programmes(npz_scran: Path, npz_lib: Path) -> dict:
    """Compute gene-set overlap and Hungarian-matched cosine similarities between loadings."""
    p_sc = bl.DonorProgrammes.load(npz_scran)
    p_lb = bl.DonorProgrammes.load(npz_lib)
    g_sc = list(p_sc.genes)
    g_lb = list(p_lb.genes)
    common = sorted(set(g_sc) & set(g_lb))
    idx_sc = {g: i for i, g in enumerate(g_sc)}
    idx_lb = {g: i for i, g in enumerate(g_lb)}
    i_sc = [idx_sc[g] for g in common]
    i_lb = [idx_lb[g] for g in common]
    l_sc = np.asarray(p_sc.loadings, dtype=np.float64)[:, i_sc]
    l_lb = np.asarray(p_lb.loadings, dtype=np.float64)[:, i_lb]
    l_sc = l_sc / np.maximum(np.linalg.norm(l_sc, axis=1, keepdims=True), 1e-12)
    l_lb = l_lb / np.maximum(np.linalg.norm(l_lb, axis=1, keepdims=True), 1e-12)
    sim = np.abs(l_sc @ l_lb.T)
    r_ind, c_ind = linear_sum_assignment(-sim)
    matched = sorted([float(sim[r, c]) for r, c in zip(r_ind, c_ind, strict=True)], reverse=True)
    return {
        "n_genes_scran": len(g_sc),
        "n_genes_library": len(g_lb),
        "n_genes_overlap": len(common),
        "gene_overlap_frac": round(len(common) / max(len(g_sc), 1), 4),
        "matched_cosines": [round(x, 4) for x in matched],
        "median_matched_cosine": round(float(np.median(matched)), 4),
        "min_matched_cosine": round(float(np.min(matched)), 4),
    }


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_validation/backed_scran")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_backed_h5ad"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[Prep] Building clean bare-counts OneK1K tiers from {INPUT_H5AD}...", flush=True)
        tiers = _prepare_clean_backed_files(INPUT_H5AD, tmp_dir)
        rows = []
        summary: dict[str, dict] = {"braidlet_version": str(bl.__version__), "tiers": {}}

        for tier_name, h5_path, meta in tiers:
            print(f"[{tier_name}] Running backed='r' bl.fit scran vs library...", flush=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_scran = pool.submit(_run_backed_child, h5_path, "scran")
                fut_lib = pool.submit(_run_backed_child, h5_path, "library")
                r_scran = fut_scran.result()
                r_lib = fut_lib.result()
            comp = _compare_programmes(Path(r_scran["npz_path"]), Path(r_lib["npz_path"]))

            for r in (r_scran, r_lib):
                rows.append(
                    {
                        "tier": tier_name,
                        "size_factors": r["size_factors"],
                        "n_cells": r["n_cells"],
                        "n_donors": r["n_donors"],
                        "n_leaves": r["n_leaves"],
                        "fit_sec": r["fit_sec"],
                        "variance_sec": r["variance_sec"],
                        "elapsed_sec": r["elapsed_sec"],
                        "peak_rss_gib": r["peak_rss_gib"],
                        "max_tier_v_obs_diff": r["max_tier_v_obs_diff"],
                        "gene_overlap_frac": comp["gene_overlap_frac"],
                        "median_matched_cosine": comp["median_matched_cosine"],
                    }
                )
            summary["tiers"][tier_name] = {
                "prep": meta,
                "scran": {k: v for k, v in r_scran.items() if k != "npz_path"},
                "library": {k: v for k, v in r_lib.items() if k != "npz_path"},
                "concordance": comp,
            }
            print(
                f"  [{tier_name}] scran={r_scran['elapsed_sec']}s ({r_scran['peak_rss_gib']} GiB) "
                f"| library={r_lib['elapsed_sec']}s ({r_lib['peak_rss_gib']} GiB) "
                f"| overlap={comp['gene_overlap_frac']:.3f} "
                f"| med_cos={comp['median_matched_cosine']:.4f}",
                flush=True,
            )

        pd.DataFrame(rows).to_csv(out_dir / "backed_scran_scaling.csv", index=False)
        (out_dir / "backed_scran_scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"[DONE] Saved {out_dir / 'backed_scran_scaling.csv'}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
