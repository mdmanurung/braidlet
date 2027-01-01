#!/usr/bin/env python3
"""Head-to-head R/Bioconductor (dreamlet, crumblr, LEMUR) vs braidlet v1.0.0 benchmark.

Purpose:
  Stage clean inputs, run braidlet v1.0.0 baselines (with isolated peak-RSS probes),
  orchestrate or ingest R/Bioconductor competitors (`benchmarks/04_r_competitors.R`),
  verify direct `m.bridge()` integration, and summarize apples-to-apples performance across:
    1. Real Stephenson 2021 COVID-19 PBMC baseline cohort (52,370 cells, 113 donors:
       90 Covid vs 23 Healthy, ~Site + sex + Status, 6 coarse lineages & 42 fine subtypes):
       - crumblr (6 lineages & 42 subtypes) vs braidlet v1.0.0 TLN CLR (both flat 42-way
         and hierarchical 6->42 conditional sibling CLR) via `m.bridge(da=...)`
       - dreamlet (6 lineages DE & 42-subtype filter/mass retention) via `m.bridge(de=...)`
         + concordance on the 14 bulk-only / 20 bulk-masked / 20 concordant PyDESeq2 genes
       - LEMUR (52,370 cells, top 3,000 HVGs, n_embedding=15) via `m.bridge(lemur=...)`
    2. Simulated NB opposing-shift (Simpson's cancellation) cohort (Track 2 exact design
       from benchmarks/02_head_to_head_competitors.py: D=30, K=4, 240 genes, 5 reps):
       - dreamlet (per-lineage DE), crumblr (DA), and braidlet v1.0.0 alongside Python baselines.

Run (sandboxed prep -> Rscript -> sandboxed analyze, or single-command `--stage all`):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    .venv/bin/python benchmarks/04_run_r_benchmarks.py --stage prepare
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    /path/to/Rscript benchmarks/04_r_competitors.R --task all
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    .venv/bin/python benchmarks/04_run_r_benchmarks.py --stage analyze --cleanup
"""

from __future__ import annotations

import argparse
import importlib.metadata as im
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import braidlet as bl  # noqa: E402
from braidlet._core import bh_fdr  # noqa: E402

# Parameters -------------------------------------------------------------------
SEED = 0
N_REPS_CANCEL = 5
N_HVG_LEMUR = 3000
ALPHA = 0.05

CURATED_SIG_SETS = {
    "ISG_IFN": ["ISG15", "IFI6", "IFIT1", "IFIT3", "IFI44L", "MX1", "OAS1", "IFITM1", "IFITM3"],
    "Myeloid_Alarmin": ["S100A8", "S100A9", "S100A12", "LYZ", "VCAN", "FCGR1A", "CD14"],
    "Cytotoxic": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "CCL5"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5", "IGHG1"],
    "T_Naive": ["CCR7", "LEF1", "TCF7", "SELL", "IL7R"],
}

BCELL_COMP_MARKERS = ["EAF2", "COBLL1", "PLPP5", "P2RX5", "STAP1", "BLNK"]


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _peak_rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _sample_nb(rng: np.random.Generator, mu: np.ndarray, disp: float = 0.25) -> np.ndarray:
    """Exact Gamma-Poisson Negative Binomial sampler (identical to 02_head_to_head_competitors)."""
    shape = 1.0 / disp
    lam = rng.gamma(shape, scale=np.clip(mu, 1e-8, None) / shape)
    return rng.poisson(lam)


def _write_csr_as_r_csc_h5(
    h5_file: h5py.File, group_name: str, mat_csr: sparse.csr_matrix, dtype
) -> None:
    """Write Python CSR (n_cells, n_genes) so R reads CSC dgCMatrix (n_genes, n_cells) zero-copy."""
    mat = mat_csr.tocsr()
    mat.sort_indices()
    n_cells, n_genes = mat.shape
    grp = h5_file.create_group(group_name)
    grp.create_dataset("data", data=mat.data.astype(dtype), compression="gzip", compression_opts=1)
    grp.create_dataset(
        "indices", data=mat.indices.astype(np.int32), compression="gzip", compression_opts=1
    )
    grp.create_dataset("indptr", data=mat.indptr.astype(np.int32))
    grp.create_dataset("shape", data=np.array([n_genes, n_cells], dtype=np.int32))


def _load_stephenson_baseline(steph_path: Path) -> tuple[ad.AnnData, sparse.csr_matrix, np.ndarray]:
    """Load Stephenson 2021 and slice to 113 cross-sectional baseline donors (52,370 cells)."""
    adata = ad.read_h5ad(steph_path)
    obs = adata.obs.copy()
    obs["patient_visit"] = obs["patient_id"].astype(str) + "_" + obs["Collection_Day"].astype(str)
    s_tab = obs[["patient_visit", "patient_id", "Collection_Day"]].drop_duplicates("patient_visit")
    s_tab["is_d0"] = (s_tab["Collection_Day"].astype(str) == "D0").astype(int)
    base_pv = set(
        s_tab.sort_values(
            ["patient_id", "is_d0", "Collection_Day", "patient_visit"],
            ascending=[True, False, True, True],
            kind="mergesort",
        )
        .drop_duplicates("patient_id")["patient_visit"]
        .tolist()
    )
    base_mask = obs["patient_visit"].isin(base_pv).to_numpy()
    ad_base = adata[base_mask].copy()

    x_csr = sparse.csr_matrix(ad_base.X)
    g_raw = ad_base.var["gene_name"].astype(str).to_numpy()
    totals = np.asarray(x_csr.sum(axis=0)).ravel()
    seen: dict[str, int] = {}
    for idx_g, nm in enumerate(g_raw):
        if nm not in seen or totals[idx_g] > totals[seen[nm]]:
            seen[nm] = idx_g
    keep_g = np.array(sorted(seen.values()), dtype=int)
    x_csr = x_csr[:, keep_g].tocsr()
    g_names = g_raw[keep_g]
    ad_base = ad_base[:, keep_g].copy()
    return ad_base, x_csr, g_names


def _generate_track2_rep(rep: int) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.DataFrame, list]:
    """Generate one Track 2 simulated NB cohort (exact 02_head_to_head_competitors RNG stream)."""
    d_n, half, k_n, g_n = 30, 15, 4, 240
    k_names = ["T_cell", "Mono", "B_cell", "NK"]
    idx_cancel = np.arange(0, 30)
    idx_act = np.arange(30, 60)
    idx_comp = np.arange(60, 90)

    rng = np.random.default_rng(SEED + 500 + rep)
    x_chunks, dons, ids, conds = [], [], [], []
    for d_i in range(d_n):
        is_case = d_i >= half
        cond = "case" if is_case else "ctrl"
        base_p = (
            np.array([0.32, 0.36, 0.16, 0.16])
            if is_case
            else np.array([0.42, 0.18, 0.20, 0.20])
        )
        pi_d = rng.dirichlet(45.0 * base_p)
        cnt = np.maximum(rng.multinomial(320, pi_d), 5)
        donor_re = rng.normal(0.0, 0.12, size=g_n)
        for k_i in range(k_n):
            rates = np.full(g_n, 1.0, dtype=float)
            if k_i == 0:
                rates[210:220] = 7.0
            elif k_i == 2:
                rates[220:230] = 7.0
            elif k_i == 3:
                rates[230:240] = 7.0
            if k_i == 1:  # Mono
                rates[idx_cancel] = 4.5 * (0.48 if is_case else 1.0)
                rates[idx_act] = 1.5 * (2.0 if is_case else 1.0)
                rates[idx_comp] = 5.0
            else:
                rates[idx_act] = 1.5
            mu_dk = rates * np.exp(donor_re)
            cell_lib = rng.lognormal(0.0, 0.20, size=cnt[k_i])
            x_chunks.append(_sample_nb(rng, cell_lib[:, None] * mu_dk[None, :], disp=0.20))
            dons.extend([f"D{d_i:02d}"] * int(cnt[k_i]))
            ids.extend([k_names[k_i]] * int(cnt[k_i]))
            conds.extend([cond] * int(cnt[k_i]))

    x_sim = sparse.csr_matrix(np.vstack(x_chunks))
    don_arr = np.array(dons)
    id_arr = np.array(ids)
    cond_arr = np.array(conds)
    d_order = [f"D{d_i:02d}" for d_i in range(d_n)]
    meta_d = pd.DataFrame(
        {
            "donor": d_order,
            "condition": ["case" if d_i >= half else "ctrl" for d_i in range(d_n)],
        }
    )
    obs_sim = pd.DataFrame(
        {
            "cell_id": [f"c{i}" for i in range(len(don_arr))],
            "donor": don_arr,
            "cell_type": id_arr,
            "condition": cond_arr,
        }
    )
    return x_sim, meta_d, obs_sim, k_names


# Isolated braidlet RSS / timing probes (clean child Python process) -----------
def _run_probe_worker(target: str, steph_path: Path, stage_dir: Path) -> None:
    t0 = time.perf_counter()
    out: dict = {"target": target}
    if target == "track2_braidlet":
        gene_names = np.array([f"G{g:03d}" for g in range(240)])
        runtimes = []
        for rep in range(N_REPS_CANCEL):
            x_sim, _, obs_sim, _ = _generate_track2_rep(rep)
            t_r = time.perf_counter()
            obs_bl = obs_sim.set_index("cell_id")
            lib_c = np.maximum(np.asarray(x_sim.sum(axis=1)).ravel(), 1.0)
            x_sc = np.log1p(x_sim.toarray() * (1e4 / lib_c[:, None]))
            st_g = bl.tl.stream_from_scores(
                x_sc,
                obs_bl,
                "donor",
                "cell_type",
                feature_names=gene_names.tolist(),
                meta_cols=("condition",),
                size_factors=lib_c / float(np.median(lib_c)),
                normalized=False,
            )
            bl.Braidlet(st_g, donor_key="donor", identity_key="cell_type").contrast(
                "condition", ref="ctrl", n_permutations=199, seed=rep
            )
            runtimes.append(time.perf_counter() - t_r)
        out["mean_rep_runtime_sec"] = float(np.mean(runtimes))
    elif target == "steph_curated_backed":
        backed = ad.read_h5ad(steph_path, backed="r")
        try:
            obs_pv = (
                backed.obs["patient_id"].astype(str)
                + "_"
                + backed.obs["Collection_Day"].astype(str)
            )
            backed.obs["patient_visit"] = obs_pv
            m_all = bl.fit(
                backed,
                donor_key="patient_id",
                sample_key="patient_visit",
                identity_key=["pbmc_lineage", "author_cell_type"],
                batch_key="Site",
                gene_symbol_col="gene_name",
                gene_sets=CURATED_SIG_SETS,
                size_factors="scran",
                meta_cols=("Status", "Site", "sex", "Collection_Day"),
                seed=SEED,
            )
        finally:
            backed.file.close()
        s_obs = m_all.stats.sample_obs.copy()
        s_obs["donor_id"] = m_all.stats.donor_ids
        s_obs["is_d0"] = (s_obs["Collection_Day"].astype(str) == "D0").astype(int)
        base_idx = (
            s_obs.sort_values(["donor_id", "is_d0"], ascending=[True, False])
            .drop_duplicates("donor_id")
            .index
        )
        base_mask = np.isin(m_all.stats.sample_ids, base_idx.to_numpy())
        m_cs = bl.Braidlet(
            m_all.stats.subset_samples(base_mask),
            donor_key="patient_id",
            sample_key="patient_visit",
            identity_key=["pbmc_lineage", "author_cell_type"],
            batch_key="Site",
            genes=m_all.genes,
        )
        m_cs.contrast(
            "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
        )
    elif target == "steph_flat42":
        ad_base, _, _ = _load_stephenson_baseline(steph_path)
        t_fit = time.perf_counter()
        m_flat42 = bl.fit(
            ad_base,
            donor_key="patient_id",
            identity_key="author_cell_type",
            batch_key="Site",
            gene_symbol_col="gene_name",
            gene_sets=CURATED_SIG_SETS,
            size_factors="library",
            seed=SEED,
        )
        con_flat42 = m_flat42.contrast(
            "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
        )
        out["fit_and_contrast_sec"] = time.perf_counter() - t_fit
        m_flat42.save(stage_dir / "braidlet_m42_flat")
        con_flat42.celltypes.to_csv(stage_dir / "braidlet_m42_flat_celltypes.csv", index=False)
        con_flat42.donor_split.to_csv(stage_dir / "braidlet_m42_flat_split.csv", index=False)
        if m_flat42.genes is not None:
            m_flat42.genes.to_csv(stage_dir / "braidlet_m42_flat_genes.csv", index=False)
    elif target == "steph_6prog_6to42":
        ad_base, _, _ = _load_stephenson_baseline(steph_path)
        t_fit = time.perf_counter()
        m42 = bl.fit(
            ad_base,
            donor_key="patient_id",
            identity_key=["pbmc_lineage", "author_cell_type"],
            batch_key="Site",
            gene_symbol_col="gene_name",
            programmes=6,
            n_genes_screen=3000,
            size_factors="library",
            seed=SEED,
        )
        m42.variance(
            batch_mode="adjust", n_permutations=49, max_exact_loo=0, n_delete_d_folds=0, seed=SEED
        )
        m42.contrast(
            "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
        )
        out["fit_and_contrast_sec"] = time.perf_counter() - t_fit
    else:
        raise ValueError(f"Unknown probe target: {target}")

    out["total_sec"] = time.perf_counter() - t0
    out["peak_rss_gib"] = _peak_rss_gib()
    (stage_dir / f"py_probe_{target}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"[probe:{target}] total={out['total_sec']:.2f}s peak_rss={out['peak_rss_gib']:.3f} GiB"
    )


def run_isolated_braidlet_probes(steph_path: Path, stage_dir: Path) -> dict[str, dict]:
    """Run clean child-process probes for isolated braidlet peak RSS & flat 42-subtype TLN CLR."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    targets = ("track2_braidlet", "steph_curated_backed", "steph_flat42", "steph_6prog_6to42")
    results = {}
    for tgt in targets:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "probe-worker",
            "--probe-target",
            tgt,
            "--data",
            str(steph_path),
            "--out-dir",
            str(stage_dir.parent),
        ]
        subprocess.run(cmd, env=env, check=True)
        results[tgt] = json.loads((stage_dir / f"py_probe_{tgt}.json").read_text())
    return results


# Stage 1: Prepare Staging Files & Run braidlet Baselines ----------------------
def stage_prepare(steph_path: Path, out_dir: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[prepare] Loading Stephenson 2021 baseline cohort (113 donors, 52,370 cells)...")
    t0 = time.perf_counter()
    ad_base, x_csr, g_names = _load_stephenson_baseline(steph_path)
    n_cells, n_genes = x_csr.shape
    assert n_cells == 52370, f"Expected 52,370 baseline cells, got {n_cells}"
    assert ad_base.obs["patient_id"].nunique() == 113

    obs_export = pd.DataFrame(
        {
            "cell_id": ad_base.obs_names.astype(str),
            "patient_id": ad_base.obs["patient_id"].astype(str).to_numpy(),
            "Site": ad_base.obs["Site"].astype(str).to_numpy(),
            "sex": ad_base.obs["sex"].astype(str).to_numpy(),
            "Status": ad_base.obs["Status"].astype(str).to_numpy(),
            "pbmc_lineage": ad_base.obs["pbmc_lineage"].astype(str).to_numpy(),
            "author_cell_type": ad_base.obs["author_cell_type"].astype(str).to_numpy(),
        }
    )
    obs_export.to_csv(stage_dir / "steph_cells_obs.csv", index=False)

    meta_donors = (
        obs_export[["patient_id", "Site", "sex", "Status"]]
        .drop_duplicates("patient_id")
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    assert len(meta_donors) == 113
    meta_donors.to_csv(stage_dir / "steph_meta_donors.csv", index=False)

    # Cell-count tables (113 x 6 lineages and 113 x 42 subtypes)
    cnt6 = pd.crosstab(obs_export["patient_id"], obs_export["pbmc_lineage"]).reindex(
        meta_donors["patient_id"], fill_value=0
    )
    cnt6.reset_index().to_csv(stage_dir / "steph_counts_6lin.csv", index=False)

    cnt42 = pd.crosstab(obs_export["patient_id"], obs_export["author_cell_type"]).reindex(
        meta_donors["patient_id"], fill_value=0
    )
    cnt42.reset_index().to_csv(stage_dir / "steph_counts_42sub.csv", index=False)

    # Full count matrix for dreamlet (16,299 x 52,370 CSC in R)
    (stage_dir / "steph_full_genes.txt").write_text("\n".join(g_names.tolist()) + "\n")
    with h5py.File(stage_dir / "steph_sce_full.h5", "w") as h5f:
        _write_csr_as_r_csc_h5(h5f, "counts", x_csr, np.int32)

    # Unsupervised top 3,000 HVGs (by variance of log1p-CP10k) for LEMUR
    lib = np.maximum(np.asarray(x_csr.sum(axis=1)).ravel().astype(np.float64), 1.0)
    x_norm = x_csr.multiply(1e4 / lib[:, None]).tocsr()
    x_norm.data = np.log1p(x_norm.data)
    mean_g = np.asarray(x_norm.mean(axis=0)).ravel()
    mean_sq = np.asarray(x_norm.power(2).mean(axis=0)).ravel()
    var_g = np.maximum(mean_sq - mean_g**2, 0.0)
    hvg_idx = np.sort(np.argsort(var_g)[::-1][:N_HVG_LEMUR])
    hvg_genes = g_names[hvg_idx]
    (stage_dir / "steph_lemur_genes.txt").write_text("\n".join(hvg_genes.tolist()) + "\n")
    with h5py.File(stage_dir / "steph_lemur_hvg.h5", "w") as h5f:
        _write_csr_as_r_csc_h5(h5f, "counts", x_csr[:, hvg_idx].tocsr(), np.int32)
        _write_csr_as_r_csc_h5(h5f, "logcounts", x_norm[:, hvg_idx].tocsr(), np.float32)

    dt_stage_steph = time.perf_counter() - t0
    print(
        f"[prepare] Staged Stephenson ({n_cells} cells x {n_genes} genes, "
        f"{len(hvg_genes)} HVGs) in {dt_stage_steph:.2f}s"
    )

    # Run braidlet v1.0.0 baselines on exact same 52,370 baseline cells (seed=0)
    print("[prepare] Fitting braidlet v1.0.0 (6-lineage & 6->42 hierarchy, seed=0)...")
    t_b6 = time.perf_counter()
    m6 = bl.fit(
        ad_base,
        donor_key="patient_id",
        identity_key="pbmc_lineage",
        batch_key="Site",
        gene_symbol_col="gene_name",
        programmes=6,
        n_genes_screen=3000,
        size_factors="library",
        seed=SEED,
    )
    m6.variance(
        batch_mode="adjust", n_permutations=49, max_exact_loo=0, n_delete_d_folds=0, seed=SEED
    )
    con6 = m6.contrast(
        "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
    )
    dt_b6 = time.perf_counter() - t_b6
    m6.save(stage_dir / "braidlet_m6")
    con6.celltypes.to_csv(stage_dir / "braidlet_m6_celltypes.csv", index=False)
    con6.donor_split.to_csv(stage_dir / "braidlet_m6_split.csv", index=False)
    if m6.genes is not None:
        m6.genes.to_csv(stage_dir / "braidlet_m6_genes.csv", index=False)
    if m6._last_variance is not None:
        m6._last_variance.to_csv(stage_dir / "braidlet_m6_variance.csv", index=False)

    t_b42 = time.perf_counter()
    m42 = bl.fit(
        ad_base,
        donor_key="patient_id",
        identity_key=["pbmc_lineage", "author_cell_type"],
        batch_key="Site",
        gene_symbol_col="gene_name",
        programmes=6,
        n_genes_screen=3000,
        size_factors="library",
        seed=SEED,
    )
    m42.variance(
        batch_mode="adjust", n_permutations=49, max_exact_loo=0, n_delete_d_folds=0, seed=SEED
    )
    con42 = m42.contrast(
        "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
    )
    dt_b42 = time.perf_counter() - t_b42
    m42.save(stage_dir / "braidlet_m42")
    con42.celltypes.to_csv(stage_dir / "braidlet_m42_celltypes.csv", index=False)
    con42.donor_split.to_csv(stage_dir / "braidlet_m42_split.csv", index=False)
    if m42.genes is not None:
        m42.genes.to_csv(stage_dir / "braidlet_m42_genes.csv", index=False)
    if m42._last_variance is not None:
        m42._last_variance.to_csv(stage_dir / "braidlet_m42_variance.csv", index=False)

    # Also fit curated 5-signature 6->42 model (for secondary bridge check on named signatures)
    t_bcur = time.perf_counter()
    m_cur = bl.fit(
        ad_base,
        donor_key="patient_id",
        identity_key=["pbmc_lineage", "author_cell_type"],
        batch_key="Site",
        gene_symbol_col="gene_name",
        gene_sets=CURATED_SIG_SETS,
        size_factors="scran",
        seed=SEED,
    )
    con_cur = m_cur.contrast(
        "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
    )
    dt_bcur = time.perf_counter() - t_bcur
    m_cur.save(stage_dir / "braidlet_mcur")
    con_cur.celltypes.to_csv(stage_dir / "braidlet_mcur_celltypes.csv", index=False)
    con_cur.donor_split.to_csv(stage_dir / "braidlet_mcur_split.csv", index=False)
    if m_cur.genes is not None:
        m_cur.genes.to_csv(stage_dir / "braidlet_mcur_genes.csv", index=False)

    # Stage Track 2 simulated NB opposing-shift cohorts (exact 02_head_to_head_competitors RNG!)
    print("[prepare] Generating Track 2 simulated NB cohorts (D=30, K=4, 240 genes, 5 reps)...")
    gene_names = np.array([f"G{g:03d}" for g in range(240)])
    idx_cancel = np.arange(0, 30)
    idx_act = np.arange(30, 60)
    idx_comp = np.arange(60, 90)
    idx_null = np.arange(90, 210)
    gs_dict = {
        "Cancelled_Sig": gene_names[idx_cancel].tolist(),
        "PureActivity_Sig": gene_names[idx_act].tolist(),
        "PureComp_Sig": gene_names[idx_comp].tolist(),
        "Null_Sig": gene_names[idx_null[:30]].tolist(),
    }

    bl_track2_rows = []
    for rep in range(N_REPS_CANCEL):
        x_sim, meta_d, obs_sim, k_names = _generate_track2_rep(rep)
        d_order = meta_d["donor"].tolist()
        cnt_sim = pd.crosstab(obs_sim["donor"], obs_sim["cell_type"]).reindex(
            index=d_order, columns=k_names, fill_value=0
        )

        # Export Track 2 replicate for R (dreamlet + crumblr)
        meta_d.to_csv(stage_dir / f"track2_rep{rep}_meta.csv", index=False)
        cnt_sim.reset_index().to_csv(stage_dir / f"track2_rep{rep}_counts.csv", index=False)
        obs_sim.to_csv(stage_dir / f"track2_rep{rep}_obs.csv", index=False)
        with h5py.File(stage_dir / f"track2_rep{rep}.h5", "w") as h5f:
            _write_csr_as_r_csc_h5(h5f, "counts", x_sim, np.int32)

        # Run braidlet v1.0.0 on the exact same replicate
        t_bl0 = time.perf_counter()
        obs_bl = obs_sim.set_index("cell_id")
        lib_c = np.maximum(np.asarray(x_sim.sum(axis=1)).ravel(), 1.0)
        x_sc = np.log1p(x_sim.toarray() * (1e4 / lib_c[:, None]))
        st_g = bl.tl.stream_from_scores(
            x_sc,
            obs_bl,
            "donor",
            "cell_type",
            feature_names=gene_names.tolist(),
            meta_cols=("condition",),
            size_factors=lib_c / float(np.median(lib_c)),
            normalized=False,
        )
        c_res = bl.Braidlet(st_g, donor_key="donor", identity_key="cell_type").contrast(
            "condition", ref="ctrl", n_permutations=199, seed=rep
        )
        dt_bl = time.perf_counter() - t_bl0

        sp = c_res.donor_split.set_index("feature").loc[gene_names]
        bl_act_sig = bh_fdr(sp["activity_p"].to_numpy()) < ALPHA
        bl_comp_sig = bh_fdr(sp["composition_p"].to_numpy()) < ALPHA
        bl_cancel_det = (
            bl_act_sig
            & bl_comp_sig
            & (sp["activity"].to_numpy() < 0)
            & (sp["composition"].to_numpy() > 0)
        )
        bl_tot_sig = bh_fdr(sp["total_p"].to_numpy()) < ALPHA

        ct_mono = c_res.celltypes[
            (c_res.celltypes["feature"] == gene_names[0]) & (c_res.celltypes["node"] == "Mono")
        ].iloc[0]
        bl_mono_clr_det = float(ct_mono["clr_fdr"] < ALPHA and ct_mono["clr_shift"] > 0)
        bl_mono_clr_shift = float(ct_mono["clr_shift"])

        ad_sim = ad.AnnData(X=x_sim, obs=obs_bl, var=pd.DataFrame(index=gene_names))
        m_sig = bl.fit(
            ad_sim,
            donor_key="donor",
            identity_key="cell_type",
            gene_sets=gs_dict,
            size_factors="library",
        )
        sp_sig = m_sig.contrast("condition", ref="ctrl", n_permutations=199, seed=rep).donor_split
        sp_sig = sp_sig.set_index("feature")
        sig_cancel_ok = float(
            sp_sig.loc["Cancelled_Sig", "composition_p"] < ALPHA
            and sp_sig.loc["Cancelled_Sig", "activity_p"] < ALPHA
            and sp_sig.loc["Cancelled_Sig", "composition"] > 0
            and sp_sig.loc["Cancelled_Sig", "activity"] < 0
        )

        bl_track2_rows.append(
            {
                "rep": rep,
                "method": "braidlet v1.0.0 (activity + TLN CLR)",
                "tpr_simpson_cancelled": float(bl_act_sig[idx_cancel].mean()),
                "tpr_pure_activity": float(bl_act_sig[idx_act].mean()),
                "fpr_pure_composition": float(bl_act_sig[idx_comp].mean()),
                "fpr_null": float(bl_act_sig[idx_null].mean()),
                "da_mono_detected": bl_mono_clr_det,
                "da_mono_logfc": bl_mono_clr_shift,
                "da_comp_gene_detected": float(bl_comp_sig[idx_comp].mean()),
                "cancellation_decomposed_rate": float(bl_cancel_det[idx_cancel].mean()),
                "bulk_total_cancelled_tpr": float(bl_tot_sig[idx_cancel].mean()),
                "sig_cancel_detected": sig_cancel_ok,
                "runtime_sec": dt_bl,
            }
        )

    pd.DataFrame(bl_track2_rows).to_csv(stage_dir / "track2_braidlet_reps.csv", index=False)

    # Run isolated child-process RSS probes + flat 42-subtype braidlet TLN CLR
    run_isolated_braidlet_probes(steph_path, stage_dir)

    prep_meta = {
        "seed": SEED,
        "steph_n_cells": int(n_cells),
        "steph_n_donors": int(len(meta_donors)),
        "steph_n_genes": int(n_genes),
        "steph_n_hvg_lemur": int(len(hvg_genes)),
        "steph_status_donor_counts": meta_donors["Status"].value_counts().to_dict(),
        "braidlet_6lin_runtime_sec": dt_b6,
        "braidlet_42sub_runtime_sec": dt_b42,
        "braidlet_curated_runtime_sec": dt_bcur,
        "braidlet_42sub_n_frontier_nodes": int(len(con42.frontier_nodes)),
        "braidlet_42sub_n_rolled_up_leaves": int(len(con42.rolled_up_map)),
        "braidlet_42sub_excluded_mass": float(con42.diagnostics["excluded_fraction_mass"]),
        "braidlet_42sub_rolled_up_map": {str(k): str(v) for k, v in con42.rolled_up_map.items()},
        "prepare_stage_peak_rss_gib": _peak_rss_gib(),
        "stage_export_sec": dt_stage_steph,
    }
    (stage_dir / "prepare_meta.json").write_text(json.dumps(prep_meta, indent=2) + "\n")
    print(f"[prepare] Complete. Stage dir: {stage_dir}")


# Stage 2: Analyze R Outputs, Run m.bridge(), and Emit Clean Deliverables ------
def _da_concordance(
    df: pd.DataFrame,
    *,
    bl_shift_col: str = "braidlet_clr_shift",
    bl_fdr_col: str = "braidlet_clr_fdr",
    alpha: float = 0.05,
) -> dict:
    ok = df["logFC"].notna() & df[bl_shift_col].notna()
    sub = df[ok]
    x = sub["logFC"].to_numpy(float)
    y = sub[bl_shift_col].to_numpy(float)
    r_p, p_p = sps.pearsonr(x, y)
    r_s, p_s = sps.spearmanr(x, y)
    sig_c = sub["adj.P.Val"].to_numpy(float) < alpha
    sig_b = sub[bl_fdr_col].to_numpy(float) < alpha
    sign_all = float(np.mean(np.sign(x) == np.sign(y)))
    sig_either = sig_c | sig_b
    sign_sig = (
        float(np.mean(np.sign(x[sig_either]) == np.sign(y[sig_either])))
        if sig_either.any()
        else float("nan")
    )
    both = int((sig_c & sig_b).sum())
    union = int((sig_c | sig_b).sum())
    slope = float(np.polyfit(y, x, 1)[0]) if np.std(y) > 1e-12 else float("nan")
    return {
        "n_celltypes": int(len(sub)),
        "pearson_r": float(r_p),
        "pearson_p": float(p_p),
        "spearman_rho": float(r_s),
        "spearman_p": float(p_s),
        "ols_slope_crumblr_on_braidlet": slope,
        "sign_agreement_all": sign_all,
        "sign_agreement_sig_either": sign_sig,
        "n_sig_crumblr_fdr05": int(sig_c.sum()),
        "n_sig_braidlet_fdr05": int(sig_b.sum()),
        "n_sig_both": both,
        "n_sig_crumblr_only": int((sig_c & ~sig_b).sum()),
        "n_sig_braidlet_only": int((~sig_c & sig_b).sum()),
        "sig_jaccard": float(both / union) if union > 0 else 1.0,
        "sig_crumblr_names": sorted(sub.loc[sig_c, "identity"].tolist()),
        "sig_braidlet_names": sorted(sub.loc[sig_b, "identity"].tolist()),
    }


def _rehydrate_braidlet_for_bridge(
    model_dir: Path, celltypes_csv: Path, split_csv: Path, genes_csv: Path, var_csv: Path | None
) -> bl.Braidlet:
    """Load saved Braidlet + attach saved contrast/genes/variance for exact offline m.bridge()."""
    m = bl.Braidlet.load(model_dir)
    if genes_csv.exists():
        m.genes = pd.read_csv(genes_csv)
    if var_csv is not None and var_csv.exists():
        m._last_variance = pd.read_csv(var_csv)

    class _ContrastShim:
        def __init__(self, ct_df: pd.DataFrame, sp_df: pd.DataFrame) -> None:
            self.celltypes = ct_df
            self.donor_split = sp_df

    m._last_contrast = _ContrastShim(pd.read_csv(celltypes_csv), pd.read_csv(split_csv))
    return m


def stage_analyze(steph_path: Path, out_dir: Path, stage_dir: Path, cleanup: bool) -> None:
    print("[analyze] Ingesting R outputs, running braidlet m.bridge(), and building summary...")
    prep_meta = json.loads((stage_dir / "prepare_meta.json").read_text())
    r_versions = json.loads((stage_dir / "r_versions.json").read_text())

    # Ensure isolated braidlet RSS probes + flat 42-subtype model exist
    probe_names = ("track2_braidlet", "steph_curated_backed", "steph_flat42", "steph_6prog_6to42")
    if not all((stage_dir / f"py_probe_{p}.json").exists() for p in probe_names):
        run_isolated_braidlet_probes(steph_path, stage_dir)
    py_probes = {
        p: json.loads((stage_dir / f"py_probe_{p}.json").read_text()) for p in probe_names
    }

    r_metrics = {}
    for name in (
        "crumblr_6lin",
        "crumblr_42sub",
        "dreamlet_6lin",
        "dreamlet_42sub",
        "lemur",
        "track2",
    ):
        r_metrics[name] = json.loads((stage_dir / f"r_metrics_{name}.json").read_text())

    m6 = _rehydrate_braidlet_for_bridge(
        stage_dir / "braidlet_m6",
        stage_dir / "braidlet_m6_celltypes.csv",
        stage_dir / "braidlet_m6_split.csv",
        stage_dir / "braidlet_m6_genes.csv",
        stage_dir / "braidlet_m6_variance.csv",
    )
    m42 = _rehydrate_braidlet_for_bridge(
        stage_dir / "braidlet_m42",
        stage_dir / "braidlet_m42_celltypes.csv",
        stage_dir / "braidlet_m42_split.csv",
        stage_dir / "braidlet_m42_genes.csv",
        stage_dir / "braidlet_m42_variance.csv",
    )
    m42_flat = _rehydrate_braidlet_for_bridge(
        stage_dir / "braidlet_m42_flat",
        stage_dir / "braidlet_m42_flat_celltypes.csv",
        stage_dir / "braidlet_m42_flat_split.csv",
        stage_dir / "braidlet_m42_flat_genes.csv",
        None,
    )
    m_cur = _rehydrate_braidlet_for_bridge(
        stage_dir / "braidlet_mcur",
        stage_dir / "braidlet_mcur_celltypes.csv",
        stage_dir / "braidlet_mcur_split.csv",
        stage_dir / "braidlet_mcur_genes.csv",
        None,
    )

    # 1. crumblr 6 lineages & 42 subtypes + direct m.bridge(da=...) ------------
    ct6 = pd.read_csv(stage_dir / "braidlet_m6_celltypes.csv")
    ct6_da = (
        ct6[ct6["feature"] == ct6["feature"].iloc[0]]
        .set_index("node")[["clr_shift", "clr_se", "clr_p", "clr_fdr", "prop_shift"]]
        .rename(columns=lambda c: f"braidlet_{c}")
    )
    cr6_raw = pd.read_csv(stage_dir / "crumblr_6lin_raw.csv")
    cr6_native = cr6_raw.set_index("identity")[
        ["logFC", "SE", "AveExpr", "t", "P.Value", "adj.P.Val", "B"]
    ]
    cr6_native.index.name = None
    br_cr6 = m6.bridge(da=cr6_native)
    assert len(br_cr6.identity_da["identity"].unique()) == 6

    cr6_out = cr6_raw.merge(
        ct6_da, left_on="identity", right_index=True, how="left", validate="1:1"
    )
    cr6_out.to_csv(out_dir / "crumblr_6lin.csv", index=False)
    conc_cr6 = _da_concordance(cr6_out, alpha=ALPHA)

    # Flat 42-subtype braidlet (exact flat 42-way CLR estimand matching crumblr)
    ct42_f = pd.read_csv(stage_dir / "braidlet_m42_flat_celltypes.csv")
    ct42_flat_da = (
        ct42_f[(ct42_f["feature"] == ct42_f["feature"].iloc[0]) & (ct42_f["is_leaf"])]
        .set_index("node")[["clr_shift", "clr_se", "clr_p", "clr_fdr", "prop_shift"]]
        .rename(columns=lambda c: f"braidlet_flat_{c}")
    )
    # Hierarchical 6->42 braidlet (within-parent conditional sibling CLR)
    ct42_h = pd.read_csv(stage_dir / "braidlet_m42_celltypes.csv")
    ct42_hier_da = (
        ct42_h[(ct42_h["feature"] == ct42_h["feature"].iloc[0]) & (ct42_h["is_leaf"])]
        .set_index("node")[
            ["parent", "in_frontier", "rolled_up_to", "clr_shift", "clr_se", "clr_p", "clr_fdr"]
        ]
        .rename(
            columns={
                "clr_shift": "braidlet_hier_clr_shift",
                "clr_se": "braidlet_hier_clr_se",
                "clr_p": "braidlet_hier_clr_p",
                "clr_fdr": "braidlet_hier_clr_fdr",
                "in_frontier": "braidlet_in_frontier",
                "rolled_up_to": "braidlet_rolled_up_to",
            }
        )
    )
    cr42_raw = pd.read_csv(stage_dir / "crumblr_42sub_raw.csv")
    cr42_native = cr42_raw.set_index("identity")[
        ["logFC", "SE", "AveExpr", "t", "P.Value", "adj.P.Val", "B"]
    ]
    cr42_native.index.name = None
    br_cr42_flat = m42_flat.bridge(da=cr42_native)
    br_cr42_hier = m42.bridge(da=cr42_native)
    assert len(br_cr42_flat.identity_da["identity"].unique()) == 42
    assert len(br_cr42_hier.identity_da["identity"].unique()) == 42

    cr42_out = cr42_raw.merge(
        ct42_flat_da, left_on="identity", right_index=True, how="left", validate="1:1"
    ).merge(ct42_hier_da, left_on="identity", right_index=True, how="left", validate="1:1")
    cr42_out.to_csv(out_dir / "crumblr_42sub.csv", index=False)

    conc_cr42_flat = _da_concordance(
        cr42_out,
        bl_shift_col="braidlet_flat_clr_shift",
        bl_fdr_col="braidlet_flat_clr_fdr",
        alpha=ALPHA,
    )
    conc_cr42_hier = _da_concordance(
        cr42_out,
        bl_shift_col="braidlet_hier_clr_shift",
        bl_fdr_col="braidlet_hier_clr_fdr",
        alpha=ALPHA,
    )

    # 2. dreamlet 6 lineages + 42-subtype retention + PyDESeq2 discordance -----
    dl6_df = pd.read_csv(out_dir / "dreamlet_6lin.csv")
    dl6_native = dl6_df[["assay", "ID", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val", "B"]]
    br_dl6 = m6.bridge(de=dl6_native)
    br_dl6_cur = m_cur.bridge(de=dl6_native)

    pde = br_dl6.programme_de.dropna(subset=["mean_signed_log2fc", "braidlet_activity_shift"])
    r_dl_act, p_dl_act = sps.pearsonr(pde["mean_signed_log2fc"], pde["braidlet_activity_shift"])

    disc_df = pd.read_csv(ROOT / "runs/v1_validation/h2h/h2h_stephenson_discordance.csv")
    dl_by_gene = (
        dl6_df.assign(abs_lfc=dl6_df["logFC"].abs())
        .sort_values("adj.P.Val", na_position="last")
        .groupby("ID", as_index=False)
        .agg(
            dl_min_global_fdr=("adj.P.Val", "min"),
            dl_min_within_fdr=("adj_P_within_assay", "min"),
            dl_n_lin_sig_global=("adj.P.Val", lambda s: int((s < ALPHA).sum())),
            dl_n_lin_sig_within=("adj_P_within_assay", lambda s: int((s < ALPHA).sum())),
            dl_top_lineage=("assay", "first"),
            dl_top_lfc=("logFC", "first"),
            dl_max_abs_lfc=("abs_lfc", "max"),
        )
        .set_index("ID")
    )
    dl_pair = dl6_df.set_index(["assay", "ID"])

    disc_cmp_rows = []
    for r in disc_df.itertuples(index=False):
        g = str(r.gene)
        top_lin = str(r.top_lineage)
        in_dl = g in dl_by_gene.index
        pair_in_dl = (top_lin, g) in dl_pair.index
        disc_cmp_rows.append(
            {
                "gene": g,
                "category": str(r.category),
                "braidlet_comp_abs_share": float(r.braidlet_comp_abs_share),
                "braidlet_act_fdr": float(r.braidlet_act_fdr),
                "pydeseq2_top_lineage": top_lin,
                "pydeseq2_top_lin_lfc": float(r.top_lin_lfc),
                "pydeseq2_min_lin_padj": float(r.min_lin_padj),
                "tested_in_dreamlet": in_dl,
                "dl_n_lin_sig_global": int(dl_by_gene.loc[g, "dl_n_lin_sig_global"])
                if in_dl
                else 0,
                "dl_n_lin_sig_within": int(dl_by_gene.loc[g, "dl_n_lin_sig_within"])
                if in_dl
                else 0,
                "dl_min_global_fdr": float(dl_by_gene.loc[g, "dl_min_global_fdr"])
                if in_dl
                else np.nan,
                "dl_min_within_fdr": float(dl_by_gene.loc[g, "dl_min_within_fdr"])
                if in_dl
                else np.nan,
                "dl_top_lineage": str(dl_by_gene.loc[g, "dl_top_lineage"]) if in_dl else "",
                "dl_same_lin_lfc": float(dl_pair.loc[(top_lin, g), "logFC"])
                if pair_in_dl
                else np.nan,
                "dl_same_lin_global_fdr": float(dl_pair.loc[(top_lin, g), "adj.P.Val"])
                if pair_in_dl
                else np.nan,
                "dl_same_lin_within_fdr": float(dl_pair.loc[(top_lin, g), "adj_P_within_assay"])
                if pair_in_dl
                else np.nan,
            }
        )
    disc_cmp = pd.DataFrame(disc_cmp_rows)

    disc_summary = {}
    for cat, sub in disc_cmp.groupby("category", sort=True):
        ok_lfc = sub[["pydeseq2_top_lin_lfc", "dl_same_lin_lfc"]].dropna()
        r_lfc = (
            float(sps.pearsonr(ok_lfc["pydeseq2_top_lin_lfc"], ok_lfc["dl_same_lin_lfc"])[0])
            if len(ok_lfc) >= 3
            else float("nan")
        )
        same_sign = (
            float(
                np.mean(
                    np.sign(ok_lfc["pydeseq2_top_lin_lfc"]) == np.sign(ok_lfc["dl_same_lin_lfc"])
                )
            )
            if len(ok_lfc) > 0
            else float("nan")
        )
        entry = {
            "n_genes": int(len(sub)),
            "n_tested_in_dreamlet": int(sub["tested_in_dreamlet"].sum()),
            "n_any_lineage_sig_global_fdr05": int((sub["dl_n_lin_sig_global"] > 0).sum()),
            "n_any_lineage_sig_within_fdr05": int((sub["dl_n_lin_sig_within"] > 0).sum()),
            "n_zero_lineage_sig_global_fdr05": int((sub["dl_n_lin_sig_global"] == 0).sum()),
            "n_same_top_lineage_sig_global_fdr05": int(
                (sub["dl_same_lin_global_fdr"] < ALPHA).fillna(False).sum()
            ),
            "n_same_top_lineage_sig_within_fdr05": int(
                (sub["dl_same_lin_within_fdr"] < ALPHA).fillna(False).sum()
            ),
            "same_lineage_lfc_pearson_r": r_lfc,
            "same_lineage_sign_agreement": same_sign,
            "any_sig_gene_names_global": sorted(
                sub.loc[sub["dl_n_lin_sig_global"] > 0, "gene"].tolist()
            ),
        }
        if str(cat).startswith("Bulk-only"):
            bcell_sub = sub[sub["gene"].isin(BCELL_COMP_MARKERS) & sub["tested_in_dreamlet"]]
            rescued_sub = sub[sub["dl_n_lin_sig_global"] > 0]
            entry["bcell_comp_markers_6_zero_dreamlet_global_de"] = int(
                (bcell_sub["dl_n_lin_sig_global"] == 0).sum()
            )
            entry["dreamlet_rescued_already_braidlet_act_fdr05"] = sorted(
                rescued_sub.loc[rescued_sub["braidlet_act_fdr"] < ALPHA, "gene"].tolist()
            )
        disc_summary[str(cat)] = entry

    # Exact cell-mass & donor-entry retention for dreamlet on 42 fine subtypes
    # Verified: dreamlet uses processAssays's min.cells=5 filter (sum(n_retain_dl) == 1,602 exact)
    cnt42 = pd.read_csv(stage_dir / "steph_counts_42sub.csv").set_index("patient_id")
    dl42_det = pd.read_csv(stage_dir / "dreamlet_42sub_details.csv")
    vals42 = cnt42.to_numpy(dtype=int)
    tot_cells = int(vals42.sum())
    tot_entries = int(vals42.size)
    nonzero_entries = int((vals42 > 0).sum())
    kept_subtypes_dl = set(dl42_det.loc[dl42_det["has_status_covid_coef"], "subtype"].tolist())
    mask_kept_cols = np.array([c in kept_subtypes_dl for c in cnt42.columns], dtype=bool)
    vals42_kept = vals42[:, mask_kept_cols]

    entries_dl_retained = int((vals42_kept >= 5).sum())
    sum_n_retain_dl = int(dl42_det.loc[dl42_det["has_status_covid_coef"], "n_retain_dl"].sum())
    assert entries_dl_retained == sum_n_retain_dl, (
        f"Mismatch between min.cells=5 count ({entries_dl_retained}) "
        f"and sum(n_retain_dl) ({sum_n_retain_dl})"
    )
    cells_dl_retained = int(vals42_kept[vals42_kept >= 5].sum())

    dl42_retention = {
        "n_subtypes_total": 42,
        "dreamlet_pass_processAssays_min5": int(
            r_metrics["dreamlet_42sub"]["n_pass_processAssays"]
        ),
        "dreamlet_pass_dreamlet": int(r_metrics["dreamlet_42sub"]["n_pass_dreamlet"]),
        "dreamlet_with_StatusCovid_coef": int(r_metrics["dreamlet_42sub"]["n_with_status_coef"]),
        "dreamlet_with_full_formula": int(
            r_metrics["dreamlet_42sub"]["n_with_full_formula_no_drops"]
        ),
        "dreamlet_dropped_subtypes": r_metrics["dreamlet_42sub"]["dropped_subtypes"],
        "dreamlet_formula_dropped_term_subtypes": r_metrics["dreamlet_42sub"][
            "formula_dropped_term_subtypes"
        ],
        "dreamlet_effective_min_cells_per_donor_subtype": 5,
        "dreamlet_median_donors_retained": float(
            r_metrics["dreamlet_42sub"]["median_donors_retained_across_tested"]
        ),
        "dreamlet_min_donors_retained": int(
            r_metrics["dreamlet_42sub"]["min_donors_retained_across_tested"]
        ),
        "donor_subtype_entries_total": tot_entries,
        "donor_subtype_entries_nonzero": nonzero_entries,
        "donor_subtype_entries_retained_in_dreamlet": entries_dl_retained,
        "donor_subtype_entry_retention_frac_of_nonzero": float(
            entries_dl_retained / nonzero_entries
        ),
        "donor_subtype_entry_retention_frac_of_grid": float(entries_dl_retained / tot_entries),
        "cells_total": tot_cells,
        "cells_retained_in_dreamlet_42sub": cells_dl_retained,
        "cells_dropped_in_dreamlet_42sub": int(tot_cells - cells_dl_retained),
        "cell_mass_retained_frac_dreamlet_42sub": float(cells_dl_retained / tot_cells),
        "cell_mass_dropped_frac_dreamlet_42sub": float(1.0 - cells_dl_retained / tot_cells),
        "braidlet_donors_retained_frac": 1.0,
        "braidlet_cell_mass_retained_frac": float(1.0 - prep_meta["braidlet_42sub_excluded_mass"]),
        "braidlet_frontier_nodes": int(prep_meta["braidlet_42sub_n_frontier_nodes"]),
        "braidlet_rolled_up_leaves": int(prep_meta["braidlet_42sub_n_rolled_up_leaves"]),
    }

    # 3. LEMUR neighborhoods + direct m.bridge(lemur=...) ----------------------
    lem_df = pd.read_csv(out_dir / "lemur_nhoods.csv")
    obs_cells = pd.read_csv(stage_dir / "steph_cells_obs.csv")
    cell_lin_map = obs_cells.set_index("cell_id")["pbmc_lineage"]
    raw_sample = pd.read_csv(stage_dir / "lemur_raw_sample.csv")
    adapted_raw = bl.tl.adapt_lemur(raw_sample, cell_identities=cell_lin_map, min_purity=0.5)
    expected_non_mixed = lem_df.head(25)
    expected_non_mixed = expected_non_mixed[expected_non_mixed["identity"] != "Mixed"]
    raw_adapt_exact_match = bool(
        set(zip(adapted_raw["gene"], adapted_raw["identity"], strict=True))
        == set(zip(expected_non_mixed["name"], expected_non_mixed["identity"], strict=True))
    )

    br_lem = m6.bridge(lemur=lem_df)
    br_lem_cur = m_cur.bridge(lemur=lem_df)
    br_unified = m6.bridge(de=dl6_native, da=cr6_native, lemur=lem_df)

    lem_idx = lem_df.set_index("name")
    lem_disc = {}
    for cat, sub in disc_df.groupby("category", sort=True):
        in_hvg = [g for g in sub["gene"] if g in lem_idx.index]
        sub_l = lem_idx.loc[in_hvg] if in_hvg else pd.DataFrame()
        lem_disc[str(cat)] = {
            "n_genes": int(len(sub)),
            "n_in_lemur_3000hvg": int(len(in_hvg)),
            "n_lemur_de_fdr05": int((sub_l["adj_pval"] < ALPHA).sum()) if len(sub_l) else 0,
            "n_lemur_did_fdr05": int((sub_l["did_adj_pval"] < ALPHA).sum()) if len(sub_l) else 0,
            "n_lemur_mixed_lineage": int((sub_l["identity"] == "Mixed").sum()) if len(sub_l) else 0,
        }

    # 4. Track 2 simulated NB opposing-shift comparison ------------------------
    t2_bl = pd.read_csv(stage_dir / "track2_braidlet_reps.csv")
    t2_r = pd.read_csv(stage_dir / "track2_r_reps.csv")

    h2h_t2 = pd.read_csv(ROOT / "runs/v1_validation/h2h/h2h_cancellation_contrast.csv")
    bl_prev = h2h_t2[h2h_t2["method"] == "braidlet (activity axis)"].iloc[0]
    fpr_comp_diff = abs(
        float(t2_bl["fpr_pure_composition"].mean()) - float(bl_prev["fpr_pure_composition"])
    )
    track2_rng_verified = bool(
        abs(float(t2_bl["tpr_simpson_cancelled"].mean()) - float(bl_prev["tpr_simpson_cancelled"]))
        < 1e-12
        and fpr_comp_diff < 1e-12
        and abs(float(t2_bl["fpr_null"].mean()) - float(bl_prev["fpr_null"])) < 1e-12
    )

    def _agg_track2(df: pd.DataFrame, ecosystem: str, source: str, rss_gib: float) -> pd.DataFrame:
        out = (
            df.groupby("method", sort=False)
            .agg(
                n_reps=("rep", "count"),
                tpr_simpson_cancelled=("tpr_simpson_cancelled", "mean"),
                tpr_pure_activity=("tpr_pure_activity", "mean"),
                fpr_pure_composition=("fpr_pure_composition", "mean"),
                fpr_null=("fpr_null", "mean"),
                da_mono_detected=("da_mono_detected", "mean"),
                cancellation_decomposed_rate=("cancellation_decomposed_rate", "mean"),
                runtime_sec=("runtime_sec", "mean"),
            )
            .reset_index()
        )
        out.insert(0, "ecosystem", ecosystem)
        out["peak_rss_gib"] = rss_gib
        out["source"] = source
        return out

    t2_r_agg = _agg_track2(
        t2_r, "R/Bioconductor", "r_h2h_run", float(r_metrics["track2"]["peak_rss_gib"])
    )
    t2_bl_agg = _agg_track2(
        t2_bl,
        "Python (braidlet)",
        "r_h2h_run",
        float(py_probes["track2_braidlet"]["peak_rss_gib"]),
    )
    py_ref = h2h_t2[h2h_t2["method"] != "braidlet (activity axis)"].copy()
    py_ref.insert(0, "ecosystem", "Python (baseline)")
    py_ref["peak_rss_gib"] = np.nan
    py_ref["source"] = "h2h_v1_same_seed"

    track2_combined = pd.concat([t2_bl_agg, t2_r_agg, py_ref], ignore_index=True)
    track2_combined.to_csv(out_dir / "track2_r_vs_braidlet.csv", index=False)

    # 5. Consolidate r_h2h_summary.json ----------------------------------------
    py_versions = {}
    for pkg in ("braidlet", "numpy", "scipy", "pandas", "anndata", "h5py"):
        try:
            py_versions[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            py_versions[pkg] = bl.__version__ if pkg == "braidlet" else "unknown"

    summary = {
        "seed": SEED,
        "versions": {
            "python": py_versions,
            "r_bioconductor": r_versions,
        },
        "cohort": {
            "dataset": "Stephenson 2021 COVID-19 PBMC baseline",
            "n_cells": prep_meta["steph_n_cells"],
            "n_donors": prep_meta["steph_n_donors"],
            "status_donor_counts": prep_meta["steph_status_donor_counts"],
            "design": "~Site + sex + Status",
            "contrast": "Covid vs Healthy (ref=Healthy)",
            "n_genes_full": prep_meta["steph_n_genes"],
            "n_hvg_lemur": prep_meta["steph_n_hvg_lemur"],
        },
        "runtimes_and_memory": {
            "braidlet_6to42_5curated_backed": {
                "total_sec": py_probes["steph_curated_backed"]["total_sec"],
                "peak_rss_gib": py_probes["steph_curated_backed"]["peak_rss_gib"],
            },
            "braidlet_flat42_5curated": {
                "fit_and_contrast_sec": py_probes["steph_flat42"]["fit_and_contrast_sec"],
                "total_sec": py_probes["steph_flat42"]["total_sec"],
                "peak_rss_gib": py_probes["steph_flat42"]["peak_rss_gib"],
            },
            "braidlet_6to42_6prog_unsupervised": {
                "fit_and_contrast_sec": py_probes["steph_6prog_6to42"]["fit_and_contrast_sec"],
                "total_sec": py_probes["steph_6prog_6to42"]["total_sec"],
                "peak_rss_gib": py_probes["steph_6prog_6to42"]["peak_rss_gib"],
            },
            "braidlet_6lin_6prog_unsupervised": {
                "runtime_sec": prep_meta["braidlet_6lin_runtime_sec"],
            },
            "crumblr_6lin": {
                "fit_sec": r_metrics["crumblr_6lin"]["fit_sec"],
                "total_sec": r_metrics["crumblr_6lin"]["total_sec"],
                "peak_rss_gib": r_metrics["crumblr_6lin"]["peak_rss_gib"],
            },
            "crumblr_42sub": {
                "fit_sec": r_metrics["crumblr_42sub"]["fit_sec"],
                "total_sec": r_metrics["crumblr_42sub"]["total_sec"],
                "peak_rss_gib": r_metrics["crumblr_42sub"]["peak_rss_gib"],
            },
            "dreamlet_6lin": {
                "aggregate_sec": r_metrics["dreamlet_6lin"]["aggregate_sec"],
                "process_assays_sec": r_metrics["dreamlet_6lin"]["process_assays_sec"],
                "dreamlet_fit_sec": r_metrics["dreamlet_6lin"]["dreamlet_fit_sec"],
                "fit_sec": r_metrics["dreamlet_6lin"]["fit_sec"],
                "total_sec": r_metrics["dreamlet_6lin"]["total_sec"],
                "peak_rss_gib": r_metrics["dreamlet_6lin"]["peak_rss_gib"],
            },
            "dreamlet_42sub": {
                "aggregate_sec": r_metrics["dreamlet_42sub"]["aggregate_sec"],
                "process_assays_sec": r_metrics["dreamlet_42sub"]["process_assays_sec"],
                "dreamlet_fit_sec": r_metrics["dreamlet_42sub"]["dreamlet_fit_sec"],
                "fit_sec": r_metrics["dreamlet_42sub"]["fit_sec"],
                "total_sec": r_metrics["dreamlet_42sub"]["total_sec"],
                "peak_rss_gib": r_metrics["dreamlet_42sub"]["peak_rss_gib"],
            },
            "lemur_3000hvg": {
                "lemur_fit_sec": r_metrics["lemur"]["lemur_fit_sec"],
                "test_de_sec": r_metrics["lemur"]["test_de_sec"],
                "find_de_nhoods_sec": r_metrics["lemur"]["find_de_nhoods_sec"],
                "fit_sec": r_metrics["lemur"]["fit_sec"],
                "total_sec": r_metrics["lemur"]["total_sec"],
                "peak_rss_gib": r_metrics["lemur"]["peak_rss_gib"],
            },
            "track2_braidlet_5reps": {
                "mean_rep_runtime_sec": py_probes["track2_braidlet"]["mean_rep_runtime_sec"],
                "total_sec": py_probes["track2_braidlet"]["total_sec"],
                "peak_rss_gib": py_probes["track2_braidlet"]["peak_rss_gib"],
            },
            "track2_r_5reps": {
                "total_sec": r_metrics["track2"]["total_sec"],
                "peak_rss_gib": r_metrics["track2"]["peak_rss_gib"],
            },
        },
        "crumblr_vs_braidlet": {
            "coarse_6_lineages": conc_cr6,
            "fine_42_subtypes_flat_clr": conc_cr42_flat,
            "fine_42_subtypes_hierarchical_sibling_clr": conc_cr42_hier,
            "bridge_6lin_matched_identities": int(br_cr6.identity_da["identity"].nunique()),
            "bridge_42sub_flat_matched_identities": int(
                br_cr42_flat.identity_da["identity"].nunique()
            ),
            "bridge_42sub_hier_matched_identities": int(
                br_cr42_hier.identity_da["identity"].nunique()
            ),
        },
        "dreamlet_vs_braidlet": {
            "coarse_6_lineages": {
                "n_tests_total": r_metrics["dreamlet_6lin"]["n_tests_total"],
                "n_de_global_fdr05_total": r_metrics["dreamlet_6lin"]["n_de_global_fdr05_total"],
                "n_de_within_fdr05_total": r_metrics["dreamlet_6lin"]["n_de_within_fdr05_total"],
                "per_lineage": r_metrics["dreamlet_6lin"]["per_lineage"],
            },
            "fine_42_subtypes_retention": dl42_retention,
            "bridge_6prog": {
                "max_de_overlap_frac": float(br_dl6.summary["max_de_overlap_frac"].max()),
                "mean_de_overlap_frac": float(br_dl6.summary["max_de_overlap_frac"].mean()),
                "programme_summary": br_dl6.summary.to_dict(orient="records"),
                "identity_de_coverage": br_dl6.identity_de_coverage.to_dict(orient="records"),
                "signed_lfc_vs_braidlet_activity_r": float(r_dl_act),
                "signed_lfc_vs_braidlet_activity_p": float(p_dl_act),
            },
            "bridge_5curated": {
                "max_de_overlap_frac": float(br_dl6_cur.summary["max_de_overlap_frac"].max()),
                "programme_summary": br_dl6_cur.summary.to_dict(orient="records"),
            },
            "pydeseq2_discordance_sets": disc_summary,
        },
        "lemur_vs_braidlet": {
            "align_status": r_metrics["lemur"]["align_status"],
            "n_hvg_tested": r_metrics["lemur"]["n_hvg"],
            "n_nhoods_total": r_metrics["lemur"]["n_nhoods_total"],
            "n_sig_adj_pval05": r_metrics["lemur"]["n_sig_adj_pval05"],
            "n_sig_did_adj_pval05": r_metrics["lemur"]["n_sig_did_adj_pval05"],
            "n_sig_both_de_and_did": r_metrics["lemur"]["n_sig_both_de_and_did"],
            "n_lineage_pure_ge50": r_metrics["lemur"]["n_lineage_pure_ge50"],
            "n_mixed_lt50": r_metrics["lemur"]["n_mixed_lt50"],
            "median_lineage_purity": r_metrics["lemur"]["median_lineage_purity"],
            "median_nhood_cells": r_metrics["lemur"]["median_nhood_cells"],
            "identity_counts": lem_df["identity"].value_counts().to_dict(),
            "sig_de_identity_counts": (
                lem_df.loc[lem_df["adj_pval"] < ALPHA, "identity"].value_counts().to_dict()
            ),
            "adapt_lemur_raw_barcode_exact_match": raw_adapt_exact_match,
            "bridge_6prog": {
                "max_de_overlap_frac": float(br_lem.summary["max_de_overlap_frac"].max()),
                "programme_summary": br_lem.summary.to_dict(orient="records"),
                "identity_de_coverage": br_lem.identity_de_coverage.to_dict(orient="records"),
                "mechanism_counts": (
                    br_lem.milo_activity["activity_mechanism"].value_counts().to_dict()
                    if br_lem.milo_activity is not None
                    else {}
                ),
            },
            "bridge_5curated": {
                "max_de_overlap_frac": float(br_lem_cur.summary["max_de_overlap_frac"].max()),
                "programme_summary": br_lem_cur.summary.to_dict(orient="records"),
            },
            "unified_bridge_dreamlet_crumblr_lemur": {
                "has_de": bool(br_unified.diagnostics["has_de"]),
                "has_da": bool(br_unified.diagnostics["has_da"]),
                "max_de_overlap_frac": float(br_unified.summary["max_de_overlap_frac"].max()),
                "n_da_rows": int(len(br_unified.identity_da)),
                "n_micro_rows": (
                    int(len(br_unified.milo_activity))
                    if br_unified.milo_activity is not None
                    else 0
                ),
            },
            "pydeseq2_discordance_sets": lem_disc,
        },
        "track2_cancellation": {
            "exact_rng_match_with_h2h_v1": track2_rng_verified,
            "braidlet_sig_cancel_detected_rate": float(t2_bl["sig_cancel_detected"].mean()),
            "braidlet_comp_gene_detected_rate": float(t2_bl["da_comp_gene_detected"].mean()),
            "braidlet_mono_clr_shift_mean": float(t2_bl["da_mono_logfc"].mean()),
            "crumblr_mono_clr_shift_mean": float(
                t2_r.loc[t2_r["method"] == "crumblr (CLR DA)", "da_mono_logfc"].mean()
            ),
            "dreamlet_mono_genes_tested_mean": float(
                t2_r.loc[
                    t2_r["method"] == "dreamlet (Mono, global FDR)", "n_genes_tested_mono"
                ].mean()
            ),
            "table": track2_combined.to_dict(orient="records"),
        },
    }

    (out_dir / "r_h2h_summary.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False) + "\n"
    )

    if cleanup and stage_dir.exists():
        shutil.rmtree(stage_dir)
        print(f"[analyze] Cleaned up temporary staging directory {stage_dir}")

    print(f"\n[DONE] Wrote R/Bioconductor head-to-head outputs to {out_dir}")
    print(
        f"  crumblr vs braidlet CLR: 6-lin r={conc_cr6['pearson_r']:.4f} "
        f"(sig sign={conc_cr6['sign_agreement_sig_either']:.0%}), "
        f"42-sub FLAT r={conc_cr42_flat['pearson_r']:.4f} "
        f"(sign={conc_cr42_flat['sign_agreement_all']:.1%}, "
        f"sig sign={conc_cr42_flat['sign_agreement_sig_either']:.0%}, "
        f"both_sig={conc_cr42_flat['n_sig_both']}/{conc_cr42_flat['n_sig_braidlet_fdr05']} "
        f"braidlet / {conc_cr42_flat['n_sig_crumblr_fdr05']} crumblr), "
        f"42-sub HIER r={conc_cr42_hier['pearson_r']:.4f}"
    )
    print(
        f"  dreamlet 42-sub retention (exact min.cells=5): "
        f"{dl42_retention['dreamlet_with_StatusCovid_coef']}/42 subtypes, "
        f"{dl42_retention['donor_subtype_entries_retained_in_dreamlet']}/"
        f"{dl42_retention['donor_subtype_entries_nonzero']} nonzero entries "
        f"({dl42_retention['donor_subtype_entry_retention_frac_of_nonzero']:.1%}), "
        f"{dl42_retention['cell_mass_retained_frac_dreamlet_42sub']:.1%} cell mass "
        f"vs braidlet 100.0%"
    )
    print(
        f"  dreamlet bridge max overlap={br_dl6.summary['max_de_overlap_frac'].max():.3f}, "
        f"signed_lfc vs act r={r_dl_act:.3f}"
    )
    print(
        f"  LEMUR: {r_metrics['lemur']['n_sig_adj_pval05']}/{r_metrics['lemur']['n_hvg']} DE, "
        f"{r_metrics['lemur']['n_sig_did_adj_pval05']} DiD, "
        f"{r_metrics['lemur']['n_lineage_pure_ge50']} pure / "
        f"{r_metrics['lemur']['n_mixed_lt50']} mixed, "
        f"bridge max overlap={br_lem.summary['max_de_overlap_frac'].max():.3f}, "
        f"peak_rss={r_metrics['lemur']['peak_rss_gib']:.2f} GiB"
    )
    print("\n--- Track 2: R Competitors vs braidlet v1.0.0 ---")
    print(track2_combined.to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "analyze", "all", "probe-worker"),
        default="all",
        help="Pipeline stage to execute (use prepare -> Rscript -> analyze to isolate R).",
    )
    parser.add_argument(
        "--probe-target",
        type=str,
        default="",
        help="Internal worker target for isolated peak-RSS / flat-42 probing.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/stephenson_2021_clean.h5ad",
        help="Path to Stephenson 2021 h5ad.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "runs/v1_validation/r_h2h",
        help="Output directory for R head-to-head results.",
    )
    parser.add_argument(
        "--rscript",
        type=str,
        default="Rscript",
        help="Path to Rscript binary (used only when --stage all).",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete temporary _stage directory after --stage analyze.",
    )
    args = parser.parse_args(argv)

    stage_dir = args.out_dir / "_stage"
    if args.stage == "probe-worker":
        _run_probe_worker(args.probe_target, args.data, stage_dir)
        return 0
    if args.stage in ("prepare", "all"):
        stage_prepare(args.data, args.out_dir, stage_dir)
    if args.stage == "all":
        env = os.environ.copy()
        env.update(
            {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
        )
        cmd = [
            args.rscript,
            str(ROOT / "benchmarks/04_r_competitors.R"),
            "--stage-dir",
            str(stage_dir),
            "--out-dir",
            str(args.out_dir),
            "--task",
            "all",
            "--seed",
            str(SEED),
        ]
        subprocess.run(cmd, env=env, check=True)
    if args.stage in ("analyze", "all"):
        do_cleanup = args.cleanup or args.stage == "all"
        stage_analyze(args.data, args.out_dir, stage_dir, cleanup=do_cleanup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
