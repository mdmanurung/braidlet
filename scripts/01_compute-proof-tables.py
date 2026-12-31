#!/usr/bin/env python3
"""Compute braidlet v1.0.0 Tree-BHDM proof tables on Stephenson 2021 COVID-19 and TMS Mouse Spleen.

Purpose:
  Generate reproducible v1.0.0 source tables for the 5 proof figures directly from
  backed='r' raw UMI counts (zero upstream pseudobulking):
    1. Stephenson 2021 COVID-19 (57,146 cells, 113 cross-sectional donors, 6 -> 42 tree):
       multi-tier tier-invariant variance (batch_mode='adjust'), COVID vs Healthy adaptive
       frontier F + P::other contrast, exact bottom-up branch telescoping, and continuous
       + categorical severity cancellation.
    2. Stephenson paired longitudinal D0 -> D28 (10 patients, 20 visits, (1|patient_id)
       Matrix Tree-BP + Webb-6 wild-cluster bootstrap) on both curated & discovered programmes.
    3. Unsupervised 6-programme discovery on 6 -> 42 tree with automatic IEG technical QC,
       cross-fit reproducibility, donor pairing coordinates, and batch_mode='adjust'.
    4. Non-destructive chunked annotation audit (kNN boundary bleed & telescoping QC status)
       on Stephenson 6 -> 42 subtypes.
    5. Cross-species backed='r' Tabula Muris Senis mouse spleen (3,619 cells, 13 mice,
       lineage -> cell_ontology_class, species='auto', size_factors='scran').

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/01_compute-proof-tables.py runs/v1_proof_figures/tables

Inputs:
  data/stephenson_2021_clean.h5ad   57,146 cells x 16,299 genes, 113 donors + 10 paired
  data/tms_spleen_clean.h5ad        3,619 cells x 22,966 genes, 13 mice

Outputs (in <out_dir>):
  fig1_covid_contrast.csv, fig1_covid_telescoping.csv, fig1_covid_celltypes.csv,
  fig1_severity_slopes.csv, fig1_severity_telescoping.csv, fig1_severity_categorical.csv,
  fig2_paired_curated.csv, fig2_paired_unsupervised.csv, fig2_paired_telescoping.csv,
  fig3_unsupervised_variance.csv, fig3_programme_checks.csv, fig3_donor_coords.csv,
  fig4_audit_nodes.csv, fig4_audit_edges.csv, fig4_telescoping_qc.csv,
  fig5_tms_variance.csv, fig5_tms_age_group.csv, fig5_tms_age_months.csv,
  meta_summary.json
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

import braidlet as bl

# Parameters -------------------------------------------------------------------
SEED = 0  # fixed seed across all permutations, discovery, and wild-cluster draws
STEPH_PATH = Path("data/stephenson_2021_clean.h5ad")
TMS_PATH = Path("data/tms_spleen_clean.h5ad")
N_PERM_VAR = 199  # permutations for variance delta_perm_p
N_PERM_CONTRAST = 499  # Louis wild-cluster draws for contrasts
N_PERM_LONG = 499  # Webb-6 draws for n=10 paired longitudinal LMM

SEVERITY_MAP = {
    "Healthy": 0,
    "Asymptomatic": 1,
    "Mild": 2,
    "Moderate": 3,
    "Severe": 4,
    "Critical": 5,
}

SIG_SETS = {
    "ISG_IFN": ["ISG15", "IFI6", "IFIT1", "IFIT3", "IFI44L", "MX1", "OAS1", "IFITM1", "IFITM3"],
    "Myeloid_Alarmin": ["S100A8", "S100A9", "S100A12", "LYZ", "VCAN", "FCGR1A", "CD14"],
    "Cytotoxic": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "CCL5"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5", "IGHG1"],
    "T_Naive": ["CCR7", "LEF1", "TCF7", "SELL", "IL7R"],
}


def _peak_rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _subset_model(m: bl.Braidlet, keep_mask: np.ndarray) -> bl.Braidlet:
    """Slice immutable SufficientStats without re-reading AnnData."""
    return bl.Braidlet(
        m.stats.subset_samples(keep_mask),
        donor_key=m.donor_key,
        sample_key=m.sample_key,
        identity_key=m.identity_key,
        batch_key=m.batch_key,
        genes=m.genes,
        programmes=m.programmes,
        programme_checks=m.programme_checks,
        metadata=dict(m.metadata),
    )


def _build_exposure_blind_knn(
    adata: ad.AnnData, *, k: int = 15, n_pcs: int = 20
) -> sparse.csr_matrix:
    """Build fast pure-NumPy/SciPy 15-NN connectivity graph on log1p top-500 variable genes."""
    x_sp = sparse.csr_matrix(adata.X, dtype=np.float64)
    rs = np.asarray(x_sp.sum(axis=1)).ravel()
    inv = np.where(rs > 0.0, 1e4 / np.maximum(rs, 1.0), 0.0)
    x_norm = sparse.diags(inv) @ x_sp
    x_norm.data = np.log1p(x_norm.data)
    mean_g = np.asarray(x_norm.mean(axis=0)).ravel()
    x2 = x_norm.copy()
    x2.data = x2.data**2
    var_g = np.asarray(x2.mean(axis=0)).ravel() - mean_g**2
    top_g = np.argsort(var_g)[-500:]
    x_sub = x_norm[:, top_g].toarray()
    x_sub -= x_sub.mean(axis=0, keepdims=True)
    u_s, s_s, _ = np.linalg.svd(x_sub, full_matrices=False)
    emb = u_s[:, :n_pcs] * s_s[:n_pcs]
    tree = cKDTree(emb)
    _, nbrs = tree.query(emb, k=k + 1)
    n_c = emb.shape[0]
    rows = np.repeat(np.arange(n_c, dtype=np.int32), k)
    cols = nbrs[:, 1:].ravel().astype(np.int32)
    w = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_c, n_c))
    return (0.5 * (w + w.T)).tocsr()


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_proof_figures/tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Single-pass backed='r' stream of Stephenson 2021 (6 -> 42 curated) ----
    t0 = time.perf_counter()
    backed = ad.read_h5ad(STEPH_PATH, backed="r")
    try:
        backed.obs["patient_visit"] = (
            backed.obs["patient_id"].astype(str) + "_" + backed.obs["Collection_Day"].astype(str)
        )
        m_all = bl.fit(
            backed,
            donor_key="patient_id",
            sample_key="patient_visit",
            identity_key=["pbmc_lineage", "author_cell_type"],
            batch_key="Site",
            gene_sets=SIG_SETS,
            gene_symbol_col="gene_name",
            meta_cols=(
                "Status",
                "Site",
                "sex",
                "Collection_Day",
                "Status_on_day_collection_summary",
            ),
            size_factors="library",
            seed=SEED,
        )
    finally:
        backed.file.close()
    dt_stream = time.perf_counter() - t0
    m_all.save(out_dir / "stephenson_curated_fit")

    s_obs = m_all.stats.sample_obs.copy()
    s_obs["donor_id"] = m_all.stats.donor_ids
    s_obs["is_d0"] = (s_obs["Collection_Day"].astype(str) == "D0").astype(int)
    base_idx = (
        s_obs.sort_values(["donor_id", "is_d0"], ascending=[True, False])
        .drop_duplicates("donor_id")
        .index
    )
    cs_mask = np.isin(m_all.stats.sample_ids, base_idx.to_numpy())
    m_cs = _subset_model(m_all, cs_mask)
    m_cs.stats.sample_obs["severity_num"] = (
        m_cs.stats.sample_obs["Status_on_day_collection_summary"]
        .astype(str)
        .map(SEVERITY_MAP)
        .astype(float)
    )
    day_counts = (
        s_obs[s_obs["Collection_Day"].astype(str).isin(["D0", "D28"])]
        .groupby("donor_id")["Collection_Day"]
        .nunique()
    )
    paired_donors = set(day_counts[day_counts >= 2].index.tolist())
    long_mask = np.isin(m_all.stats.donor_ids, list(paired_donors)) & (
        s_obs["Collection_Day"].astype(str).isin(["D0", "D28"]).to_numpy()
    )
    m_long = _subset_model(m_all, long_mask)

    # Fig 1: Multi-tier variance, COVID vs Healthy, telescoping, severity slopes
    t1 = time.perf_counter()
    v_cur = m_cs.variance(
        tier="all",
        by="Status",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=120,
        seed=SEED,
    )
    v_cur.to_csv(out_dir / "fig1_curated_variance_tiers.csv", index=False)

    con_cov = m_cs.contrast(
        "Status",
        ref="Healthy",
        covariates=("Site", "sex"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    con_cov.donor_split.to_csv(out_dir / "fig1_covid_contrast.csv", index=False)
    con_cov.celltypes.to_csv(out_dir / "fig1_covid_celltypes.csv", index=False)
    tele_cov = m_cs.telescoping()
    tele_cov.to_csv(out_dir / "fig1_covid_telescoping.csv", index=False)

    con_sev = m_cs.contrast(
        "severity_num",
        covariates=("Site", "sex"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED + 1,
    )
    con_sev.donor_split.to_csv(out_dir / "fig1_severity_slopes.csv", index=False)
    m_cs.telescoping().to_csv(out_dir / "fig1_severity_telescoping.csv", index=False)

    cat_rows = []
    for grp in ("Asymptomatic", "Mild", "Moderate", "Severe", "Critical"):
        c_cat = m_cs.contrast(
            "Status_on_day_collection_summary",
            contrast_groups=("Healthy", grp),
            covariates=("Site", "sex"),
            n_permutations=199,
            seed=SEED + 2,
        )
        df_c = c_cat.donor_split.copy()
        df_c.insert(0, "severity_group", grp)
        cat_rows.append(df_c)
    pd.concat(cat_rows, ignore_index=True).to_csv(
        out_dir / "fig1_severity_categorical.csv", index=False
    )
    print(f"[Fig 1] Done in {time.perf_counter() - t1:.1f}s (113 donors, 6->42)", flush=True)

    # Fig 2: Paired longitudinal D0 -> D28 (10 patients, Matrix Tree-BP + Webb-6)
    t2 = time.perf_counter()
    con_long = m_long.contrast(
        "Collection_Day",
        ref="D0",
        n_permutations=N_PERM_LONG,
        seed=SEED + 10,
    )
    con_long.donor_split.to_csv(out_dir / "fig2_paired_curated.csv", index=False)
    m_long.telescoping().to_csv(out_dir / "fig2_paired_telescoping.csv", index=False)

    ad_full = ad.read_h5ad(STEPH_PATH)
    ad_full.obs["patient_visit"] = (
        ad_full.obs["patient_id"].astype(str) + "_" + ad_full.obs["Collection_Day"].astype(str)
    )
    ad_long = ad_full[
        ad_full.obs["patient_id"].astype(str).isin(paired_donors)
        & ad_full.obs["Collection_Day"].astype(str).isin(["D0", "D28"])
    ].copy()
    m_long_u = bl.fit(
        ad_long,
        donor_key="patient_id",
        sample_key="patient_visit",
        identity_key=["pbmc_lineage", "author_cell_type"],
        gene_symbol_col="gene_name",
        programmes=3,
        n_genes_screen=2000,
        size_factors="library",
        seed=SEED,
    )
    con_long_u = m_long_u.contrast(
        "Collection_Day", ref="D0", n_permutations=N_PERM_LONG, seed=SEED + 11
    )
    con_long_u.donor_split.to_csv(out_dir / "fig2_paired_unsupervised.csv", index=False)
    if m_long_u.programme_checks is not None:
        m_long_u.programme_checks.to_csv(out_dir / "fig2_paired_programme_checks.csv", index=False)
    print(f"[Fig 2] Done in {time.perf_counter() - t2:.1f}s (10 paired patients)", flush=True)

    # Fig 3: Unsupervised 6-programme discovery on 113 cross-sectional donors (6 -> 42)
    t3 = time.perf_counter()
    ad_cs = ad_full[ad_full.obs["patient_visit"].isin(set(base_idx.astype(str)))].copy()
    m_unsup = bl.fit(
        ad_cs,
        donor_key="patient_id",
        identity_key=["pbmc_lineage", "author_cell_type"],
        batch_key="Site",
        gene_symbol_col="gene_name",
        programmes=6,
        n_genes_screen=3000,
        size_factors="library",
        seed=SEED,
    )
    v_unsup = m_unsup.variance(
        tier="all",
        by="Status",
        batch_mode="adjust",
        n_permutations=N_PERM_VAR,
        max_exact_loo=120,
        seed=SEED,
    )
    v_unsup.to_csv(out_dir / "fig3_unsupervised_variance.csv", index=False)
    if m_unsup.programme_checks is not None:
        m_unsup.programme_checks.to_csv(out_dir / "fig3_programme_checks.csv", index=False)
    if m_unsup.genes is not None:
        m_unsup.genes.to_csv(out_dir / "fig3_programme_top_genes.csv", index=False)
    m_unsup.donors(tier="author_cell_type").to_csv(
        out_dir / "fig3_donor_coords.csv", index=False
    )
    print(f"[Fig 3] Done in {time.perf_counter() - t3:.1f}s (6 programmes, 6->42)", flush=True)

    # Fig 4: Non-destructive chunked kNN annotation audit & telescoping QC
    t4 = time.perf_counter()
    ad_cs.obsp["connectivities"] = _build_exposure_blind_knn(ad_cs, k=15, n_pcs=20)
    aud = m_cs.annotation_audit(
        ad_cs,
        connectivities_obsp="connectivities",
        exposure="Status",
        ref="Healthy",
        covariates=("Site", "sex"),
    )
    aud.nodes.to_csv(out_dir / "fig4_audit_nodes.csv", index=False)
    aud.edges.to_csv(out_dir / "fig4_audit_edges.csv", index=False)
    tele_qc = bl.tl.annotate_telescoping_qc(tele_cov, con_cov.celltypes, aud)
    tele_qc.to_csv(out_dir / "fig4_telescoping_qc.csv", index=False)
    del ad_full, ad_cs, ad_long
    print(f"[Fig 4] Done in {time.perf_counter() - t4:.1f}s (kNN audit + QC)", flush=True)

    # Fig 5: Cross-species backed='r' Tabula Muris Senis mouse spleen (13 mice)
    t5 = time.perf_counter()
    tms_meta: dict = {}
    if TMS_PATH.exists():
        m_tms = bl.fit(
            TMS_PATH,
            donor_key="mouse_id",
            identity_key=["lineage", "cell_ontology_class"],
            programmes=3,
            n_genes_screen=1500,
            species="auto",
            size_factors="scran",
            seed=SEED,
        )
        v_tms = m_tms.variance(
            tier="all",
            n_permutations=N_PERM_VAR,
            max_exact_loo=20,
            seed=SEED,
        )
        v_tms.to_csv(out_dir / "fig5_tms_variance.csv", index=False)
        c_ag = m_tms.contrast("age_group", n_permutations=N_PERM_CONTRAST, seed=SEED)
        c_ag.donor_split.to_csv(out_dir / "fig5_tms_age_group.csv", index=False)
        m_tms.stats.sample_obs["age_months"] = (
            m_tms.stats.sample_obs["age"].astype(str).str.rstrip("m").astype(float)
        )
        c_am = m_tms.contrast("age_months", n_permutations=N_PERM_CONTRAST, seed=SEED + 1)
        c_am.donor_split.to_csv(out_dir / "fig5_tms_age_months.csv", index=False)
        if m_tms.programme_checks is not None:
            m_tms.programme_checks.to_csv(out_dir / "fig5_tms_programme_checks.csv", index=False)
        tms_meta = {
            "n_mice": int(m_tms.n_donors),
            "n_leaves": int(m_tms.tree.n_leaves),
            "tiers": list(m_tms.tree.tier_names),
            "elapsed_sec": round(time.perf_counter() - t5, 2),
            "v_obs_tier_max_diff": float(
                max(
                    abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
                    for _, sub in v_tms.groupby("feature")
                )
            ),
            "excluded_mass": float(c_ag.donor_split["excluded_fraction_mass"].max()),
        }
        print(f"[Fig 5] TMS Spleen done in {tms_meta['elapsed_sec']}s", flush=True)

    # Consolidated summary JSON ------------------------------------------------
    v_obs_tier_diff = float(
        max(
            abs(float(sub["observed"].iloc[0]) - float(sub["observed"].iloc[-1]))
            for _, sub in v_cur.groupby(["stratum", "feature"])
        )
    )
    summary = {
        "braidlet_version": str(bl.__version__),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "stream_sec": round(dt_stream, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "stephenson": {
            "n_donors_cs": int(m_cs.n_donors),
            "n_donors_long": int(m_long.n_donors),
            "n_leaves": int(m_cs.tree.n_leaves),
            "n_frontier_covid": int(con_cov.donor_split["n_frontier_nodes"].iloc[0]),
            "excluded_fraction_mass": float(con_cov.donor_split["excluded_fraction_mass"].max()),
            "max_telescoping_residual": float(tele_cov["closure_residual"].abs().max()),
            "max_tier_v_obs_diff": v_obs_tier_diff,
            "n_audit_edges": int(len(aud.edges)),
            "n_bleed_flagged_edges": int(aud.edges["bleed_flag"].sum())
            if not aud.edges.empty
            else 0,
            "telescoping_qc_counts": tele_qc["telescoping_qc_status"].value_counts().to_dict(),
        },
        "tms_spleen": tms_meta,
    }
    (out_dir / "meta_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] v1.0.0 proof tables computed in {summary['elapsed_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
