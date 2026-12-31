#!/usr/bin/env python3
"""Perez et al. (2022, Science) Systemic Lupus Erythematosus braidlet 0.9.0 analysis.

Dataset: /tmp/braidlet_datasets/perez_sle.h5ad (1,263,676 PBMCs x 30,172 genes;
261 donors / 274 samples: 162 SLE [175 samples] vs 99 normal [99 samples],
11 repeated-visit longitudinal SLE donors across flare / managed / treated).

Run:
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl_braidlet \
      .venv/bin/python scripts/12_run-perez-sle.py
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from scipy import stats as sps

import braidlet as bl
from braidlet.stats import decompose
from braidlet.uncertainty import _build_perm_blocks, _draw_permutation

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = (
    Path("data/atlases/perez_sle.h5ad")
    if Path("data/atlases/perez_sle.h5ad").exists()
    else Path("/tmp/braidlet_datasets/perez_sle.h5ad")
)
OUT_DIR = Path("runs/perez_sle_2022")
SEED = 0
N_PERM_UNSUP = 499
N_PERM_CURATED = 999
N_PERM_CONTRAST = 999
N_PERM_DELTA = 999
N_PERM_GRN = 199

# Exact 1:1 nesting of 22 clean fine PBMC subtypes -> 10 non-Progen coarse lineages.
COARSE_MAP: dict[str, str] = {
    "T4_naive": "T4",
    "T4_em": "T4",
    "T4_reg": "T4",
    "T4": "T4",
    "T8_naive": "T8",
    "CytoT_GZMH+": "T8",
    "CytoT_GZMK+": "T8",
    "T_mait": "T8",
    "T8": "T8",
    "NK_dim": "NK",
    "NK_bright": "NK",
    "NK": "NK",
    "B_naive": "B",
    "B_mem": "B",
    "B_atypical": "B",
    "B": "B",
    "PB": "PB",
    "cM": "cM",
    "ncM": "ncM",
    "cDC": "cDC",
    "pDC": "pDC",
    "Prolif": "Prolif",
}

# Curated SLE biological signatures (100% verified present in perez_sle.h5ad raw.var).
# Note: CCL5, IGKC, IGHG1, IGHD are absent from the Perez 30,172-gene panel.
CURATED_SIGS: dict[str, list[str]] = {
    "ISG_IFN": [
        "ISG15",
        "IFI6",
        "IFIT1",
        "IFIT3",
        "IFI44L",
        "MX1",
        "OAS1",
        "IFITM1",
        "IFITM3",
        "STAT1",
        "IRF7",
        "XAF1",
        "RSAD2",
        "LY6E",
    ],
    "CytoT_GZMH": [
        "GZMH",
        "GZMB",
        "NKG7",
        "GNLY",
        "PRF1",
        "CST7",
        "FGFBP2",
        "KLRD1",
        "GZMA",
        "CTSW",
    ],
    "Naive_CD4_T": ["CCR7", "LEF1", "TCF7", "SELL", "IL7R", "MAL"],
    "Myeloid_Alarmin": [
        "S100A8",
        "S100A9",
        "S100A12",
        "LYZ",
        "VCAN",
        "CD14",
        "FCGR1A",
        "CD68",
    ],
    "Plasmablast": [
        "MZB1",
        "JCHAIN",
        "XBP1",
        "TXNDC5",
        "SDC1",
        "TNFRSF17",
        "PRDM1",
        "IRF4",
        "DERL3",
        "SSR4",
    ],
    "B_Atypical": [
        "ITGAX",
        "TBX21",
        "FCRL5",
        "ZEB2",
        "FGR",
        "SOX5",
        "FCRL3",
        "ENC1",
    ],
}

# 45-gene bilinear GRN panel across 6 immune modules (all 45 present & unique).
GRN_MODULES: dict[str, list[str]] = {
    "ISG": [
        "ISG15",
        "IFI6",
        "IFIT1",
        "IFIT3",
        "MX1",
        "OAS1",
        "IFI44L",
        "STAT1",
        "IRF7",
        "XAF1",
        "RSAD2",
    ],
    "T4_naive": ["CCR7", "LEF1", "TCF7", "SELL", "IL7R", "MAL", "CD3D", "CD4"],
    "CytoT_GZMH": ["GZMH", "GZMB", "NKG7", "GNLY", "PRF1", "CST7", "FGFBP2", "CD8A"],
    "Monocyte": ["CD14", "LYZ", "S100A8", "S100A9", "FCGR3A", "VCAN", "FCGR1A"],
    "B_PB": ["MS4A1", "CD79A", "MZB1", "JCHAIN", "ITGAX", "TBX21"],
    "AP1_NFKB": ["FOS", "JUNB", "JUN", "NFKBIA", "TNFAIP3"],
}
GRN_45: list[str] = [g for genes in GRN_MODULES.values() for g in genes]
GENE_TO_MODULE: dict[str, str] = {g: mod for mod, genes in GRN_MODULES.items() for g in genes}


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


def _add_t_ci(df: pd.DataFrame, cols: tuple[str, ...], dof: float) -> pd.DataFrame:
    out = df.copy()
    t_crit = float(sps.t.ppf(0.975, max(dof, 1.0)))
    for col in cols:
        se_col = f"{col}_se"
        if col in out.columns and se_col in out.columns:
            out[f"{col}_low"] = out[col] - t_crit * out[se_col]
            out[f"{col}_high"] = out[col] + t_crit * out[se_col]
    return out


def _parse_age(series: pd.Series) -> np.ndarray:
    ages = np.empty(len(series), dtype=np.float64)
    vals = series.astype(str).to_numpy()
    pat = re.compile(r"^(\d+(?:\.\d+)?)-year-old stage$")
    cache: dict[str, float] = {}
    for i, s in enumerate(vals):
        if s not in cache:
            m = pat.match(s.strip())
            if not m:
                raise ValueError(f"Cannot parse numeric age from development_stage={s!r}")
            cache[s] = float(m.group(1))
        ages[i] = cache[s]
    return ages


def _disambiguate_symbols(
    var_df: pd.DataFrame, col: str = "feature_name"
) -> tuple[pd.DataFrame, int]:
    """Ensure var[col] has unique symbols so pd.Index.get_indexer never raises."""
    var = var_df.copy()
    raw_sym = var[col].astype(str).to_numpy()
    seen: dict[str, int] = {}
    fixed = []
    n_dups = 0
    for idx_name, sym in zip(var.index.astype(str), raw_sym, strict=True):
        if sym in seen:
            seen[sym] += 1
            fixed.append(f"{sym}__{idx_name}")
            n_dups += 1
        else:
            seen[sym] = 1
            fixed.append(sym)
    var[col] = fixed
    return var, n_dups


def load_perez_sle() -> tuple[ad.AnnData, dict]:
    """Load raw integer UMI counts directly from raw/X + clean metadata & fine subtypes."""
    t0 = time.perf_counter()
    with h5py.File(DATA_PATH, "r") as f:
        obs = read_elem(f["obs"])
        raw_var = read_elem(f["raw/var"])
        raw_x = read_elem(f["raw/X"])

    n_cells_orig, n_genes_orig = raw_x.shape
    if not sparse.isspmatrix_csr(raw_x):
        raw_x = raw_x.tocsr()
    # Downcast CSR indices/indptr to int32 when safely below 2^31-1 (~4 GB RAM savings).
    if raw_x.nnz < np.iinfo(np.int32).max and max(raw_x.shape) < np.iinfo(np.int32).max:
        raw_x.indices = raw_x.indices.astype(np.int32, copy=False)
        raw_x.indptr = raw_x.indptr.astype(np.int32, copy=False)

    # Disambiguate the 10 duplicate feature_name symbols in memory.
    raw_var, n_dup_sym = _disambiguate_symbols(raw_var, "feature_name")

    # Exclude Progen cells from either ct_cov or author_cell_type.
    is_progen = (obs["ct_cov"].astype(str) == "Progen") | (
        obs["author_cell_type"].astype(str) == "Progen"
    )
    keep_mask = (~is_progen).to_numpy()
    n_excluded_progen = int(is_progen.sum())

    obs_clean = obs.loc[keep_mask].copy()
    x_clean = raw_x[keep_mask].copy()
    del raw_x
    gc.collect()

    # Build clean 22 fine PBMC subtypes: ct_cov where non-null else author_cell_type,
    # unifying B_plasma + PB -> PB.
    ct_nonnull = obs_clean["ct_cov"].notna()
    fine = (
        obs_clean["ct_cov"]
        .astype("object")
        .where(ct_nonnull, obs_clean["author_cell_type"].astype("object"))
    )
    fine = fine.replace({"B_plasma": "PB"}).astype(str)
    unknown_fine = set(fine.unique()) - set(COARSE_MAP)
    if unknown_fine:
        raise ValueError(f"Unexpected fine_cell_type labels: {sorted(unknown_fine)}")
    obs_clean["fine_cell_type"] = fine
    obs_clean["coarse_lineage"] = fine.map(COARSE_MAP).astype(str)
    obs_clean["author_cell_type_clean"] = obs_clean["author_cell_type"].astype(str)

    # Parse numeric age and compute majority Processing_Cohort per sample_uuid.
    obs_clean["age"] = _parse_age(obs_clean["development_stage"])
    s_uuid = obs_clean["sample_uuid"].astype(str)
    cohort_mode = (
        obs_clean.groupby("sample_uuid", observed=True)["Processing_Cohort"]
        .agg(lambda s: f"cohort_{int(float(s.value_counts().index[0]))}")
        .to_dict()
    )
    obs_clean["cohort_primary"] = s_uuid.map(cohort_mode).astype(str)

    # Flag whether each sample has ct_cov lymphocyte subtyping populated.
    lymph_mask = obs_clean["author_cell_type_clean"].isin(["T4", "T8", "B", "NK", "PB", "Prolif"])
    lymph_ctcov_frac = (
        obs_clean.loc[lymph_mask]
        .groupby("sample_uuid", observed=True)["ct_cov"]
        .apply(lambda s: float(s.notna().mean()))
        .to_dict()
    )
    obs_clean["has_ct_cov_subtypes"] = s_uuid.map(
        lambda u: lymph_ctcov_frac.get(u, 0.0) > 0.0
    ).astype(bool)

    # Clean string keys for all covariates used in models.
    for col in (
        "donor_id",
        "sample_uuid",
        "disease",
        "disease_state",
        "sex",
        "self_reported_ethnicity",
    ):
        obs_clean[col] = obs_clean[col].astype(str)

    # Collapsed 3-level ancestry covariate for flare vs managed (avoids singleton Hispanic LOO).
    obs_clean["ancestry_3grp"] = np.where(
        obs_clean["self_reported_ethnicity"].isin(["Asian", "European American"]),
        obs_clean["self_reported_ethnicity"],
        "Other",
    )

    adata = ad.AnnData(X=x_clean, obs=obs_clean, var=raw_var)
    dt = time.perf_counter() - t0

    s_meta = (
        obs_clean[
            [
                "sample_uuid",
                "donor_id",
                "disease",
                "disease_state",
                "sex",
                "self_reported_ethnicity",
                "age",
                "cohort_primary",
                "has_ct_cov_subtypes",
            ]
        ]
        .drop_duplicates("sample_uuid")
        .reset_index(drop=True)
    )
    load_info = {
        "load_seconds": round(dt, 2),
        "n_cells_original": int(n_cells_orig),
        "n_genes": int(n_genes_orig),
        "n_cells_excluded_progen": n_excluded_progen,
        "n_cells_clean": int(adata.n_obs),
        "n_duplicate_feature_names_disambiguated": n_dup_sym,
        "n_samples": int(len(s_meta)),
        "n_donors": int(s_meta["donor_id"].nunique()),
        "samples_by_disease": s_meta["disease"].value_counts().to_dict(),
        "donors_by_disease": s_meta.groupby("disease")["donor_id"].nunique().to_dict(),
        "samples_by_disease_state": s_meta["disease_state"].value_counts().to_dict(),
        "samples_with_ct_cov": int(s_meta["has_ct_cov_subtypes"].sum()),
        "samples_without_ct_cov": sorted(
            s_meta.loc[~s_meta["has_ct_cov_subtypes"], "donor_id"].unique().tolist()
        ),
        "n_fine_subtypes": int(obs_clean["fine_cell_type"].nunique()),
        "fine_subtypes": sorted(obs_clean["fine_cell_type"].unique().tolist()),
        "n_coarse_lineages": int(obs_clean["coarse_lineage"].nunique()),
        "coarse_lineages": sorted(obs_clean["coarse_lineage"].unique().tolist()),
        "age_min": float(s_meta["age"].min()),
        "age_median": float(s_meta["age"].median()),
        "age_max": float(s_meta["age"].max()),
        "raw_counts_source": (
            "perez_sle.h5ad::raw/X copied into adata.X (with raw/var) so both "
            "braidlet core and baselines pseudobulk_de use exact integer UMI counts"
        ),
    }
    print(
        f"[Load] {adata.n_obs:,} x {adata.n_vars:,} raw UMI counts loaded in {dt:.1f}s "
        f"(excluded {n_excluded_progen:,} Progen; {load_info['n_donors']} donors / "
        f"{load_info['n_samples']} samples; peak RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )
    return adata, load_info


def compute_retention_curve(adata: ad.AnnData, out_dir: Path) -> pd.DataFrame:
    """Compare sample & donor retention across min_cells under EB shrink vs drop_donors."""
    obs = adata.obs
    ct_fine = pd.crosstab(obs["sample_uuid"], obs["fine_cell_type"])
    ct_coarse = pd.crosstab(obs["sample_uuid"], obs["author_cell_type_clean"])
    sample_to_donor = (
        obs[["sample_uuid", "donor_id"]]
        .drop_duplicates("sample_uuid")
        .set_index("sample_uuid")["donor_id"]
    )
    donors_fine = sample_to_donor.reindex(ct_fine.index)
    donors_coarse = sample_to_donor.reindex(ct_coarse.index)
    n_samples_tot = len(ct_fine)
    n_donors_tot = int(donors_fine.nunique())

    rows = []
    for thr in (1, 2, 5, 10, 20):
        # 22 fine subtypes: EB shrink keeps every sample with >= max(thr, 2) total cells.
        keep_eb = ct_fine.sum(axis=1) >= max(thr, 2)
        rows.append(
            {
                "min_cells": thr,
                "strategy": "22 fine subtypes: EB shrink",
                "n_samples_retained": int(keep_eb.sum()),
                "pct_samples_retained": float(keep_eb.mean() * 100.0),
                "n_donors_retained": int(donors_fine[keep_eb].nunique()),
                "pct_donors_retained": float(donors_fine[keep_eb].nunique() / n_donors_tot * 100.0),
                "sparse_entry_pct": float((ct_fine < thr).to_numpy().mean() * 100.0),
            }
        )
        keep_drop_fine = (ct_fine >= thr).all(axis=1)
        rows.append(
            {
                "min_cells": thr,
                "strategy": "22 fine subtypes: drop_donors",
                "n_samples_retained": int(keep_drop_fine.sum()),
                "pct_samples_retained": float(keep_drop_fine.mean() * 100.0),
                "n_donors_retained": int(donors_fine[keep_drop_fine].nunique()),
                "pct_donors_retained": float(
                    donors_fine[keep_drop_fine].nunique() / n_donors_tot * 100.0
                ),
                "sparse_entry_pct": float((ct_fine < thr).to_numpy().mean() * 100.0),
            }
        )
        keep_drop_coarse = (ct_coarse >= thr).all(axis=1)
        rows.append(
            {
                "min_cells": thr,
                "strategy": "10 coarse lineages: drop_donors",
                "n_samples_retained": int(keep_drop_coarse.sum()),
                "pct_samples_retained": float(keep_drop_coarse.mean() * 100.0),
                "n_donors_retained": int(donors_coarse[keep_drop_coarse].nunique()),
                "pct_donors_retained": float(
                    donors_coarse[keep_drop_coarse].nunique() / n_donors_tot * 100.0
                ),
                "sparse_entry_pct": float((ct_coarse < thr).to_numpy().mean() * 100.0),
            }
        )
    ret_df = pd.DataFrame(rows)
    ret_df.to_csv(out_dir / "retention_curve.csv", index=False)
    print(
        f"[Retention] Saved retention_curve.csv (22 fine at min_cells=2: "
        f"EB={rows[3]['n_samples_retained']}/{n_samples_tot} vs "
        f"drop_donors={rows[4]['n_samples_retained']}/{n_samples_tot}, "
        f"sparse={rows[3]['sparse_entry_pct']:.1f}%)",
        flush=True,
    )
    return ret_df


def _identify_programmes(genes_df: pd.DataFrame) -> dict[str, str]:
    """Identify unsupervised ISG and CytoT_GZMH+ programmes by top-gene overlap."""
    isg_markers = set(CURATED_SIGS["ISG_IFN"])
    cyto_markers = set(CURATED_SIGS["CytoT_GZMH"])
    naive_markers = set(CURATED_SIGS["Naive_CD4_T"])
    myel_markers = set(CURATED_SIGS["Myeloid_Alarmin"])

    best = {}
    for label, mset in (
        ("isg", isg_markers),
        ("cyto", cyto_markers),
        ("naive", naive_markers),
        ("myeloid", myel_markers),
    ):
        best_p, best_score = None, -1.0
        for prog, grp in genes_df.groupby("programme", sort=False):
            top30 = grp.reindex(grp["loading"].abs().sort_values(ascending=False).index).head(30)
            hit_score = float(top30.loc[top30["gene"].isin(mset), "loading"].abs().sum())
            if hit_score > best_score:
                best_score = hit_score
                best_p = str(prog)
        best[label] = best_p if best_p is not None else "P1"
    return best


def run_analysis1_unsup_and_curated(
    adata: ad.AnnData, out_dir: Path
) -> tuple[bl.Analysis, bl.Analysis, bl.Analysis, np.ndarray, list[str], dict]:
    """Analysis 1: Unsupervised 6-programme SLE vs Normal LMM + 6 curated signatures."""
    timings: dict[str, float] = {}

    # 1a. Unsupervised discovery + variance decomposition + LMM contrast + DE/DA baselines.
    t0 = time.perf_counter()
    res_unsup = bl.analyse(
        adata,
        donor_key="donor_id",
        sample_key="sample_uuid",
        stratum_key="disease",
        identity_key="fine_cell_type",
        coarse_identities=COARSE_MAP,
        batch_key="cohort_primary",
        covariate_keys=["sex", "self_reported_ethnicity", "age", "cohort_primary"],
        rare_identity_strategy="shrink",
        size_factors="library",
        gene_symbol_col="feature_name",
        n_programmes=6,
        n_genes=2000,
        baselines=True,
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_UNSUP,
        store=True,
        key_added="braidlet_unsup",
        seed=SEED,
    )
    timings["unsup_analyse_seconds"] = round(time.perf_counter() - t0, 2)
    print(
        f"[1a Unsup] Done in {timings['unsup_analyse_seconds']:.1f}s "
        f"(retained={res_unsup.diagnostics['retained']}/{res_unsup.diagnostics['donors']}, "
        f"model={res_unsup.contrast.diagnostics['model']}, "
        f"clustered_jk={res_unsup.diagnostics['clustered_jackknife']}, "
        f"peak RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )

    # Export clean unsupervised tables.
    summ = res_unsup.summary()
    summ.to_csv(out_dir / "sle_vs_normal_bridge_summary.csv", index=False)

    meta_cols = [
        c
        for c in (
            "stratum",
            "programme",
            "top_genes",
            "reproducibility",
            "technical_flag",
            "batch_flag",
            "regime",
        )
        if c in summ.columns
    ]
    comp_df = res_unsup.components.merge(
        summ[meta_cols].drop_duplicates(["stratum", "programme"]),
        on=["stratum", "programme"],
        how="left",
        validate="1:1",
    )
    comp_df.to_csv(out_dir / "components.csv", index=False)

    top_genes_df = (
        res_unsup.genes.assign(abs_loading=lambda d: d["loading"].abs())
        .sort_values(["programme", "abs_loading"], ascending=[True, False])
        .groupby("programme", sort=False)
        .head(50)
        .drop(columns=["abs_loading"])
    )
    top_genes_df.to_csv(out_dir / "programme_genes.csv", index=False)
    if res_unsup.programme_checks is not None:
        res_unsup.programme_checks.to_csv(out_dir / "programme_checks.csv", index=False)
    if res_unsup.batch_sensitivity is not None:
        res_unsup.batch_sensitivity.to_csv(out_dir / "batch_sensitivity.csv", index=False)

    dof_unsup = float(res_unsup.contrast.diagnostics["n_subjects"] - 1)
    tg_lookup = summ[["programme", "top_genes"]].drop_duplicates("programme")
    unsup_split = res_unsup.contrast.split.merge(
        tg_lookup, on="programme", how="left", validate="m:1"
    )
    unsup_split = _add_t_ci(
        unsup_split,
        ("total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"),
        dof_unsup,
    )
    unsup_split.to_csv(out_dir / "sle_vs_normal_contrast_split.csv", index=False)
    res_unsup.contrast.composition.to_csv(
        out_dir / "sle_vs_normal_contrast_composition.csv", index=False
    )
    res_unsup.contrast.shift.to_csv(out_dir / "sle_vs_normal_contrast_shift.csv", index=False)
    if res_unsup.contrast.adjusted is not None:
        res_unsup.contrast.adjusted.to_csv(
            out_dir / "sle_vs_normal_contrast_adjusted.csv", index=False
        )
    if res_unsup.de is not None:
        res_unsup.de.to_csv(out_dir / "sle_vs_normal_de.csv", index=False)
    if res_unsup.da is not None:
        res_unsup.da.to_csv(out_dir / "sle_vs_normal_da.csv", index=False)
    if res_unsup.programmes is not None:
        res_unsup.programmes.save(out_dir / "programmes.npz")
    (out_dir / "unsup_diagnostics.json").write_text(
        json.dumps(res_unsup.diagnostics, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )

    # 1b. Score 6 curated SLE signatures once, store in adata.obsm["curated_sigs"],
    #     and run bl.analyse across BOTH 22 fine subtypes and 10 coarse author_cell_type lineages.
    t1 = time.perf_counter()
    gene_names = adata.var["feature_name"].astype(str).to_numpy()
    cur_scores, cur_names = bl.tl.score_gene_sets(adata.X, gene_names, CURATED_SIGS)
    adata.obsm["curated_sigs"] = pd.DataFrame(cur_scores, index=adata.obs_names, columns=cur_names)

    res_cur_fine = bl.analyse(
        adata,
        donor_key="donor_id",
        sample_key="sample_uuid",
        stratum_key="disease",
        identity_key="fine_cell_type",
        coarse_identities=COARSE_MAP,
        batch_key="cohort_primary",
        covariate_keys=["sex", "self_reported_ethnicity", "age", "cohort_primary"],
        rare_identity_strategy="shrink",
        scores_obsm="curated_sigs",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_CURATED,
        seed=SEED,
    )
    res_cur_coarse = bl.analyse(
        adata,
        donor_key="donor_id",
        sample_key="sample_uuid",
        stratum_key="disease",
        identity_key="author_cell_type_clean",
        batch_key="cohort_primary",
        covariate_keys=["sex", "self_reported_ethnicity", "age", "cohort_primary"],
        rare_identity_strategy="shrink",
        scores_obsm="curated_sigs",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_CURATED,
        seed=SEED,
    )

    # Sensitivity check: fine_cell_type on the 267 samples with populated ct_cov subtyping.
    ct_mask = adata.obs["has_ct_cov_subtypes"].to_numpy()
    s_ct = adata.obs.loc[ct_mask]
    s_ct_meta = (
        s_ct[
            [
                "sample_uuid",
                "donor_id",
                "disease",
                "sex",
                "self_reported_ethnicity",
                "age",
                "cohort_primary",
            ]
        ]
        .drop_duplicates("sample_uuid")
        .set_index("sample_uuid")
    )
    c_cur_ctcov = bl.contrast(
        cur_scores[ct_mask],
        s_ct["sample_uuid"].to_numpy(),
        s_ct["fine_cell_type"].to_numpy(),
        s_ct_meta["disease"],
        subjects=s_ct_meta["donor_id"],
        covariates=s_ct_meta[["sex", "self_reported_ethnicity", "age", "cohort_primary"]],
        names=cur_names,
        contrast_groups=("normal", "systemic lupus erythematosus"),
        coarse=COARSE_MAP,
        n_permutations=N_PERM_CURATED,
        seed=SEED,
    )
    c_cur_coarse_ctcov = bl.contrast(
        cur_scores[ct_mask],
        s_ct["sample_uuid"].to_numpy(),
        s_ct["author_cell_type_clean"].to_numpy(),
        s_ct_meta["disease"],
        subjects=s_ct_meta["donor_id"],
        covariates=s_ct_meta[["sex", "self_reported_ethnicity", "age", "cohort_primary"]],
        names=cur_names,
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_CURATED,
        seed=SEED,
    )

    res_cur_fine.components.to_csv(out_dir / "curated_components_fine22.csv", index=False)
    res_cur_coarse.components.to_csv(out_dir / "curated_components_coarse10.csv", index=False)
    if res_cur_fine.batch_sensitivity is not None:
        res_cur_fine.batch_sensitivity.to_csv(
            out_dir / "curated_batch_sensitivity_fine22.csv", index=False
        )
    res_cur_fine.contrast.shift.to_csv(
        out_dir / "curated_sle_vs_normal_shift_fine22.csv", index=False
    )

    dof_cur_fine = float(res_cur_fine.contrast.diagnostics["n_subjects"] - 1)
    dof_cur_coarse = float(res_cur_coarse.contrast.diagnostics["n_subjects"] - 1)
    dof_cur_ct = float(c_cur_ctcov.diagnostics["n_subjects"] - 1)

    split_terms = (
        "total",
        "composition",
        "activity",
        "direct_ref",
        "indirect_ref",
        "interaction_shift",
    )
    sp_fine = _add_t_ci(res_cur_fine.contrast.split, split_terms, dof_cur_fine)
    sp_fine["panel"] = np.where(
        sp_fine["resolution"] == "identity", "fine22_all274", "coarse10_nested_all274"
    )
    sp_coarse = _add_t_ci(res_cur_coarse.contrast.split, split_terms, dof_cur_coarse)
    sp_coarse["panel"] = "author_coarse10_all274"
    sp_ct = _add_t_ci(
        c_cur_ctcov.split[c_cur_ctcov.split["resolution"] == "identity"],
        split_terms,
        dof_cur_ct,
    )
    sp_ct["panel"] = "fine22_ctcov267_sensitivity"
    sp_coarse_ct = _add_t_ci(
        c_cur_coarse_ctcov.split[c_cur_coarse_ctcov.split["resolution"] == "identity"],
        split_terms,
        dof_cur_ct,
    )
    sp_coarse_ct["panel"] = "author_coarse10_ctcov267_matched"

    cur_split_all = pd.concat([sp_fine, sp_coarse, sp_ct, sp_coarse_ct], ignore_index=True)
    cur_split_all.to_csv(out_dir / "curated_sle_vs_normal_split.csv", index=False)

    timings["curated_analyse_seconds"] = round(time.perf_counter() - t1, 2)
    matched_cols = [
        "programme",
        "total",
        "total_fdr",
        "direct_ref",
        "direct_ref_fdr",
        "indirect_ref",
        "indirect_ref_fdr",
        "interaction_shift",
        "interaction_shift_fdr",
        "composition_share",
        "interaction_share",
        "bulk_shift",
        "pairing_cov_shift",
    ]
    timings["curated_ctcov267_matched"] = {
        "fine22": sp_ct[matched_cols].to_dict(orient="records"),
        "coarse10": sp_coarse_ct[matched_cols].to_dict(orient="records"),
    }
    print(
        f"[1b Curated] Done in {timings['curated_analyse_seconds']:.1f}s "
        f"(fine22 + coarse10 + ctcov267 sensitivity; peak RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )
    return res_unsup, res_cur_fine, res_cur_coarse, cur_scores, cur_names, timings


def _extract_coupling_coords(
    res: bl.Analysis,
    stratum: str,
    programme: str,
    sample_to_donor: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Compute exact EB-shrunk donor-weighted coupling coordinates for one stratum & programme."""
    prof = res.profiles[
        (res.profiles["stratum"] == stratum)
        & (res.profiles["programme"] == programme)
        & (res.profiles["included"].astype(bool))
    ].copy()
    d_ids = np.sort(prof["donor"].astype(str).unique())
    k_ids = np.sort(prof["identity"].astype(str).unique())
    m_mat = (
        prof.pivot(index="donor", columns="identity", values="mean")
        .loc[d_ids, k_ids]
        .to_numpy(float)
    )
    v_mat = (
        prof.pivot(index="donor", columns="identity", values="variance_of_mean")
        .loc[d_ids, k_ids]
        .to_numpy(float)
    )
    n_mat = (
        prof.pivot(index="donor", columns="identity", values="cells")
        .loc[d_ids, k_ids]
        .to_numpy(float)
    )
    # Apply the exact same within-stratum EB shrinkage used by estimate(..., eb_shrink=True).
    from braidlet._core import eb_shrink_stratum_moments

    p_eb, m_eb, v_eb, fc_eb, _ = eb_shrink_stratum_moments(
        n_mat, m_mat[:, :, None], v_mat[:, :, None], min_cells=2
    )
    subjs = sample_to_donor.reindex(d_ids).astype(str).to_numpy()
    uniq_u, inv_u, cnt_u = np.unique(subjs, return_inverse=True, return_counts=True)
    w = 1.0 / (len(uniq_u) * cnt_u[inv_u])
    m_eb2 = m_eb[:, :, 0]
    p_bar = w @ p_eb
    m_bar = w @ m_eb2
    comp_coord = (p_eb - p_bar[None, :]) @ m_bar
    act_coord = (m_eb2 - m_bar[None, :]) @ p_bar
    obs_y = (p_eb * m_eb2).sum(axis=1)

    coord_df = pd.DataFrame(
        {
            "sample_uuid": d_ids,
            f"{programme}_comp_component": comp_coord,
            f"{programme}_act_component": act_coord,
            f"{programme}_observed_score": obs_y,
        }
    )
    raw_arrays = {
        "d_ids": d_ids,
        "k_ids": k_ids,
        "p_eb": p_eb,
        "m_eb": m_eb,
        "v_eb": v_eb,
        "fc_eb": fc_eb,
    }
    return coord_df, raw_arrays


def run_analysis2_perez_coupling(
    adata: ad.AnnData,
    res_unsup: bl.Analysis,
    res_cur_fine: bl.Analysis,
    prog_map: dict[str, str],
    out_dir: Path,
) -> dict:
    """Analysis 2: Direct test of Perez 2022 coupling claim in SLE (n=162 donors / 175 samples)."""
    t0 = time.perf_counter()
    sle_stratum = "systemic lupus erythematosus"
    obs = adata.obs
    sle_obs = obs[obs["disease"] == sle_stratum].copy()
    cur_df = adata.obsm["curated_sigs"]
    sle_isg = cur_df.loc[sle_obs.index, "ISG_IFN"].to_numpy(float)
    sle_cyto = cur_df.loc[sle_obs.index, "CytoT_GZMH"].to_numpy(float)
    sle_naive = cur_df.loc[sle_obs.index, "Naive_CD4_T"].to_numpy(float)

    sample_meta = (
        sle_obs[
            [
                "sample_uuid",
                "donor_id",
                "disease_state",
                "self_reported_ethnicity",
                "cohort_primary",
                "sex",
                "age",
                "has_ct_cov_subtypes",
            ]
        ]
        .drop_duplicates("sample_uuid")
        .set_index("sample_uuid")
    )

    # Per-sample subtype percentages and compartment-specific ISG scores.
    ct = pd.crosstab(sle_obs["sample_uuid"], sle_obs["fine_cell_type"])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    sle_cell = pd.DataFrame(
        {
            "sample_uuid": sle_obs["sample_uuid"].to_numpy(),
            "fine_cell_type": sle_obs["fine_cell_type"].to_numpy(),
            "ISG_IFN": sle_isg,
            "CytoT_GZMH": sle_cyto,
            "Naive_CD4_T": sle_naive,
        }
    )
    bulk_scores = sle_cell.groupby("sample_uuid", observed=True)[
        ["ISG_IFN", "CytoT_GZMH", "Naive_CD4_T"]
    ].mean()
    cm_isg = (
        sle_cell[sle_cell["fine_cell_type"] == "cM"]
        .groupby("sample_uuid", observed=True)["ISG_IFN"]
        .mean()
    )
    t4n_isg = (
        sle_cell[sle_cell["fine_cell_type"] == "T4_naive"]
        .groupby("sample_uuid", observed=True)["ISG_IFN"]
        .mean()
    )
    gzmh_cyto = (
        sle_cell[sle_cell["fine_cell_type"] == "CytoT_GZMH+"]
        .groupby("sample_uuid", observed=True)["CytoT_GZMH"]
        .mean()
    )

    isg_prog = prog_map["isg"]
    cyto_prog = prog_map["cyto"]
    s2d = sample_meta["donor_id"]
    coords_isg_p, arr_isg_p = _extract_coupling_coords(res_unsup, sle_stratum, isg_prog, s2d)
    coords_cyto_p, arr_cyto_p = _extract_coupling_coords(res_unsup, sle_stratum, cyto_prog, s2d)
    coords_isg_c, arr_isg_c = _extract_coupling_coords(res_cur_fine, sle_stratum, "ISG_IFN", s2d)
    coords_cyto_c, arr_cyto_c = _extract_coupling_coords(
        res_cur_fine, sle_stratum, "CytoT_GZMH", s2d
    )
    coords_naive_c, _ = _extract_coupling_coords(res_cur_fine, sle_stratum, "Naive_CD4_T", s2d)

    # Assemble clean sample-level coupling coordinate table.
    tbl = sample_meta.reset_index()
    for cdf in (coords_isg_p, coords_cyto_p, coords_isg_c, coords_cyto_c, coords_naive_c):
        tbl = tbl.merge(cdf, on="sample_uuid", how="left", validate="1:1")

    tbl["T4_naive_pct"] = pct["T4_naive"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["cM_pct"] = pct["cM"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["CytoT_GZMH_pct"] = pct["CytoT_GZMH+"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["T4_em_pct"] = pct["T4_em"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["B_atypical_pct"] = pct["B_atypical"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["PB_pct"] = pct["PB"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["cM_ISG_score"] = cm_isg.reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["T4_naive_ISG_score"] = t4n_isg.reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["CytoT_GZMH_score_within"] = gzmh_cyto.reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["bulk_ISG_score"] = bulk_scores["ISG_IFN"].reindex(tbl["sample_uuid"]).to_numpy(float)
    tbl["bulk_CytoT_GZMH_score"] = (
        bulk_scores["CytoT_GZMH"].reindex(tbl["sample_uuid"]).to_numpy(float)
    )
    tbl["bulk_Naive_CD4_T_score"] = (
        bulk_scores["Naive_CD4_T"].reindex(tbl["sample_uuid"]).to_numpy(float)
    )

    # Canonical aliases requested in brief for the lead ISG programme.
    tbl["comp_component"] = tbl[f"{isg_prog}_comp_component"]
    tbl["act_component"] = tbl[f"{isg_prog}_act_component"]
    tbl["observed_score"] = tbl[f"{isg_prog}_observed_score"]
    tbl.to_csv(out_dir / "donor_coupling_coordinates.csv", index=False)

    # Donor-averaged table (n = 162 independent SLE donors; n = 158 ct_cov-annotated).
    num_cols = [
        "T4_naive_pct",
        "cM_pct",
        "CytoT_GZMH_pct",
        "cM_ISG_score",
        "bulk_ISG_score",
        f"{isg_prog}_comp_component",
        f"{isg_prog}_act_component",
        f"{cyto_prog}_comp_component",
        f"{cyto_prog}_act_component",
        "ISG_IFN_comp_component",
        "ISG_IFN_act_component",
        "CytoT_GZMH_comp_component",
        "CytoT_GZMH_act_component",
        "Naive_CD4_T_comp_component",
        "Naive_CD4_T_act_component",
    ]
    donor_avg = tbl.groupby("donor_id", observed=True)[num_cols].mean()
    donor_ctcov = tbl.groupby("donor_id", observed=True)["has_ct_cov_subtypes"].all()
    donor_avg["has_ct_cov_subtypes"] = donor_ctcov

    def _corr_pair(df_in: pd.DataFrame, x_col: str, y_col: str) -> dict:
        sub = df_in[[x_col, y_col]].dropna()
        r_p, p_p = sps.pearsonr(sub[x_col], sub[y_col])
        r_s, p_s = sps.spearmanr(sub[x_col], sub[y_col])
        return {
            "n": int(len(sub)),
            "pearson_r": float(r_p),
            "pearson_p": float(p_p),
            "spearman_rho": float(r_s),
            "spearman_p": float(p_s),
        }

    # Exact cohort_primary-blocked & donor-clustered 999-draw null permutation distribution.
    null_rows = []
    null_summary = {}
    for label, arrs in (
        (f"unsup_{isg_prog}_ISG", arr_isg_p),
        (f"unsup_{cyto_prog}_Cyto", arr_cyto_p),
        ("curated_ISG_IFN", arr_isg_c),
        ("curated_CytoT_GZMH", arr_cyto_c),
    ):
        d_ids = arrs["d_ids"]
        subjs = sample_meta.loc[d_ids, "donor_id"].to_numpy().astype(str)
        batches = sample_meta.loc[d_ids, "cohort_primary"].to_numpy().astype(str)
        uniq_u, inv_u, cnt_u = np.unique(subjs, return_inverse=True, return_counts=True)
        weights = 1.0 / (len(uniq_u) * cnt_u[inv_u])
        base = decompose(
            arrs["p_eb"],
            arrs["m_eb"],
            arrs["v_eb"],
            fraction_cov=arrs["fc_eb"],
            weights=weights,
            posterior=True,
        )
        obs_delta = float(base["delta"].iloc[0])
        obs_var = float(base["observed"].iloc[0])
        mode, blocks = _build_perm_blocks(len(d_ids), batches=batches, subjects=subjs)
        rng = np.random.default_rng(SEED)
        row_idx = np.arange(len(d_ids))
        null_d = np.empty(N_PERM_DELTA, dtype=np.float64)
        for it in range(N_PERM_DELTA):
            perm = _draw_permutation(row_idx, mode, blocks, rng)
            est = decompose(
                arrs["p_eb"][perm],
                arrs["m_eb"],
                arrs["v_eb"],
                fraction_cov=arrs["fc_eb"][perm],
                weights=weights,
                posterior=True,
            )
            null_d[it] = float(est["delta"].iloc[0])
        null_mean = float(null_d.mean())
        perm_p = float(
            (np.sum(np.abs(null_d - null_mean) >= abs(obs_delta - null_mean) - 1e-12) + 1)
            / (N_PERM_DELTA + 1)
        )
        for draw_i, val in enumerate(null_d, start=1):
            null_rows.append(
                {
                    "programme": label,
                    "draw": draw_i,
                    "null_delta": float(val),
                    "observed_delta": obs_delta,
                    "delta_share": obs_delta / obs_var if obs_var > 0 else np.nan,
                    "perm_p": perm_p,
                }
            )
        null_summary[label] = {
            "n_samples": int(len(d_ids)),
            "n_donors": int(len(uniq_u)),
            "observed_var": obs_var,
            "observed_delta": obs_delta,
            "delta_share": float(obs_delta / obs_var) if obs_var > 0 else None,
            "null_mean_delta": null_mean,
            "cohort_blocked_perm_p": perm_p,
            "perm_mode": mode,
        }
    pd.DataFrame(null_rows).to_csv(out_dir / "donor_coupling_null_deltas.csv", index=False)

    # Within-cohort correlation of T4_naive_pct vs cM_ISG_score on ct_cov-annotated SLE samples.
    ct_sle = tbl[tbl["has_ct_cov_subtypes"]].copy()
    within_cohort = {
        str(coh): _corr_pair(grp, "T4_naive_pct", "cM_ISG_score")
        for coh, grp in ct_sle.groupby("cohort_primary", sort=True)
    }

    ct_donor_avg = donor_avg[donor_avg["has_ct_cov_subtypes"]]
    coupling_info = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "identified_programmes": prog_map,
        "sle_donor_T4_naive_vs_cM_ISG_all162": _corr_pair(
            donor_avg, "T4_naive_pct", "cM_ISG_score"
        ),
        "sle_donor_T4_naive_vs_cM_ISG_ctcov158": _corr_pair(
            ct_donor_avg, "T4_naive_pct", "cM_ISG_score"
        ),
        "sle_sample_T4_naive_vs_cM_ISG_within_cohort": within_cohort,
        "sle_donor_unsup_ISG_comp_vs_act_all162": _corr_pair(
            donor_avg, f"{isg_prog}_comp_component", f"{isg_prog}_act_component"
        ),
        "sle_donor_unsup_Cyto_comp_vs_act_all162": _corr_pair(
            donor_avg, f"{cyto_prog}_comp_component", f"{cyto_prog}_act_component"
        ),
        "sle_donor_curated_ISG_comp_vs_act_all162": _corr_pair(
            donor_avg, "ISG_IFN_comp_component", "ISG_IFN_act_component"
        ),
        "sle_donor_curated_Cyto_comp_vs_act_all162": _corr_pair(
            donor_avg, "CytoT_GZMH_comp_component", "CytoT_GZMH_act_component"
        ),
        "sle_donor_CytoT_GZMH_pct_vs_cM_ISG_ctcov158": _corr_pair(
            ct_donor_avg, "CytoT_GZMH_pct", "cM_ISG_score"
        ),
        "cohort_blocked_delta_permutations": null_summary,
    }
    print(
        f"[2 Coupling] Done in {coupling_info['runtime_seconds']:.1f}s | "
        f"T4_naive% vs cM_ISG (n=158 ct_cov SLE donors): "
        f"rho={coupling_info['sle_donor_T4_naive_vs_cM_ISG_ctcov158']['spearman_rho']:.3f} "
        f"(p={coupling_info['sle_donor_T4_naive_vs_cM_ISG_ctcov158']['spearman_p']:.2e})",
        flush=True,
    )
    return coupling_info


def run_analysis3_flare_and_ancestry(
    adata: ad.AnnData,
    unsup_names: list[str],
    cur_names: list[str],
    out_dir: Path,
) -> dict:
    """Analysis 3: SLE flare vs managed LMM (+ flare vs treated) AND Asian vs EA SLE ancestry."""
    t0 = time.perf_counter()
    unsup_scores = np.asarray(adata.obsm["braidlet_unsup_scores"], dtype=np.float64)
    cur_scores = adata.obsm["curated_sigs"].to_numpy(dtype=np.float64)
    all_scores = np.hstack([unsup_scores, cur_scores])
    all_names = list(unsup_names) + list(cur_names)
    obs = adata.obs

    # 3a. SLE Flare (19) vs Managed (146) mixed paired+unpaired (1|donor_id) LMM.
    # Note: All 19 flare samples sit in cohort_3 while 145/146 managed sit in cohort_2/4
    # (only 1 managed in cohort_3), so cohort_primary is nearly collinear with flare.
    # Also 4/19 flare samples lack ct_cov subtyping, so we evaluate:
    #  (i)   coarse10_all165 (all 19 flare vs 146 managed on 10 author_cell_type lineages),
    #  (ii)  fine22_all165 (all 19 flare vs 146 managed on 22 fine subtypes),
    #  (iii) fine22_ctcov161 (15 ct_cov-annotated flare vs 146 managed on 22 fine subtypes),
    #  (iv)  flare_vs_treated_cohort3 (19 flare vs 10 treated, 10 paired donors, within cohort_3).
    fm_splits = []
    fm_comps = []
    fm_shifts = []
    fm_diag: dict[str, dict] = {}

    fm_ctcov_mask = (
        obs["disease_state"].isin(["flare", "managed"]) & obs["has_ct_cov_subtypes"]
    ).to_numpy()
    ft_ctcov_mask = (
        obs["disease_state"].isin(["flare", "treated"]) & obs["has_ct_cov_subtypes"]
    ).to_numpy()

    fm_configs = [
        (
            "flare_vs_managed_coarse10_all165",
            obs["disease_state"].isin(["flare", "managed"]).to_numpy(),
            "author_cell_type_clean",
            ("managed", "flare"),
            ["sex", "ancestry_3grp", "age"],
            None,
        ),
        (
            "flare_vs_managed_fine22_all165",
            obs["disease_state"].isin(["flare", "managed"]).to_numpy(),
            "fine_cell_type",
            ("managed", "flare"),
            ["sex", "ancestry_3grp", "age"],
            COARSE_MAP,
        ),
        (
            "flare_vs_managed_fine22_ctcov161",
            fm_ctcov_mask,
            "fine_cell_type",
            ("managed", "flare"),
            ["sex", "self_reported_ethnicity", "age"],
            COARSE_MAP,
        ),
        (
            "flare_vs_treated_coarse10_cohort3",
            obs["disease_state"].isin(["flare", "treated"]).to_numpy(),
            "author_cell_type_clean",
            ("treated", "flare"),
            ["age"],
            None,
        ),
        (
            "flare_vs_treated_fine22_ctcov_cohort3",
            ft_ctcov_mask,
            "fine_cell_type",
            ("treated", "flare"),
            ["age"],
            COARSE_MAP,
        ),
    ]

    for tag, mask, id_col, cgroups, cov_cols, coarse_arg in fm_configs:
        sub_obs = obs.loc[mask]
        meta = (
            sub_obs[["sample_uuid", "donor_id", "disease_state", *cov_cols]]
            .drop_duplicates("sample_uuid")
            .set_index("sample_uuid")
        )
        c_res = bl.contrast(
            all_scores[mask],
            sub_obs["sample_uuid"].to_numpy(),
            sub_obs[id_col].to_numpy(),
            meta["disease_state"],
            subjects=meta["donor_id"],
            covariates=meta[cov_cols],
            names=all_names,
            contrast_groups=cgroups,
            coarse=coarse_arg,
            n_permutations=N_PERM_CONTRAST,
            seed=SEED,
        )
        dof = float(c_res.diagnostics["n_subjects"] - 1)
        sp = _add_t_ci(
            c_res.split,
            ("total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"),
            dof,
        )
        sp.insert(0, "analysis", tag)
        sp["feature_set"] = np.where(sp["programme"].isin(unsup_names), "unsupervised", "curated")
        fm_splits.append(sp)

        if tag in (
            "flare_vs_managed_coarse10_all165",
            "flare_vs_managed_fine22_ctcov161",
            "flare_vs_treated_coarse10_cohort3",
        ):
            cc = c_res.composition.copy()
            cc.insert(0, "analysis", tag)
            fm_comps.append(cc)
            sh = c_res.shift.copy()
            sh.insert(0, "analysis", tag)
            fm_shifts.append(sh)

        fm_diag[tag] = {
            "groups": c_res.diagnostics["groups"],
            "n_subjects": c_res.diagnostics["n_subjects"],
            "paired_donors": c_res.diagnostics["paired_donors"],
            "model": c_res.diagnostics["model"],
            "inference": c_res.diagnostics["inference"],
            "covariates": cov_cols,
        }

    pd.concat(fm_splits, ignore_index=True).to_csv(
        out_dir / "flare_vs_managed_contrast_split.csv", index=False
    )
    pd.concat(fm_comps, ignore_index=True).to_csv(
        out_dir / "flare_vs_managed_composition.csv", index=False
    )
    pd.concat(fm_shifts, ignore_index=True).to_csv(
        out_dir / "flare_vs_managed_shift.csv", index=False
    )

    # 3b. Asian (91 samples / 83 donors) vs European American (78 samples / 75 donors) within SLE.
    # Adjusted for sex, age, cohort_primary, disease_state; ALL 169 samples have full ct_cov!
    anc_mask = (
        (obs["disease"] == "systemic lupus erythematosus")
        & obs["self_reported_ethnicity"].isin(["Asian", "European American"])
    ).to_numpy()
    anc_obs = obs.loc[anc_mask]
    anc_covs = ["sex", "age", "cohort_primary", "disease_state"]
    anc_meta = (
        anc_obs[["sample_uuid", "donor_id", "self_reported_ethnicity", *anc_covs]]
        .drop_duplicates("sample_uuid")
        .set_index("sample_uuid")
    )
    c_anc_fine = bl.contrast(
        all_scores[anc_mask],
        anc_obs["sample_uuid"].to_numpy(),
        anc_obs["fine_cell_type"].to_numpy(),
        anc_meta["self_reported_ethnicity"],
        subjects=anc_meta["donor_id"],
        covariates=anc_meta[anc_covs],
        names=all_names,
        contrast_groups=("European American", "Asian"),
        coarse=COARSE_MAP,
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    c_anc_coarse = bl.contrast(
        all_scores[anc_mask],
        anc_obs["sample_uuid"].to_numpy(),
        anc_obs["author_cell_type_clean"].to_numpy(),
        anc_meta["self_reported_ethnicity"],
        subjects=anc_meta["donor_id"],
        covariates=anc_meta[anc_covs],
        names=all_names,
        contrast_groups=("European American", "Asian"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )

    dof_anc = float(c_anc_fine.diagnostics["n_subjects"] - 1)
    sp_anc_f = _add_t_ci(
        c_anc_fine.split,
        ("total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"),
        dof_anc,
    )
    sp_anc_f.insert(
        0,
        "panel",
        np.where(sp_anc_f["resolution"] == "identity", "fine22", "coarse10_nested"),
    )
    sp_anc_c = _add_t_ci(
        c_anc_coarse.split,
        ("total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"),
        dof_anc,
    )
    sp_anc_c.insert(0, "panel", "author_coarse10")
    anc_split = pd.concat([sp_anc_f, sp_anc_c], ignore_index=True)
    anc_split["feature_set"] = np.where(
        anc_split["programme"].isin(unsup_names), "unsupervised", "curated"
    )
    anc_split.to_csv(out_dir / "sle_ancestry_contrast_split.csv", index=False)
    c_anc_fine.composition.to_csv(out_dir / "sle_ancestry_composition.csv", index=False)
    c_anc_fine.shift.to_csv(out_dir / "sle_ancestry_shift.csv", index=False)

    dt = time.perf_counter() - t0
    print(
        f"[3 Flare & Ancestry] Done in {dt:.1f}s | "
        f"ancestry groups={c_anc_fine.diagnostics['groups']}, "
        f"n_subjects={c_anc_fine.diagnostics['n_subjects']}, "
        f"model={c_anc_fine.diagnostics['model']}",
        flush=True,
    )
    return {
        "runtime_seconds": round(dt, 2),
        "flare_models": fm_diag,
        "ancestry_model": {
            "groups": c_anc_fine.diagnostics["groups"],
            "n_subjects": c_anc_fine.diagnostics["n_subjects"],
            "paired_donors": c_anc_fine.diagnostics["paired_donors"],
            "model": c_anc_fine.diagnostics["model"],
            "inference": c_anc_fine.diagnostics["inference"],
            "covariates": anc_covs,
        },
    }


def run_analysis4_grn(adata: ad.AnnData, out_dir: Path) -> dict:
    """Analysis 4: 45-gene bilinear GRN co-expression (cohort-pooled + blocked perm check)."""
    t0 = time.perf_counter()
    co_pool = bl.coexpression(
        adata,
        features=GRN_45,
        donor_key="donor_id",
        sample_key="sample_uuid",
        stratum_key="disease",
        identity_key="fine_cell_type",
        batch_key="cohort_primary",
        batch_mode="pool",
        eb_shrink=True,
        gene_symbol_col="feature_name",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    t_pool = time.perf_counter() - t0

    # Complementary batch_mode="block" run for exact cohort_primary-blocked delta_perm_p.
    t1 = time.perf_counter()
    co_block = bl.coexpression(
        adata,
        features=GRN_45,
        donor_key="donor_id",
        sample_key="sample_uuid",
        stratum_key="disease",
        identity_key="fine_cell_type",
        batch_key="cohort_primary",
        batch_mode="block",
        eb_shrink=True,
        gene_symbol_col="feature_name",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        n_permutations=N_PERM_GRN,
        max_perm_pairs=990,
        seed=SEED,
    )
    t_block = time.perf_counter() - t1

    # Annotate module membership on pairs and differential tables.
    pairs = co_pool.pairs.copy()
    pairs["module_a"] = pairs["feature_a"].map(GENE_TO_MODULE)
    pairs["module_b"] = pairs["feature_b"].map(GENE_TO_MODULE)
    pairs.to_csv(out_dir / "grn_pairs.csv", index=False)
    co_pool.summary().to_csv(out_dir / "grn_summary.csv", index=False)

    diff = co_pool.differential.copy()
    diff["module_a"] = diff["feature_a"].map(GENE_TO_MODULE)
    diff["module_b"] = diff["feature_b"].map(GENE_TO_MODULE)
    diff.to_csv(out_dir / "grn_differential.csv", index=False)

    pairs_blk = co_block.pairs.copy()
    pairs_blk["module_a"] = pairs_blk["feature_a"].map(GENE_TO_MODULE)
    pairs_blk["module_b"] = pairs_blk["feature_b"].map(GENE_TO_MODULE)
    pairs_blk.to_csv(out_dir / "grn_pairs_block_check.csv", index=False)

    # Focused table of cross-compartment ISG <-> T4_naive (CCR7, LEF1, TCF7, SELL, IL7R, MAL) edges.
    isg_set = set(GRN_MODULES["ISG"])
    naive_set = {"CCR7", "LEF1", "TCF7", "SELL", "IL7R", "MAL"}
    is_cross = (pairs["feature_a"].isin(isg_set) & pairs["feature_b"].isin(naive_set)) | (
        pairs["feature_b"].isin(isg_set) & pairs["feature_a"].isin(naive_set)
    )
    cross_pool = pairs[is_cross].copy()
    blk_lookup = pairs_blk[
        ["stratum", "feature_a", "feature_b", "r_obs", "r_Delta", "delta_perm_p"]
    ].rename(
        columns={
            "r_obs": "block_r_obs",
            "r_Delta": "block_r_Delta",
            "delta_perm_p": "block_delta_perm_p",
        }
    )
    cross_df = cross_pool.merge(
        blk_lookup, on=["stratum", "feature_a", "feature_b"], how="left", validate="1:1"
    )
    cross_df.to_csv(out_dir / "grn_isg_naive_coupling.csv", index=False)

    # Save matrices for SLE & Normal under runs/perez_sle_2022/grn_matrices/.
    mat_dir = out_dir / "grn_matrices"
    mat_dir.mkdir(parents=True, exist_ok=True)
    for strat, mdict in co_pool.matrices.items():
        safe = "sle" if "lupus" in strat else strat
        for k in ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta"):
            mdict[k].to_csv(mat_dir / f"{safe}_{k}.csv")

    sle_cross = cross_df[cross_df["stratum"] == "systemic lupus erythematosus"]
    sig_rewire_a = diff[diff["diff_r_A_fdr"] < 0.05]
    sig_rewire_c = diff[diff["diff_r_C_fdr"] < 0.05]
    sig_rewire_d = diff[diff["diff_r_Delta_fdr"] < 0.05]

    print(
        f"[4 GRN] Done in {t_pool + t_block:.1f}s (pool={t_pool:.1f}s, block={t_block:.1f}s) | "
        f"ISG-naive SLE pairs={len(sle_cross)} (mean r_Delta={sle_cross['r_Delta'].mean():.3f}, "
        f"r_Delta_fdr<0.05={(sle_cross['r_Delta_fdr'] < 0.05).sum()}) | "
        f"rewiring FDR<0.05: diff_r_A={len(sig_rewire_a)}, diff_r_C={len(sig_rewire_c)}, "
        f"diff_r_Delta={len(sig_rewire_d)}",
        flush=True,
    )
    return {
        "pool_seconds": round(t_pool, 2),
        "block_seconds": round(t_block, 2),
        "n_genes": len(GRN_45),
        "n_pairs_per_stratum": int(len(pairs) // 2),
        "summary_by_stratum": co_pool.summary().to_dict(orient="records"),
        "sle_isg_naive_n_pairs": int(len(sle_cross)),
        "sle_isg_naive_mean_r_obs": float(sle_cross["r_obs"].mean()),
        "sle_isg_naive_mean_r_C": float(sle_cross["r_C"].mean()),
        "sle_isg_naive_mean_r_A": float(sle_cross["r_A"].mean()),
        "sle_isg_naive_mean_r_A_inter": float(sle_cross["r_A_inter"].mean()),
        "sle_isg_naive_mean_r_Delta": float(sle_cross["r_Delta"].mean()),
        "sle_isg_naive_n_r_Delta_fdr_lt_005": int((sle_cross["r_Delta_fdr"] < 0.05).sum()),
        "sle_isg_naive_n_block_perm_p_lt_005": int((sle_cross["block_delta_perm_p"] < 0.05).sum()),
        "diff_n_r_obs_fdr_lt_005": int((diff["diff_r_obs_fdr"] < 0.05).sum()),
        "diff_n_r_A_fdr_lt_005": int(len(sig_rewire_a)),
        "diff_n_r_C_fdr_lt_005": int(len(sig_rewire_c)),
        "diff_n_r_Delta_fdr_lt_005": int(len(sig_rewire_d)),
        "diff_driver_counts": diff["diff_driver"].value_counts().to_dict(),
    }


def run_ctcov267_unsup_and_de(
    adata: ad.AnnData,
    unsup_scores: np.ndarray,
    unsup_names: list[str],
    tg_lookup: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """22/22-estimable SLE vs Normal unsup contrast & fine-22 DE/DA on ct_cov-annotated samples.

    Because the 4 African American flare/treated samples lack ct_cov subtyping in Perez 2022,
    adjusting for 4-level self_reported_ethnicity across all 274 samples makes the 12 ct_cov
    subtypes rank-deficient in contrast/DE. Restricting to the 267 ct_cov-annotated samples
    (256 donors: 158 SLE / 169 samples vs 98 normal / 98 samples) yields 22/22 estimable fine
    subtypes (0.0% excluded cell mass) for both braidlet contrast and standard pseudobulk DE/DA.
    """
    t0 = time.perf_counter()
    ct_mask = adata.obs["has_ct_cov_subtypes"].to_numpy()
    ad_ct = adata[ct_mask].copy()
    sub_obs = ad_ct.obs
    cov_cols = ["sex", "self_reported_ethnicity", "age", "cohort_primary"]
    s_meta = (
        sub_obs[["sample_uuid", "donor_id", "disease", *cov_cols]]
        .drop_duplicates("sample_uuid")
        .set_index("sample_uuid")
    )
    c_ct = bl.contrast(
        unsup_scores[ct_mask],
        sub_obs["sample_uuid"].to_numpy(),
        sub_obs["fine_cell_type"].to_numpy(),
        s_meta["disease"],
        subjects=s_meta["donor_id"],
        covariates=s_meta[cov_cols],
        names=unsup_names,
        contrast_groups=("normal", "systemic lupus erythematosus"),
        coarse=COARSE_MAP,
        n_permutations=N_PERM_UNSUP,
        seed=SEED,
    )
    dof = float(c_ct.diagnostics["n_subjects"] - 1)
    sp = c_ct.split.merge(tg_lookup, on="programme", how="left", validate="m:1")
    sp = _add_t_ci(
        sp,
        ("total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"),
        dof,
    )
    sp.to_csv(out_dir / "sle_vs_normal_contrast_split_fine22_ctcov267.csv", index=False)
    c_ct.composition.to_csv(
        out_dir / "sle_vs_normal_contrast_composition_fine22_ctcov267.csv", index=False
    )
    c_ct.shift.to_csv(out_dir / "sle_vs_normal_contrast_shift_fine22_ctcov267.csv", index=False)

    de_ct = bl.pseudobulk_de(
        ad_ct,
        "donor_id",
        "fine_cell_type",
        sample_key="sample_uuid",
        stratum_key="disease",
        covariate_keys=cov_cols,
        gene_symbol_col="feature_name",
        contrast_groups=("normal", "systemic lupus erythematosus"),
        min_cells=2,
        min_donors=5,
    )
    da_ct = bl.differential_abundance(
        ad_ct,
        "donor_id",
        "fine_cell_type",
        sample_key="sample_uuid",
        stratum_key="disease",
        covariate_keys=cov_cols,
        contrast_groups=("normal", "systemic lupus erythematosus"),
    )
    de_ct.to_csv(out_dir / "sle_vs_normal_de_fine22_ctcov267.csv", index=False)
    da_ct.to_csv(out_dir / "sle_vs_normal_da_fine22_ctcov267.csv", index=False)
    dt = time.perf_counter() - t0
    n_de_ids = int(de_ct["identity"].nunique()) if len(de_ct) else 0
    n_de_sig = int((de_ct["fdr"] < 0.05).sum()) if len(de_ct) else 0
    n_da_sig = int((da_ct["clr_fdr"] < 0.05).sum()) if len(da_ct) else 0
    n_est = len(c_ct.diagnostics["estimable_identities"])
    print(
        f"[1c ct_cov267] Done in {dt:.1f}s | est={n_est}/22 "
        f"(excluded_mass={c_ct.diagnostics['excluded_fraction_mass']:.4f}) | "
        f"DE={len(de_ct)} rows across {n_de_ids} subtypes ({n_de_sig} FDR<0.05) | "
        f"DA={n_da_sig}/22 FDR<0.05",
        flush=True,
    )
    return {
        "runtime_seconds": round(dt, 2),
        "n_samples": int(len(s_meta)),
        "n_subjects": int(c_ct.diagnostics["n_subjects"]),
        "n_estimable_identities": len(c_ct.diagnostics["estimable_identities"]),
        "excluded_fraction_mass": float(c_ct.diagnostics["excluded_fraction_mass"]),
        "de_rows": int(len(de_ct)),
        "de_subtypes": n_de_ids,
        "de_sig_fdr05": n_de_sig,
        "de_unique_genes_fdr05": int(de_ct.loc[de_ct["fdr"] < 0.05, "gene"].nunique())
        if len(de_ct)
        else 0,
        "da_sig_fdr05": n_da_sig,
        "unsup_split_identity": c_ct.split[c_ct.split["resolution"] == "identity"][
            [
                "programme",
                "total",
                "total_fdr",
                "direct_ref",
                "direct_ref_fdr",
                "indirect_ref",
                "indirect_ref_fdr",
                "interaction_shift",
                "interaction_shift_fdr",
                "composition_share",
                "interaction_share",
                "bulk_shift",
                "pairing_cov_shift",
                "resolution_shift",
                "resolution_flag",
            ]
        ].to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Perez et al. (2022) SLE braidlet 0.9.0 analysis")
    parser.add_argument(
        "--supplement-ctcov267",
        action="store_true",
        help=(
            "Run only the 22/22-estimable ct_cov267 unsup contrast + DE/DA supplement "
            "and update summary.json."
        ),
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"braidlet {bl.__version__} | Perez et al. (2022, Science) SLE analysis", flush=True)

    adata, load_info = load_perez_sle()

    if args.supplement_ctcov267:
        progs = bl.DonorProgrammes.load(OUT_DIR / "programmes.npz")
        gene_names = adata.var["feature_name"].astype(str).to_numpy()
        unsup_scores = progs.score(adata.X, gene_names)
        unsup_names = [f"P{j + 1}" for j in range(unsup_scores.shape[1])]
        bridge_df = pd.read_csv(OUT_DIR / "sle_vs_normal_bridge_summary.csv")
        tg_lookup = bridge_df[["programme", "top_genes"]].drop_duplicates("programme")
        ct267_info = run_ctcov267_unsup_and_de(adata, unsup_scores, unsup_names, tg_lookup, OUT_DIR)
        summ_path = OUT_DIR / "summary.json"
        summary = json.loads(summ_path.read_text(encoding="utf-8"))
        summary["ctcov267_fine22_unsup_and_de"] = ct267_info
        summary["output_files"] = sorted(str(p) for p in OUT_DIR.rglob("*") if p.is_file())
        summ_path.write_text(
            json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8"
        )
        print(
            f"[DONE supplement] Finished in {time.perf_counter() - t_start:.1f}s | "
            f"peak RSS={_peak_rss_gb():.2f} GB",
            flush=True,
        )
        return

    ret_df = compute_retention_curve(adata, OUT_DIR)

    res_unsup, res_cur_fine, res_cur_coarse, _cur_scores, cur_names, t1_info = (
        run_analysis1_unsup_and_curated(adata, OUT_DIR)
    )
    prog_map = _identify_programmes(res_unsup.genes)
    unsup_names = [f"P{j + 1}" for j in range(6)]
    tg_lookup = res_unsup.summary()[["programme", "top_genes"]].drop_duplicates("programme")
    ct267_info = run_ctcov267_unsup_and_de(
        adata,
        np.asarray(adata.obsm["braidlet_unsup_scores"], dtype=np.float64),
        unsup_names,
        tg_lookup,
        OUT_DIR,
    )

    coupling_info = run_analysis2_perez_coupling(adata, res_unsup, res_cur_fine, prog_map, OUT_DIR)
    a3_info = run_analysis3_flare_and_ancestry(adata, unsup_names, cur_names, OUT_DIR)
    a4_info = run_analysis4_grn(adata, OUT_DIR)

    total_sec = round(time.perf_counter() - t_start, 2)
    peak_rss_gb = round(_peak_rss_gb(), 3)

    # Compact executive summary JSON for downstream review & reporting.
    unsup_sle_comp = res_unsup.components[
        res_unsup.components["stratum"] == "systemic lupus erythematosus"
    ][
        [
            "programme",
            "n_donors",
            "observed",
            "composition_share",
            "activity_share",
            "interaction_share",
            "delta_share",
            "delta_perm_p",
        ]
    ].to_dict(orient="records")
    unsup_split_id = res_unsup.contrast.split[res_unsup.contrast.split["resolution"] == "identity"][
        [
            "programme",
            "total",
            "total_fdr",
            "direct_ref",
            "direct_ref_fdr",
            "indirect_ref",
            "indirect_ref_fdr",
            "interaction_shift",
            "interaction_shift_fdr",
            "composition_share",
            "interaction_share",
            "bulk_shift",
            "pairing_cov_shift",
            "resolution_shift",
            "resolution_flag",
        ]
    ].to_dict(orient="records")

    summary = {
        "braidlet_version": bl.__version__,
        "dataset": str(DATA_PATH),
        "output_dir": str(OUT_DIR),
        "seed": SEED,
        "total_wallclock_seconds": total_sec,
        "peak_rss_gb": peak_rss_gb,
        "load": load_info,
        "timings": {
            "load_seconds": load_info["load_seconds"],
            "unsup_analyse_seconds": t1_info["unsup_analyse_seconds"],
            "curated_analyse_seconds": t1_info["curated_analyse_seconds"],
            "coupling_seconds": coupling_info["runtime_seconds"],
            "flare_ancestry_seconds": a3_info["runtime_seconds"],
            "grn_pool_seconds": a4_info["pool_seconds"],
            "grn_block_seconds": a4_info["block_seconds"],
        },
        "retention_min_cells_2": ret_df[ret_df["min_cells"] == 2].to_dict(orient="records"),
        "unsup_diagnostics": {
            "retained": res_unsup.diagnostics["retained"],
            "donors": res_unsup.diagnostics["donors"],
            "support_mode": res_unsup.diagnostics["support_mode"],
            "clustered_jackknife": res_unsup.diagnostics["clustered_jackknife"],
            "contrast_model": res_unsup.contrast.diagnostics["model"],
            "contrast_inference": res_unsup.contrast.diagnostics["inference"],
            "n_subjects": res_unsup.contrast.diagnostics["n_subjects"],
            "de_rows": int(len(res_unsup.de)) if res_unsup.de is not None else 0,
            "da_sig_fdr05": (
                int((res_unsup.da["clr_fdr"] < 0.05).sum()) if res_unsup.da is not None else 0
            ),
            "identified_programmes": prog_map,
            "crossfit_min_cosine": res_unsup.diagnostics.get("discovery", {}).get(
                "crossfit_min_cosine"
            ),
            "crossfit_unreproduced": res_unsup.diagnostics.get("discovery", {}).get(
                "crossfit_unreproduced"
            ),
            "batch_sensitivity_rows": (
                int(len(res_unsup.batch_sensitivity))
                if res_unsup.batch_sensitivity is not None
                else 0
            ),
            "programme_checks": (
                res_unsup.programme_checks.to_dict(orient="records")
                if res_unsup.programme_checks is not None
                else []
            ),
        },
        "unsup_sle_variance": unsup_sle_comp,
        "unsup_sle_vs_normal_split": unsup_split_id,
        "ctcov267_fine22_unsup_and_de": ct267_info,
        "curated_sle_vs_normal_fine22": res_cur_fine.contrast.split[
            res_cur_fine.contrast.split["resolution"] == "identity"
        ][
            [
                "programme",
                "total",
                "total_fdr",
                "direct_ref",
                "direct_ref_fdr",
                "indirect_ref",
                "indirect_ref_fdr",
                "interaction_shift",
                "interaction_shift_fdr",
                "composition_share",
                "interaction_share",
                "bulk_shift",
                "pairing_cov_shift",
                "resolution_shift",
                "resolution_flag",
            ]
        ].to_dict(orient="records"),
        "curated_sle_vs_normal_coarse10": res_cur_coarse.contrast.split[
            [
                "programme",
                "total",
                "total_fdr",
                "direct_ref",
                "direct_ref_fdr",
                "indirect_ref",
                "indirect_ref_fdr",
                "interaction_shift",
                "interaction_shift_fdr",
                "composition_share",
                "interaction_share",
                "bulk_shift",
                "pairing_cov_shift",
            ]
        ].to_dict(orient="records"),
        "curated_sle_vs_normal_ctcov267_matched": t1_info["curated_ctcov267_matched"],
        "perez_coupling_claim": coupling_info,
        "flare_and_ancestry": a3_info,
        "grn_45": a4_info,
        "output_files": sorted(str(p) for p in OUT_DIR.rglob("*") if p.is_file()),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    print(
        f"[DONE] All analyses finished in {total_sec:.1f}s | peak RSS={peak_rss_gb:.2f} GB | "
        f"outputs in {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
