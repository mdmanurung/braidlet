#!/usr/bin/env python3
"""Atlas-scale braidlet 0.9.0 analysis of OneK1K (Yazar et al. 2022, Science).

Dataset:
  /tmp/braidlet_datasets/onek1k.h5ad  (1,248,980 cells x 35,528 genes, 981 donors, 75 pools)
  Clean PBMC subset excluding Platelet, Eryth, Doublet -> 1,246,749 cells, 28 subtypes, 6 lineages.

Run:
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl_braidlet \
      .venv/bin/python scripts/11_run-onek1k.py runs/onek1k_2022
"""

from __future__ import annotations

import gc
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats as sps

import braidlet as bl

# Configuration ----------------------------------------------------------------
INPUT_H5AD = (
    Path("data/atlases/onek1k.h5ad")
    if Path("data/atlases/onek1k.h5ad").exists()
    else Path("/tmp/braidlet_datasets/onek1k.h5ad")
)
DEFAULT_OUT = Path("runs/onek1k_2022")
SEED = 0
N_PERM_ANALYSE = 499
N_PERM_AGING = 999

EXCLUDE_SUBTYPES = frozenset({"Platelet", "Eryth", "Doublet"})

COARSE_MAP_6: dict[str, str] = {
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

CURATED_AGING_SIGS: dict[str, list[str]] = {
    "Naive_T": ["CCR7", "SELL", "TCF7", "LEF1", "IL7R", "MAL"],
    "Cytotoxic_Senescent": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "FGFBP2", "KLRD1"],
    "Myeloid_Inflammaging": ["S100A8", "S100A9", "LYZ", "VCAN", "CD14", "IL1B", "NFKBIA"],
    "ISG_IFN": ["ISG15", "IFI6", "IFIT1", "IFIT3", "IFI44L", "MX1", "OAS1", "IFITM1", "IFITM3"],
    "B_Naive": ["TCL1A", "IGHD", "FCER2", "MS4A1", "CD79A"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5"],
}

GRN_45: list[str] = [
    # Naive T / thymic aging (7)
    "CCR7",
    "SELL",
    "TCF7",
    "LEF1",
    "IL7R",
    "MAL",
    "CD3D",
    # Cytotoxic / senescent CD8 & NK (11)
    "CD8A",
    "CD8B",
    "NKG7",
    "GNLY",
    "GZMB",
    "GZMH",
    "GZMK",
    "PRF1",
    "CST7",
    "FGFBP2",
    "CCL5",
    # Myeloid / inflammaging (8)
    "S100A8",
    "S100A9",
    "LYZ",
    "VCAN",
    "CD14",
    "FCGR3A",
    "IL1B",
    "CST3",
    # ISG / Type-I IFN (8)
    "STAT1",
    "IRF7",
    "ISG15",
    "IFI6",
    "IFIT1",
    "IFIT3",
    "IFI44L",
    "MX1",
    # B-cell / plasmablast (6)
    "MS4A1",
    "CD79A",
    "TCL1A",
    "IGHD",
    "MZB1",
    "JCHAIN",
    # AP-1 / NF-kB stress-aging (5)
    "FOS",
    "JUN",
    "JUNB",
    "NFKBIA",
    "TNFAIP3",
]


def peak_rss_gb() -> float:
    """Return process peak RSS in GiB (Linux ru_maxrss is KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} | RSS {peak_rss_gb():.2f} GiB] {msg}", flush=True)


def disambiguate_feature_names(adata: ad.AnnData) -> list[dict[str, str]]:
    """Keep canonical HGNC symbol on higher-expressed copy; disambiguate duplicate secondary IDs."""
    raw_names = adata.var["feature_name"].astype(str).to_numpy()
    ensg_ids = adata.var_names.astype(str).to_numpy()
    vst_mean = (
        adata.var["vst.mean"].to_numpy(dtype=float)
        if "vst.mean" in adata.var.columns
        else np.zeros(len(raw_names), dtype=float)
    )
    counts = pd.Series(raw_names).value_counts()
    dup_syms = sorted(counts[counts > 1].index.tolist())
    new_names = raw_names.copy()
    renamed: list[dict[str, str]] = []
    for sym in dup_syms:
        idxs = np.flatnonzero(raw_names == sym)
        order = idxs[np.argsort(-vst_mean[idxs], kind="mergesort")]
        keep_idx = int(order[0])
        for sec_idx in order[1:]:
            sec_i = int(sec_idx)
            new_sym = f"{sym}__{ensg_ids[sec_i]}"
            new_names[sec_i] = new_sym
            renamed.append(
                {
                    "symbol": sym,
                    "kept_ensembl": str(ensg_ids[keep_idx]),
                    "kept_vst_mean": float(vst_mean[keep_idx]),
                    "renamed_ensembl": str(ensg_ids[sec_i]),
                    "renamed_vst_mean": float(vst_mean[sec_i]),
                    "new_feature_name": new_sym,
                }
            )
    adata.var["feature_name"] = new_names
    assert pd.Index(adata.var["feature_name"].astype(str)).is_unique
    return renamed


def load_clean_onek1k(h5ad_path: Path) -> tuple[ad.AnnData, dict]:
    """Load OneK1K into memory, exclude non-PBMC/doublet labels, add 6-lineage & age_band."""
    t0 = time.perf_counter()
    log(f"Loading {h5ad_path} into memory...")
    raw_ad = ad.read_h5ad(h5ad_path)
    load_sec = time.perf_counter() - t0
    n_raw_cells, n_genes = raw_ad.shape
    log(f"Loaded raw shape {raw_ad.shape} in {load_sec:.1f}s")

    sub_raw = raw_ad.obs["predicted.celltype.l2"].astype(str)
    excl_counts = {k: int((sub_raw == k).sum()) for k in sorted(EXCLUDE_SUBTYPES)}
    keep_mask = ~sub_raw.isin(EXCLUDE_SUBTYPES).to_numpy()
    adata = raw_ad[keep_mask].copy()
    del raw_ad
    gc.collect()

    subtypes = sorted(adata.obs["predicted.celltype.l2"].astype(str).unique().tolist())
    if set(subtypes) != set(COARSE_MAP_6):
        missing = sorted(set(subtypes) - set(COARSE_MAP_6))
        extra = sorted(set(COARSE_MAP_6) - set(subtypes))
        raise ValueError(f"Subtype mismatch vs COARSE_MAP_6: missing={missing}, extra={extra}")

    adata.obs["donor_id"] = adata.obs["donor_id"].astype(str)
    adata.obs["sex"] = adata.obs["sex"].astype(str)
    adata.obs["pool_number"] = adata.obs["pool_number"].astype(str)
    adata.obs["predicted.celltype.l2"] = adata.obs["predicted.celltype.l2"].astype(str)
    adata.obs["coarse_lineage"] = adata.obs["predicted.celltype.l2"].map(COARSE_MAP_6).astype(str)
    adata.obs["age"] = adata.obs["age"].astype(float)
    adata.obs["age_band"] = np.where(
        adata.obs["age"] < 50.0,
        "young",
        np.where(adata.obs["age"] >= 70.0, "old", "middle"),
    )

    renamed = disambiguate_feature_names(adata)
    donors = (
        adata.obs[["donor_id", "sex", "age", "pool_number", "age_band"]]
        .drop_duplicates("donor_id")
        .set_index("donor_id")
    )
    meta = {
        "input_h5ad": str(h5ad_path),
        "raw_cells": int(n_raw_cells),
        "n_genes": int(n_genes),
        "clean_cells": int(adata.n_obs),
        "excluded_cells": int(n_raw_cells - adata.n_obs),
        "excluded_breakdown": excl_counts,
        "n_donors": int(len(donors)),
        "sex_counts": donors["sex"].value_counts().to_dict(),
        "age_band_counts": donors["age_band"].value_counts().to_dict(),
        "age_min": float(donors["age"].min()),
        "age_median": float(donors["age"].median()),
        "age_max": float(donors["age"].max()),
        "n_pools": int(donors["pool_number"].nunique()),
        "n_fine_subtypes": len(subtypes),
        "n_coarse_lineages": int(adata.obs["coarse_lineage"].nunique()),
        "duplicate_feature_names_disambiguated": renamed,
        "load_sec": round(load_sec, 2),
        "rss_after_load_gb": round(peak_rss_gb(), 3),
    }
    log(
        f"Cleaned OneK1K: {adata.n_obs:,} cells, {len(donors)} donors, "
        f"{len(subtypes)} subtypes -> 6 lineages, {len(renamed)} duplicate symbols disambiguated"
    )
    return adata, meta


def run_sparsity_rescue(adata: ad.AnnData, out_dir: Path) -> dict:
    """Analysis 4: Sparsity / EB rescue check on 28 fine subtypes & 6 coarse lineages."""
    t0 = time.perf_counter()
    ct28 = pd.crosstab(adata.obs["donor_id"], adata.obs["predicted.celltype.l2"])
    ct6 = pd.crosstab(adata.obs["donor_id"], adata.obs["coarse_lineage"])
    n_donors = len(ct28)

    ret_rows = []
    for mc in (1, 2, 5, 10, 20):
        n_drop_28 = int((ct28 >= mc).all(axis=1).sum())
        n_eb_28 = int((ct28.sum(axis=1) >= max(mc, 2)).sum())
        n_drop_6 = int((ct6 >= mc).all(axis=1).sum())
        n_eb_6 = int((ct6.sum(axis=1) >= max(mc, 2)).sum())
        for gran, strat, n_ret in (
            ("28_fine_subtypes", "drop_donors", n_drop_28),
            ("28_fine_subtypes", "shrink", n_eb_28),
            ("6_coarse_lineages", "drop_donors", n_drop_6),
            ("6_coarse_lineages", "shrink", n_eb_6),
        ):
            ret_rows.append(
                {
                    "granularity": gran,
                    "strategy": strat,
                    "min_cells": mc,
                    "n_donors_total": n_donors,
                    "n_donors_retained": n_ret,
                    "pct_retained": 100.0 * n_ret / n_donors,
                }
            )
    ret_df = pd.DataFrame(ret_rows)
    ret_df.to_csv(out_dir / "retention_curve.csv", index=False)

    tot_cells = float(ct28.to_numpy().sum())
    sp_rows = []
    for sub in sorted(ct28.columns):
        col = ct28[sub].to_numpy(dtype=float)
        sp_rows.append(
            {
                "subtype": sub,
                "coarse_lineage": COARSE_MAP_6[sub],
                "total_cells": int(col.sum()),
                "cell_pct": 100.0 * col.sum() / tot_cells,
                "donors_ge_1": int((col >= 1).sum()),
                "donors_ge_2": int((col >= 2).sum()),
                "donors_ge_5": int((col >= 5).sum()),
                "donors_ge_10": int((col >= 10).sum()),
                "pct_donors_ge_2": 100.0 * float((col >= 2).mean()),
                "pct_donors_zero": 100.0 * float((col == 0).mean()),
                "median_cells_per_donor": float(np.median(col)),
                "mean_cells_per_donor": float(np.mean(col)),
            }
        )
    sp_df = pd.DataFrame(sp_rows).sort_values("pct_donors_ge_2")
    sp_df.to_csv(out_dir / "subtype_sparsity.csv", index=False)

    summary = {
        "matrix_cells_28x981": int(ct28.size),
        "pct_donor_subtype_lt2": round(float((ct28 < 2).to_numpy().mean() * 100.0), 3),
        "pct_donor_subtype_zero": round(float((ct28 == 0).to_numpy().mean() * 100.0), 3),
        "retained_28_drop_min1": int((ct28 >= 1).all(axis=1).sum()),
        "retained_28_drop_min2": int((ct28 >= 2).all(axis=1).sum()),
        "retained_28_drop_min5": int((ct28 >= 5).all(axis=1).sum()),
        "retained_28_drop_min10": int((ct28 >= 10).all(axis=1).sum()),
        "retained_28_shrink_min2": int((ct28.sum(axis=1) >= 2).sum()),
        "retained_6_drop_min2": int((ct6 >= 2).all(axis=1).sum()),
        "retained_6_drop_min10": int((ct6 >= 10).all(axis=1).sum()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    log(
        f"[Analysis 4] Sparsity rescue: 28 subtypes min_cells=2 -> "
        f"drop_donors={summary['retained_28_drop_min2']}/{n_donors} vs "
        f"shrink={summary['retained_28_shrink_min2']}/{n_donors} "
        f"({summary['pct_donor_subtype_lt2']:.2f}% donor-subtype cells <2)"
    )
    return summary


def run_atlas_analyse(adata: ad.AnnData, out_dir: Path) -> tuple[bl.Analysis, dict]:
    """Analysis 1: Atlas-scale bl.analyse benchmark, unsupervised programmes, sex split, DE/DA."""
    rss_before = peak_rss_gb()
    t0 = time.perf_counter()
    log(
        "Starting Analysis 1: bl.analyse(n=981 donors, 1.25M cells, 28 subtypes, "
        "rare_identity_strategy='shrink', baselines=True, n_permutations=499)..."
    )
    res = bl.analyse(
        adata,
        donor_key="donor_id",
        stratum_key="sex",
        identity_key="predicted.celltype.l2",
        batch_key="pool_number",
        covariate_keys=["age", "pool_number"],
        coarse_identities=COARSE_MAP_6,
        rare_identity_strategy="shrink",
        size_factors="library",
        gene_symbol_col="feature_name",
        n_programmes=6,
        n_genes=2000,
        baselines=True,
        n_permutations=N_PERM_ANALYSE,
        store=True,
        key_added="braidlet_sex",
        seed=SEED,
    )
    analyse_sec = time.perf_counter() - t0
    rss_after = peak_rss_gb()
    log(f"[Analysis 1] bl.analyse finished in {analyse_sec:.1f}s (peak RSS {rss_after:.2f} GiB)")

    # Write full native braidlet directory + summary table.
    native_dir = out_dir / "analyse_sex"
    if native_dir.exists():
        shutil.rmtree(native_dir)
    res.write(native_dir)
    res.summary().to_csv(out_dir / "summary.csv", index=False)

    # Enriched components table merging top_genes, checks, and regime.
    summ = res.summary()
    meta_cols = [
        c
        for c in (
            "stratum",
            "programme",
            "top_genes",
            "reproducibility",
            "technical_flag",
            "regime",
        )
        if c in summ.columns
    ]
    comp = res.components.merge(summ[meta_cols], on=["stratum", "programme"], how="left")
    if res.programme_checks is not None:
        chk_cols = [
            c
            for c in ("programme", "crossfit_min_cosine", "explained", "depth_spearman")
            if c in res.programme_checks
        ]
        comp = comp.merge(res.programme_checks[chk_cols], on="programme", how="left")
        res.programme_checks.to_csv(out_dir / "programme_checks.csv", index=False)
    if res.batch_sensitivity is not None:
        res.batch_sensitivity.to_csv(out_dir / "batch_sensitivity.csv", index=False)
    comp.to_csv(out_dir / "components.csv", index=False)

    if res.programmes is not None:
        res.programmes.top_genes(n=20).to_csv(out_dir / "programme_top_genes.csv", index=False)

    # Sex contrast tables (female vs male, adjusted for age + pool_number).
    if res.contrast is not None:
        res.contrast.split.to_csv(out_dir / "sex_contrast_split.csv", index=False)
        res.contrast.composition.to_csv(out_dir / "sex_contrast_composition.csv", index=False)
        res.contrast.shift.to_csv(out_dir / "sex_contrast_shift.csv", index=False)
        if res.contrast.adjusted is not None:
            res.contrast.adjusted.to_csv(out_dir / "sex_contrast_adjusted.csv", index=False)

    # Baselines: DE, DA, and interpretation bridge.
    de_n_sig, de_n_genes_sig, da_n_sig = 0, 0, 0
    if res.de is not None:
        res.de.to_csv(out_dir / "sex_de.csv", index=False)
        de_sig = res.de[res.de["fdr"] < 0.05].copy()
        de_sig.to_csv(out_dir / "sex_de_sig.csv", index=False)
        de_n_sig = int(len(de_sig))
        de_n_genes_sig = int(de_sig["gene"].nunique()) if len(de_sig) else 0
    if res.da is not None:
        res.da.to_csv(out_dir / "sex_da.csv", index=False)
        da_n_sig = int((res.da["clr_fdr"] < 0.05).sum())
    if res.bridge is not None:
        res.bridge.summary.to_csv(out_dir / "sex_bridge_summary.csv", index=False)
        res.bridge.programme_de.to_csv(out_dir / "sex_bridge_programme_de.csv", index=False)
        res.bridge.identity_da_bridge.to_csv(out_dir / "sex_bridge_identity_da.csv", index=False)

    # Donor-level coupling coordinates (within each sex, from EB-shrunk res.donors).
    donor_meta = (
        adata.obs[["donor_id", "sex", "age", "pool_number", "age_band"]]
        .drop_duplicates("donor_id")
        .rename(columns={"donor_id": "donor"})
    )
    ct_sub = pd.crosstab(adata.obs["donor_id"], adata.obs["predicted.celltype.l2"])
    sub_pct = ct_sub.div(ct_sub.sum(axis=1), axis=0) * 100.0
    ct_lin = pd.crosstab(adata.obs["donor_id"], adata.obs["coarse_lineage"])
    lin_pct = ct_lin.div(ct_lin.sum(axis=1), axis=0) * 100.0
    key_fracs = pd.DataFrame(
        {
            "donor": sub_pct.index,
            "n_cells": ct_sub.sum(axis=1).to_numpy(int),
            "CD4_Naive_pct": sub_pct["CD4 Naive"].to_numpy(float),
            "CD8_Naive_pct": sub_pct["CD8 Naive"].to_numpy(float),
            "CD8_TEM_pct": sub_pct["CD8 TEM"].to_numpy(float),
            "CD4_CTL_pct": sub_pct["CD4 CTL"].to_numpy(float),
            "NK_pct": lin_pct["NK"].to_numpy(float),
            "Myeloid_pct": lin_pct["Myeloid"].to_numpy(float),
            "B_lineage_pct": lin_pct["B_lineage"].to_numpy(float),
            "CD14_Mono_pct": sub_pct["CD14 Mono"].to_numpy(float),
        }
    )

    coupling = res.donors.copy()
    coupling["comp_component"] = coupling["composition_only"] - coupling.groupby(
        ["stratum", "programme"]
    )["composition_only"].transform("mean")
    coupling["act_component"] = coupling["stratum_standardised"] - coupling.groupby(
        ["stratum", "programme"]
    )["stratum_standardised"].transform("mean")
    coupling = coupling.merge(donor_meta, on="donor", how="left", validate="m:1").merge(
        key_fracs, on="donor", how="left", validate="m:1"
    )
    coupling.to_csv(out_dir / "donor_coupling_sex.csv", index=False)

    corr_rows = []
    comp_idx = comp.set_index(["stratum", "programme"])
    for (strat, prog), grp in coupling.groupby(["stratum", "programme"], sort=False):
        r_p, p_p = sps.pearsonr(grp["comp_component"], grp["act_component"])
        r_s, p_s = sps.spearmanr(grp["comp_component"], grp["act_component"])
        r_age, p_age = sps.spearmanr(grp["age"], grp["observed"])
        row_c = comp_idx.loc[(strat, prog)]
        corr_rows.append(
            {
                "stratum": strat,
                "programme": prog,
                "n_donors": int(len(grp)),
                "pearson_r_comp_act": float(r_p),
                "pearson_p": float(p_p),
                "spearman_r_comp_act": float(r_s),
                "spearman_p": float(p_s),
                "spearman_r_age_obs": float(r_age),
                "spearman_p_age_obs": float(p_age),
                "delta_share": float(row_c["delta_share"]),
                "delta_share_low": float(row_c["delta_share_low"]),
                "delta_share_high": float(row_c["delta_share_high"]),
                "delta_perm_p": float(row_c["delta_perm_p"]),
                "top_genes": str(row_c.get("top_genes", "")),
            }
        )
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "coupling_correlations_sex.csv", index=False)

    diag = {
        "analyse_sec": round(analyse_sec, 2),
        "rss_before_analyse_gb": round(rss_before, 3),
        "rss_after_analyse_gb": round(rss_after, 3),
        "donors_retained": int(res.diagnostics["retained"]),
        "donors_total": int(res.diagnostics["donors"]),
        "support_mode": res.diagnostics["support_mode"],
        "sex_contrast_reference": (
            res.contrast.diagnostics.get("reference") if res.contrast is not None else None
        ),
        "sex_contrast_estimable_identities": (
            len(res.contrast.diagnostics.get("estimable_identities", []))
            if res.contrast is not None
            else 0
        ),
        "sex_contrast_excluded_identities": (
            res.contrast.diagnostics.get("excluded_identities", [])
            if res.contrast is not None
            else []
        ),
        "sex_contrast_excluded_mass": (
            round(float(res.contrast.diagnostics.get("excluded_fraction_mass", 0.0)), 5)
            if res.contrast is not None
            else None
        ),
        "sex_de_sig_hits": de_n_sig,
        "sex_de_sig_genes": de_n_genes_sig,
        "sex_da_clr_sig_hits": da_n_sig,
        "discovery_crossfit_min_cosine": res.diagnostics.get("discovery", {}).get(
            "crossfit_min_cosine"
        ),
        "discovery_crossfit_unreproduced": res.diagnostics.get("discovery", {}).get(
            "crossfit_unreproduced"
        ),
        "batch_sensitivity_rows": (
            int(len(res.batch_sensitivity)) if res.batch_sensitivity is not None else 0
        ),
        "sex_summary": summ.to_dict(orient="records"),
    }
    return res, diag


def _annotate_aging_split(
    split_df: pd.DataFrame,
    *,
    feature_set: str,
    granularity: str,
    dof: float,
) -> pd.DataFrame:
    df = split_df.copy()
    df.insert(0, "feature_set", feature_set)
    df.insert(1, "granularity", granularity)
    t_crit = float(sps.t.ppf(0.975, max(dof, 1.0)))
    for col in ("total", "composition", "activity"):
        if f"{col}_se" in df.columns:
            df[f"{col}_low"] = df[col] - t_crit * df[f"{col}_se"]
            df[f"{col}_high"] = df[col] + t_crit * df[f"{col}_se"]
        df[f"{col}_per_decade"] = df[col] * 10.0
    df["opposing_signs"] = (df["composition"] * df["activity"]) < 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        df["cancellation_ratio"] = (df["composition"].abs() + df["activity"].abs()) / df[
            "total"
        ].abs()
    return df


def run_continuous_aging(adata: ad.AnnData, res: bl.Analysis, out_dir: Path) -> dict:
    """Analysis 2: Continuous human immune aging (age 19->97, n=981, sex + pool_number adjusted)."""
    t0 = time.perf_counter()
    log("Starting Analysis 2: Continuous immune aging (6 discovered + 6 curated, 28 vs 6)...")

    gene_names = adata.var["feature_name"].astype(str).to_numpy()
    lib_sf, _ = bl.tl.library_size_factors(adata.X)

    # (a) 6 discovered programmes using strictly out-of-fold cross-fit scores from bl.analyse
    prog_scores = np.asarray(adata.obsm["braidlet_sex_scores"], dtype=np.float64)
    prog_names = [f"P{j + 1}" for j in range(prog_scores.shape[1])]

    # (b) 6 curated aging/immune signatures scored per cell
    sig_scores, sig_names = bl.tl.score_gene_sets(
        adata.X, gene_names, CURATED_AGING_SIGS, size_factors=lib_sf
    )

    donors_arr = adata.obs["donor_id"].to_numpy()
    fine_arr = adata.obs["predicted.celltype.l2"].to_numpy()
    coarse_arr = adata.obs["coarse_lineage"].to_numpy()
    donor_meta = (
        adata.obs[["donor_id", "age", "sex", "pool_number", "age_band"]]
        .drop_duplicates("donor_id")
        .set_index("donor_id")
    )
    age_s = donor_meta["age"].astype(float)
    cov_df = donor_meta[["sex", "pool_number"]].copy()
    dof = float(len(donor_meta) - 1)

    split_frames, comp28_frames, comp6_frames = [], [], []
    shift28_frames, shift6_frames, adj28_frames, adj6_frames = [], [], [], []
    diag_aging: dict[str, dict] = {}

    for feat_set, mat, names in (
        ("discovered_programmes", prog_scores, prog_names),
        ("curated_signatures", sig_scores, sig_names),
    ):
        t_c = time.perf_counter()
        c28 = bl.contrast(
            mat,
            donors_arr,
            fine_arr,
            age_s,
            covariates=cov_df,
            names=names,
            coarse=COARSE_MAP_6,
            n_permutations=N_PERM_AGING,
            seed=SEED,
        )
        c6 = bl.contrast(
            mat,
            donors_arr,
            coarse_arr,
            age_s,
            covariates=cov_df,
            names=names,
            n_permutations=N_PERM_AGING,
            seed=SEED,
        )
        dt_c = time.perf_counter() - t_c
        log(f"  Aging contrast [{feat_set}] (28 fine + 6 coarse, 999 perms) done in {dt_c:.1f}s")

        # Keep both identity and coarse-check rows from c28, plus full-inference 6-lineage rows.
        s28 = _annotate_aging_split(
            c28.split, feature_set=feat_set, granularity="28_fine_with_coarse_check", dof=dof
        )
        s6 = _annotate_aging_split(
            c6.split, feature_set=feat_set, granularity="6_coarse_full", dof=dof
        )
        split_frames.extend([s28, s6])

        c28_comp = c28.composition.copy()
        c28_comp.insert(0, "feature_set", feat_set)
        comp28_frames.append(c28_comp)
        c6_comp = c6.composition.copy()
        c6_comp.insert(0, "feature_set", feat_set)
        comp6_frames.append(c6_comp)

        sh28 = c28.shift.copy()
        sh28.insert(0, "feature_set", feat_set)
        shift28_frames.append(sh28)
        sh6 = c6.shift.copy()
        sh6.insert(0, "feature_set", feat_set)
        shift6_frames.append(sh6)

        if c28.adjusted is not None:
            a28 = c28.adjusted.copy()
            a28.insert(0, "feature_set", feat_set)
            adj28_frames.append(a28)
        if c6.adjusted is not None:
            a6 = c6.adjusted.copy()
            a6.insert(0, "feature_set", feat_set)
            adj6_frames.append(a6)

        diag_aging[feat_set] = {
            "elapsed_sec": round(dt_c, 2),
            "28_estimable": len(c28.diagnostics["estimable_identities"]),
            "28_excluded": c28.diagnostics["excluded_identities"],
            "28_excluded_mass": round(float(c28.diagnostics["excluded_fraction_mass"]), 5),
            "6_estimable": len(c6.diagnostics["estimable_identities"]),
            "inference": c28.diagnostics["inference"],
        }

    aging_split = pd.concat(split_frames, ignore_index=True)
    aging_split.to_csv(out_dir / "aging_slopes_28_vs_6.csv", index=False)
    # Composition is identical across feature_set; save clean single copy (from curated run).
    comp28_frames[1].drop(columns=["feature_set"]).to_csv(
        out_dir / "aging_composition_28.csv", index=False
    )
    comp6_frames[1].drop(columns=["feature_set"]).to_csv(
        out_dir / "aging_composition_6.csv", index=False
    )
    pd.concat(shift28_frames, ignore_index=True).to_csv(out_dir / "aging_shift_28.csv", index=False)
    pd.concat(shift6_frames, ignore_index=True).to_csv(out_dir / "aging_shift_6.csv", index=False)
    pd.concat(adj28_frames, ignore_index=True).to_csv(
        out_dir / "aging_adjusted_28.csv", index=False
    )
    pd.concat(adj6_frames, ignore_index=True).to_csv(out_dir / "aging_adjusted_6.csv", index=False)

    # Curated signatures variance anatomy across age_band (young / middle / old) with pool perms.
    log("  Estimating curated aging-signature variance anatomy across age_band...")
    est_cur = bl.estimate(
        sig_scores,
        donors_arr,
        fine_arr,
        strata=adata.obs["age_band"].to_numpy(),
        batches=adata.obs["pool_number"].to_numpy(),
        names=sig_names,
        eb_shrink=True,
        n_permutations=N_PERM_ANALYSE,
        seed=SEED,
    )
    est_cur.components.to_csv(out_dir / "curated_components_by_age_band.csv", index=False)

    # Donor-level trajectories (n=981) + age deciles.
    all_names = prog_names + sig_names
    all_scores = np.hstack([prog_scores, sig_scores])
    cell_df = pd.DataFrame(all_scores, columns=all_names)
    cell_df["donor_id"] = donors_arr
    cell_df["subtype"] = fine_arr
    cell_df["lineage"] = coarse_arr

    bulk_by_d = cell_df.groupby("donor_id", observed=True)[all_names].mean()
    ct_sub = pd.crosstab(donors_arr, fine_arr)
    sub_pct = ct_sub.div(ct_sub.sum(axis=1), axis=0) * 100.0
    ct_lin = pd.crosstab(donors_arr, coarse_arr)
    lin_pct = ct_lin.div(ct_lin.sum(axis=1), axis=0) * 100.0

    traj = donor_meta.join(bulk_by_d, how="inner")
    traj["n_cells"] = ct_sub.sum(axis=1).reindex(traj.index).astype(int)
    traj["age_decile"] = pd.qcut(traj["age"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    for sub_c in (
        "CD4 Naive",
        "CD8 Naive",
        "CD4 TCM",
        "CD8 TEM",
        "CD4 CTL",
        "Treg",
        "NK",
        "CD14 Mono",
        "CD16 Mono",
        "B naive",
        "B memory",
        "Plasmablast",
        "MAIT",
        "gdT",
    ):
        col_key = f"pct_{sub_c.replace(' ', '_')}"
        traj[col_key] = sub_pct[sub_c].reindex(traj.index)
    for lin_c in sorted(lin_pct.columns):
        traj[f"pct_lin_{lin_c}"] = lin_pct[lin_c].reindex(traj.index)

    # Key within-compartment trajectories to visualize Simpson's cancellation directly.
    within_specs = [
        ("Naive_T_in_CD4_Naive", "subtype", "CD4 Naive", "Naive_T"),
        ("Naive_T_in_CD8_Naive", "subtype", "CD8 Naive", "Naive_T"),
        ("Naive_T_in_CD4_T", "lineage", "CD4_T", "Naive_T"),
        ("Naive_T_in_CD8_T", "lineage", "CD8_T", "Naive_T"),
        ("Cyto_in_CD8_TEM", "subtype", "CD8 TEM", "Cytotoxic_Senescent"),
        ("Cyto_in_NK", "lineage", "NK", "Cytotoxic_Senescent"),
        ("Cyto_in_CD4_CTL", "subtype", "CD4 CTL", "Cytotoxic_Senescent"),
        ("Inflamm_in_CD14_Mono", "subtype", "CD14 Mono", "Myeloid_Inflammaging"),
        ("Inflamm_in_CD16_Mono", "subtype", "CD16 Mono", "Myeloid_Inflammaging"),
        ("Inflamm_in_Myeloid", "lineage", "Myeloid", "Myeloid_Inflammaging"),
        ("ISG_in_CD14_Mono", "subtype", "CD14 Mono", "ISG_IFN"),
        ("ISG_in_CD4_T", "lineage", "CD4_T", "ISG_IFN"),
        ("B_Naive_in_B_naive", "subtype", "B naive", "B_Naive"),
        ("Plasmablast_in_Plasmablast", "subtype", "Plasmablast", "Plasmablast"),
    ]
    for out_col, grp_col, grp_val, score_col in within_specs:
        sub_m = cell_df[cell_df[grp_col] == grp_val]
        traj[out_col] = (
            sub_m.groupby("donor_id", observed=True)[score_col].mean().reindex(traj.index)
        )

    traj_out = traj.reset_index()
    traj_out.to_csv(out_dir / "donor_aging_trajectories.csv", index=False)

    num_cols = [
        c
        for c in traj_out.columns
        if c not in ("donor_id", "sex", "pool_number", "age_band", "age_decile")
    ]
    dec_df = traj_out.groupby("age_decile", observed=True)[num_cols].agg(
        ["count", "mean", "median"]
    )
    dec_df.columns = [f"{a}_{b}" for a, b in dec_df.columns]
    dec_df = dec_df.reset_index()
    dec_df.to_csv(out_dir / "aging_deciles.csv", index=False)

    elapsed = time.perf_counter() - t0
    log(f"[Analysis 2] Continuous aging complete in {elapsed:.1f}s")
    return {
        "elapsed_sec": round(elapsed, 2),
        "details": diag_aging,
        "slopes_28_identity": aging_split[
            (aging_split["granularity"] == "28_fine_with_coarse_check")
            & (aging_split["resolution"] == "identity")
        ].to_dict(orient="records"),
        "slopes_6_full": aging_split[aging_split["granularity"] == "6_coarse_full"].to_dict(
            orient="records"
        ),
    }


def run_pool_grns(adata: ad.AnnData, out_dir: Path) -> dict:
    """Analysis 3: Pool-adjusted bilinear GRN co-expression (aging rewiring + all-981 atlas)."""
    t0 = time.perf_counter()
    avail = set(adata.var["feature_name"].astype(str))
    genes = [g for g in GRN_45 if g in avail]
    missing = [g for g in GRN_45 if g not in avail]
    if missing:
        raise ValueError(f"GRN_45 missing genes: {missing}")

    # 3a) Aging GRN rewiring: young (<50, n=184) vs old (>=70, n=419), pool-adjusted.
    log(
        "Starting Analysis 3a: Pool-adjusted aging GRN rewiring "
        "(young <50 vs old >=70, 45 genes, batch_mode='pool', eb_shrink=True, min_donors=4)..."
    )
    t_a = time.perf_counter()
    mask_yo = adata.obs["age_band"].isin(["young", "old"]).to_numpy()
    ad_yo = adata[mask_yo]
    co_age = bl.coexpression(
        ad_yo,
        features=genes,
        donor_key="donor_id",
        identity_key="predicted.celltype.l2",
        stratum_key="age_band",
        contrast_groups=("young", "old"),
        batch_key="pool_number",
        batch_mode="pool",
        eb_shrink=True,
        gene_symbol_col="feature_name",
        min_donors=4,
        n_permutations=0,
        seed=SEED,
    )
    dt_a = time.perf_counter() - t_a
    co_age.pairs.to_csv(out_dir / "grn_aging_pairs.csv", index=False)
    co_age.summary().to_csv(out_dir / "grn_aging_summary.csv", index=False)
    if co_age.differential is not None:
        co_age.differential.to_csv(out_dir / "grn_aging_differential.csv", index=False)
    age_mat_dir = out_dir / "grn_aging_matrices"
    age_mat_dir.mkdir(parents=True, exist_ok=True)
    for strat, m_dict in co_age.matrices.items():
        for key in ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta"):
            if key in m_dict:
                m_dict[key].to_csv(age_mat_dir / f"{strat}_{key}.csv")
    log(f"  [3a] Aging GRN (min_donors=4) done in {dt_a:.1f}s")

    # 3b) Sensitivity check with strict default min_donors=5 on young vs old.
    t_a5 = time.perf_counter()
    co_age5 = bl.coexpression(
        ad_yo,
        features=genes,
        donor_key="donor_id",
        identity_key="predicted.celltype.l2",
        stratum_key="age_band",
        contrast_groups=("young", "old"),
        batch_key="pool_number",
        batch_mode="pool",
        eb_shrink=True,
        gene_symbol_col="feature_name",
        min_donors=5,
        n_permutations=0,
        seed=SEED,
    )
    dt_a5 = time.perf_counter() - t_a5
    if co_age5.differential is not None:
        co_age5.differential.to_csv(out_dir / "grn_aging_pool5_differential.csv", index=False)
    log(f"  [3b] Aging GRN sensitivity (min_donors=5) done in {dt_a5:.1f}s")

    # 3c) Full-atlas n=981 pool-adjusted human PBMC GRN (all 75 pools, 981/981 donors).
    log(
        "Starting Analysis 3c: Full-atlas n=981 pool-adjusted GRN "
        "(75/75 pools, 45 genes, batch_mode='pool', eb_shrink=True, min_donors=5)..."
    )
    t_all = time.perf_counter()
    co_all = bl.coexpression(
        adata,
        features=genes,
        donor_key="donor_id",
        identity_key="predicted.celltype.l2",
        stratum_key=None,
        batch_key="pool_number",
        batch_mode="pool",
        eb_shrink=True,
        gene_symbol_col="feature_name",
        min_donors=5,
        n_permutations=0,
        seed=SEED,
    )
    dt_all = time.perf_counter() - t_all
    co_all.pairs.to_csv(out_dir / "grn_all981_pairs.csv", index=False)
    co_all.summary().to_csv(out_dir / "grn_all981_summary.csv", index=False)
    all_mat_dir = out_dir / "grn_all981_matrices"
    all_mat_dir.mkdir(parents=True, exist_ok=True)
    for key in ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta"):
        if key in co_all.matrices["all"]:
            co_all.matrices["all"][key].to_csv(all_mat_dir / f"all_{key}.csv")
    log(f"  [3c] Full-atlas n=981 GRN done in {dt_all:.1f}s")

    diff = co_age.differential
    diff5 = co_age5.differential
    corr_pool4_vs_5 = None
    if diff is not None and diff5 is not None:
        ok_c = np.isfinite(diff["diff_r_A"]) & np.isfinite(diff5["diff_r_A"])
        if ok_c.sum() >= 3:
            corr_pool4_vs_5 = {
                "pearson_diff_r_A": float(
                    np.corrcoef(diff.loc[ok_c, "diff_r_A"], diff5.loc[ok_c, "diff_r_A"])[0, 1]
                ),
                "pearson_diff_r_C": float(
                    np.corrcoef(diff.loc[ok_c, "diff_r_C"], diff5.loc[ok_c, "diff_r_C"])[0, 1]
                ),
            }

    total_sec = time.perf_counter() - t0
    return {
        "elapsed_sec": round(total_sec, 2),
        "n_genes": len(genes),
        "n_pairs": int(len(co_all.pairs)),
        "aging_pool4_sec": round(dt_a, 2),
        "aging_pool4_strata": co_age.diagnostics["strata"],
        "aging_pool4_summary": co_age.summary().to_dict(orient="records"),
        "aging_pool4_sig_counts": (
            {
                "diff_r_obs_fdr05": int((diff["diff_r_obs_fdr"] < 0.05).sum()),
                "diff_r_C_fdr05": int((diff["diff_r_C_fdr"] < 0.05).sum()),
                "diff_r_A_fdr05": int((diff["diff_r_A_fdr"] < 0.05).sum()),
                "diff_r_Delta_fdr05": int((diff["diff_r_Delta_fdr"] < 0.05).sum()),
            }
            if diff is not None
            else {}
        ),
        "aging_pool5_strata": co_age5.diagnostics["strata"],
        "aging_pool5_sig_counts": (
            {
                "diff_r_obs_fdr05": int((diff5["diff_r_obs_fdr"] < 0.05).sum()),
                "diff_r_C_fdr05": int((diff5["diff_r_C_fdr"] < 0.05).sum()),
                "diff_r_A_fdr05": int((diff5["diff_r_A_fdr"] < 0.05).sum()),
                "diff_r_Delta_fdr05": int((diff5["diff_r_Delta_fdr"] < 0.05).sum()),
            }
            if diff5 is not None
            else {}
        ),
        "aging_pool4_vs_pool5_corr": corr_pool4_vs_5,
        "all981_sec": round(dt_all, 2),
        "all981_strata": co_all.diagnostics["strata"],
        "all981_summary": co_all.summary().to_dict(orient="records"),
    }


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    adata, data_meta = load_clean_onek1k(INPUT_H5AD)
    sparsity_meta = run_sparsity_rescue(adata, out_dir)
    res, analyse_meta = run_atlas_analyse(adata, out_dir)
    aging_meta = run_continuous_aging(adata, res, out_dir)
    grn_meta = run_pool_grns(adata, out_dir)

    total_sec = time.perf_counter() - t_start
    summary = {
        "braidlet_version": bl.__version__,
        "seed": SEED,
        "total_wallclock_sec": round(total_sec, 2),
        "peak_rss_gb": round(peak_rss_gb(), 3),
        "dataset": data_meta,
        "sparsity_rescue": sparsity_meta,
        "atlas_analyse_sex": analyse_meta,
        "continuous_aging": aging_meta,
        "pool_grn": grn_meta,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    log(
        f"ALL ONEK1K ANALYSES COMPLETE in {total_sec:.1f}s "
        f"(peak RSS {summary['peak_rss_gb']:.3f} GiB) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
