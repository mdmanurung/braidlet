#!/usr/bin/env python3
"""Indonesian Ancestral & Environmental Immune Diversity PBMC analysis (braidlet 0.9.0).

Cohort: Fachrul & Gallego Romero et al. (2026) — 462,034 PBMCs (432,659 filtered singlets
excluding Platelets) across 199 donors (206 donor x batch samples), 27 balanced 8-plex
batches, 12 immune cell types, and 4 communities (`Balinese urban`, `Balinese rural`,
`Papuan lowland`, `Papuan highland`).

Run:
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLCONFIGDIR=/tmp/mpl_braidlet \
      .venv/bin/python scripts/10_run-indonesia.py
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

import braidlet as bl

# Configuration ----------------------------------------------------------------
INPUT_H5AD = (
    Path("data/atlases/indonesia_pbmc.h5ad")
    if Path("data/atlases/indonesia_pbmc.h5ad").exists()
    else Path("/tmp/braidlet_datasets/indonesia_pbmc.h5ad")
)
OUT_DIR = Path("runs/indonesia_2026")
SEED = 0
N_PROG = 6
N_GENES = 2000
N_PERM_UNSUP = 499
N_PERM_CURATED = 999
N_PERM_GRN = 199

COVARIATES_PRIMARY = ["sex", "age", "Duration_of_Sample_Processing_hours", "batch"]
COVARIATES_NOBATCH = ["sex", "age", "Duration_of_Sample_Processing_hours"]

COARSE_MAP: dict[str, str] = {
    "CD4+ T": "CD4_T",
    "CD8+ T": "CD8_T",
    "Naïve CD8+ T": "CD8_T",
    "NK": "NK",
    "Memory B": "B_lineage",
    "Naïve B": "B_lineage",
    "Plasma": "B_lineage",
    "CD14+ Monocyte": "Myeloid",
    "CD16+ Monocyte": "Myeloid",
    "DC": "Myeloid",
    "pDC": "Myeloid",
    "Proliferating T/NK": "Prolif",
}

CURATED_SIGNATURES: dict[str, list[str]] = {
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
    ],
    "Myeloid_Alarmin": ["S100A8", "S100A9", "S100A12", "LYZ", "VCAN", "FCGR1A", "CD14"],
    "Cytotoxic": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "CCL5"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5", "IGHG1"],
    "Stress_IEG": [
        "FOS",
        "FOSB",
        "JUN",
        "JUNB",
        "DUSP1",
        "NFKBIA",
        "TNFAIP3",
        "NR4A2",
        "ZFP36",
        "HSPA1A",
    ],
    "Antigen_Presentation": [
        "HLA-DRA",
        "HLA-DRB1",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "CD74",
        "CIITA",
        "HLA-E",
        "B2M",
    ],
}

GRN_46: list[str] = [
    # ISG / IFN / JAK-STAT (12)
    "STAT1",
    "STAT2",
    "IRF7",
    "IRF9",
    "ISG15",
    "IFI6",
    "IFIT1",
    "IFIT3",
    "IFI44L",
    "MX1",
    "OAS1",
    "IFITM3",
    # Myeloid / Alarmin / Scavenger (8)
    "S100A8",
    "S100A9",
    "S100A12",
    "LYZ",
    "CD14",
    "VCAN",
    "MARCO",
    "FCGR3A",
    # T-cell / Naive / Helper (5)
    "CD3D",
    "CD3E",
    "CD4",
    "IL7R",
    "CCR7",
    # Cytotoxic / NK / CD8 (8)
    "CD8A",
    "CD8B",
    "NKG7",
    "GNLY",
    "GZMB",
    "GZMH",
    "PRF1",
    "CCL5",
    # B-cell / Plasmablast (5)
    "MS4A1",
    "CD79A",
    "MZB1",
    "JCHAIN",
    "IGKC",
    # Antigen presentation / MHC (3)
    "HLA-DRA",
    "HLA-E",
    "CD74",
    # AP-1 / NF-kB / Stress IEG (5)
    "FOS",
    "JUN",
    "JUNB",
    "NFKBIA",
    "TNFAIP3",
]

ISG_GENES = frozenset(
    {
        "STAT1",
        "STAT2",
        "IRF7",
        "IRF9",
        "ISG15",
        "IFI6",
        "IFIT1",
        "IFIT3",
        "IFI44L",
        "MX1",
        "OAS1",
        "IFITM3",
    }
)


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_clean_cohort(h5ad_path: Path) -> tuple[ad.AnnData, dict]:
    """Load Indonesia PBMC h5ad, filter singlets/non-platelets, put raw UMI counts in X & raw."""
    t0 = time.perf_counter()
    raw_ad = ad.read_h5ad(h5ad_path)
    n_cells_raw = int(raw_ad.n_obs)

    obs_raw = raw_ad.obs
    keep = (obs_raw["final.doublet_type"].astype(str) == "Singlet") & (
        obs_raw["author_cell_type"].astype(str) != "Platelet"
    )
    keep_idx = np.flatnonzero(keep.to_numpy())
    if raw_ad.raw is None:
        raise RuntimeError("Expected raw integer counts in adata.raw.X")

    x_counts = sparse.csr_matrix(raw_ad.raw.X[keep_idx])
    if x_counts.nnz > 0 and not np.allclose(x_counts.data, np.round(x_counts.data)):
        raise RuntimeError("adata.raw.X contains non-integer values")

    var_df = raw_ad.raw.var.copy()
    # Disambiguate rare duplicate HGNC symbols by keeping the higher-UMI Ensembl ID canonical.
    gene_totals = np.asarray(x_counts.sum(axis=0)).ravel()
    sym = var_df["feature_name"].astype(str).to_numpy().copy()
    dup_mask = pd.Series(sym).duplicated(keep=False).to_numpy()
    n_dup_resolved = 0
    if dup_mask.any():
        for dup_sym in pd.unique(sym[dup_mask]):
            pos = np.flatnonzero(sym == dup_sym)
            best = pos[int(np.argmax(gene_totals[pos]))]
            for pi in pos:
                if pi != best:
                    sym[pi] = f"{dup_sym}__{var_df.index[pi]}"
                    n_dup_resolved += 1
    var_df["feature_name"] = sym
    assert pd.Index(var_df["feature_name"]).is_unique

    obs = obs_raw.iloc[keep_idx].copy()
    obs["donor_id"] = obs["donor_id"].astype(str)
    obs["batch"] = obs["batch"].astype(str)
    obs["donor_batch"] = obs["donor_id"] + "_" + obs["batch"]
    obs["sex"] = obs["sex"].astype(str)
    obs["pop_eth_env"] = obs["pop_eth_env"].astype(str)
    obs["Parents_Ethnicity"] = obs["Parents_Ethnicity"].astype(str)
    obs["author_cell_type"] = obs["author_cell_type"].astype(str)
    obs["Malaria"] = obs["Malaria"].astype(str)
    obs["malaria_pos"] = obs["Malaria"].str.startswith("Pos")

    age_parsed = obs["development_stage"].astype(str).str.extract(r"(\d+)-year-old")[0]
    if age_parsed.isna().any():
        bad = obs.loc[age_parsed.isna(), "development_stage"].unique().tolist()
        raise ValueError(f"Could not parse numeric age from development_stage: {bad}")
    obs["age"] = age_parsed.astype(float)

    proc_h = pd.to_numeric(obs["Duration_of_Sample_Processing_hours"], errors="coerce")
    if proc_h.isna().any():
        raise ValueError("Duration_of_Sample_Processing_hours contains missing values")
    obs["Duration_of_Sample_Processing_hours"] = proc_h.astype(float)

    missing_ct = sorted(set(obs["author_cell_type"].unique()) - set(COARSE_MAP))
    if missing_ct:
        raise ValueError(f"Unmapped author_cell_type values: {missing_ct}")
    obs["coarse_lineage"] = obs["author_cell_type"].map(COARSE_MAP)

    # Verify per-donor_batch constancy of every analysis covariate.
    for col in (*COVARIATES_PRIMARY, "donor_id", "pop_eth_env", "Parents_Ethnicity", "malaria_pos"):
        mx = int(obs.groupby("donor_batch", observed=True)[col].nunique(dropna=False).max())
        if mx > 1:
            raise ValueError(f"Covariate {col!r} is not constant within donor_batch (max={mx})")

    # Store raw UMI counts in BOTH .X and .raw so use_raw=True and pseudobulk_de both use raw UMIs.
    adata = ad.AnnData(X=x_counts, obs=obs, var=var_df)
    adata.raw = adata.copy()
    del raw_ad

    donor_meta = obs.drop_duplicates("donor_id")
    multi_batch = obs.groupby("donor_id", observed=True)["batch"].nunique()
    info = {
        "input_h5ad": str(h5ad_path),
        "n_cells_raw": n_cells_raw,
        "n_cells_filtered": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_duplicate_symbols_disambiguated": int(n_dup_resolved),
        "n_donors": int(obs["donor_id"].nunique()),
        "n_donor_batch_samples": int(obs["donor_batch"].nunique()),
        "donors_with_two_batches": sorted(multi_batch[multi_batch > 1].index.tolist()),
        "n_batches": int(obs["batch"].nunique()),
        "n_fine_identities": int(obs["author_cell_type"].nunique()),
        "n_coarse_identities": int(obs["coarse_lineage"].nunique()),
        "community_donor_counts": donor_meta["pop_eth_env"].value_counts().sort_index().to_dict(),
        "ethnicity_donor_counts": donor_meta["Parents_Ethnicity"]
        .value_counts()
        .sort_index()
        .to_dict(),
        "malaria_donor_counts": donor_meta["Malaria"].value_counts().sort_index().to_dict(),
        "n_malaria_pos_donors": int(donor_meta["malaria_pos"].sum()),
        "malaria_pos_donors": sorted(
            donor_meta.loc[donor_meta["malaria_pos"], "donor_id"].tolist()
        ),
        "age_range": [float(donor_meta["age"].min()), float(donor_meta["age"].max())],
        "processing_hours_range": [
            float(donor_meta["Duration_of_Sample_Processing_hours"].min()),
            float(donor_meta["Duration_of_Sample_Processing_hours"].max()),
        ],
        "load_sec": round(time.perf_counter() - t0, 2),
    }
    print(
        f"[Load] {info['n_cells_filtered']:,}/{info['n_cells_raw']:,} cells, "
        f"{info['n_donors']} donors ({info['n_donor_batch_samples']} donor_batch samples), "
        f"{info['n_malaria_pos_donors']} malaria+ donors in {info['load_sec']}s "
        f"(RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )
    return adata, info


def compute_retention_and_metadata(adata: ad.AnnData, out_dir: Path) -> dict:
    """Save donor/sample metadata, cell-type fractions, and sparsity retention curves."""
    obs = adata.obs
    ct_fine_db = pd.crosstab(obs["donor_batch"], obs["author_cell_type"])
    ct_coarse_db = pd.crosstab(obs["donor_batch"], obs["coarse_lineage"])
    ct_fine_d = pd.crosstab(obs["donor_id"], obs["author_cell_type"])
    ct_coarse_d = pd.crosstab(obs["donor_id"], obs["coarse_lineage"])

    ret_rows = []
    for unit, ct_f, ct_c in (
        ("donor_batch", ct_fine_db, ct_coarse_db),
        ("donor_id", ct_fine_d, ct_coarse_d),
    ):
        for thr in (1, 2, 5, 10, 20):
            for label, mat, strategy in (
                ("12_fine", ct_f, "shrink"),
                ("12_fine", ct_f, "drop_donors"),
                ("6_coarse", ct_c, "shrink"),
                ("6_coarse", ct_c, "drop_donors"),
            ):
                if strategy == "shrink":
                    kept = mat.sum(axis=1) >= max(thr, 2)
                else:
                    kept = (mat >= thr).all(axis=1)
                ret_rows.append(
                    {
                        "unit": unit,
                        "resolution": label,
                        "strategy": strategy,
                        "min_cells": thr,
                        "n_total": int(len(mat)),
                        "n_retained": int(kept.sum()),
                        "pct_retained": float(kept.mean() * 100.0),
                    }
                )
    ret_df = pd.DataFrame(ret_rows)
    ret_df.to_csv(out_dir / "retention_curve.csv", index=False)

    # Save per-donor_batch metadata + fine and coarse proportions.
    meta_cols = [
        "donor_batch",
        "donor_id",
        "batch",
        "pop_eth_env",
        "Parents_Ethnicity",
        "environment",
        "Village",
        "sex",
        "age",
        "Duration_of_Sample_Processing_hours",
        "Malaria",
        "malaria_pos",
        "Fever",
        "Pregnant_Breastfeeding",
    ]
    sample_meta = obs[meta_cols].drop_duplicates("donor_batch").set_index("donor_batch")
    sample_meta["n_cells"] = ct_fine_db.sum(axis=1).reindex(sample_meta.index)
    props_fine = ct_fine_db.div(ct_fine_db.sum(axis=1), axis=0)
    props_fine.columns = [f"prop_{c}" for c in props_fine.columns]
    props_coarse = ct_coarse_db.div(ct_coarse_db.sum(axis=1), axis=0)
    props_coarse.columns = [f"prop_coarse_{c}" for c in props_coarse.columns]
    full_meta = (
        sample_meta.join(props_fine, how="left").join(props_coarse, how="left").reset_index()
    )
    full_meta.to_csv(out_dir / "sample_metadata.csv", index=False)

    return {
        "complete_case_fine12_donor_batch_min2": int((ct_fine_db.min(axis=1) >= 2).sum()),
        "complete_case_fine12_donor_id_min2": int((ct_fine_d.min(axis=1) >= 2).sum()),
        "eb_shrink_fine12_donor_batch_min2": int((ct_fine_db.sum(axis=1) >= 2).sum()),
        "eb_shrink_fine12_donor_id_min2": int((ct_fine_d.sum(axis=1) >= 2).sum()),
        "sparse_donor_by_identity_pct_min2": float((ct_fine_db < 2).to_numpy().mean() * 100.0),
    }


def _save_donor_coordinates(res: bl.Analysis, adata: ad.AnnData, out_path: Path) -> None:
    """Export per-sample decomposition coordinates (observed, standardised, comp & act axes)."""
    meta_cols = [
        "donor_batch",
        "donor_id",
        "batch",
        "pop_eth_env",
        "Parents_Ethnicity",
        "sex",
        "age",
        "Duration_of_Sample_Processing_hours",
        "Malaria",
        "malaria_pos",
    ]
    s_meta = (
        adata.obs[meta_cols].drop_duplicates("donor_batch").rename(columns={"donor_batch": "donor"})
    )
    df = res.donors.copy()
    # Add exact within-stratum centered composition & activity coordinates for coupling plots.
    comp_parts = []
    for (strat, prog), grp in res.profiles[res.profiles["included"]].groupby(
        ["stratum", "programme"], sort=False
    ):
        p_mat = grp.pivot(index="donor", columns="identity", values="fraction")
        m_mat = grp.pivot(index="donor", columns="identity", values="mean")
        # Use observed means where available; fall back to column mean for 0-cell entries.
        m_fill = m_mat.fillna(m_mat.mean(axis=0))
        p_bar = p_mat.mean(axis=0).to_numpy(float)
        m_bar = m_fill.mean(axis=0).to_numpy(float)
        p_arr = p_mat.to_numpy(float)
        m_arr = m_fill.to_numpy(float)
        comp_coord = (p_arr - p_bar[None, :]) @ m_bar
        act_coord = (m_arr - m_bar[None, :]) @ p_bar
        comp_parts.append(
            pd.DataFrame(
                {
                    "stratum": strat,
                    "programme": prog,
                    "donor": p_mat.index.astype(str),
                    "comp_component_raw": comp_coord,
                    "act_component_raw": act_coord,
                }
            )
        )
    if comp_parts:
        c_df = pd.concat(comp_parts, ignore_index=True)
        df = df.merge(c_df, on=["stratum", "programme", "donor"], how="left", validate="1:1")
    df = df.merge(s_meta, on="donor", how="left", validate="m:1")
    df.to_csv(out_path, index=False)


def _run_contrast_suite(
    scores: np.ndarray,
    names: list[str],
    adata: ad.AnnData,
    *,
    tag: str,
    n_permutations: int,
    out_dir: Path,
) -> dict:
    """Run Ancestry, Elevation, Malaria-sensitivity, and No-Batch sensitivity contrasts."""
    obs = adata.obs
    donors_all = obs["donor_batch"].astype(str).to_numpy()
    idents_all = obs["author_cell_type"].astype(str).to_numpy()
    levels_all = sorted(COARSE_MAP.keys())

    sample_meta = (
        obs[
            [
                "donor_batch",
                "donor_id",
                "pop_eth_env",
                "Parents_Ethnicity",
                "malaria_pos",
                *COVARIATES_PRIMARY,
            ]
        ]
        .drop_duplicates("donor_batch")
        .set_index("donor_batch")
    )
    subj_map = sample_meta["donor_id"].astype(str).to_dict()

    specs = [
        (
            "bali_rural_vs_urban",
            obs["pop_eth_env"].isin(["Balinese urban", "Balinese rural"]).to_numpy(),
            "pop_eth_env",
            "Balinese urban",
            "Balinese rural",
            COVARIATES_PRIMARY,
        ),
        (
            "bali_rural_vs_urban_nobatch",
            obs["pop_eth_env"].isin(["Balinese urban", "Balinese rural"]).to_numpy(),
            "pop_eth_env",
            "Balinese urban",
            "Balinese rural",
            COVARIATES_NOBATCH,
        ),
        (
            "papuan_vs_balinese",
            np.ones(len(obs), dtype=bool),
            "Parents_Ethnicity",
            "Balinese",
            "Papuan",
            COVARIATES_PRIMARY,
        ),
        (
            "papuan_vs_balinese_no_malaria",
            (~obs["malaria_pos"]).to_numpy(),
            "Parents_Ethnicity",
            "Balinese",
            "Papuan",
            COVARIATES_PRIMARY,
        ),
        (
            "papuan_vs_balinese_nobatch",
            np.ones(len(obs), dtype=bool),
            "Parents_Ethnicity",
            "Balinese",
            "Papuan",
            COVARIATES_NOBATCH,
        ),
        (
            "papuan_highland_vs_lowland",
            obs["pop_eth_env"].isin(["Papuan lowland", "Papuan highland"]).to_numpy(),
            "pop_eth_env",
            "Papuan lowland",
            "Papuan highland",
            COVARIATES_PRIMARY,
        ),
        (
            "papuan_highland_vs_lowland_no_malaria",
            (
                obs["pop_eth_env"].isin(["Papuan lowland", "Papuan highland"])
                & (~obs["malaria_pos"])
            ).to_numpy(),
            "pop_eth_env",
            "Papuan lowland",
            "Papuan highland",
            COVARIATES_PRIMARY,
        ),
        (
            "papuan_highland_vs_lowland_nobatch",
            obs["pop_eth_env"].isin(["Papuan lowland", "Papuan highland"]).to_numpy(),
            "pop_eth_env",
            "Papuan lowland",
            "Papuan highland",
            COVARIATES_NOBATCH,
        ),
    ]

    split_frames, shift_frames, comp_frames, adj_frames = [], [], [], []
    diag_out: dict[str, dict] = {}
    for cname, cell_mask, grp_col, ref, alt, cov_cols in specs:
        t0 = time.perf_counter()
        sub_d = donors_all[cell_mask]
        sub_k = idents_all[cell_mask]
        sub_s = scores[cell_mask]
        uniq_d = np.unique(sub_d)
        sub_meta = sample_meta.loc[uniq_d]
        groups = sub_meta[grp_col].astype(str)
        cov_df = sub_meta[cov_cols].copy()
        c_res = bl.contrast(
            sub_s,
            sub_d,
            sub_k,
            groups,
            subjects=subj_map,
            covariates=cov_df,
            names=names,
            min_cells=2,
            identity_levels=levels_all,
            reference=ref,
            coarse=COARSE_MAP,
            n_permutations=n_permutations,
            seed=SEED,
        )
        for tbl, bucket in (
            (c_res.split, split_frames),
            (c_res.shift, shift_frames),
            (c_res.composition, comp_frames),
            (c_res.adjusted, adj_frames),
        ):
            if tbl is not None and len(tbl):
                t_copy = tbl.copy()
                t_copy.insert(0, "comparison", alt)
                t_copy.insert(0, "reference", ref)
                t_copy.insert(0, "contrast", cname)
                bucket.append(t_copy)
        diag_out[cname] = {
            **c_res.diagnostics,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [Contrast {tag}:{cname}] n_subj={c_res.diagnostics['n_subjects']}, "
            f"estimable={len(c_res.diagnostics['estimable_identities'])}/12 "
            f"(excl_mass={c_res.diagnostics['excluded_fraction_mass']:.4f}) "
            f"in {diag_out[cname]['elapsed_sec']}s",
            flush=True,
        )

    pd.concat(split_frames, ignore_index=True).to_csv(
        out_dir / f"contrasts_{tag}_split.csv", index=False
    )
    pd.concat(shift_frames, ignore_index=True).to_csv(
        out_dir / f"contrasts_{tag}_shift.csv", index=False
    )
    pd.concat(comp_frames, ignore_index=True).to_csv(
        out_dir / f"contrasts_{tag}_composition.csv", index=False
    )
    pd.concat(adj_frames, ignore_index=True).to_csv(
        out_dir / f"contrasts_{tag}_adjusted.csv", index=False
    )
    return diag_out


def run_unsupervised_and_curated(adata: ad.AnnData, out_dir: Path) -> dict:
    """Run Analyses 1, 2, 3: unsupervised 6-programme discovery, curated 6-sig, and contrasts."""
    out: dict = {}

    # 1. Unsupervised discovery across all 4 communities + Bali Rural vs Urban contrast + DE/DA.
    t0 = time.perf_counter()
    res_unsup = bl.analyse(
        adata,
        donor_key="donor_id",
        sample_key="donor_batch",
        stratum_key="pop_eth_env",
        identity_key="author_cell_type",
        coarse_identities=COARSE_MAP,
        batch_key="batch",
        covariate_keys=COVARIATES_PRIMARY,
        rare_identity_strategy="shrink",
        size_factors="library",
        use_raw=True,
        gene_symbol_col="feature_name",
        n_programmes=N_PROG,
        n_genes=N_GENES,
        baselines=True,
        contrast_groups=("Balinese urban", "Balinese rural"),
        n_permutations=N_PERM_UNSUP,
        store=True,
        key_added="unsup",
        seed=SEED,
    )
    dt_unsup = round(time.perf_counter() - t0, 2)
    print(
        f"[Unsupervised] 6 programmes across 4 strata + Bali Rural vs Urban + baselines "
        f"in {dt_unsup}s (RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )

    summ_u = res_unsup.summary()
    summ_u.to_csv(out_dir / "unsup_summary.csv", index=False)
    comp_u = res_unsup.components.merge(
        summ_u[["stratum", "programme", "top_genes", "reproducibility", "technical_flag"]],
        on=["stratum", "programme"],
        how="left",
        validate="1:1",
    )
    comp_u.to_csv(out_dir / "components_unsup_4strata.csv", index=False)
    res_unsup.genes.to_csv(out_dir / "unsup_genes.csv", index=False)
    res_unsup.programme_checks.to_csv(out_dir / "unsup_programme_checks.csv", index=False)
    res_unsup.programmes.top_genes(n=20).to_csv(out_dir / "unsup_top20_genes.csv", index=False)
    res_unsup.profiles.to_csv(out_dir / "unsup_profiles.csv", index=False)
    res_unsup.coverage.to_csv(out_dir / "unsup_coverage.csv", index=False)
    if res_unsup.batch_sensitivity is not None:
        res_unsup.batch_sensitivity.to_csv(out_dir / "unsup_batch_sensitivity.csv", index=False)
    (out_dir / "unsup_diagnostics.json").write_text(
        json.dumps(res_unsup.diagnostics, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    _save_donor_coordinates(res_unsup, adata, out_dir / "donor_coordinates_unsup.csv")

    # Save Bali Rural vs Urban baseline DE/DA + bridge from unsupervised run.
    res_unsup.de.to_csv(out_dir / "de_bali_rural_vs_urban.csv", index=False)
    res_unsup.da.to_csv(out_dir / "da_bali_rural_vs_urban.csv", index=False)
    if res_unsup.bridge is not None:
        res_unsup.bridge.write(out_dir / "bridge_bali_rural_vs_urban")

    # Also compute 2-stratum (Balinese vs Papuan) variance anatomy on the discovered programmes.
    res_unsup_eth = bl.estimate(
        adata.obsm["unsup_scores"],
        adata.obs["donor_batch"],
        adata.obs["author_cell_type"],
        strata=adata.obs["Parents_Ethnicity"],
        batches=adata.obs["batch"],
        subjects=adata.obs["donor_id"],
        names=[f"P{j + 1}" for j in range(N_PROG)],
        eb_shrink=True,
        n_permutations=N_PERM_UNSUP,
        seed=SEED,
    )
    res_unsup_eth.components.to_csv(out_dir / "components_unsup_ethnicity.csv", index=False)

    # Full contrast suite on the 6 cross-fit discovered programmes.
    unsup_names = [f"P{j + 1}" for j in range(N_PROG)]
    unsup_contrasts = _run_contrast_suite(
        np.asarray(adata.obsm["unsup_scores"], dtype=float),
        unsup_names,
        adata,
        tag="unsup",
        n_permutations=N_PERM_UNSUP,
        out_dir=out_dir,
    )

    # 2. Curated immune signatures across all 4 strata + full contrast suite (n_permutations=999).
    t1 = time.perf_counter()
    res_cur = bl.analyse(
        adata,
        donor_key="donor_id",
        sample_key="donor_batch",
        stratum_key="pop_eth_env",
        identity_key="author_cell_type",
        coarse_identities=COARSE_MAP,
        batch_key="batch",
        covariate_keys=COVARIATES_PRIMARY,
        rare_identity_strategy="shrink",
        size_factors="library",
        use_raw=True,
        gene_symbol_col="feature_name",
        gene_sets=CURATED_SIGNATURES,
        contrast_groups=("Balinese urban", "Balinese rural"),
        n_permutations=N_PERM_CURATED,
        store=True,
        key_added="curated",
        seed=SEED,
    )
    dt_cur = round(time.perf_counter() - t1, 2)
    print(
        f"[Curated] 6 immune signatures across 4 strata + Bali Rural vs Urban "
        f"in {dt_cur}s (RSS={_peak_rss_gb():.2f} GB)",
        flush=True,
    )
    res_cur.components.to_csv(out_dir / "components_curated_4strata.csv", index=False)
    res_cur.profiles.to_csv(out_dir / "curated_profiles.csv", index=False)
    if res_cur.batch_sensitivity is not None:
        res_cur.batch_sensitivity.to_csv(out_dir / "curated_batch_sensitivity.csv", index=False)
    _save_donor_coordinates(res_cur, adata, out_dir / "donor_coordinates_curated.csv")

    cur_names = list(adata.uns["curated"]["programmes"])
    res_cur_eth = bl.estimate(
        adata.obsm["curated_scores"],
        adata.obs["donor_batch"],
        adata.obs["author_cell_type"],
        strata=adata.obs["Parents_Ethnicity"],
        batches=adata.obs["batch"],
        subjects=adata.obs["donor_id"],
        names=cur_names,
        eb_shrink=True,
        n_permutations=N_PERM_CURATED,
        seed=SEED,
    )
    res_cur_eth.components.to_csv(out_dir / "components_curated_ethnicity.csv", index=False)

    cur_contrasts = _run_contrast_suite(
        np.asarray(adata.obsm["curated_scores"], dtype=float),
        cur_names,
        adata,
        tag="curated",
        n_permutations=N_PERM_CURATED,
        out_dir=out_dir,
    )

    out["unsupervised"] = {
        "elapsed_sec": dt_unsup,
        "retained_samples": int(res_unsup.diagnostics["retained"]),
        "total_samples": int(res_unsup.diagnostics["donors"]),
        "reproducibility": {
            str(r["programme"]): round(float(r["reproducibility"]), 4)
            for _, r in res_unsup.programme_checks.iterrows()
        },
        "crossfit_min_cosine": res_unsup.diagnostics.get("discovery", {}).get(
            "crossfit_min_cosine"
        ),
        "crossfit_unreproduced": res_unsup.diagnostics.get("discovery", {}).get(
            "crossfit_unreproduced"
        ),
        "batch_sensitivity_rows": (
            int(len(res_unsup.batch_sensitivity)) if res_unsup.batch_sensitivity is not None else 0
        ),
        "technical_flag": {
            str(r["programme"]): bool(r["technical_flag"])
            for _, r in res_unsup.programme_checks.iterrows()
        },
        "top5_genes": {
            str(p): str(g)
            for p, g in summ_u[["programme", "top_genes"]].drop_duplicates().to_numpy()
        },
        "delta_sig_4strata": comp_u.loc[
            comp_u["delta_perm_p"] < 0.05,
            ["stratum", "programme", "n_donors", "delta_share", "delta_perm_p"],
        ].to_dict(orient="records"),
        "contrasts": unsup_contrasts,
    }
    out["curated"] = {
        "elapsed_sec": dt_cur,
        "signatures": CURATED_SIGNATURES,
        "delta_sig_4strata": res_cur.components.loc[
            res_cur.components["delta_perm_p"] < 0.05,
            ["stratum", "programme", "n_donors", "delta_share", "delta_perm_p"],
        ].to_dict(orient="records"),
        "contrasts": cur_contrasts,
    }
    return out


def run_standard_deda(adata: ad.AnnData, out_dir: Path) -> dict:
    """Run Analysis 5: covariate-adjusted pseudobulk DE & CLR DA for Ancestry & Elevation."""
    t0 = time.perf_counter()
    # Bali rural vs urban DE/DA was already saved by bl.analyse(baselines=True); load to summarize.
    de_bali = pd.read_csv(out_dir / "de_bali_rural_vs_urban.csv")
    da_bali = pd.read_csv(out_dir / "da_bali_rural_vs_urban.csv")

    adata_nomal = adata[~adata.obs["malaria_pos"]].copy()

    specs = [
        (
            "papuan_vs_balinese",
            adata,
            "Parents_Ethnicity",
            ("Balinese", "Papuan"),
        ),
        (
            "papuan_vs_balinese_no_malaria",
            adata_nomal,
            "Parents_Ethnicity",
            ("Balinese", "Papuan"),
        ),
        (
            "papuan_highland_vs_lowland",
            adata,
            "pop_eth_env",
            ("Papuan lowland", "Papuan highland"),
        ),
        (
            "papuan_highland_vs_lowland_no_malaria",
            adata_nomal,
            "pop_eth_env",
            ("Papuan lowland", "Papuan highland"),
        ),
    ]

    summary_rows = []

    def _summarize(name: str, de_df: pd.DataFrame, da_df: pd.DataFrame) -> dict:
        de_sig = de_df[de_df["fdr"] < 0.05]
        da_clr_sig = da_df[da_df["clr_fdr"] < 0.05]
        da_w_sig = da_df[da_df["wilcoxon_fdr"] < 0.05]
        row = {
            "contrast": name,
            "de_identities_tested": int(de_df["identity"].nunique()) if len(de_df) else 0,
            "de_tests_total": int(len(de_df)),
            "de_hits_fdr05": int(len(de_sig)),
            "de_unique_genes_fdr05": int(de_sig["gene"].nunique()) if len(de_sig) else 0,
            "da_identities_tested": int(len(da_df)),
            "da_clr_hits_fdr05": int(len(da_clr_sig)),
            "da_wilcoxon_hits_fdr05": int(len(da_w_sig)),
            "da_clr_sig_identities": sorted(da_clr_sig["identity"].astype(str).tolist()),
            "de_hits_by_identity": de_sig.groupby("identity").size().to_dict()
            if len(de_sig)
            else {},
        }
        summary_rows.append(row)
        return row

    results: dict[str, dict] = {}
    results["bali_rural_vs_urban"] = _summarize("bali_rural_vs_urban", de_bali, da_bali)

    for cname, ad_use, grp_col, cgroups in specs:
        ts = time.perf_counter()
        de_df = bl.pseudobulk_de(
            ad_use,
            "donor_id",
            "author_cell_type",
            sample_key="donor_batch",
            stratum_key=grp_col,
            covariate_keys=COVARIATES_PRIMARY,
            gene_symbol_col="feature_name",
            contrast_groups=cgroups,
            min_cells=2,
            min_donors=5,
        )
        da_df = bl.differential_abundance(
            ad_use,
            "donor_id",
            "author_cell_type",
            sample_key="donor_batch",
            stratum_key=grp_col,
            covariate_keys=COVARIATES_PRIMARY,
            contrast_groups=cgroups,
        )
        de_df.to_csv(out_dir / f"de_{cname}.csv", index=False)
        da_df.to_csv(out_dir / f"da_{cname}.csv", index=False)
        info = _summarize(cname, de_df, da_df)
        info["elapsed_sec"] = round(time.perf_counter() - ts, 2)
        results[cname] = info
        print(
            f"  [DE/DA {cname}] DE hits(FDR<0.05)={info['de_hits_fdr05']} "
            f"({info['de_unique_genes_fdr05']} unique genes across "
            f"{info['de_identities_tested']} subtypes), "
            f"DA CLR hits(FDR<0.05)={info['da_clr_hits_fdr05']} "
            f"in {info['elapsed_sec']}s",
            flush=True,
        )

    # Also save focal DE checks for genes highlighted in Fachrul & Gallego Romero et al. (2026).
    focal_genes = [
        "MARCO",
        "IL7R",
        "HLA-E",
        "STAT2",
        "STAT1",
        "ISG15",
        "IFI6",
        "IFIT1",
        "IFIT3",
        "IFI44L",
        "MX1",
        "OAS1",
        "S100A8",
        "S100A9",
        "GNLY",
        "GZMB",
    ]
    focal_parts = []
    for cname in (
        "bali_rural_vs_urban",
        "papuan_vs_balinese",
        "papuan_vs_balinese_no_malaria",
        "papuan_highland_vs_lowland",
        "papuan_highland_vs_lowland_no_malaria",
    ):
        df = pd.read_csv(out_dir / f"de_{cname}.csv")
        sub = df[df["gene"].isin(focal_genes)].copy()
        sub.insert(0, "contrast", cname)
        focal_parts.append(sub)
    pd.concat(focal_parts, ignore_index=True).to_csv(out_dir / "de_focal_genes.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(out_dir / "deda_summary.csv", index=False)
    print(f"[DE/DA] Completed all contrasts in {round(time.perf_counter() - t0, 2)}s", flush=True)
    return results


def _annotate_grn_diff(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["both_isg"] = out["feature_a"].isin(ISG_GENES) & out["feature_b"].isin(ISG_GENES)
    out["either_isg"] = out["feature_a"].isin(ISG_GENES) | out["feature_b"].isin(ISG_GENES)
    return out


def run_grn_coexpression(adata: ad.AnnData, out_dir: Path) -> dict:
    """Run Analysis 4: Bilinear 46-gene GRN co-expression (pool-adjusted & batch-blocked)."""
    t0 = time.perf_counter()
    grn_summary: dict = {"n_genes": len(GRN_46), "genes": GRN_46}

    # Note on 8-plex design:
    # - Per Parents_Ethnicity: 25/27 batches have >=3 Balinese (max 6) and 23/27 have >=3 Papuan
    #   (max 4), so batch_mode="pool" with min_donors=3 pools ~98% of donors with exact jackknife!
    # - Per 4-way pop_eth_env: each 8-plex pool holds 2 Balinese urban + 2 Balinese rural + 2
    #   Papuan lowland + 2 Papuan highland (max=3 in rural [1 batch], max=4 in urban [7 batches]).
    #   Therefore:
    #     (a) batch_mode="block" uses all 60 urban vs 52 rural donors with exact donor-clustered
    #         jackknife SEs/FDRs + exact batch-blocked delta_perm_p;
    #     (b) batch_mode="pool" with min_donors=2 pools 26/27 urban & 25/27 rural batches for
    #         strictly within-batch point-estimate verification (no between-batch variance).

    # 4A. Papuan vs Balinese: pool-adjusted (min_donors=3) AND batch-blocked.
    t_ep = time.perf_counter()
    co_eth_pool = bl.coexpression(
        adata,
        features=GRN_46,
        donor_key="donor_id",
        sample_key="donor_batch",
        identity_key="author_cell_type",
        stratum_key="Parents_Ethnicity",
        batch_key="batch",
        batch_mode="pool",
        eb_shrink=True,
        use_raw=True,
        gene_symbol_col="feature_name",
        contrast_groups=("Balinese", "Papuan"),
        min_donors=3,
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    co_eth_pool.pairs.to_csv(out_dir / "grn_ethnicity_pool_pairs.csv", index=False)
    co_eth_pool.summary().to_csv(out_dir / "grn_ethnicity_pool_summary.csv", index=False)
    eth_pool_diff = _annotate_grn_diff(co_eth_pool.differential)
    eth_pool_diff.to_csv(out_dir / "grn_ethnicity_pool_diff.csv", index=False)
    print(
        f"  [GRN ethnicity pool(min_donors=3)] {len(co_eth_pool.pairs)} pairs, "
        f"strata={co_eth_pool.diagnostics['strata']} in {round(time.perf_counter() - t_ep, 2)}s",
        flush=True,
    )

    t_eb = time.perf_counter()
    co_eth_block = bl.coexpression(
        adata,
        features=GRN_46,
        donor_key="donor_id",
        sample_key="donor_batch",
        identity_key="author_cell_type",
        stratum_key="Parents_Ethnicity",
        batch_key="batch",
        batch_mode="block",
        eb_shrink=True,
        use_raw=True,
        gene_symbol_col="feature_name",
        contrast_groups=("Balinese", "Papuan"),
        min_donors=5,
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    co_eth_block.pairs.to_csv(out_dir / "grn_ethnicity_block_pairs.csv", index=False)
    co_eth_block.summary().to_csv(out_dir / "grn_ethnicity_block_summary.csv", index=False)
    eth_block_diff = _annotate_grn_diff(co_eth_block.differential)
    eth_block_diff.to_csv(out_dir / "grn_ethnicity_block_diff.csv", index=False)
    print(
        f"  [GRN ethnicity block] {len(co_eth_block.pairs)} pairs in "
        f"{round(time.perf_counter() - t_eb, 2)}s",
        flush=True,
    )

    # 4B. Bali Rural vs Bali Urban: batch-blocked (full inference) + pool(min_donors=2) check.
    adata_bali = adata[adata.obs["pop_eth_env"].isin(["Balinese urban", "Balinese rural"])].copy()
    t_bb = time.perf_counter()
    co_bali_block = bl.coexpression(
        adata_bali,
        features=GRN_46,
        donor_key="donor_id",
        sample_key="donor_batch",
        identity_key="author_cell_type",
        stratum_key="pop_eth_env",
        batch_key="batch",
        batch_mode="block",
        eb_shrink=True,
        use_raw=True,
        gene_symbol_col="feature_name",
        contrast_groups=("Balinese urban", "Balinese rural"),
        min_donors=5,
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    co_bali_block.pairs.to_csv(out_dir / "grn_bali_env_block_pairs.csv", index=False)
    co_bali_block.summary().to_csv(out_dir / "grn_bali_env_block_summary.csv", index=False)
    bali_block_diff = _annotate_grn_diff(co_bali_block.differential)
    bali_block_diff.to_csv(out_dir / "grn_bali_env_block_diff.csv", index=False)
    print(
        f"  [GRN Bali rural vs urban block] {len(co_bali_block.pairs)} pairs in "
        f"{round(time.perf_counter() - t_bb, 2)}s",
        flush=True,
    )

    t_bp = time.perf_counter()
    co_bali_pool2 = bl.coexpression(
        adata_bali,
        features=GRN_46,
        donor_key="donor_id",
        sample_key="donor_batch",
        identity_key="author_cell_type",
        stratum_key="pop_eth_env",
        batch_key="batch",
        batch_mode="pool",
        eb_shrink=True,
        use_raw=True,
        gene_symbol_col="feature_name",
        contrast_groups=("Balinese urban", "Balinese rural"),
        min_donors=2,
        n_permutations=0,
        seed=SEED,
    )
    co_bali_pool2.pairs.to_csv(out_dir / "grn_bali_env_pool2_pairs.csv", index=False)
    co_bali_pool2.summary().to_csv(out_dir / "grn_bali_env_pool2_summary.csv", index=False)
    bali_pool2_diff = _annotate_grn_diff(co_bali_pool2.differential)
    bali_pool2_diff.to_csv(out_dir / "grn_bali_env_pool2_diff.csv", index=False)
    print(
        f"  [GRN Bali rural vs urban pool(min_donors=2)] "
        f"strata={co_bali_pool2.diagnostics['strata']} in {round(time.perf_counter() - t_bp, 2)}s",
        flush=True,
    )

    # 4C. Papuan Highland vs Lowland (batch-blocked + pool min_donors=2 verification).
    adata_pap = adata[adata.obs["pop_eth_env"].isin(["Papuan lowland", "Papuan highland"])].copy()
    t_pb = time.perf_counter()
    co_pap_block = bl.coexpression(
        adata_pap,
        features=GRN_46,
        donor_key="donor_id",
        sample_key="donor_batch",
        identity_key="author_cell_type",
        stratum_key="pop_eth_env",
        batch_key="batch",
        batch_mode="block",
        eb_shrink=True,
        use_raw=True,
        gene_symbol_col="feature_name",
        contrast_groups=("Papuan lowland", "Papuan highland"),
        min_donors=5,
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    co_pap_block.pairs.to_csv(out_dir / "grn_papuan_elev_block_pairs.csv", index=False)
    co_pap_block.summary().to_csv(out_dir / "grn_papuan_elev_block_summary.csv", index=False)
    pap_block_diff = _annotate_grn_diff(co_pap_block.differential)
    pap_block_diff.to_csv(out_dir / "grn_papuan_elev_block_diff.csv", index=False)
    print(
        f"  [GRN Papuan elev block] {len(co_pap_block.pairs)} pairs in "
        f"{round(time.perf_counter() - t_pb, 2)}s",
        flush=True,
    )

    # Summarize key GRN metrics (ISG-ISG rewiring, block vs pool correlation, top differential).
    def _grn_metrics(diff_df: pd.DataFrame, pairs_df: pd.DataFrame, label: str) -> dict:
        isg_sub = diff_df[diff_df["both_isg"]]
        m = {
            "label": label,
            "n_pairs": int(len(diff_df)),
            "n_diff_r_obs_fdr05": int((diff_df["diff_r_obs_fdr"] < 0.05).sum()),
            "n_diff_r_A_fdr05": int((diff_df["diff_r_A_fdr"] < 0.05).sum()),
            "n_diff_r_C_fdr05": int((diff_df["diff_r_C_fdr"] < 0.05).sum()),
            "n_diff_r_Delta_fdr05": int((diff_df["diff_r_Delta_fdr"] < 0.05).sum()),
            "isg_pair_count": int(len(isg_sub)),
            "isg_mean_r_obs_ref": float(isg_sub["r_obs_ref"].mean()),
            "isg_mean_r_obs_target": float(isg_sub["r_obs_target"].mean()),
            "isg_mean_diff_r_obs": float(isg_sub["diff_r_obs"].mean()),
            "isg_mean_diff_r_A": float(isg_sub["diff_r_A"].mean()),
            "isg_mean_diff_r_A_intra": float(isg_sub["diff_r_A_intra"].mean()),
            "isg_mean_diff_r_A_inter": float(isg_sub["diff_r_A_inter"].mean()),
            "isg_mean_diff_r_C": float(isg_sub["diff_r_C"].mean()),
            "isg_mean_diff_r_Delta": float(isg_sub["diff_r_Delta"].mean()),
            "stratum_summary": co_eth_pool.summary().to_dict(orient="records")
            if label == "ethnicity_pool3"
            else None,
        }
        # Recompute exact per-stratum summary from pairs_df.
        s_rows = []
        for st, grp in pairs_df.groupby("stratum", sort=False):
            strong = grp[grp["regime"] != "weak"]
            s_rows.append(
                {
                    "stratum": str(st),
                    "n_donors": int(grp["n_donors"].iloc[0]),
                    "n_subjects": int(grp["n_subjects"].iloc[0]),
                    "n_strong": int(len(strong)),
                    "n_compositional": int((strong["regime"] == "compositional").sum()),
                    "n_regulatory": int((strong["regime"] == "regulatory").sum()),
                    "n_coupled_mixed": int((strong["regime"] == "coupled_mixed").sum()),
                }
            )
        m["stratum_summary"] = s_rows
        return m

    # Cross-check correlation between block and pool estimates.
    def _corr_pair(df1: pd.DataFrame, df2: pd.DataFrame, col: str) -> float:
        a = df1[col].to_numpy(float)
        b = df2[col].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 3 else float("nan")

    grn_summary["ethnicity_pool3"] = _grn_metrics(
        eth_pool_diff, co_eth_pool.pairs, "ethnicity_pool3"
    )
    grn_summary["ethnicity_pool3"]["diagnostics_strata"] = co_eth_pool.diagnostics["strata"]
    grn_summary["ethnicity_block"] = _grn_metrics(
        eth_block_diff, co_eth_block.pairs, "ethnicity_block"
    )
    grn_summary["ethnicity_pool_vs_block_corr"] = {
        col: round(_corr_pair(eth_pool_diff, eth_block_diff, col), 4)
        for col in ("diff_r_obs", "diff_r_A", "diff_r_C", "diff_r_Delta")
    }
    grn_summary["bali_env_block"] = _grn_metrics(
        bali_block_diff, co_bali_block.pairs, "bali_env_block"
    )
    grn_summary["bali_env_pool2"] = _grn_metrics(
        bali_pool2_diff, co_bali_pool2.pairs, "bali_env_pool2"
    )
    grn_summary["bali_env_pool2"]["diagnostics_strata"] = co_bali_pool2.diagnostics["strata"]
    grn_summary["bali_env_pool2_vs_block_corr"] = {
        col: round(_corr_pair(bali_pool2_diff, bali_block_diff, col), 4)
        for col in ("diff_r_obs", "diff_r_A", "diff_r_C", "diff_r_Delta")
    }
    grn_summary["papuan_elev_block"] = _grn_metrics(
        pap_block_diff, co_pap_block.pairs, "papuan_elev_block"
    )
    grn_summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(
        f"[GRN] All co-expression analyses completed in {grn_summary['elapsed_sec']}s",
        flush=True,
    )
    return grn_summary


def main() -> None:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== Indonesia PBMC braidlet {bl.__version__} analysis -> {OUT_DIR} ===", flush=True)

    adata, cohort_info = load_clean_cohort(INPUT_H5AD)
    retention_info = compute_retention_and_metadata(adata, OUT_DIR)
    decomp_info = run_unsupervised_and_curated(adata, OUT_DIR)
    deda_info = run_standard_deda(adata, OUT_DIR)
    grn_info = run_grn_coexpression(adata, OUT_DIR)

    summary = {
        "braidlet_version": bl.__version__,
        "seed": SEED,
        "cohort": cohort_info,
        "retention": retention_info,
        "decomposition": decomp_info,
        "standard_deda": deda_info,
        "grn_coexpression": grn_info,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "peak_rss_gb": round(_peak_rss_gb(), 3),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(
        f"=== DONE in {summary['total_elapsed_sec']}s "
        f"(peak RSS {summary['peak_rss_gb']:.2f} GB) -> {OUT_DIR / 'summary.json'} ===",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
