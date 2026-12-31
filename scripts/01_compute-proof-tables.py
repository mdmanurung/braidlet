#!/usr/bin/env python3
"""Compute exact braidlet 0.9.0 source tables for the 5 Stephenson 2021 proof figures.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      scripts/01_compute-proof-tables.py runs/proof_figures/tables

Inputs:
  data/stephenson_2021_clean.h5ad          57,146 cells x 16,299 genes, 113 donors
  scripts/stephenson_coarse_identities.json 6 PBMC lineages -> 4 coarse lineages

Outputs (in <out_dir>):
  fig1_donor_severity.csv, fig1_severity_slopes.csv
  fig2_paired_donors.csv, fig2_paired_deltas.csv, fig2_paired_da.csv, fig2_paired_contrast.csv
  fig3_components.csv, fig3_p4_donor_coupling.csv, fig3_p4_null_deltas.csv
  fig4_sentinel_matrices.csv, fig4_covid_pairs.csv, fig4_longitudinal_grn.csv
  fig5_resolution_compare.csv, fig5_sparsity_matrix.csv, fig5_retention_curve.csv,
  fig5_fine42_vanderweele.csv, meta_summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats as sps

import braidlet as bl
from braidlet.stats import decompose, fraction_covariance
from braidlet.uncertainty import _build_perm_blocks, _draw_permutation

# Parameters -------------------------------------------------------------------
SEED = 0  # fixed seed across all permutations, wild-cluster draws, and discovery
N_PERM_CONTRAST = 999  # wild-cluster bootstrap draws for severity & fine42 contrasts
N_PERM_LONG = 499  # Webb-6 draws for n=10 paired longitudinal LMM
N_PERM_DELTA = 999  # Site-blocked pairing permutations for P4 null calibration
N_PERM_GRN = 199  # Site-blocked permutations for bilinear GRN Delta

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
}

GRN_47 = [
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
    "IFITM1",
    "IFITM3",
    "XAF1",
    "S100A8",
    "S100A9",
    "S100A12",
    "LYZ",
    "CD14",
    "VCAN",
    "FCGR1A",
    "CD68",
    "CD3D",
    "CD3E",
    "CD4",
    "IL7R",
    "CCR7",
    "CD8A",
    "CD8B",
    "NKG7",
    "GNLY",
    "GZMB",
    "GZMH",
    "PRF1",
    "CST7",
    "CCL5",
    "MS4A1",
    "CD79A",
    "CD79B",
    "MZB1",
    "JCHAIN",
    "IGKC",
    "FOS",
    "JUN",
    "JUNB",
    "NFKBIA",
    "TNFAIP3",
]

SENTINEL_GENES = [
    "CD3D",
    "CD3E",
    "MS4A1",
    "CD79A",
    "S100A8",
    "S100A9",
    "NKG7",
    "GNLY",
    "STAT1",
    "IRF7",
    "ISG15",
    "IFI6",
    "FOS",
    "JUNB",
    "NFKBIA",
    "TNFAIP3",
]

LONG_GRN_GENES = [
    "STAT1",
    "IRF7",
    "ISG15",
    "IFI6",
    "IFIT3",
    "MX1",
    "OAS1",
    "IFITM3",
    "S100A8",
    "S100A9",
    "LYZ",
    "CD14",
    "CD3D",
    "CD3E",
    "NKG7",
    "GNLY",
    "MS4A1",
    "CD79A",
    "FOS",
    "JUNB",
    "NFKBIA",
    "TNFAIP3",
]


def _add_t_ci(df: pd.DataFrame, est_col: str, se_col: str, dof: float) -> pd.DataFrame:
    t_crit = float(sps.t.ppf(0.975, max(dof, 1.0)))
    df[f"{est_col}_low"] = df[est_col] - t_crit * df[se_col]
    df[f"{est_col}_high"] = df[est_col] + t_crit * df[se_col]
    return df


def compute_fig1(st: ad.AnnData, out_dir: Path) -> dict:
    """Figure 1: Continuous clinical severity slope (0=Healthy -> 5=Critical, 113 donors)."""
    t0 = time.perf_counter()
    sev_num = st.obs["Status_on_day_collection_summary"].astype(str).map(SEVERITY_MAP)
    ok = sev_num.notna().to_numpy()
    st_s = st[ok].copy()
    scores, sig_names = bl.tl.score_gene_sets(st_s.X, st_s.var_names, SIG_SETS)

    donors = st_s.obs["patient_id"].astype(str).to_numpy()
    lineage = st_s.obs["pbmc_lineage"].astype(str).to_numpy()
    d_meta = (
        st_s.obs[["patient_id", "Site", "sex", "Status_on_day_collection_summary"]]
        .drop_duplicates("patient_id")
        .rename(columns={"Status_on_day_collection_summary": "severity_label"})
        .set_index("patient_id")
    )
    d_meta["severity_num"] = d_meta["severity_label"].astype(str).map(SEVERITY_MAP).astype(float)

    # Donor-level bulk scores, NK+CD8 proportion, and within-(NK+CD8) cytotoxic score.
    cell_df = pd.DataFrame(scores, columns=sig_names)
    cell_df["patient_id"] = donors
    cell_df["lineage"] = lineage
    cell_df["is_nk_cd8"] = np.isin(lineage, ["NK", "CD8_T"])

    bulk_by_d = cell_df.groupby("patient_id", observed=True)[sig_names].mean()
    nk_cd8_frac = cell_df.groupby("patient_id", observed=True)["is_nk_cd8"].mean() * 100.0
    nk_cd8_n = cell_df.groupby("patient_id", observed=True)["is_nk_cd8"].sum()
    cyto_in_nk_cd8 = (
        cell_df[cell_df["is_nk_cd8"]].groupby("patient_id", observed=True)["Cytotoxic"].mean()
    )

    donor_tbl = d_meta.join(bulk_by_d, how="inner")
    donor_tbl["nk_cd8_pct"] = nk_cd8_frac.reindex(donor_tbl.index)
    donor_tbl["nk_cd8_n_cells"] = nk_cd8_n.reindex(donor_tbl.index).fillna(0).astype(int)
    donor_tbl["within_nk_cd8_cytotoxic"] = cyto_in_nk_cd8.reindex(donor_tbl.index)
    donor_tbl = donor_tbl.reset_index()
    donor_tbl.to_csv(out_dir / "fig1_donor_severity.csv", index=False)

    # Covariate-adjusted continuous severity contrast (Site + sex, 999 wild-cluster draws).
    c_sev = bl.contrast(
        scores,
        donors,
        lineage,
        d_meta["severity_num"],
        covariates=d_meta[["Site", "sex"]],
        names=sig_names,
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    split = c_sev.split.copy()
    dof = float(len(d_meta) - 1)
    for col in ("total", "composition", "activity"):
        split = _add_t_ci(split, col, f"{col}_se", dof)
    split.to_csv(out_dir / "fig1_severity_slopes.csv", index=False)

    # Categorical severity sensitivity (each COVID severity vs Healthy, Site + sex adjusted).
    cat_frames = []
    for sev_lbl in ("Asymptomatic", "Mild", "Moderate", "Severe", "Critical"):
        sel_cat = np.isin(
            st_s.obs["Status_on_day_collection_summary"].astype(str).to_numpy(),
            ["Healthy", sev_lbl],
        )
        d_sub = d_meta[d_meta["severity_label"].isin(["Healthy", sev_lbl])].copy()
        c_cat = bl.contrast(
            scores[sel_cat],
            donors[sel_cat],
            lineage[sel_cat],
            d_sub["severity_label"].astype(str),
            covariates=d_sub[["Site", "sex"]],
            names=sig_names,
            contrast_groups=("Healthy", sev_lbl),
            n_permutations=N_PERM_CONTRAST,
            seed=SEED,
        )
        cat_sp = c_cat.split.copy()
        cat_sp.insert(0, "severity_level", sev_lbl)
        cat_sp["n_healthy"] = int((d_sub["severity_label"] == "Healthy").sum())
        cat_sp["n_level"] = int((d_sub["severity_label"] == sev_lbl).sum())
        cat_frames.append(cat_sp)
    pd.concat(cat_frames, ignore_index=True).to_csv(
        out_dir / "fig1_severity_categorical.csv", index=False
    )
    dt = time.perf_counter() - t0
    print(f"[Fig 1] Computed in {dt:.1f}s ({len(donor_tbl)} donors)")
    return {"fig1_n_donors": int(len(donor_tbl)), "fig1_inference": c_sev.diagnostics["inference"]}


def compute_fig2(st: ad.AnnData, out_dir: Path) -> tuple[ad.AnnData, dict]:
    """Figure 2: Real paired longitudinal D0 Acute vs D28 Convalescent (10 paired patients)."""
    t0 = time.perf_counter()
    per_p = st.obs.groupby("patient_id", observed=True)["Collection_Day"].nunique()
    paired_ids = sorted(per_p[per_p > 1].index.astype(str).tolist())
    st_long = st[st.obs["patient_id"].astype(str).isin(paired_ids)].copy()
    st_long.obs["patient_visit"] = (
        st_long.obs["patient_id"].astype(str) + "_" + st_long.obs["Collection_Day"].astype(str)
    )

    res_long = bl.analyse(
        st_long,
        donor_key="patient_id",
        sample_key="patient_visit",
        stratum_key="Collection_Day",
        identity_key="pbmc_lineage",
        rare_identity_strategy="shrink",
        n_programmes=3,
        n_genes=1500,
        baselines=True,
        contrast_groups=("D0", "D28"),
        n_permutations=N_PERM_LONG,
        seed=SEED,
    )

    # Extract per-(patient, visit) programme scores and lineage percentages.
    donors_wide = (
        res_long.donors.pivot(index="donor", columns="programme", values="observed")
        .reset_index()
        .rename(columns={"donor": "patient_visit"})
    )
    visit_meta = (
        st_long.obs[["patient_visit", "patient_id", "Collection_Day"]]
        .drop_duplicates("patient_visit")
        .rename(columns={"Collection_Day": "visit"})
    )
    lin_counts = pd.crosstab(st_long.obs["patient_visit"], st_long.obs["pbmc_lineage"])
    lin_pct = lin_counts.div(lin_counts.sum(axis=1), axis=0) * 100.0
    lin_pct["nk_cd8_pct"] = lin_pct["NK"] + lin_pct["CD8_T"]
    lin_pct = lin_pct.reset_index()

    paired_df = visit_meta.merge(
        donors_wide, on="patient_visit", how="inner", validate="1:1"
    ).merge(lin_pct, on="patient_visit", how="inner", validate="1:1")
    paired_df.to_csv(out_dir / "fig2_paired_donors.csv", index=False)

    # Per-patient paired deltas (D28 - D0).
    d0 = paired_df[paired_df["visit"] == "D0"].set_index("patient_id")
    d28 = paired_df[paired_df["visit"] == "D28"].set_index("patient_id").reindex(d0.index)
    deltas = pd.DataFrame(
        {
            "patient_id": d0.index,
            "delta_P1": (d28["P1"] - d0["P1"]).to_numpy(float),
            "delta_P3": (d28["P3"] - d0["P3"]).to_numpy(float),
            "delta_nk_cd8_pct": (d28["nk_cd8_pct"] - d0["nk_cd8_pct"]).to_numpy(float),
            "delta_myeloid_pct": (d28["Myeloid"] - d0["Myeloid"]).to_numpy(float),
        }
    )
    deltas.to_csv(out_dir / "fig2_paired_deltas.csv", index=False)

    res_long.da.to_csv(out_dir / "fig2_paired_da.csv", index=False)

    summ_genes = res_long.summary()[["programme", "top_genes"]].drop_duplicates("programme")
    split = res_long.contrast.split.merge(summ_genes, on="programme", how="left", validate="m:1")
    dof = float(res_long.contrast.diagnostics["n_subjects"] - 1)
    for col in ("total", "direct_ref", "indirect_ref", "interaction_shift"):
        split = _add_t_ci(split, col, f"{col}_se", dof)
    split.to_csv(out_dir / "fig2_paired_contrast.csv", index=False)

    dt = time.perf_counter() - t0
    print(f"[Fig 2] Computed in {dt:.1f}s ({len(paired_ids)} paired patients)")
    return st_long, {
        "fig2_n_patients": len(paired_ids),
        "fig2_model": res_long.contrast.diagnostics["model"],
        "fig2_inference": res_long.contrast.diagnostics["inference"],
    }


def compute_fig3_and_5a(
    st: ad.AnnData, coarse_map: dict[str, str], out_dir: Path, *, force: bool = False
) -> tuple:
    """Figure 3 (variance coupling + P4 null) and coarse/lineage resolution baseline for Fig 5a."""
    t0 = time.perf_counter()
    cache_dir = out_dir / "_res_coarse"
    if (
        not force
        and (cache_dir / "profiles.csv").exists()
        and (cache_dir / "contrast" / "contrast_split.csv").exists()
    ):
        print("[Fig 3] Reusing cached _res_coarse outputs")
        prof_all = pd.read_csv(cache_dir / "profiles.csv")
        coarse_split = pd.read_csv(cache_dir / "contrast" / "contrast_split.csv")
    else:
        res_coarse = bl.analyse(
            st,
            donor_key="patient_id",
            stratum_key="Status",
            identity_key="pbmc_lineage",
            batch_key="Site",
            covariate_keys=["Site", "sex"],
            coarse_identities=coarse_map,
            n_permutations=N_PERM_DELTA,
            seed=SEED,
        )
        res_coarse.write(cache_dir, overwrite=True)
        summ = res_coarse.summary()[
            ["stratum", "programme", "top_genes", "reproducibility", "technical_flag"]
        ]
        comp = res_coarse.components.merge(
            summ, on=["stratum", "programme"], how="left", validate="1:1"
        )
        comp.to_csv(out_dir / "fig3_components.csv", index=False)
        if res_coarse.batch_sensitivity is not None:
            res_coarse.batch_sensitivity.to_csv(
                out_dir / "fig3_coarse_batch_sensitivity.csv", index=False
            )
        if res_coarse.programme_checks is not None:
            res_coarse.programme_checks.to_csv(out_dir / "fig3_programme_checks.csv", index=False)
        prof_all = res_coarse.profiles
        coarse_split = res_coarse.contrast.split

    # Exact donor-level composition vs activity coordinates for P4 in Covid (n=85 retained).
    prof = prof_all[
        (prof_all["stratum"] == "Covid")
        & (prof_all["programme"] == "P4")
        & (prof_all["included"].astype(bool))
    ].copy()
    d_ids = np.sort(prof["donor"].astype(str).unique())
    k_ids = np.sort(prof["identity"].astype(str).unique())
    p_mat = (
        prof.pivot(index="donor", columns="identity", values="fraction")
        .loc[d_ids, k_ids]
        .to_numpy(float)
    )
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
    fc_mat = fraction_covariance(n_mat)

    p_bar = p_mat.mean(axis=0)
    m_bar = m_mat.mean(axis=0)
    comp_coord = (p_mat - p_bar[None, :]) @ m_bar
    act_coord = (m_mat - m_bar[None, :]) @ p_bar
    obs_y = (p_mat * m_mat).sum(axis=1)

    site_map = (
        st.obs[["patient_id", "Site"]]
        .drop_duplicates("patient_id")
        .set_index("patient_id")["Site"]
        .astype(str)
    )
    nk_cd8_idx = [i for i, k in enumerate(k_ids) if k in ("NK", "CD8_T")]
    coupling_df = pd.DataFrame(
        {
            "patient_id": d_ids,
            "Site": site_map.reindex(d_ids).to_numpy(),
            "comp_component": comp_coord,
            "act_component": act_coord,
            "observed_score": obs_y,
            "nk_cd8_pct": p_mat[:, nk_cd8_idx].sum(axis=1) * 100.0,
        }
    )
    coupling_df.to_csv(out_dir / "fig3_p4_donor_coupling.csv", index=False)

    # Exact Site-blocked 999-draw null permutation distribution for P4 Delta in Covid.
    batches = site_map.reindex(d_ids).to_numpy()
    base_dec = decompose(p_mat, m_mat[:, :, None], v_mat[:, :, None], fraction_cov=fc_mat)
    obs_delta = float(base_dec["delta"][0])
    mode, blocks = _build_perm_blocks(len(d_ids), batches=batches, subjects=None)
    rng = np.random.default_rng(SEED)
    row_idx = np.arange(len(d_ids))
    null_deltas = np.empty(N_PERM_DELTA, dtype=np.float64)
    for it in range(N_PERM_DELTA):
        perm = _draw_permutation(row_idx, mode, blocks, rng)
        est = decompose(
            p_mat[perm], m_mat[:, :, None], v_mat[:, :, None], fraction_cov=fc_mat[perm]
        )
        null_deltas[it] = float(est["delta"][0])
    null_mean = float(null_deltas.mean())
    perm_p = float(
        (np.sum(np.abs(null_deltas - null_mean) >= abs(obs_delta - null_mean) - 1e-12) + 1)
        / (N_PERM_DELTA + 1)
    )
    pd.DataFrame(
        {
            "draw": np.arange(1, N_PERM_DELTA + 1),
            "null_delta": null_deltas,
            "observed_delta": obs_delta,
            "perm_p": perm_p,
        }
    ).to_csv(out_dir / "fig3_p4_null_deltas.csv", index=False)

    dt = time.perf_counter() - t0
    print(f"[Fig 3] Computed in {dt:.1f}s (P4 obs_delta={obs_delta:.3f}, perm_p={perm_p:.4f})")
    return coarse_split, {"fig3_p4_obs_delta": obs_delta, "fig3_p4_perm_p": perm_p}


def compute_fig4(st: ad.AnnData, st_long: ad.AnnData, out_dir: Path) -> dict:
    """Figure 4: 45-gene GRN co-expression decomposition + paired D0->D28 longitudinal GRN."""
    t0 = time.perf_counter()
    genes_45 = [g for g in GRN_47 if g in st.var_names]
    co_all = bl.coexpression(
        st,
        features=genes_45,
        donor_key="patient_id",
        stratum_key="Status",
        identity_key="pbmc_lineage",
        batch_key="Site",
        batch_mode="pool",
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    covid_pairs = co_all.pairs[co_all.pairs["stratum"] == "Covid"].copy()
    covid_pairs.to_csv(out_dir / "fig4_covid_pairs.csv", index=False)

    # Extract sentinel 16x16 matrices in Covid (r_obs, r_C, r_A, r_Delta).
    sent = [g for g in SENTINEL_GENES if g in genes_45]
    mats = co_all.matrices["Covid"]
    rows = []
    for gi, ga in enumerate(sent):
        for hi, gb in enumerate(sent):
            rows.append(
                {
                    "gene_a": ga,
                    "gene_b": gb,
                    "idx_a": gi,
                    "idx_b": hi,
                    "r_obs": float(mats["r_obs"].loc[ga, gb]),
                    "r_C": float(mats["r_C"].loc[ga, gb]),
                    "r_A": float(mats["r_A"].loc[ga, gb]),
                    "r_Delta": float(mats["r_Delta"].loc[ga, gb]),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "fig4_sentinel_matrices.csv", index=False)

    # Paired longitudinal D0 -> D28 GRN rewiring (22 genes).
    lg = [g for g in LONG_GRN_GENES if g in st_long.var_names]
    co_long = bl.coexpression(
        st_long,
        features=lg,
        donor_key="patient_id",
        sample_key="patient_visit",
        stratum_key="Collection_Day",
        identity_key="pbmc_lineage",
        eb_shrink=True,
        contrast_groups=("D0", "D28"),
        n_permutations=N_PERM_GRN,
        seed=SEED,
    )
    co_long.differential.to_csv(out_dir / "fig4_longitudinal_grn.csv", index=False)
    dt = time.perf_counter() - t0
    print(f"[Fig 4] Computed in {dt:.1f}s ({len(genes_45)} genes, {len(covid_pairs)} Covid pairs)")
    return {"fig4_n_genes": len(genes_45), "fig4_n_covid_pairs": int(len(covid_pairs))}


def compute_fig5(
    st: ad.AnnData, coarse_split: pd.DataFrame, coarse_map: dict[str, str], out_dir: Path
) -> dict:
    """Figure 5: Resolution artifacts (4 vs 6 vs 42), 42-subtype sparsity, and EB recovery."""
    t0 = time.perf_counter()
    # 5a: Resolution comparison for unsupervised P1, P2, P4 (6 lineages vs 4 coarse)
    #     AND curated signatures across 4 coarse -> 6 lineages -> 42 fine subtypes.
    unsup_rows = []
    for _, r in coarse_split.iterrows():
        if str(r["programme"]) in ("P1", "P2", "P4"):
            unsup_rows.append(
                {
                    "panel_group": "Unsupervised programmes",
                    "feature": str(r["programme"]),
                    "granularity": "6 lineages" if r["resolution"] == "identity" else "4 coarse",
                    "n_identities": 6 if r["resolution"] == "identity" else 4,
                    "composition_share": float(r["composition_share"]),
                    "total": float(r["total"]),
                    "direct_ref": float(r["direct_ref"]),
                    "indirect_ref": float(r["indirect_ref"]),
                    "interaction_shift": float(r["interaction_shift"]),
                }
            )

    # Fine 42 subtypes (author_cell_type) with within-stratum EB shrinkage on curated signatures.
    fine_to_lineage = (
        st.obs[["author_cell_type", "pbmc_lineage"]]
        .drop_duplicates("author_cell_type")
        .set_index("author_cell_type")["pbmc_lineage"]
        .astype(str)
        .to_dict()
    )
    res_fine42 = bl.analyse(
        st,
        donor_key="patient_id",
        stratum_key="Status",
        identity_key="author_cell_type",
        batch_key="Site",
        covariate_keys=["Site", "sex"],
        coarse_identities=fine_to_lineage,
        rare_identity_strategy="shrink",
        gene_sets=SIG_SETS,
        contrast_groups=("Healthy", "Covid"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    # Also run curated signatures on 6 lineages + 4 coarse for 4 -> 6 -> 42 slopegraph.
    res_sig6 = bl.analyse(
        st,
        donor_key="patient_id",
        stratum_key="Status",
        identity_key="pbmc_lineage",
        batch_key="Site",
        covariate_keys=["Site", "sex"],
        coarse_identities=coarse_map,
        rare_identity_strategy="shrink",
        gene_sets=SIG_SETS,
        contrast_groups=("Healthy", "Covid"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )

    sig_rows = []
    for _, r in res_sig6.contrast.split.iterrows():
        sig_rows.append(
            {
                "panel_group": "Curated signatures",
                "feature": str(r["programme"]),
                "granularity": "6 lineages" if r["resolution"] == "identity" else "4 coarse",
                "n_identities": 6 if r["resolution"] == "identity" else 4,
                "composition_share": float(r["composition_share"]),
                "total": float(r["total"]),
                "direct_ref": float(r["direct_ref"]),
                "indirect_ref": float(r["indirect_ref"]),
                "interaction_shift": float(r["interaction_shift"]),
            }
        )
    for _, r in res_fine42.contrast.split[
        res_fine42.contrast.split["resolution"] == "identity"
    ].iterrows():
        sig_rows.append(
            {
                "panel_group": "Curated signatures",
                "feature": str(r["programme"]),
                "granularity": "42 subtypes (EB)",
                "n_identities": 42,
                "composition_share": float(r["composition_share"]),
                "total": float(r["total"]),
                "direct_ref": float(r["direct_ref"]),
                "indirect_ref": float(r["indirect_ref"]),
                "interaction_shift": float(r["interaction_shift"]),
            }
        )
    pd.DataFrame(unsup_rows + sig_rows).to_csv(out_dir / "fig5_resolution_compare.csv", index=False)
    res_fine42.components.to_csv(out_dir / "fig5_fine42_components.csv", index=False)
    if res_fine42.batch_sensitivity is not None:
        res_fine42.batch_sensitivity.to_csv(
            out_dir / "fig5_fine42_batch_sensitivity.csv", index=False
        )

    # 5b: Structural-zero sparsity matrix (113 donors x 42 subtypes) + retention curves.
    ct42 = pd.crosstab(st.obs["patient_id"].astype(str), st.obs["author_cell_type"].astype(str))
    status_s = (
        st.obs[["patient_id", "Status"]]
        .drop_duplicates("patient_id")
        .set_index("patient_id")["Status"]
        .astype(str)
        .reindex(ct42.index)
    )
    # Order donors by Status (Healthy then Covid) and present count; subtypes by prevalence.
    donor_ord = pd.DataFrame(
        {
            "patient_id": ct42.index,
            "Status": status_s.to_numpy(),
            "n_present": (ct42 >= 2).sum(axis=1).to_numpy(),
        }
    ).sort_values(["Status", "n_present"], ascending=[False, False])
    sub_ord = (ct42 >= 2).mean(axis=0).sort_values(ascending=False).index.tolist()
    ct_long = (
        ct42.loc[donor_ord["patient_id"], sub_ord]
        .reset_index()
        .melt(id_vars="patient_id", var_name="subtype", value_name="n_cells")
        .merge(donor_ord, on="patient_id", how="left", validate="m:1")
    )
    ct_long["status_cell"] = np.where(
        ct_long["n_cells"] >= 2, "Observed (>=2 cells)", "Sparse (<2 cells)"
    )
    ct_long["donor_rank"] = ct_long["patient_id"].map(
        {d: i for i, d in enumerate(donor_ord["patient_id"])}
    )
    ct_long["subtype_rank"] = ct_long["subtype"].map({s: i for i, s in enumerate(sub_ord)})
    ct_long.to_csv(out_dir / "fig5_sparsity_matrix.csv", index=False)

    ct6 = pd.crosstab(st.obs["patient_id"].astype(str), st.obs["pbmc_lineage"].astype(str))
    ret_rows = []
    for thr in (1, 2, 5, 10, 20):
        ret_rows.append(
            {
                "min_cells": thr,
                "strategy": "42 subtypes: EB shrink",
                "n_retained": int((ct42.sum(axis=1) >= max(thr, 2)).sum()),
                "pct_retained": float((ct42.sum(axis=1) >= max(thr, 2)).mean() * 100.0),
            }
        )
        ret_rows.append(
            {
                "min_cells": thr,
                "strategy": "42 subtypes: drop_donors",
                "n_retained": int((ct42 >= thr).all(axis=1).sum()),
                "pct_retained": float((ct42 >= thr).all(axis=1).mean() * 100.0),
            }
        )
        ret_rows.append(
            {
                "min_cells": thr,
                "strategy": "6 lineages: drop_donors",
                "n_retained": int((ct6 >= thr).all(axis=1).sum()),
                "pct_retained": float((ct6 >= thr).all(axis=1).mean() * 100.0),
            }
        )
    pd.DataFrame(ret_rows).to_csv(out_dir / "fig5_retention_curve.csv", index=False)

    # 5c: Fine 42-subtype Kitagawa-Oaxaca split (Covid - Healthy, Site+sex adjusted).
    f42_split = res_fine42.contrast.split[
        res_fine42.contrast.split["resolution"] == "identity"
    ].copy()
    dof = float(res_fine42.diagnostics["retained"] - 1)
    for col in ("total", "direct_ref", "indirect_ref", "interaction_shift"):
        f42_split = _add_t_ci(f42_split, col, f"{col}_se", dof)
    f42_split.to_csv(out_dir / "fig5_fine42_vanderweele.csv", index=False)

    dt = time.perf_counter() - t0
    n_ret = res_fine42.diagnostics["retained"]
    n_tot = res_fine42.diagnostics["donors"]
    print(f"[Fig 5] Computed in {dt:.1f}s (42-subtype EB retained={n_ret}/{n_tot})")
    return {
        "fig5_42_retained_eb": int(res_fine42.diagnostics["retained"]),
        "fig5_42_retained_drop": int((ct42 >= 2).all(axis=1).sum()),
        "fig5_42_sparse_pct": float((ct42 < 2).to_numpy().mean() * 100.0),
    }


def compute_tms_spleen(out_dir: Path) -> dict:
    """Backed HDF5 Tabula Muris Senis Mouse Spleen validation (3,619 cells, 13 mice)."""
    tms_path = Path("data/tms_spleen_clean.h5ad")
    if not tms_path.exists():
        return {"tms_skipped": True}
    t0 = time.perf_counter()
    tms = ad.read_h5ad(tms_path, backed="r")
    try:
        res_tms = bl.analyse(
            tms,
            donor_key="mouse_id",
            identity_key="lineage",
            stratum_key="age_group",
            covariate_keys=["sex"],
            contrast_groups=("young", "old"),
            n_programmes=3,
            n_genes=1500,
            min_donors=4,
            species="mouse",
            size_factors="scran",
            n_permutations=199,
            seed=SEED,
        )
        # Continuous age slope across 3 / 18 / 24 months
        obs_tms = tms.obs.copy()
        obs_tms["age_months"] = obs_tms["age"].astype(str).str.rstrip("m").astype(float)
        meta_m = obs_tms.groupby("mouse_id", observed=True)[["age_months", "sex"]].first()
        tms_scores = res_tms.programmes.score(
            tms.X,
            tms.var_names.to_numpy(),
            identities=obs_tms["lineage"].to_numpy(),
        )
        con_age = bl.contrast(
            tms_scores,
            donors=obs_tms["mouse_id"],
            identities=obs_tms["lineage"],
            groups=meta_m["age_months"],
            covariates=meta_m[["sex"]],
            names=res_tms.components["programme"].unique().tolist(),
            exposure_type="continuous",
            n_permutations=199,
            seed=SEED,
        )
        n_cells, n_genes = tms.shape
    finally:
        tms.file.close()

    res_tms.components.to_csv(out_dir / "tms_components.csv", index=False)
    res_tms.contrast.split.to_csv(out_dir / "tms_age_group_contrast.csv", index=False)
    con_age.split.to_csv(out_dir / "tms_age_months_slope.csv", index=False)
    dt = time.perf_counter() - t0
    tms_meta = {
        "tms_cells": int(n_cells),
        "tms_genes": int(n_genes),
        "tms_mice_retained": int(res_tms.diagnostics["retained"]),
        "tms_elapsed_sec": round(dt, 2),
    }
    (out_dir / "tms_spleen_summary.json").write_text(json.dumps(tms_meta, indent=2) + "\n")
    print(f"[TMS] Backed scran spleen run computed in {dt:.1f}s -> {out_dir}")
    return tms_meta


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    if len(args) != 1:
        raise SystemExit("Usage: 01_compute-proof-tables.py [--force] <out_dir>")
    out_dir = Path(args[0])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    st = ad.read_h5ad("data/stephenson_2021_clean.h5ad")
    coarse_map = json.loads(Path("scripts/stephenson_coarse_identities.json").read_text())

    meta = {"braidlet_version": bl.__version__, "seed": SEED, "force": force}
    if (
        not force
        and (out_dir / "fig1_donor_severity.csv").exists()
        and (out_dir / "fig1_severity_slopes.csv").exists()
        and (out_dir / "fig1_severity_categorical.csv").exists()
    ):
        print("[Fig 1] Using cached tables")
    else:
        meta.update(compute_fig1(st, out_dir))

    per_p = st.obs.groupby("patient_id", observed=True)["Collection_Day"].nunique()
    paired_ids = sorted(per_p[per_p > 1].index.astype(str).tolist())
    st_long = st[st.obs["patient_id"].astype(str).isin(paired_ids)].copy()
    st_long.obs["patient_visit"] = (
        st_long.obs["patient_id"].astype(str) + "_" + st_long.obs["Collection_Day"].astype(str)
    )
    if not force and all(
        (out_dir / f).exists()
        for f in (
            "fig2_paired_donors.csv",
            "fig2_paired_deltas.csv",
            "fig2_paired_da.csv",
            "fig2_paired_contrast.csv",
        )
    ):
        print("[Fig 2] Using cached tables")
    else:
        st_long, m2 = compute_fig2(st, out_dir)
        meta.update(m2)

    coarse_split, m3 = compute_fig3_and_5a(st, coarse_map, out_dir, force=force)
    meta.update(m3)
    meta.update(compute_fig4(st, st_long, out_dir))
    meta.update(compute_fig5(st, coarse_split, coarse_map, out_dir))
    meta.update(compute_tms_spleen(out_dir))
    meta["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    (out_dir / "meta_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ALL PROOF TABLES COMPUTED in {meta['elapsed_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
