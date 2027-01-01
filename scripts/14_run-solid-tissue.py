#!/usr/bin/env python3
"""Human Lung Cell Atlas (HLCA) Core solid-tissue validation (braidlet v1.0.0).

Purpose:
  Stream the official CZ CELLxGENE Human Lung Cell Atlas (HLCA) Core reference
  (Sikkema et al. 2023, Nature Medicine; dataset 066943a2-fdac-4b29-b348-40cede398e4e,
  collection 6f6d381a-7701-4781-935c-db10d30de293; 584,944 cells, 107 donors / 166
  samples, 14 datasets across 11 studies and 6 dissociation protocols, 5 nested
  ontology tiers ann_level_1 -> ann_level_5 with 4 -> 11 -> 27 -> 51 -> 61 nodes,
  418,277 trailing 'None' annotations, and 3 synthesized Parent::unspecified leaves)
  directly from backed='r' raw.X integer UMI counts using braidlet v1.0.0 Tree-BHDM:
    1. Multi-tier tier-invariant variance partitioning across ALL 5 ontology tiers
       with genuine REML (1|dataset) and (1|study) BLUP batch_mode='adjust' on
       independent donors (N=107 full atlas; N=66 lung parenchyma only to isolate
       pure technical batch/dissociation variance from anatomical region) across
       9 curated solid-tissue signatures and 6 unsupervised programmes.
    2. Covariate-adjusted biological contrasts + exact 5-tier bottom-up telescoping
       with (1|donor_id) Matrix Tree-BP across multi-region donors and adaptive
       frontier F (+ P::other pooling when triggered):
         - Proximal-to-distal respiratory axis (anatomical_region_ccf_score)
         - Paired airway vs nose & parenchyma vs airway tissue contrasts
         - Smoking (ever vs never; active vs never; full atlas & lung parenchyma)
         - Continuous respiratory aging (age per decade) & sex (male vs female)
    3. Non-destructive chunked Mode D kNN annotation audits on HLCA's official
       584,944-cell scANVI connectivity graph (obsp['connectivities']) + solid-tissue
       ambient-RNA spillover and dissociation-protocol Stress_IEG QC tables.
    4. Offline detached model bundles saved under <out_dir>/*_fit.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      scripts/14_run-solid-tissue.py runs/v1_solid_tissue --jobs 5
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import braidlet as bl
from braidlet._core import BackedRowView

# Parameters -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_H5AD = REPO_ROOT / "data" / "atlases" / "hlca_core.h5ad"
SEED = 0
N_PROG = 6
N_GENES = 2000
N_PERM_VAR = 199
N_PERM_CONTRAST = 499
CHUNK_SIZE = 16_384

SMOKING_EVER_MAP: dict[str, str] = {
    "never": "never",
    "former": "ever",
    "active": "ever",
}
DISSOCIATION_CLASS_MAP: dict[str, str] = {
    "Cold protease 1h": "cold_protease",
    "Cold protease overnight": "cold_protease",
    "Collagenase + Elastase + DNAse": "warm_enzymatic",
    "Collagenase A + DNAse": "warm_enzymatic",
    "Collagenase D + DNAse": "warm_enzymatic",
    "Dispase + collagenase": "warm_enzymatic",
}

TIER_COLS: list[str] = [
    "ann_level_1",
    "ann_level_2",
    "ann_level_3",
    "ann_level_4",
    "ann_level_5",
]

# 9 curated solid-tissue signatures covering all 4 compartments (Epithelial,
# Immune, Endothelial, Stroma), cross-atlas PBMC anchors, smoking xenobiotic
# response, alveolar surfactant (ambient-RNA probe), and dissociation IEG stress.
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
    "Myeloid_Alarmin": [
        "S100A8",
        "S100A9",
        "S100A12",
        "LYZ",
        "VCAN",
        "FCGR1A",
        "CD14",
    ],
    "Cytotoxic": [
        "NKG7",
        "GNLY",
        "GZMB",
        "GZMH",
        "PRF1",
        "CST7",
        "CCL5",
    ],
    "Epithelial_Secretory": [
        "SCGB1A1",
        "SCGB3A1",
        "MUC5B",
        "MUC5AC",
        "SLPI",
        "WFDC2",
        "PIGR",
        "TFF3",
        "BPIFB1",
        "LTF",
    ],
    "Alveolar_Surfactant": [
        "SFTPC",
        "SFTPB",
        "SFTPA1",
        "SFTPA2",
        "SFTPD",
        "NAPSA",
        "PGC",
        "SLC34A2",
        "ABCA3",
    ],
    "Fibroblast_ECM": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "DCN",
        "LUM",
        "MFAP4",
        "FBLN1",
        "PDGFRA",
        "ACTA2",
        "TAGLN",
    ],
    "Endothelial_Vascular": [
        "PECAM1",
        "VWF",
        "CLDN5",
        "RAMP2",
        "GNG11",
        "CDH5",
        "CAV1",
        "ENG",
        "CALCRL",
        "SPARCL1",
    ],
    "Xenobiotic_Detox": [
        "CYP1B1",
        "CYP1A1",
        "AHRR",
        "AKR1C1",
        "AKR1C2",
        "AKR1C3",
        "NQO1",
        "ALDH3A1",
        "GPX2",
        "GCLM",
    ],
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
}


class _BackedRawFacade:
    """Zero-copy backed AnnData facade pointing X directly to HDF5 raw.X or BackedRowView."""

    def __init__(self, x_mat, obs: pd.DataFrame, var: pd.DataFrame) -> None:
        self.X = x_mat
        self.obs = obs
        self.var = var
        self.var_names = var.index
        self.layers: dict = {}
        self.obsm: dict = {}
        self.obsp: dict = {}
        self.raw = None
        self.n_obs = int(len(obs))
        self.n_vars = int(len(var))


def _peak_rss_gib() -> float:
    self_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_kb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return max(self_kb, child_kb) / (1024.0 * 1024.0)


def _self_rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _max_tier_v_obs_diff(vdf: pd.DataFrame) -> float:
    """Maximum |max_tier(V_obs) - min_tier(V_obs)| across all (stratum, feature) groups."""
    diffs = []
    for _, sub in vdf.groupby(["stratum", "feature"], sort=False):
        vals = sub["observed"].to_numpy(dtype=float)
        diffs.append(float(np.max(vals) - np.min(vals)))
    return max(diffs) if diffs else 0.0


def _compute_ambient_compartment_means(m: bl.Braidlet) -> pd.DataFrame:
    """Quantify per-compartment signature means by tissue (solid-tissue ambient bleed check)."""
    nc, ns, _, _ = m.stats.roll_up()
    means = m.stats.node_means(nc, ns)
    s_obs = m.stats.sample_obs
    tissues = s_obs["tissue"].astype(str).to_numpy()
    tier0 = m.tree.tier_names[0]
    rows = []
    for tissue_val in sorted(np.unique(tissues).tolist()):
        t_mask = tissues == tissue_val
        for nd in m.tree.tier_nodes[tier0]:
            nd_i = int(nd)
            nd_name = str(m.tree.node_names[nd_i])
            cnt_s = nc[t_mask, nd_i]
            tot_cells = int(cnt_s.sum())
            n_samp_pos = int((cnt_s > 0).sum())
            for r_i, fn in enumerate(m.feature_names):
                vals = means[t_mask, nd_i, r_i]
                ok = np.isfinite(vals) & (cnt_s > 0)
                w_mean = (
                    float(np.average(vals[ok], weights=cnt_s[ok])) if ok.any() else float("nan")
                )
                u_mean = float(np.mean(vals[ok])) if ok.any() else float("nan")
                rows.append(
                    {
                        "tissue": tissue_val,
                        "compartment": nd_name,
                        "feature": fn,
                        "n_cells": tot_cells,
                        "n_samples_pos": n_samp_pos,
                        "cell_weighted_mean": w_mean,
                        "sample_unweighted_mean": u_mean,
                    }
                )
    return pd.DataFrame(rows)


def _compute_dissociation_protocol_qc(m: bl.Braidlet) -> pd.DataFrame:
    """Summarize sample-level bulk signatures by enzymatic / cold-protease protocol."""
    nc, ns, _, _ = m.stats.roll_up()
    root = m.tree.root
    bulk = m.stats.node_means(nc, ns)[:, root, :]
    s_obs = m.stats.sample_obs.copy()
    s_obs["donor_id"] = m.stats.donor_ids
    s_obs["n_cells"] = nc[:, root]
    for r_i, fn in enumerate(m.feature_names):
        s_obs[f"bulk_{fn}"] = bulk[:, r_i]

    rows = []
    for (d_cls, proto), grp in s_obs.groupby(
        ["dissociation_class", "tissue_dissociation_protocol"], sort=True
    ):
        rec: dict = {
            "dissociation_class": str(d_cls),
            "tissue_dissociation_protocol": str(proto),
            "n_studies": int(grp["study"].nunique()),
            "n_donors": int(grp["donor_id"].nunique()),
            "n_samples": int(len(grp)),
            "n_cells": int(grp["n_cells"].sum()),
            "tissues": ",".join(sorted(grp["tissue"].astype(str).unique().tolist())),
        }
        for fn in m.feature_names:
            rec[f"mean_{fn}"] = float(grp[f"bulk_{fn}"].mean())
            rec[f"sd_{fn}"] = (
                float(grp[f"bulk_{fn}"].std(ddof=1)) if len(grp) > 1 else float("nan")
            )
        rows.append(rec)
    return pd.DataFrame(rows)


# Detached worker tasks (run sequentially if --jobs 1, or in parallel if --jobs > 1)
def _task_variance(
    fit_dir: str,
    out_csv: str,
    batch_key: str,
    n_perm: int,
    seed: int,
    tag: str,
) -> dict:
    t0 = time.perf_counter()
    model = bl.Braidlet.load(fit_dir)
    vdf = model.variance(
        tier="all",
        batch_key=batch_key,
        batch_mode="adjust",
        n_permutations=n_perm,
        max_exact_loo=0,
        n_delete_d_folds=0,
        seed=seed,
    )
    vdf.to_csv(out_csv, index=False)
    dt = time.perf_counter() - t0
    diff = _max_tier_v_obs_diff(vdf)
    print(
        f"  [Variance {tag}] done in {dt:.1f}s | rows={len(vdf)} | max_tier_v_obs_diff={diff:.2e}",
        flush=True,
    )
    return {"tag": tag, "elapsed_sec": round(dt, 2), "max_tier_v_obs_diff": diff}


def _task_contrasts(out_dir_str: str) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(out_dir_str)
    m_cur_sample = bl.Braidlet.load(out_dir / "curated_sample_fit")
    m_cur_paren = bl.Braidlet.load(out_dir / "curated_parenchyma_fit")
    m_unsup_sample = bl.Braidlet.load(out_dir / "unsupervised_sample_fit")

    curated_specs: list[tuple[str, bl.Braidlet, str, dict]] = [
        (
            "anatomical_proximal_to_distal",
            m_cur_sample,
            "anatomical_region_ccf_score",
            {"covariates": ("sex", "age_decade", "study")},
        ),
        (
            "airway_vs_nose",
            m_cur_sample,
            "tissue",
            {
                "contrast_groups": ("nose", "respiratory airway"),
                "covariates": ("sex", "age_decade", "study"),
            },
        ),
        (
            "parenchyma_vs_airway",
            m_cur_sample,
            "tissue",
            {
                "contrast_groups": ("respiratory airway", "lung parenchyma"),
                "covariates": ("sex", "age_decade", "study"),
            },
        ),
        (
            "smoking_ever_vs_never_all",
            m_cur_sample,
            "ever_smoker",
            {
                "contrast_groups": ("never", "ever"),
                "covariates": ("sex", "age_decade", "tissue", "study"),
            },
        ),
        (
            "smoking_active_vs_never_all",
            m_cur_sample,
            "smoking_status",
            {
                "contrast_groups": ("never", "active"),
                "covariates": ("sex", "age_decade", "tissue", "study"),
            },
        ),
        (
            "age_per_decade_all",
            m_cur_sample,
            "age_decade",
            {"covariates": ("sex", "tissue", "study")},
        ),
        (
            "sex_male_vs_female_all",
            m_cur_sample,
            "sex",
            {"ref": "female", "covariates": ("age_decade", "tissue", "study")},
        ),
        (
            "smoking_ever_vs_never_parenchyma",
            m_cur_paren,
            "ever_smoker",
            {
                "contrast_groups": ("never", "ever"),
                "covariates": ("sex", "age_decade", "study"),
            },
        ),
        (
            "smoking_active_vs_never_parenchyma",
            m_cur_paren,
            "smoking_status",
            {
                "contrast_groups": ("never", "active"),
                "covariates": ("sex", "age_decade", "study"),
            },
        ),
        (
            "age_per_decade_parenchyma",
            m_cur_paren,
            "age_decade",
            {"covariates": ("sex", "study")},
        ),
        (
            "sex_male_vs_female_parenchyma",
            m_cur_paren,
            "sex",
            {"ref": "female", "covariates": ("age_decade", "study")},
        ),
    ]

    split_frames, tele_frames = [], []
    frontier_counts: dict[str, int] = {}
    p_other_nodes_map: dict[str, list[str]] = {}
    save_ct_labels = {
        "anatomical_proximal_to_distal",
        "airway_vs_nose",
        "parenchyma_vs_airway",
        "smoking_ever_vs_never_all",
        "smoking_ever_vs_never_parenchyma",
        "age_per_decade_all",
    }

    for idx_c, (label, model_use, exp_col, kw) in enumerate(curated_specs):
        tc = time.perf_counter()
        con = model_use.contrast(
            exp_col,
            n_permutations=N_PERM_CONTRAST,
            seed=SEED + idx_c,
            **kw,
        )
        sp = con.donor_split.copy()
        sp.insert(0, "contrast", label)
        split_frames.append(sp)

        tl = model_use.telescoping().copy()
        if not tl.empty:
            tl.insert(0, "contrast", label)
            tele_frames.append(tl)

        ct = con.celltypes
        p_other_nodes = sorted({str(n) for n in ct["node"].astype(str) if "::other" in str(n)})
        p_other_nodes_map[label] = p_other_nodes
        frontier_counts[label] = int(sp["n_frontier_nodes"].iloc[0])

        if label in save_ct_labels:
            ct.to_csv(out_dir / f"{label}_celltypes.csv", index=False)

        tele_res = float(tl["closure_residual"].abs().max()) if not tl.empty else 0.0
        print(
            f"  [Contrast {label}] {time.perf_counter() - tc:.1f}s | "
            f"frontier={frontier_counts[label]}, p_other={len(p_other_nodes)}, "
            f"excl_mass={float(sp['excluded_fraction_mass'].max()):.2e}, "
            f"tele_rows={len(tl)}, tele_res={tele_res:.2e}",
            flush=True,
        )

    sp_df = pd.concat(split_frames, ignore_index=True)
    tl_df = pd.concat(tele_frames, ignore_index=True) if tele_frames else pd.DataFrame()
    sp_df.to_csv(out_dir / "curated_contrasts.csv", index=False)
    tl_df.to_csv(out_dir / "curated_telescoping.csv", index=False)

    # Unsupervised 6-programme contrasts + 5-tier telescoping
    unsup_specs = [
        (
            "anatomical_proximal_to_distal",
            "anatomical_region_ccf_score",
            {"covariates": ("sex", "age_decade", "study")},
        ),
        (
            "airway_vs_nose",
            "tissue",
            {
                "contrast_groups": ("nose", "respiratory airway"),
                "covariates": ("sex", "age_decade", "study"),
            },
        ),
        (
            "smoking_ever_vs_never_all",
            "ever_smoker",
            {
                "contrast_groups": ("never", "ever"),
                "covariates": ("sex", "age_decade", "tissue", "study"),
            },
        ),
        (
            "age_per_decade_all",
            "age_decade",
            {"covariates": ("sex", "tissue", "study")},
        ),
    ]
    u_splits, u_teles = [], []
    for idx_u, (label, exp_col, kw) in enumerate(unsup_specs):
        con_u = m_unsup_sample.contrast(
            exp_col,
            n_permutations=N_PERM_CONTRAST,
            seed=SEED + 100 + idx_u,
            **kw,
        )
        sp_u = con_u.donor_split.copy()
        sp_u.insert(0, "contrast", label)
        u_splits.append(sp_u)
        tl_u = m_unsup_sample.telescoping().copy()
        if not tl_u.empty:
            tl_u.insert(0, "contrast", label)
            u_teles.append(tl_u)

    u_sp_df = pd.concat(u_splits, ignore_index=True)
    u_tl_df = pd.concat(u_teles, ignore_index=True) if u_teles else pd.DataFrame()
    u_sp_df.to_csv(out_dir / "unsupervised_contrasts.csv", index=False)
    u_tl_df.to_csv(out_dir / "unsupervised_telescoping.csv", index=False)

    dt = time.perf_counter() - t0
    return {
        "elapsed_sec": round(dt, 2),
        "frontier_counts": frontier_counts,
        "p_other_nodes": p_other_nodes_map,
        "max_excluded_fraction_mass_curated": float(sp_df["excluded_fraction_mass"].max()),
        "max_excluded_fraction_mass_unsupervised": float(u_sp_df["excluded_fraction_mass"].max()),
        "max_telescoping_residual_curated": float(tl_df["closure_residual"].abs().max())
        if not tl_df.empty
        else 0.0,
        "max_telescoping_residual_unsupervised": float(u_tl_df["closure_residual"].abs().max())
        if not u_tl_df.empty
        else 0.0,
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run HLCA Core solid-tissue validation for braidlet.")
    ap.add_argument(
        "out_dir",
        nargs="?",
        default="runs/v1_solid_tissue",
        help="Output directory (default: runs/v1_solid_tissue)",
    )
    ap.add_argument(
        "--data",
        default=str(DEFAULT_INPUT_H5AD),
        help=f"Path to HLCA Core .h5ad file (default: {DEFAULT_INPUT_H5AD})",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel detached post-streaming worker processes (default: 1; bit-exact identical)",
    )
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = max(1, int(args.jobs))
    t_all = time.perf_counter()
    input_h5ad = Path(args.data)
    if not input_h5ad.exists():
        raise FileNotFoundError(
            f"HLCA Core input h5ad not found at {input_h5ad}. "
            "Pass --data /path/to/hlca_core.h5ad"
        )

    # 1. Single-pass backed='r' streaming + Mode D kNN audits ------------------
    raw_ad = ad.read_h5ad(input_h5ad, backed="r")
    try:
        obs_cols = [
            "donor_id",
            "sample",
            "study",
            "dataset",
            "tissue",
            "anatomical_region_ccf_score",
            "sex",
            "age_or_mean_of_age_range",
            "smoking_status",
            "tissue_dissociation_protocol",
            "tissue_sampling_method",
            "assay",
            "subject_type",
            *TIER_COLS,
        ]
        obs = raw_ad.obs[obs_cols].copy()
        for col in (
            "donor_id",
            "sample",
            "study",
            "dataset",
            "tissue",
            "sex",
            "tissue_dissociation_protocol",
            "tissue_sampling_method",
            "assay",
            "subject_type",
        ):
            obs[col] = obs[col].astype(str)

        obs["age_decade"] = (
            pd.to_numeric(obs["age_or_mean_of_age_range"], errors="coerce").astype(float) / 10.0
        )
        obs["anatomical_region_ccf_score"] = pd.to_numeric(
            obs["anatomical_region_ccf_score"], errors="raise"
        ).astype(float)

        sm_na = obs["smoking_status"].isna().to_numpy()
        sm_str = obs["smoking_status"].astype(str).str.strip()
        obs["smoking_status"] = sm_str.where(~sm_na, np.nan)
        unmapped_sm = set(obs["smoking_status"].dropna().unique()) - set(SMOKING_EVER_MAP)
        if unmapped_sm:
            raise ValueError(
                f"Unexpected smoking_status values in HLCA Core: {sorted(unmapped_sm)}"
            )
        obs["ever_smoker"] = obs["smoking_status"].map(SMOKING_EVER_MAP)

        unmapped_proto = set(obs["tissue_dissociation_protocol"].dropna().unique()) - set(
            DISSOCIATION_CLASS_MAP
        )
        if unmapped_proto:
            raise ValueError(
                f"Unexpected tissue_dissociation_protocol values in HLCA Core: "
                f"{sorted(unmapped_proto)}"
            )
        obs["dissociation_class"] = obs["tissue_dissociation_protocol"].map(DISSOCIATION_CLASS_MAP)

        trailing_missing_counts = {
            c: int((obs[c].isna() | (obs[c].astype(str).str.strip() == "None")).sum())
            for c in TIER_COLS
        }

        raw_x = raw_ad.raw.X if raw_ad.raw is not None else raw_ad.X
        raw_var = raw_ad.raw.var if raw_ad.raw is not None else raw_ad.var
        sub_ad = _BackedRawFacade(raw_x, obs, raw_var)

        meta_sample = (
            "study",
            "dataset",
            "tissue",
            "anatomical_region_ccf_score",
            "sex",
            "age_decade",
            "smoking_status",
            "ever_smoker",
            "tissue_dissociation_protocol",
            "dissociation_class",
            "tissue_sampling_method",
            "assay",
            "subject_type",
        )
        meta_donor = (
            "study",
            "dataset",
            "sex",
            "age_decade",
            "smoking_status",
            "ever_smoker",
            "tissue_dissociation_protocol",
            "dissociation_class",
            "assay",
            "subject_type",
        )

        # (a) Curated 9-signature full-atlas independent-donor model (N=107 donors)
        t_cd = time.perf_counter()
        m_cur_donor = bl.fit(
            sub_ad,
            donor_key="donor_id",
            identity_key=TIER_COLS,
            batch_key="dataset",
            gene_sets=CURATED_SIGNATURES,
            gene_symbol_col="feature_name",
            meta_cols=meta_donor,
            on_collision="disambiguate",
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_cur_donor = time.perf_counter() - t_cd
        rss_cur = _self_rss_gib()
        print(
            f"[HLCA Core] Streamed curated donor-level {len(obs):,} cells in {dt_cur_donor:.1f}s "
            f"(RSS={rss_cur:.2f} GiB) | {m_cur_donor}",
            flush=True,
        )

        # (b) Curated 9-signature full-atlas sample-level model (N=166 samples / 107 donors)
        t_cs = time.perf_counter()
        m_cur_sample = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="sample",
            identity_key=TIER_COLS,
            batch_key="dataset",
            gene_sets=CURATED_SIGNATURES,
            gene_symbol_col="feature_name",
            meta_cols=meta_sample,
            on_collision="disambiguate",
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_cur_sample = time.perf_counter() - t_cs
        print(
            f"[HLCA Core] Streamed curated sample-level {len(obs):,} cells in {dt_cur_sample:.1f}s "
            f"(RSS={_self_rss_gib():.2f} GiB) | {m_cur_sample}",
            flush=True,
        )

        # (c) Curated lung-parenchyma-only independent-donor model (333,468 cells, N=66 donors)
        t_cp = time.perf_counter()
        par_mask = (obs["tissue"] == "lung parenchyma").to_numpy()
        obs_par = obs.loc[par_mask].reset_index(drop=True)
        sub_par = _BackedRawFacade(BackedRowView(raw_x, par_mask), obs_par, raw_var)
        m_cur_paren = bl.fit(
            sub_par,
            donor_key="donor_id",
            identity_key=TIER_COLS,
            batch_key="dataset",
            gene_sets=CURATED_SIGNATURES,
            gene_symbol_col="feature_name",
            meta_cols=meta_donor,
            on_collision="disambiguate",
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_cur_paren = time.perf_counter() - t_cp
        print(
            f"[HLCA Core] Streamed parenchyma {len(obs_par):,} cells in {dt_cur_paren:.1f}s "
            f"(RSS={_self_rss_gib():.2f} GiB) | {m_cur_paren}",
            flush=True,
        )

        # (d) Unsupervised 6-programme discovery on independent donors + sample-level projection
        t_ud = time.perf_counter()
        m_unsup_donor = bl.fit(
            sub_ad,
            donor_key="donor_id",
            identity_key=TIER_COLS,
            batch_key="dataset",
            programmes=N_PROG,
            n_genes_screen=N_GENES,
            gene_symbol_col="feature_name",
            meta_cols=meta_donor,
            on_collision="disambiguate",
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_unsup_donor = time.perf_counter() - t_ud
        rss_unsup = _self_rss_gib()
        print(
            f"[HLCA Core] Streamed unsupervised {N_PROG} programmes (donor) in "
            f"{dt_unsup_donor:.1f}s (RSS={rss_unsup:.2f} GiB)",
            flush=True,
        )

        t_us = time.perf_counter()
        m_unsup_sample = bl.fit(
            sub_ad,
            donor_key="donor_id",
            sample_key="sample",
            identity_key=TIER_COLS,
            batch_key="dataset",
            programmes=m_unsup_donor.programmes,
            gene_symbol_col="feature_name",
            meta_cols=meta_sample,
            on_collision="disambiguate",
            size_factors="library",
            chunk_size=CHUNK_SIZE,
            seed=SEED,
        )
        dt_unsup_sample = time.perf_counter() - t_us
        print(
            f"[HLCA Core] Projected unsupervised programmes (sample) in {dt_unsup_sample:.1f}s "
            f"(RSS={_self_rss_gib():.2f} GiB)",
            flush=True,
        )

        # (e) Non-destructive Mode D kNN annotation audits on HLCA official scANVI graph
        t_aud = time.perf_counter()
        conn_full = raw_ad.obsp["connectivities"]
        sub_ad.obsp["connectivities"] = conn_full
        aud_anat = m_cur_sample.annotation_audit(
            sub_ad,
            connectivities_obsp="connectivities",
            exposure="anatomical_region_ccf_score",
            batch_key="dataset",
            covariates=("sex",),
        )
        sub_ad.obsp.clear()

        sm_keep = obs["ever_smoker"].notna().to_numpy()
        obs_sm = obs.loc[sm_keep].reset_index(drop=True)
        sub_ad_sm = _BackedRawFacade(BackedRowView(raw_x, sm_keep), obs_sm, raw_var)
        sub_ad_sm.obsp["connectivities"] = conn_full[sm_keep][:, sm_keep].tocsr()
        aud_smoke = m_cur_sample.annotation_audit(
            sub_ad_sm,
            connectivities_obsp="connectivities",
            exposure="ever_smoker",
            ref="never",
            batch_key="dataset",
            covariates=("sex", "age_decade", "tissue"),
        )
        sub_ad_sm.obsp.clear()
        del conn_full
        dt_audit = time.perf_counter() - t_aud
        rss_audit = _self_rss_gib()
        print(
            f"[HLCA Core] Mode D kNN audits done in {dt_audit:.1f}s (RSS={rss_audit:.2f} GiB) | "
            f"anat: edges={len(aud_anat.edges)}, bleed={int(aud_anat.edges['bleed_flag'].sum())}, "
            f"batch_drift={int(aud_anat.nodes['batch_drift_flag'].sum())}/{len(aud_anat.nodes)} | "
            f"smoke: edges={len(aud_smoke.edges)}, "
            f"bleed={int(aud_smoke.edges['bleed_flag'].sum())}, "
            f"batch_drift={int(aud_smoke.nodes['batch_drift_flag'].sum())}/{len(aud_smoke.nodes)}",
            flush=True,
        )
    finally:
        raw_ad.file.close()

    # Persist offline detached model bundles, audit tables, and solid-tissue QC
    m_cur_donor.save(out_dir / "curated_donor_fit")
    m_cur_sample.save(out_dir / "curated_sample_fit")
    m_cur_paren.save(out_dir / "curated_parenchyma_fit")
    m_unsup_donor.save(out_dir / "unsupervised_donor_fit")
    m_unsup_sample.save(out_dir / "unsupervised_sample_fit")

    for prefix, aud_obj in (("anatomical", aud_anat), ("smoking", aud_smoke)):
        aud_obj.nodes.to_csv(out_dir / f"audit_knn_{prefix}_nodes.csv", index=False)
        aud_obj.edges.to_csv(out_dir / f"audit_knn_{prefix}_edges.csv", index=False)
        aud_obj.tiers.to_csv(out_dir / f"audit_knn_{prefix}_tiers.csv", index=False)
        aud_obj.recommended_frontier.to_csv(
            out_dir / f"audit_knn_{prefix}_recommended_frontier.csv", index=False
        )

    if m_unsup_donor.programme_checks is not None:
        m_unsup_donor.programme_checks.to_csv(out_dir / "programme_checks.csv", index=False)
    if m_unsup_donor.genes is not None:
        m_unsup_donor.genes.to_csv(out_dir / "programme_top_genes.csv", index=False)

    _compute_ambient_compartment_means(m_cur_sample).to_csv(
        out_dir / "ambient_compartment_means.csv", index=False
    )
    _compute_dissociation_protocol_qc(m_cur_sample).to_csv(
        out_dir / "dissociation_protocol_qc.csv", index=False
    )

    # 2. Detached 5-tier REML variance partitioning & contrasts ----------------
    t_post = time.perf_counter()
    var_jobs = [
        (
            str(out_dir / "curated_donor_fit"),
            str(out_dir / "curated_variance_tiers.csv"),
            "dataset",
            N_PERM_VAR,
            SEED,
            "curated_14datasets",
        ),
        (
            str(out_dir / "curated_donor_fit"),
            str(out_dir / "curated_variance_study_tiers.csv"),
            "study",
            99,
            SEED,
            "curated_11studies",
        ),
        (
            str(out_dir / "curated_parenchyma_fit"),
            str(out_dir / "curated_variance_parenchyma_tiers.csv"),
            "dataset",
            N_PERM_VAR,
            SEED,
            "parenchyma_8datasets",
        ),
        (
            str(out_dir / "unsupervised_donor_fit"),
            str(out_dir / "unsupervised_variance_tiers.csv"),
            "dataset",
            N_PERM_VAR,
            SEED,
            "unsupervised_14datasets",
        ),
    ]

    var_results: dict[str, dict] = {}
    if n_jobs == 1:
        for vj in var_jobs:
            res_v = _task_variance(*vj)
            var_results[res_v["tag"]] = res_v
        con_res = _task_contrasts(str(out_dir))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs_v = [ex.submit(_task_variance, *vj) for vj in var_jobs]
            fut_c = ex.submit(_task_contrasts, str(out_dir))
            for fv in futs_v:
                res_v = fv.result()
                var_results[res_v["tag"]] = res_v
            con_res = fut_c.result()
    dt_post = time.perf_counter() - t_post

    # 3. Non-destructive telescoping QC annotation using Mode D audits ---------
    tl_all = pd.read_csv(out_dir / "curated_telescoping.csv")
    ct_anat = pd.read_csv(out_dir / "anatomical_proximal_to_distal_celltypes.csv")
    ct_smoke = pd.read_csv(out_dir / "smoking_ever_vs_never_all_celltypes.csv")

    tl_anat = tl_all[tl_all["contrast"] == "anatomical_proximal_to_distal"].drop(
        columns=["contrast"]
    )
    tl_smoke = tl_all[tl_all["contrast"] == "smoking_ever_vs_never_all"].drop(columns=["contrast"])
    tele_qc_anat = bl.tl.annotate_telescoping_qc(tl_anat, ct_anat, aud_anat)
    tele_qc_anat.to_csv(out_dir / "anatomical_telescoping_qc.csv", index=False)
    tele_qc_smoke = bl.tl.annotate_telescoping_qc(tl_smoke, ct_smoke, aud_smoke)
    tele_qc_smoke.to_csv(out_dir / "smoking_ever_telescoping_qc.csv", index=False)

    # 4. Consolidated summary.json ---------------------------------------------
    v_cur_ds = pd.read_csv(out_dir / "curated_variance_tiers.csv")
    v_cur_st = pd.read_csv(out_dir / "curated_variance_study_tiers.csv")
    v_cur_par = pd.read_csv(out_dir / "curated_variance_parenchyma_tiers.csv")
    finest_tier = m_cur_donor.tree.tier_names[-1]
    v_fine_ds = v_cur_ds[v_cur_ds["tier"] == finest_tier]
    v_fine_st = v_cur_st[v_cur_st["tier"] == finest_tier]
    v_fine_par = v_cur_par[v_cur_par["tier"] == finest_tier]

    unspec_leaves = [str(nm) for nm in m_cur_donor.tree.leaf_names if "::unspecified" in str(nm)]
    unspec_cells = {
        nm: int(m_cur_donor.stats.counts[:, list(m_cur_donor.tree.leaf_names).index(nm)].sum())
        for nm in unspec_leaves
    }

    summary = {
        "braidlet_version": str(bl.__version__),
        "atlas": "HLCA_Core_2023",
        "source_citation": "Sikkema et al. (2023) Nature Medicine",
        "cellxgene_collection_id": "6f6d381a-7701-4781-935c-db10d30de293",
        "cellxgene_dataset_id": "066943a2-fdac-4b29-b348-40cede398e4e",
        "census_release": "2025-11-08",
        "n_cells": int(m_cur_donor.stats.diagnostics.get("n_cells", 0)),
        "n_cells_parenchyma": int(m_cur_paren.stats.diagnostics.get("n_cells", 0)),
        "n_donors": int(m_cur_donor.n_donors),
        "n_donors_parenchyma": int(m_cur_paren.n_donors),
        "n_samples": int(m_cur_sample.n_samples),
        "n_datasets": int(m_cur_donor.stats.sample_obs["dataset"].nunique()),
        "n_studies": int(m_cur_donor.stats.sample_obs["study"].nunique()),
        "n_dissociation_protocols": int(
            m_cur_donor.stats.sample_obs["tissue_dissociation_protocol"].nunique()
        ),
        "n_leaves": int(m_cur_donor.tree.n_leaves),
        "n_leaves_parenchyma": int(m_cur_paren.tree.n_leaves),
        "n_tree_nodes": int(m_cur_donor.tree.n_nodes),
        "tiers": list(m_cur_donor.tree.tier_names),
        "tier_node_counts": {
            t: int(len(m_cur_donor.tree.tier_nodes[t])) for t in m_cur_donor.tree.tier_names
        },
        "tier_node_counts_parenchyma": {
            t: int(len(m_cur_paren.tree.tier_nodes[t])) for t in m_cur_paren.tree.tier_names
        },
        "trailing_missing_cell_counts": trailing_missing_counts,
        "unspecified_leaves_cells": unspec_cells,
        "jobs": n_jobs,
        "curated_donor_stream_sec": round(dt_cur_donor, 2),
        "curated_sample_stream_sec": round(dt_cur_sample, 2),
        "curated_parenchyma_stream_sec": round(dt_cur_paren, 2),
        "unsupervised_donor_stream_sec": round(dt_unsup_donor, 2),
        "unsupervised_sample_project_sec": round(dt_unsup_sample, 2),
        "audit_knn_sec": round(dt_audit, 2),
        "post_stream_wall_sec": round(dt_post, 2),
        "variance_stage_timings": var_results,
        "contrasts_stage_sec": con_res["elapsed_sec"],
        "total_sec": round(time.perf_counter() - t_all, 2),
        "rss_after_curated_stream_gib": round(rss_cur, 3),
        "rss_after_unsupervised_stream_gib": round(rss_unsup, 3),
        "rss_after_knn_audit_gib": round(rss_audit, 3),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "max_tier_v_obs_diff_dataset": var_results["curated_14datasets"]["max_tier_v_obs_diff"],
        "max_tier_v_obs_diff_study": var_results["curated_11studies"]["max_tier_v_obs_diff"],
        "max_tier_v_obs_diff_parenchyma": var_results["parenchyma_8datasets"][
            "max_tier_v_obs_diff"
        ],
        "max_tier_v_obs_diff_unsupervised": var_results["unsupervised_14datasets"][
            "max_tier_v_obs_diff"
        ],
        "dataset_adj_v_obs_removed_frac": {
            str(r.feature): round(float(1.0 - r.observed / r.v_obs_unadjusted), 4)
            for r in v_fine_ds.itertuples(index=False)
        },
        "dataset_rho_batch": {
            str(r.feature): round(float(r.rho_batch), 4) for r in v_fine_ds.itertuples(index=False)
        },
        "study_adj_v_obs_removed_frac": {
            str(r.feature): round(float(1.0 - r.observed / r.v_obs_unadjusted), 4)
            for r in v_fine_st.itertuples(index=False)
        },
        "parenchyma_dataset_adj_v_obs_removed_frac": {
            str(r.feature): round(float(1.0 - r.observed / r.v_obs_unadjusted), 4)
            for r in v_fine_par.itertuples(index=False)
        },
        "parenchyma_dataset_rho_batch": {
            str(r.feature): round(float(r.rho_batch), 4) for r in v_fine_par.itertuples(index=False)
        },
        "frontier_nodes_by_contrast": con_res["frontier_counts"],
        "p_other_nodes_by_contrast": con_res["p_other_nodes"],
        "max_excluded_fraction_mass_curated": con_res["max_excluded_fraction_mass_curated"],
        "max_excluded_fraction_mass_unsupervised": con_res[
            "max_excluded_fraction_mass_unsupervised"
        ],
        "max_telescoping_residual_curated": con_res["max_telescoping_residual_curated"],
        "max_telescoping_residual_unsupervised": con_res["max_telescoping_residual_unsupervised"],
        "audit_knn_anatomical": {
            "n_cells": int(aud_anat.diagnostics.get("n_cells", 0)),
            "n_nodes": int(len(aud_anat.nodes)),
            "n_active_edges": int(len(aud_anat.edges)),
            "n_cross_parent_edges": int((~aud_anat.edges["same_parent"]).sum())
            if not aud_anat.edges.empty
            else 0,
            "n_bleed_flagged_edges": int(aud_anat.edges["bleed_flag"].sum())
            if not aud_anat.edges.empty
            else 0,
            "n_exposure_conf_drop_nodes": int(aud_anat.nodes["differential_drop_flag"].sum()),
            "n_batch_drift_nodes": int(aud_anat.nodes["batch_drift_flag"].sum()),
            "n_recommended_frontier_nodes": int(len(aud_anat.recommended_frontier)),
            "telescoping_qc_counts_anatomical": tele_qc_anat["telescoping_qc_status"]
            .value_counts()
            .to_dict(),
            "tier_mean_entropy": {
                str(r.tier): round(float(r.mean_entropy), 4)
                for r in aud_anat.tiers.itertuples(index=False)
            },
        },
        "audit_knn_smoking": {
            "n_cells": int(aud_smoke.diagnostics.get("n_cells", 0)),
            "n_nodes": int(len(aud_smoke.nodes)),
            "n_active_edges": int(len(aud_smoke.edges)),
            "n_cross_parent_edges": int((~aud_smoke.edges["same_parent"]).sum())
            if not aud_smoke.edges.empty
            else 0,
            "n_bleed_flagged_edges": int(aud_smoke.edges["bleed_flag"].sum())
            if not aud_smoke.edges.empty
            else 0,
            "n_exposure_conf_drop_nodes": int(aud_smoke.nodes["differential_drop_flag"].sum()),
            "n_batch_drift_nodes": int(aud_smoke.nodes["batch_drift_flag"].sum()),
            "n_recommended_frontier_nodes": int(len(aud_smoke.recommended_frontier)),
            "telescoping_qc_counts_smoking_ever": tele_qc_smoke["telescoping_qc_status"]
            .value_counts()
            .to_dict(),
            "tier_mean_entropy": {
                str(r.tier): round(float(r.mean_entropy), 4)
                for r in aud_smoke.tiers.itertuples(index=False)
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[DONE] HLCA Core solid-tissue v1.0.0 complete in {summary['total_sec']}s "
        f"(RSS={summary['peak_rss_gib']} GiB) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
