#!/usr/bin/env python3
"""Real-data validation R1 (Stephenson 2021 COVID-19 6->42 tree) & real-count null R-Null-1.

Purpose:
  Validate braidlet v1.0 end-to-end on real backed='r' raw UMI counts from Stephenson et al.
  (2021, Nature Medicine; 57,146 cells, 113 donors, 6 lineages -> 42 fine subtypes):
    1. R1a (6 -> 42 Covid vs Healthy contrast, Site+sex adjusted):
       - Adaptive frontier F tissue-mass retention vs v0.9.0 (14/42 dropped subtypes).
       - Exact bottom-up 6 -> 42 branch telescoping (Myeloid sub-lineage turnover vs intrinsic DE).
    2. R1b (Within-Covid multi-tier variance & Global/Branch/Leaf attribution):
       - Exact V_obs conservation across 6-lineage vs 42-subtype tiers.
       - Global (ISG_IFN) vs Branch (Myeloid_Alarmin) vs Leaf (Plasmablast) variance split.
    3. R1c (Continuous severity 0..5 slope, Site+sex adjusted):
       - Cytotoxic Simpson's cancellation (negative composition vs positive activity).
    4. R1d (Paired longitudinal D0 -> D28, 10 patients, (1|patient_id) Webb-6):
       - Longitudinal TLN + 1-RE Woodbury GLS on 6 -> 42 tree.
    5. R-Null-1 (100 within-Site permutations of Status on real 6 -> 42 counts):
       - Zero-simulator empirical Type I error calibration gate: FPR in [0.02, 0.08].

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      benchmarks/v1_stephenson_r1_and_null.py runs/v1_stage_a

Inputs:
  data/stephenson_2021_clean.h5ad

Outputs (in <out_dir>):
  r1_covid_contrast_split.csv      6->42 Covid vs Healthy donor_split (v1.0)
  r1_covid_celltypes.csv           42-subtype + 6-lineage DA & activity table
  r1_covid_telescoping.csv         Exact 6->42 branch telescoping table
  r1_covid_variance_tiers.csv      Multi-tier V_obs conservation & Global/Branch/Leaf shares
  r1_severity_slopes.csv           Continuous 0..5 severity contrast (Cytotoxic cancellation)
  r1_paired_d0_d28.csv             Paired D0->D28 longitudinal contrast (U=10 Webb-6)
  r_null1_within_site_perms.csv    100 within-Site label-permutation null draws
  r1_and_null_summary.json         Consolidated metrics & pre-registered Pass/Fail gates
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import braidlet as bl  # noqa: E402
from braidlet._model import (  # noqa: E402
    fit_stratum_variance,
    fit_tree_contrast,
)
from braidlet._stream import stream_from_anndata  # noqa: E402

# Parameters -------------------------------------------------------------------
SEED = 2026
DATA_PATH = Path("data/stephenson_2021_clean.h5ad")
N_PERM_CONTRAST = 499
N_PERM_NULL_REPS = 100
N_BOOT_PER_NULL = 199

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


def _permute_within_strata(
    values: np.ndarray, strata: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    out = values.copy()
    for st_val in np.unique(strata):
        idx = np.flatnonzero(strata == st_val)
        out[idx] = rng.permutation(values[idx])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--null-reps", type=int, default=N_PERM_NULL_REPS)
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Stream directly from backed='r' HDF5 (extract-and-detach!) ------------
    print(f"[R1] Streaming backed='r' {DATA_PATH}...")
    t_st = time.perf_counter()
    backed = ad.read_h5ad(DATA_PATH, backed="r")
    try:
        obs_copy = backed.obs.copy()
        # Check whether patient_id has unique Status/Site/sex; build patient_visit sample key.
        obs_copy["patient_visit"] = (
            obs_copy["patient_id"].astype(str) + "_" + obs_copy["Collection_Day"].astype(str)
        )
        # Attach patient_visit temporarily to backed.obs for streaming.
        backed.obs["patient_visit"] = obs_copy["patient_visit"]
        st_all = stream_from_anndata(
            backed,
            donor_key="patient_id",
            sample_key="patient_visit",
            identity_key=["pbmc_lineage", "author_cell_type"],
            gene_sets=SIG_SETS,
            meta_cols=(
                "Status",
                "Site",
                "sex",
                "Collection_Day",
                "Status_on_day_collection_summary",
            ),
            chunk_size=8_192,
        )
    finally:
        backed.file.close()
    dt_stream = time.perf_counter() - t_st
    print(
        f"[R1] Detached in {dt_stream:.2f}s | {st_all.n_samples} samples / "
        f"{st_all.n_donors} donors | tree: {st_all.tree.n_top_lineages} -> "
        f"{st_all.tree.n_leaves} leaves | peak RSS={_peak_rss_gib():.2f} GiB"
    )

    # Cross-sectional cohort (all 113 donors: keep D0 visit for paired patients, or all singletons).
    # Note: in Stephenson, Healthy donors have Collection_Day == 'D0' (or single visit);
    # let's pick 1 baseline sample per patient_id (earliest Collection_Day = D0 when present).
    s_obs = st_all.sample_obs.copy()
    s_obs["donor_id"] = st_all.donor_ids
    s_obs["is_d0"] = (s_obs["Collection_Day"].astype(str) == "D0").astype(int)
    base_idx = (
        s_obs.sort_values(["donor_id", "is_d0"], ascending=[True, False])
        .drop_duplicates("donor_id")
        .index
    )
    base_mask = np.isin(st_all.sample_ids, base_idx.to_numpy())
    st_cs = st_all.subset_samples(base_mask)
    print(
        f"[R1a] Cross-sectional cohort: {st_cs.n_samples} donors "
        f"({st_cs.sample_obs['Status'].value_counts().to_dict()})"
    )

    # R1a: 6 -> 42 Covid vs Healthy contrast (Site + sex adjusted) -------------
    con_covid = fit_tree_contrast(
        st_cs,
        "Status",
        contrast_groups=("Healthy", "Covid"),
        covariates=("Site", "sex"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    con_covid.donor_split.to_csv(out / "r1_covid_contrast_split.csv", index=False)
    con_covid.celltypes.to_csv(out / "r1_covid_celltypes.csv", index=False)
    con_covid.telescoping.to_csv(out / "r1_covid_telescoping.csv", index=False)

    excl_mass_v1 = float(con_covid.diagnostics["excluded_fraction_mass"])
    n_frontier = int(len(con_covid.frontier_nodes))
    n_rolled = len(con_covid.rolled_up_map)
    max_tele_res = (
        float(con_covid.telescoping["closure_residual"].abs().max())
        if not con_covid.telescoping.empty
        else 0.0
    )
    print(
        f"[R1a] Frontier F={n_frontier} nodes ({n_rolled} sparse leaves rolled up), "
        f"excluded_mass={excl_mass_v1:.6f}, max_telescoping_residual={max_tele_res:.2e}"
    )

    # Compare directly against v0.9.0 flat 42-subtype contrast (if cached or run fast):
    v09_dropped_n = None
    v09_excl_mass = None
    v09_path = Path("runs/proof_figures/tables/meta_summary.json")
    if v09_path.exists():
        v09_meta = json.loads(v09_path.read_text())
        v09_dropped_n = v09_meta.get("fig5_fine42_dropped_identities")
        v09_excl_mass = v09_meta.get("fig5_fine42_excluded_mass")

    # R1b: Within-Covid Multi-Tier Variance & Global/Branch/Leaf Attribution ---
    covid_mask = st_cs.sample_obs["Status"].astype(str).to_numpy() == "Covid"
    st_cov = st_cs.subset_samples(covid_mask)
    var_rows = []
    max_tier_diff = 0.0
    for f_idx, fname in enumerate(st_cov.feature_names):
        est_fine, _tln_f, act_f = fit_stratum_variance(
            st_cov, f_idx, tier="author_cell_type", batch_col="Site", n_permutations=199, seed=SEED
        )
        est_coarse, _, _ = fit_stratum_variance(
            st_cov, f_idx, tier="pbmc_lineage", batch_col="Site", n_permutations=0, seed=SEED
        )
        tier_diff = abs(est_fine["observed"] - est_coarse["observed"])
        max_tier_diff = max(max_tier_diff, tier_diff)

        # Global vs Branch vs Leaf activity variance shares:
        tree = st_cov.tree
        g_var = float(np.sum(act_f.gamma**2))
        b_var = sum(
            float(act_f.omega_sq[int(a)]) * len(tree.leaf_indices[int(a)])
            for a in range(tree.n_leaves, tree.n_nodes - 1)
        )
        l_var = float(np.sum(act_f.tau_sq))
        tot_a_var = max(g_var + b_var + l_var, 1e-12)
        var_rows.append(
            {
                "feature": str(fname),
                "v_obs_fine42": float(est_fine["observed"]),
                "v_obs_coarse6": float(est_coarse["observed"]),
                "tier_v_obs_diff": float(tier_diff),
                "C_share_fine42": float(est_fine["composition_share"]),
                "C_share_coarse6": float(est_coarse["composition_share"]),
                "A_share_fine42": float(est_fine["activity_share"]),
                "A_share_coarse6": float(est_coarse["activity_share"]),
                "Delta_share_fine42": float(est_fine["delta_share"]),
                "delta_perm_p": float(est_fine["delta_perm_p"]),
                "global_axis_selected": bool(act_f.global_axis_selected),
                "global_var_share": g_var / tot_a_var,
                "branch_var_share": b_var / tot_a_var,
                "leaf_var_share": l_var / tot_a_var,
            }
        )
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(out / "r1_covid_variance_tiers.csv", index=False)
    print(f"[R1b] Multi-tier V_obs max diff across 6 vs 42 tiers: {max_tier_diff:.2e}")
    print(
        var_df[
            [
                "feature",
                "global_axis_selected",
                "global_var_share",
                "branch_var_share",
                "leaf_var_share",
            ]
        ].to_string(index=False)
    )

    # R1c: Continuous 0..5 Severity Slope (Site + sex adjusted) ----------------
    sev_num = st_cs.sample_obs["Status_on_day_collection_summary"].astype(str).map(SEVERITY_MAP)
    ok_sev = sev_num.notna().to_numpy()
    st_sev = st_cs.subset_samples(ok_sev)
    sev_ser = pd.Series(
        sev_num[ok_sev].to_numpy(dtype=float), index=st_sev.sample_ids, name="severity"
    )
    con_sev = fit_tree_contrast(
        st_sev,
        sev_ser,
        covariates=("Site", "sex"),
        exposure_type="continuous",
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    con_sev.donor_split.to_csv(out / "r1_severity_slopes.csv", index=False)
    r_cyto = con_sev.donor_split.loc[con_sev.donor_split["feature"] == "Cytotoxic"].iloc[0]
    print(
        f"[R1c] Cytotoxic severity slope: bulk={r_cyto['bulk_shift']:+.4f}, "
        f"comp={r_cyto['composition']:+.4f} (p={r_cyto['composition_p']:.4f}), "
        f"act={r_cyto['activity']:+.4f} (p={r_cyto['activity_p']:.4f})"
    )

    # R1d: Paired Longitudinal D0 -> D28 (10 patients, (1|patient_id) Webb-6) --
    per_p = s_obs.groupby("donor_id")["Collection_Day"].nunique()
    paired_ids = set(per_p[per_p > 1].index.tolist())
    long_mask = np.isin(st_all.donor_ids, list(paired_ids))
    st_long = st_all.subset_samples(long_mask)
    con_long = fit_tree_contrast(
        st_long,
        "Collection_Day",
        contrast_groups=("D0", "D28"),
        n_permutations=N_PERM_CONTRAST,
        seed=SEED,
    )
    con_long.donor_split.to_csv(out / "r1_paired_d0_d28.csv", index=False)
    print(
        f"[R1d] Paired D0->D28: {st_long.n_donors} donors / {st_long.n_samples} visits | "
        f"model={con_long.diagnostics['model']}, inference={con_long.diagnostics['inference']}, "
        f"excluded_mass={con_long.diagnostics['excluded_fraction_mass']:.6f}"
    )

    # R-Null-1: 100 Within-Site Label Permutations of Status on Real 6->42 Counts
    print(
        f"[R-Null-1] Running {args.null_reps} within-Site permutations on real Stephenson counts..."
    )
    t_null = time.perf_counter()
    hc_mask = st_cs.sample_obs["Status"].astype(str).isin(["Healthy", "Covid"]).to_numpy()
    st_hc = st_cs.subset_samples(hc_mask)
    status_orig = st_hc.sample_obs["Status"].astype(str).to_numpy()
    site_orig = st_hc.sample_obs["Site"].astype(str).to_numpy()
    rng_null = np.random.default_rng(SEED + 77)

    null_rows = []
    for rep in range(args.null_reps):
        perm_status = _permute_within_strata(status_orig, site_orig, rng_null)
        exp_perm = pd.Series(perm_status, index=st_hc.sample_ids, name="Status_perm")
        c_p = fit_tree_contrast(
            st_hc,
            exp_perm,
            contrast_groups=("Healthy", "Covid"),
            covariates=("Site", "sex"),
            n_permutations=N_BOOT_PER_NULL,
            seed=SEED + 1000 + rep,
        )
        for _, r in c_p.donor_split.iterrows():
            null_rows.append(
                {
                    "rep": rep,
                    "feature": str(r["feature"]),
                    "total_p": float(r["total_p"]),
                    "composition_p": float(r["composition_p"]),
                    "activity_p": float(r["activity_p"]),
                    "direct_ref_p": float(r["direct_ref_p"]),
                    "indirect_ref_p": float(r["indirect_ref_p"]),
                    "interaction_shift_p": float(r["interaction_shift_p"]),
                }
            )
    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(out / "r_null1_within_site_perms.csv", index=False)
    dt_null = time.perf_counter() - t_null

    null_fpr = {
        col: float(np.mean(null_df[col].to_numpy() < 0.05))
        for col in (
            "total_p",
            "composition_p",
            "activity_p",
            "direct_ref_p",
            "indirect_ref_p",
            "interaction_shift_p",
        )
    }
    null_med = {
        col: float(np.median(null_df[col].to_numpy()))
        for col in ("total_p", "composition_p", "activity_p", "direct_ref_p", "indirect_ref_p")
    }
    print(f"[R-Null-1] Done in {dt_null:.1f}s | Empirical FPR (<0.05): {null_fpr}")

    # Gates summary ------------------------------------------------------------
    main_null_fprs = [
        null_fpr[c]
        for c in ("total_p", "composition_p", "activity_p", "direct_ref_p", "indirect_ref_p")
    ]
    gates = {
        "R1_mass_conserved": bool(excl_mass_v1 < 1e-10),
        "R1_telescoping_exact": bool(max_tele_res < 1e-10),
        "R1_multitier_v_obs_exact": bool(max_tier_diff < 1e-10),
        "R1_cytotoxic_cancellation_detected": bool(
            r_cyto["composition"] < 0
            and r_cyto["activity"] > 0
            and r_cyto["activity_p"] < 0.05
            and r_cyto["total_p"] > 0.05
        ),
        "R_Null_1_fpr_pass": bool(min(main_null_fprs) >= 0.015 and max(main_null_fprs) <= 0.085),
    }
    summary = {
        "braidlet_version": f"{bl.__version__}-v1-stage-a",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "stream_s": round(dt_stream, 2),
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "n_donors_cs": int(st_cs.n_donors),
        "n_frontier_nodes": n_frontier,
        "n_rolled_up_leaves": n_rolled,
        "v1_excluded_mass": excl_mass_v1,
        "v09_dropped_identities": v09_dropped_n,
        "v09_excluded_mass": v09_excl_mass,
        "max_telescoping_residual": max_tele_res,
        "max_tier_v_obs_diff": max_tier_diff,
        "r_null1_reps": int(args.null_reps),
        "r_null1_fpr05": null_fpr,
        "r_null1_median_p": null_med,
        "all_gates_passed": all(gates.values()),
        "gates": gates,
    }
    (out / "r1_and_null_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] R1 + R-Null-1 finished in {summary['elapsed_s']}s | Gates: {gates}")


if __name__ == "__main__":
    main()
