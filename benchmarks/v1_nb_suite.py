#!/usr/bin/env python3
"""Tier 2 Ground-Truth Negative Binomial Falsification Suite (S1-S8) for braidlet v1.0.

Purpose:
  Pre-registered adversarial verification of the unified Tree-Structured Bilinear
  Hierarchical Mixed Model (v1.0) on genuine raw Gamma-Poisson (Negative Binomial)
  UMI counts against exact Monte Carlo oracle ground truth, v0.9.0 baselines, and
  explicit negative controls.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      benchmarks/v1_nb_suite.py runs/v1_stage_a

Inputs:
  None (self-contained seeded NB count simulations).

Outputs (in <out_dir>):
  s1_sparsity_closure.csv      S1: 1%-60% sparsity, H0/H1, Tree-BHDM vs raw-CAI vs v0.9
  s2_sparse_contrasts.csv      S2: Zero abundant->sparse DE leakage & 100% frontier mass
  s3_level1_endogeneity.csv    S3: Exogenous depth-trend vs pooled vs Smyth EB vs raw s2/n
  s4_telescoping.csv           S4: Multi-tier turnover vs uniform DE separation
  s5_tln_vs_dm.csv             S5: Positive sibling co-variation & C accuracy under 35% zeros
  s6_attribution_heywood.csv   S6: Global/Branch/Leaf BIC attribution & D=16 Chung barrier
  s7_longitudinal_cont.csv     S7: Paired (1|donor) Webb-6/Rademacher & continuous cancellation
  s8_annotation_audit.csv      S8: Disease-differential confidence drop audit & soft/hard bias
  v1_nb_gate_summary.json      Automated Pass/Fail report against pre-registered gates
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import braidlet as bl  # noqa: E402
from braidlet._audit import annotation_audit  # noqa: E402
from braidlet._core import eb_dirichlet_props  # noqa: E402
from braidlet._gls import _dl_weights, _ols  # noqa: E402
from braidlet._model import (  # noqa: E402
    _fit_activity_em,
    decompose_full_posterior,
    fit_activity_tree,
    fit_stratum_variance,
    fit_tln_tree,
    fit_tree_contrast,
)
from braidlet._stream import (  # noqa: E402
    CellTypeTree,
    compute_level1_variance,
    stream_from_scores,
)

# Parameters -------------------------------------------------------------------
SEED = 202601
NB_DISP = 0.25  # Negative Binomial overdispersion (var = mu + disp * mu^2)
N_PROG = 12  # programme genes per cell
N_HK = 18  # housekeeping genes per cell
HK_RATE = 10.0


# Shared NB Count & Oracle Helpers ---------------------------------------------
def _sample_nb(rng: np.random.Generator, mu: np.ndarray, disp: float = NB_DISP) -> np.ndarray:
    """Exact Gamma-Poisson Negative Binomial count sampler."""
    shape = 1.0 / disp
    lam = rng.gamma(shape, scale=np.clip(mu, 1e-8, None) / shape)
    return rng.poisson(lam)


def _nb_cell_scores_and_sf(
    rng: np.random.Generator,
    eta_cells: np.ndarray,
    cell_lib: np.ndarray,
    *,
    n_prog: int = N_PROG,
    n_hk: int = N_HK,
    hk_rate: float = HK_RATE,
    disp: float = NB_DISP,
    ref_med_tot: float = 200.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate raw NB counts -> fixed-scale library size factors & log1p(c / sf) mean score."""
    prog_mu = (cell_lib * np.exp(np.clip(eta_cells, -4.0, 4.0)))[:, None] * np.ones(
        (1, n_prog), dtype=np.float64
    )
    hk_mu = (cell_lib * hk_rate)[:, None] * np.ones((1, n_hk), dtype=np.float64)
    prog_c = _sample_nb(rng, prog_mu, disp=disp)
    hk_c = _sample_nb(rng, hk_mu, disp=disp)
    tot = np.maximum(prog_c.sum(axis=1) + hk_c.sum(axis=1), 1.0)
    sf = tot / max(ref_med_tot, 1.0)
    scores = np.log1p(prog_c / sf[:, None]).mean(axis=1)
    return scores, sf


def _build_nb_oracle_curve(seed: int = SEED + 999) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact E[log1p(c / sf) | eta] across a dense eta grid."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-3.0, 3.0, 121)
    n_mc = 4000
    vals = np.empty_like(grid)
    for i, e_val in enumerate(grid):
        lib = rng.lognormal(0.0, 0.25, size=n_mc)
        sc, _ = _nb_cell_scores_and_sf(rng, np.full(n_mc, e_val), lib)
        vals[i] = float(sc.mean())
    return grid, vals


def _make_6x4_tree_labels() -> tuple[list[str], list[str]]:
    """6 lineages x 4 subtypes = 24 leaves."""
    l1_list, l2_list = [], []
    for g in range(6):
        for s in range(4):
            l1_list.append(f"Lin{g}")
            l2_list.append(f"Lin{g}_Sub{s}")
    return l1_list, l2_list


# S1: Sparsity & Clash 1 Closure -----------------------------------------------
def run_s1_sparsity_closure(n_reps: int = 40, n_reps_h0: int = 60) -> tuple[pd.DataFrame, dict]:
    print(f"[S1] Sparsity & Clash 1 Closure (H0={n_reps_h0} reps, H1={n_reps} reps)...")
    rng = np.random.default_rng(SEED + 1)
    eta_grid, mu_grid = _build_nb_oracle_curve()
    l1_map, l2_names = _make_6x4_tree_labels()
    k_n = len(l2_names)  # 24 leaves in 6 lineages
    base_eta = np.linspace(1.3, -1.1, k_n)

    # Sparsity configs: (label, base_p over 24 leaves, total cells/donor)
    p_mod = np.array([0.10] * 6 + [0.40 / 18] * 18)
    p_high = np.array([0.12] * 6 + [0.28 / 18] * 18)
    p_ext = np.array([0.135] * 6 + [0.19 / 18] * 18)
    configs = [
        ("Low_1pct", np.full(k_n, 1.0 / k_n), 960),
        ("Mod_30pct", p_mod, 240),
        ("High_50pct", p_high, 150),
        ("Extreme_60pct", p_ext, 105),
    ]
    regimes = ("H0_global_shared", "H0_2block_orthog", "H1_amplified", "H1_buffered")

    rows = []
    for d_n in (30, 80):
        for sp_label, base_p, n_cells in configs:
            for regime in regimes:
                # Focus H0_2block / H1 across all; run full H0 reps at 60% & 1% for tight FPR SE.
                reps = (
                    n_reps_h0
                    if (regime.startswith("H0") and sp_label == "Extreme_60pct")
                    else n_reps
                )
                run_perm = regime.startswith("H0") and sp_label in ("Low_1pct", "Extreme_60pct")
                n_perm = 99 if run_perm else 0

                v1_c_rat, v1_a_rat, v1_d_rat, v1_dde_rat = [], [], [], []
                v1_cov_c, v1_cov_a, v1_cov_d = [], [], []
                v1_h0_p, raw_h0_p, raw_d_bias, v1_d_bias = [], [], [], []
                v09_cov_a, v09_cov_d, v09_a_rat, v09_d_rat = [], [], [], []
                cc_ret, sparse_frac = [], []

                for rep in range(reps):
                    pi = rng.dirichlet(24.0 * base_p, size=d_n)
                    c_lat = (pi - pi.mean(axis=0)) @ base_eta
                    c_std = max(float(np.std(c_lat)), 1e-6)

                    if regime == "H0_global_shared":
                        xi = rng.normal(0.0, 0.55, size=(d_n, 1))
                        eta = base_eta[None, :] + xi + rng.normal(0.0, 0.25, size=(d_n, k_n))
                    elif regime == "H0_2block_orthog":
                        xi1 = rng.normal(0.0, 0.65, size=(d_n, 1))
                        xi2 = rng.normal(0.0, 0.65, size=(d_n, 1))
                        block_eff = np.hstack(
                            [np.repeat(xi1, 12, axis=1), np.repeat(xi2, 12, axis=1)]
                        )
                        eta = base_eta[None, :] + block_eff + rng.normal(0.0, 0.25, size=(d_n, k_n))
                    elif regime == "H1_amplified":
                        eta = (
                            base_eta[None, :]
                            + 0.85 * (c_lat / c_std)[:, None] * 0.6
                            + rng.normal(0.0, 0.25, size=(d_n, k_n))
                        )
                    else:  # H1_buffered
                        eta = (
                            base_eta[None, :]
                            - 0.85 * (c_lat / c_std)[:, None] * 0.6
                            + rng.normal(0.0, 0.25, size=(d_n, k_n))
                        )
                    eta = np.clip(eta, -2.9, 2.9)
                    mu_oracle = np.interp(eta, eta_grid, mu_grid)
                    v_zero_o = np.zeros((d_n, k_n, k_n), dtype=np.float64)
                    t_row = decompose_full_posterior(pi, v_zero_o, mu_oracle, v_zero_o)

                    counts = np.array([rng.multinomial(n_cells, pi[d]) for d in range(d_n)])
                    sparse_frac.append(float(np.mean(counts < 2)))
                    cc_ret.append(float(np.mean((counts >= 2).all(axis=1))))

                    cell_d, cell_k = np.divmod(
                        np.repeat(np.arange(counts.size), counts.ravel()), k_n
                    )
                    donor_lib = rng.lognormal(0.0, 0.25, size=d_n)
                    cell_lib = donor_lib[cell_d] * rng.lognormal(0.0, 0.25, size=len(cell_d))
                    cell_scores, cell_sf = _nb_cell_scores_and_sf(
                        rng, eta[cell_d, cell_k], cell_lib
                    )

                    obs_df = pd.DataFrame(
                        {
                            "donor": np.array([f"D{i:03d}" for i in cell_d]),
                            "L1": np.array([l1_map[k] for k in cell_k]),
                            "L2": np.array([l2_names[k] for k in cell_k]),
                        }
                    )
                    st = stream_from_scores(
                        cell_scores[:, None],
                        obs_df,
                        "donor",
                        ["L1", "L2"],
                        size_factors=cell_sf,
                        normalized=False,
                    )
                    est, tln_f, act_f = fit_stratum_variance(
                        st, 0, n_permutations=n_perm, seed=rep, max_exact_loo=100
                    )

                    tc = float(t_row["composition"])
                    ta = float(t_row["activity"])
                    td = float(t_row["delta"])
                    v1_c_rat.append(est["composition"] / max(tc, 1e-9))
                    v1_a_rat.append(est["activity"] / max(ta, 1e-9))
                    v1_cov_c.append(float(est["composition_low"] <= tc <= est["composition_high"]))
                    v1_cov_a.append(float(est["activity_low"] <= ta <= est["activity_high"]))
                    v1_cov_d.append(float(est["delta_low"] <= td <= est["delta_high"]))
                    v1_d_bias.append(est["delta"] - td)

                    # Negative control: V_obs_raw - (C_EB + A_EB + I_EB) (Clash 1 anti-pattern!)
                    delta_raw_ctrl = est["v_obs_raw_diag"] - est["independent"]
                    raw_d_bias.append(delta_raw_ctrl - td)

                    if run_perm:
                        v1_h0_p.append(float(est["delta_perm_p"]))
                        # Permutation test on raw-CAI anti-pattern (using same null distribution)
                        obs_raw_shift = abs(delta_raw_ctrl - est["delta_perm_null_mean"])
                        obs_eb_shift = abs(est["delta"] - est["delta_perm_null_mean"])
                        # Direct comparison: compute raw-CAI p-val via its own perm of pi_t vs mu_t
                        rng_p = np.random.default_rng(rep + 5000)
                        w_eq = np.full(d_n, 1.0 / d_n)
                        null_d = np.empty(n_perm, dtype=np.float64)
                        for bi in range(n_perm):
                            pm = rng_p.permutation(d_n)
                            null_d[bi] = decompose_full_posterior(
                                tln_f.pi_hat[pm], tln_f.v_pi[pm], act_f.mu_hat, act_f.v_mu, w_eq
                            )["delta"]
                        nm = float(null_d.mean())
                        p_raw = float(
                            (np.sum(np.abs(null_d - nm) >= abs(delta_raw_ctrl - nm) - 1e-12) + 1)
                            / (n_perm + 1)
                        )
                        raw_h0_p.append(p_raw)
                        _ = obs_raw_shift, obs_eb_shift

                    if not regime.startswith("H0"):
                        v1_d_rat.append(est["delta"] / td if abs(td) > 1e-6 else np.nan)
                        v1_dde_rat.append(est["delta_deatt"] / td if abs(td) > 1e-6 else np.nan)

                    # Optional historical v0.9.0 ablation when legacy API is present:
                    if sp_label in ("Low_1pct", "Extreme_60pct") and hasattr(bl, "estimate"):
                        res09 = bl.estimate(
                            cell_scores[:, None],
                            obs_df["donor"].to_numpy(),
                            obs_df["L2"].to_numpy(),
                            names=["P1"],
                            eb_shrink=True,
                            n_permutations=0,
                            seed=rep,
                        ).components.iloc[0]
                        v09_a_rat.append(float(res09["activity"]) / max(ta, 1e-9))
                        v09_cov_a.append(
                            float(res09["activity_low"] <= ta <= res09["activity_high"])
                        )
                        v09_cov_d.append(float(res09["delta_low"] <= td <= res09["delta_high"]))
                        if not regime.startswith("H0") and abs(td) > 1e-6:
                            v09_d_rat.append(float(res09["delta"]) / td)

                rows.append(
                    {
                        "D": d_n,
                        "sparsity": sp_label,
                        "regime": regime,
                        "n_reps": reps,
                        "actual_sparse_lt2": float(np.mean(sparse_frac)),
                        "complete_case_ret": float(np.mean(cc_ret)),
                        "v1_C_ratio": float(np.mean(v1_c_rat)),
                        "v1_A_ratio": float(np.mean(v1_a_rat)),
                        "v1_Delta_ratio": float(np.nanmean(v1_d_rat)) if v1_d_rat else np.nan,
                        "v1_Delta_deatt_ratio": (
                            float(np.nanmean(v1_dde_rat)) if v1_dde_rat else np.nan
                        ),
                        "v1_Delta_bias": float(np.mean(v1_d_bias)),
                        "raw_minus_CAI_Delta_bias": float(np.mean(raw_d_bias)),
                        "v1_cov95_C": float(np.mean(v1_cov_c)),
                        "v1_cov95_A": float(np.mean(v1_cov_a)),
                        "v1_cov95_Delta": float(np.mean(v1_cov_d)),
                        "v1_H0_fpr05": (
                            float(np.mean(np.array(v1_h0_p) < 0.05)) if v1_h0_p else np.nan
                        ),
                        "raw_minus_CAI_H0_fpr05": (
                            float(np.mean(np.array(raw_h0_p) < 0.05)) if raw_h0_p else np.nan
                        ),
                        "v09_A_ratio": float(np.mean(v09_a_rat)) if v09_a_rat else np.nan,
                        "v09_Delta_ratio": float(np.nanmean(v09_d_rat)) if v09_d_rat else np.nan,
                        "v09_cov95_A": float(np.mean(v09_cov_a)) if v09_cov_a else np.nan,
                        "v09_cov95_Delta": float(np.mean(v09_cov_d)) if v09_cov_d else np.nan,
                    }
                )
                print(
                    f"  [S1] D={d_n} {sp_label} {regime} (n={reps}): "
                    f"C={np.mean(v1_c_rat):.2f} A={np.mean(v1_a_rat):.2f} "
                    f"cov(C/A/D)=({np.mean(v1_cov_c):.2f}/{np.mean(v1_cov_a):.2f}/"
                    f"{np.mean(v1_cov_d):.2f})",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    h0_ext = df[(df["sparsity"] == "Extreme_60pct") & (df["regime"].str.startswith("H0"))]
    h1_all = df[df["regime"].str.startswith("H1")]
    max_h0_fpr = float(h0_ext["v1_H0_fpr05"].max())
    min_h0_fpr = float(h0_ext["v1_H0_fpr05"].min())
    min_cov = float(
        min(h0_ext["v1_cov95_C"].min(), h0_ext["v1_cov95_A"].min(), h0_ext["v1_cov95_Delta"].min())
    )
    h1_deatt_med = float(h1_all["v1_Delta_deatt_ratio"].median())
    gate = {
        "S1_H0_60pct_fpr_range": [min_h0_fpr, max_h0_fpr],
        "S1_H0_60pct_fpr_pass": bool(0.015 <= min_h0_fpr and max_h0_fpr <= 0.085),
        "S1_H0_60pct_min_cov95": min_cov,
        "S1_H0_60pct_cov95_pass": bool(min_cov >= 0.90),
        "S1_H1_deatt_ratio_median": h1_deatt_med,
        "S1_H1_deatt_pass": bool(0.85 <= h1_deatt_med <= 1.15),
        "S1_raw_minus_CAI_max_fpr": float(h0_ext["raw_minus_CAI_H0_fpr05"].max()),
        "S1_v09_extreme_D80_cov_Delta": float(
            df[(df["D"] == 80) & (df["sparsity"] == "Extreme_60pct")]["v09_cov95_Delta"].mean()
        ),
    }
    return df, gate


# S2: Clash 2 Sparse Contrasts & Zero DE Leakage -------------------------------
def run_s2_sparse_contrasts(n_reps: int = 60) -> tuple[pd.DataFrame, dict]:
    print(f"[S2] Clash 2 Sparse Contrasts & Zero DE Leakage ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 2)
    d_n = 48
    n_batches = 12
    # 6 lineages x 4 subtypes = 24 leaves; Lin0 = Myeloid:
    #   Lin0_Sub0 = CD14_Mono (abundant, +1.5 DE)
    #   Lin0_Sub1 = CD16_Mono (abundant, +1.2 DE)
    #   Lin0_Sub2 = cDC1      (sparse n=0..3, EXACT NULL DE = 0.0!)
    #   Lin0_Sub3 = ASDC      (arm-absent: 0 ctrl donors, present in case!)
    l1_map, l2_names = _make_6x4_tree_labels()
    l2_names[0], l2_names[1], l2_names[2], l2_names[3] = "CD14_Mono", "CD16_Mono", "cDC1", "ASDC"
    l1_map[0] = l1_map[1] = l1_map[2] = l1_map[3] = "Myeloid"
    k_n = len(l2_names)

    v1_cdc1_p, mv_cdc1_p, v09_cdc1_p = [], [], []
    v1_cdc1_bias, mv_cdc1_bias = [], []
    v1_excl_mass, v09_excl_mass = [], []
    v1_asdc_est = []

    for rep in range(n_reps):
        arm = np.array(["ctrl"] * (d_n // 2) + ["case"] * (d_n // 2))
        batch = np.array([f"B{i % n_batches:02d}" for i in range(d_n)])
        batch_eff = rng.normal(0.0, 0.2, size=n_batches)
        donor_lib = rng.lognormal(0.0, 0.25, size=d_n)

        rows_obs, scores_all, sf_all = [], [], []
        for d in range(d_n):
            is_case = arm[d] == "case"
            b_idx = d % n_batches
            # Shared Myeloid donor baseline (triggers shrinkage borrowing in multivariate EB!).
            myeloid_u = rng.normal(0.0, 0.45)
            for k in range(k_n):
                if k == 0:
                    n_c = int(rng.integers(25, 45))
                    eta_dk = 0.5 + myeloid_u + batch_eff[b_idx] + (1.5 if is_case else 0.0)
                elif k == 1:
                    n_c = int(rng.integers(15, 30))
                    eta_dk = 0.4 + myeloid_u + batch_eff[b_idx] + (1.2 if is_case else 0.0)
                elif k == 2:  # cDC1: sparse n=0..3, EXACT NULL DE = 0.0!
                    n_c = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.30, 0.30, 0.20]))
                    eta_dk = 0.3 + myeloid_u + batch_eff[b_idx] + 0.0
                elif k == 3:  # ASDC: strictly absent in ctrl arm!
                    n_c = 0 if not is_case else int(rng.integers(2, 6))
                    eta_dk = 0.2 + myeloid_u + batch_eff[b_idx]
                else:
                    n_c = int(rng.integers(8, 18))
                    eta_dk = 0.1 * (k % 4) + batch_eff[b_idx] + rng.normal(0.0, 0.25)
                if n_c == 0:
                    continue
                clib = donor_lib[d] * rng.lognormal(0.0, 0.25, size=n_c)
                sc, sf = _nb_cell_scores_and_sf(rng, np.full(n_c, eta_dk), clib)
                scores_all.append(sc)
                sf_all.append(sf)
                for _ in range(n_c):
                    rows_obs.append(
                        {
                            "donor": f"D{d:02d}",
                            "arm": arm[d],
                            "batch": batch[d],
                            "L1": l1_map[k],
                            "L2": l2_names[k],
                        }
                    )

        obs_df = pd.DataFrame(rows_obs)
        sc_vec = np.concatenate(scores_all)
        sf_vec = np.concatenate(sf_all)
        st = stream_from_scores(
            sc_vec[:, None],
            obs_df,
            "donor",
            ["L1", "L2"],
            meta_cols=("arm", "batch"),
            size_factors=sf_vec,
            normalized=False,
        )

        # 1. v1.0 Univariate Z-fitted GLS + adaptive frontier F
        con = fit_tree_contrast(
            st, "arm", reference="ctrl", covariates=("batch",), n_permutations=0, seed=rep
        )
        ct = con.celltypes
        row_cdc1 = ct.loc[ct["node"] == "cDC1"].iloc[0]
        row_asdc = ct.loc[ct["node"] == "ASDC"].iloc[0]
        v1_cdc1_p.append(float(row_cdc1["activity_p"]))
        v1_cdc1_bias.append(float(row_cdc1["activity_shift"]))
        v1_asdc_est.append(bool(row_asdc["activity_estimable"]))
        v1_excl_mass.append(float(con.diagnostics["excluded_fraction_mass"]))

        # 2. Negative control: Multivariate Tree+Global EB posterior -> OLS on exposure!
        nc, ns, nq, ninv = st.roll_up()
        vl1, _, _ = compute_level1_variance(nc, nq, ninv, normalized=False)
        means = st.node_means(nc, ns)[:, :k_n, 0]
        tln_f = fit_tln_tree(st.tree, nc)
        act_mv = fit_activity_tree(st.tree, means, vl1[:, :k_n, 0], tln_f.pi_hat.mean(axis=0))
        cdc1_idx = int(np.flatnonzero(st.tree.leaf_names == "cDC1")[0])
        x_arm = (st.sample_obs["arm"] == "case").astype(float).to_numpy()
        b_dum = pd.get_dummies(st.sample_obs["batch"].astype(str), drop_first=True).to_numpy(float)
        x_mv = np.column_stack([np.ones(d_n), x_arm, b_dum - b_dum.mean(axis=0)])
        b1_mv, se_mv, _, dof_mv = _ols(x_mv, act_mv.mu_hat[:, cdc1_idx : cdc1_idx + 1])
        p_mv = float(2.0 * sps.t.sf(abs(b1_mv[0] / max(se_mv[0], 1e-12)), df=max(dof_mv[0], 1.0)))
        mv_cdc1_p.append(p_mv)
        mv_cdc1_bias.append(float(b1_mv[0]))

        # 3. Optional historical v0.9.0 WLS baseline when legacy API is present
        if hasattr(bl, "contrast"):
            s_meta = st.sample_obs
            con09 = bl.contrast(
                sc_vec[:, None],
                obs_df["donor"].to_numpy(),
                obs_df["L2"].to_numpy(),
                s_meta["arm"],
                covariates=s_meta[["batch"]],
                reference="ctrl",
                min_cells=2,
                n_permutations=0,
            )
            v09_excl_mass.append(float(con09.diagnostics.get("excluded_fraction_mass", 0.0)))
            r09_cdc1 = con09.shift.loc[con09.shift["identity"] == "cDC1"]
            if not r09_cdc1.empty and np.isfinite(r09_cdc1["p"].iloc[0]):
                v09_cdc1_p.append(float(r09_cdc1["p"].iloc[0]))

    df = pd.DataFrame(
        [
            {
                "method": "v1_univariate_gls_frontier",
                "cDC1_null_fpr05": float(np.mean(np.array(v1_cdc1_p) < 0.05)),
                "cDC1_mean_shift": float(np.mean(v1_cdc1_bias)),
                "excluded_mass_mean": float(np.mean(v1_excl_mass)),
                "ASDC_estimable_rate": float(np.mean(v1_asdc_est)),
            },
            {
                "method": "neg_ctrl_multivariate_eb_gls",
                "cDC1_null_fpr05": float(np.mean(np.array(mv_cdc1_p) < 0.05)),
                "cDC1_mean_shift": float(np.mean(mv_cdc1_bias)),
                "excluded_mass_mean": 0.0,
                "ASDC_estimable_rate": 1.0,
            },
            {
                "method": "v09_flat_wls_min2",
                "cDC1_null_fpr05": (
                    float(np.mean(np.array(v09_cdc1_p) < 0.05)) if v09_cdc1_p else np.nan
                ),
                "cDC1_mean_shift": np.nan,
                "excluded_mass_mean": float(np.mean(v09_excl_mass)),
                "ASDC_estimable_rate": 0.0,
            },
        ]
    )
    v1_fpr = float(df.loc[0, "cDC1_null_fpr05"])
    mv_fpr = float(df.loc[1, "cDC1_null_fpr05"])
    gate = {
        "S2_v1_cDC1_fpr05": v1_fpr,
        "S2_v1_cDC1_fpr_pass": bool(v1_fpr <= 0.07),
        "S2_neg_ctrl_multivariate_fpr05": mv_fpr,
        "S2_v1_excluded_mass": float(df.loc[0, "excluded_mass_mean"]),
        "S2_v1_mass_conserved_pass": bool(df.loc[0, "excluded_mass_mean"] < 1e-10),
        "S2_ASDC_estimable_rate": float(df.loc[0, "ASDC_estimable_rate"]),
        "S2_ASDC_flagged_pass": bool(df.loc[0, "ASDC_estimable_rate"] == 0.0),
    }
    return df, gate


# S3: Clash 3 Level-1 Variance Endogeneity -------------------------------------
def run_s3_level1_endogeneity(n_reps: int = 120) -> tuple[pd.DataFrame, dict]:
    print(f"[S3] Clash 3 Level-1 Variance Endogeneity ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 3)
    d_n = 50
    arm = np.array([0.0] * (d_n // 2) + [1.0] * (d_n // 2))
    x_des = np.column_stack([np.ones(d_n), arm])
    z_null = x_des[:, :1]

    methods = ("exogenous_depth_trend", "pooled", "smyth_eb", "raw_s2_over_n")
    rows = []
    for scenario, shift_arm, depth_shift in (
        ("H0_zero_inflated_depth_confound", 0.0, True),
        ("H1_shift_0.4_small_n", 0.4, False),
    ):
        betas = {m: [] for m in methods}
        pvals = {m: [] for m in methods}
        for _rep in range(n_reps):
            # Extreme small-n NB skew: n in {1, 2, 3, 5}, 5x donor depth spread!
            # Under depth_shift=True, arm 1 has slightly lower depth (testing depth-skew endogeneity
            # on zero-inflated NB counts where mean and variance are tightly coupled!).
            n_vec = rng.choice([1, 2, 3, 5], size=d_n, p=[0.20, 0.30, 0.30, 0.20])
            donor_lib = rng.lognormal(0.0, 0.55, size=d_n)
            if depth_shift:
                donor_lib[arm == 1] *= 0.65

            means = np.empty(d_n, dtype=np.float64)
            sse = np.empty(d_n, dtype=np.float64)
            sum_inv = np.empty(d_n, dtype=np.float64)
            for d in range(d_n):
                nd = int(n_vec[d])
                # Low-expression zero-inflated NB (~70% zeros -> strong mean-var coupling).
                eta_d = -1.6 + shift_arm * arm[d] + rng.normal(0.0, 0.15)
                mu_prog = donor_lib[d] * np.exp(eta_d)
                mu_hk = donor_lib[d] * 12.0
                c_p = _sample_nb(rng, np.full((nd, 4), mu_prog), disp=0.5)
                c_hk = _sample_nb(rng, np.full((nd, 16), mu_hk), disp=0.25)
                tot = np.maximum(c_p.sum(axis=1) + c_hk.sum(axis=1), 1.0)
                sf = tot / 200.0
                sc = np.log1p(c_p / sf[:, None]).mean(axis=1)
                means[d] = float(sc.mean())
                sse[d] = float(np.sum((sc - means[d]) ** 2))
                sum_inv[d] = float(np.sum(1.0 / sf))

            cnt_2d = n_vec[:, None]
            sse_3d = sse[:, None, None]
            inv_2d = sum_inv[:, None]
            v_exo, _, _ = compute_level1_variance(cnt_2d, sse_3d, inv_2d, normalized=False)
            v_pool, _, _ = compute_level1_variance(cnt_2d, sse_3d, inv_2d, normalized=True)

            # Raw s^2 / n (drops n=1, small floor on 0-SSE cells -> upward weight on zeros).
            s2_raw = np.where(n_vec >= 2, sse / np.maximum(n_vec - 1, 1), np.nan)
            v_raw = np.where(n_vec >= 2, np.maximum(s2_raw, 1e-4) / n_vec, np.nan)

            # Smyth EB shrinkage of s_d^2 toward prior s0^2 (d0=4, still endogenous via SSE).
            gt1 = n_vec >= 2
            s0_sq = float(np.sum(sse[gt1]) / max(np.sum(n_vec[gt1] - 1), 1))
            d0 = 4.0
            df_d = np.maximum(n_vec - 1, 0).astype(float)
            s2_smyth = (d0 * s0_sq + sse) / (d0 + df_d)
            v_smyth = np.maximum(s2_smyth, 1e-6) / n_vec

            var_map = {
                "exogenous_depth_trend": v_exo[:, 0, 0],
                "pooled": v_pool[:, 0, 0],
                "smyth_eb": v_smyth,
                "raw_s2_over_n": v_raw,
            }
            for m_name, v_arr in var_map.items():
                ok = np.isfinite(v_arr) & (v_arr > 0)
                w_dl = _dl_weights(z_null[ok], means[ok], v_arr[ok])
                b1, se, _, dof = _ols(x_des[ok], means[ok : ok + 1] if False else means[ok], w=w_dl)
                betas[m_name].append(float(b1[0]))
                p_m = float(2.0 * sps.t.sf(abs(b1[0] / max(se[0], 1e-12)), df=max(dof[0], 1.0)))
                pvals[m_name].append(p_m)

        for m_name in methods:
            b_arr = np.array(betas[m_name])
            p_arr = np.array(pvals[m_name])
            rows.append(
                {
                    "scenario": scenario,
                    "method": m_name,
                    "mean_beta": float(np.mean(b_arr)),
                    "sd_beta": float(np.std(b_arr, ddof=1)),
                    "rej05": float(np.mean(p_arr < 0.05)),
                }
            )

    df = pd.DataFrame(rows)
    r_h0 = df[
        (df["scenario"] == "H0_zero_inflated_depth_confound")
        & (df["method"] == "exogenous_depth_trend")
    ].iloc[0]
    r_raw = df[
        (df["scenario"] == "H0_zero_inflated_depth_confound") & (df["method"] == "raw_s2_over_n")
    ].iloc[0]
    gate = {
        "S3_exogenous_H0_abs_bias": float(abs(r_h0["mean_beta"])),
        "S3_exogenous_H0_bias_pass": bool(abs(r_h0["mean_beta"]) < 0.02),
        "S3_exogenous_H0_fpr05": float(r_h0["rej05"]),
        "S3_exogenous_H0_fpr_pass": bool(r_h0["rej05"] <= 0.07),
        "S3_raw_s2_H0_bias": float(r_raw["mean_beta"]),
        "S3_raw_s2_H0_fpr05": float(r_raw["rej05"]),
    }
    return df, gate


# S4: Multi-Tier Telescoping ---------------------------------------------------
def run_s4_telescoping(n_reps: int = 40) -> tuple[pd.DataFrame, dict]:
    print(f"[S4] Multi-Tier Telescoping (4 -> 16 tree, {n_reps} reps)...")
    rng = np.random.default_rng(SEED + 4)
    d_n = 36
    # L1 = 4 lineages (CD8_T, CD4_T, Myeloid, B_cell), L2 = 4 subtypes each = 16 leaves.
    lin_defs = [
        ("CD8_T", ["CD8_Naive", "CD8_CM", "CD8_EM", "CD8_TEM"]),
        ("CD4_T", ["CD4_Naive", "CD4_CM", "CD4_EM", "CD4_Treg"]),
        ("Myeloid", ["CD14_Mono", "CD16_Mono", "cDC2", "pDC"]),
        ("B_cell", ["B_Naive", "B_Mem", "B_Int", "Plasmablast"]),
    ]
    rows = []
    for regime in ("A_turnover_only", "B_uniform_DE"):
        turn_shares, intr_shares, max_res = [], [], []
        for rep in range(n_reps):
            obs_rows, sc_list, sf_list = [], [], []
            for d in range(d_n):
                arm = "case" if d >= d_n // 2 else "ctrl"
                dlib = float(rng.lognormal(0.0, 0.20))
                for l1_name, sub_list in lin_defs:
                    n_lin = int(rng.integers(55, 80))
                    if l1_name == "CD8_T" and regime == "A_turnover_only":
                        # Parent CD8_T total fixed; subtype fractions shift CD8_Naive -> CD8_TEM.
                        probs = (
                            np.array([0.55, 0.15, 0.15, 0.15])
                            if arm == "ctrl"
                            else np.array([0.10, 0.15, 0.15, 0.60])
                        )
                    else:
                        probs = np.array([0.25, 0.25, 0.25, 0.25])
                    sub_cnt = rng.multinomial(n_lin, probs)
                    for si, sub_name in enumerate(sub_list):
                        nc = int(sub_cnt[si])
                        if nc == 0:
                            continue
                        if l1_name == "CD8_T":
                            # Baseline subtype gradient: CD8_Naive=-0.8, CD8_TEM=+1.4
                            base = [-0.8, 0.0, 0.5, 1.4][si]
                            shift = 1.0 if (regime == "B_uniform_DE" and arm == "case") else 0.0
                        else:
                            base, shift = 0.0, 0.0
                        eta = base + shift + rng.normal(0.0, 0.12)
                        clib = dlib * rng.lognormal(0.0, 0.2, size=nc)
                        sc, sf = _nb_cell_scores_and_sf(rng, np.full(nc, eta), clib)
                        sc_list.append(sc)
                        sf_list.append(sf)
                        for _ in range(nc):
                            obs_rows.append(
                                {"donor": f"D{d:02d}", "arm": arm, "L1": l1_name, "L2": sub_name}
                            )

            obs_df = pd.DataFrame(obs_rows)
            st = stream_from_scores(
                np.concatenate(sc_list)[:, None],
                obs_df,
                "donor",
                ["L1", "L2"],
                meta_cols=("arm",),
                size_factors=np.concatenate(sf_list),
                normalized=False,
            )
            con = fit_tree_contrast(st, "arm", reference="ctrl", n_permutations=0, seed=rep)
            tele = con.telescoping
            r_cd8 = tele.loc[tele["parent"] == "CD8_T"].iloc[0]
            ts = float(r_cd8["turnover_abs_share"])
            turn_shares.append(ts)
            intr_shares.append(1.0 - ts)
            max_res.append(float(np.max(np.abs(tele["closure_residual"]))))

        rows.append(
            {
                "regime": regime,
                "mean_turnover_share": float(np.mean(turn_shares)),
                "mean_intrinsic_share": float(np.mean(intr_shares)),
                "max_closure_residual": float(np.max(max_res)),
            }
        )

    df = pd.DataFrame(rows)
    a_turn = float(df.loc[df["regime"] == "A_turnover_only", "mean_turnover_share"].iloc[0])
    b_intr = float(df.loc[df["regime"] == "B_uniform_DE", "mean_intrinsic_share"].iloc[0])
    gate = {
        "S4_A_turnover_share": a_turn,
        "S4_A_pass": bool(a_turn > 0.90),
        "S4_B_intrinsic_share": b_intr,
        "S4_B_pass": bool(b_intr > 0.90),
        "S4_max_closure_residual": float(df["max_closure_residual"].max()),
        "S4_closure_pass": bool(df["max_closure_residual"].max() < 1e-10),
    }
    return df, gate


# S5: TLN vs Dirichlet-Multinomial ---------------------------------------------
def run_s5_tln_vs_dm(n_reps: int = 40) -> tuple[pd.DataFrame, dict]:
    print(f"[S5] TLN vs Dirichlet-Multinomial on Positive Sibling Co-variation ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 5)
    d_n = 60
    # 4 lineages x 4 subtypes = 16 leaves.
    # Inside T_cell: (CD4_Naive, CD8_Naive, CD4_Mem, CD8_Mem) where naive siblings
    # share a strong positive donor factor (r ~ +0.75) while other lineages have 35% zeros.
    lin_defs = [
        ("T_cell", ["CD4_Naive", "CD8_Naive", "CD4_Mem", "CD8_Mem"]),
        ("Myeloid", ["M1", "M2", "M3", "M4"]),
        ("B_cell", ["B1", "B2", "B3", "B4"]),
        ("NK_cell", ["NK1", "NK2", "NK3", "NK4"]),
    ]
    l1_list = [p for p, subs in lin_defs for _ in subs]
    l2_list = [s for _, subs in lin_defs for s in subs]
    k_n = len(l2_list)
    mu_fixed = np.linspace(1.5, -1.5, k_n)

    tln_r, dm_r, clr_r = [], [], []
    tln_c_rat, dm_c_rat = [], []
    zero_fracs = []

    for _rep in range(n_reps):
        # Generate true simplex pi with positive correlation between CD4_Naive and CD8_Naive.
        z_naive = rng.normal(0.0, 1.15, size=d_n)
        # Parent lineage proportions: T_cell ~ 50%, others ~ 17% each.
        w_lin = rng.dirichlet([15.0, 5.0, 5.0, 5.0], size=d_n)
        pi_true = np.zeros((d_n, k_n), dtype=np.float64)
        # Within T_cell: log-odds of (CD4_Naive, CD8_Naive, CD4_Mem, CD8_Mem)
        eta_t = np.column_stack(
            [
                z_naive + rng.normal(0.0, 0.35, size=d_n),
                z_naive + rng.normal(0.0, 0.35, size=d_n),
                -z_naive + rng.normal(0.0, 0.35, size=d_n),
                -z_naive + rng.normal(0.0, 0.35, size=d_n),
            ]
        )
        et_s = np.exp(eta_t - eta_t.max(axis=1, keepdims=True))
        w_t = et_s / et_s.sum(axis=1, keepdims=True)
        pi_true[:, 0:4] = w_lin[:, [0]] * w_t
        # Other 3 lineages: skewed with rare subtypes producing ~35% zeros at n_cells=120.
        for g_idx in range(1, 4):
            w_g = rng.dirichlet([6.0, 2.0, 0.4, 0.3], size=d_n)
            pi_true[:, g_idx * 4 : (g_idx + 1) * 4] = w_lin[:, [g_idx]] * w_g

        # Exact true composition variance C_true = Var(pi_true @ mu_fixed)
        c_true = float(np.var(pi_true @ mu_fixed, ddof=0))
        counts = np.array([rng.multinomial(120, pi_true[d]) for d in range(d_n)], dtype=np.int64)
        zero_fracs.append(float(np.mean(counts == 0)))

        tree, _ = CellTypeTree.from_obs(pd.DataFrame({"L1": l1_list, "L2": l2_list}), ["L1", "L2"])
        # Align count columns explicitly to tree.leaf_names (no positional mismatch!).
        leaf_order = [l2_list.index(str(nm)) for nm in tree.leaf_names]
        counts_tree = counts[:, leaf_order]
        nc, _, _, _ = tree.roll_up(counts_tree, np.zeros((d_n, k_n, 1)), np.zeros((d_n, k_n, 1)))
        tln = fit_tln_tree(tree, nc)
        idx_cd4n = int(np.flatnonzero(tree.leaf_names == "CD4_Naive")[0])
        idx_cd8n = int(np.flatnonzero(tree.leaf_names == "CD8_Naive")[0])
        r_tln = float(np.corrcoef(tln.pi_hat[:, idx_cd4n], tln.pi_hat[:, idx_cd8n])[0, 1])
        tln_r.append(r_tln)

        # Composition variance C_hat under TLN (using fixed mu_fixed, zero activity variance)
        mu_ordered = mu_fixed[leaf_order]
        mu_mat = np.broadcast_to(mu_ordered[None, :], (d_n, k_n)).copy()
        v_zero = np.zeros((d_n, k_n, k_n), dtype=np.float64)
        c_tln = decompose_full_posterior(tln.pi_hat, tln.v_pi, mu_mat, v_zero)["composition"]
        tln_c_rat.append(c_tln / max(c_true, 1e-12))

        # Competitor 1: v0.9.0 Dirichlet-Multinomial (eb_dirichlet_props)
        pi_dm, v_dm, _ = eb_dirichlet_props(counts)
        r_dm = float(np.corrcoef(pi_dm[:, 0], pi_dm[:, 1])[0, 1])
        dm_r.append(r_dm)
        c_dm = decompose_full_posterior(
            pi_dm, v_dm, np.broadcast_to(mu_fixed[None, :], (d_n, k_n)), v_zero
        )["composition"]
        dm_c_rat.append(c_dm / max(c_true, 1e-12))

        # Competitor 2: CLR + 0.5 correlation between CD4_Naive and CD8_Naive
        log_c = np.log(counts + 0.5)
        clr = log_c - log_c.mean(axis=1, keepdims=True)
        clr_r.append(float(np.corrcoef(clr[:, 0], clr[:, 1])[0, 1]))

    df = pd.DataFrame(
        [
            {
                "method": "v1_TLN",
                "mean_r_sibling": float(np.mean(tln_r)),
                "mean_C_ratio": float(np.mean(tln_c_rat)),
                "mean_zero_frac": float(np.mean(zero_fracs)),
            },
            {
                "method": "v09_Dirichlet_Multinomial",
                "mean_r_sibling": float(np.mean(dm_r)),
                "mean_C_ratio": float(np.mean(dm_c_rat)),
                "mean_zero_frac": float(np.mean(zero_fracs)),
            },
            {
                "method": "CLR_plus_0.5",
                "mean_r_sibling": float(np.mean(clr_r)),
                "mean_C_ratio": np.nan,
                "mean_zero_frac": float(np.mean(zero_fracs)),
            },
        ]
    )
    r_val = float(df.loc[0, "mean_r_sibling"])
    c_val = float(df.loc[0, "mean_C_ratio"])
    gate = {
        "S5_TLN_r_sibling": r_val,
        "S5_TLN_r_pass": bool(r_val > 0.55),
        "S5_TLN_C_ratio": c_val,
        "S5_TLN_C_pass": bool(0.95 <= c_val <= 1.05),
        "S5_DM_r_sibling": float(df.loc[1, "mean_r_sibling"]),
        "S5_DM_C_ratio": float(df.loc[1, "mean_C_ratio"]),
    }
    return df, gate


# S6: Global vs Branch vs Leaf Attribution & Heywood Guard ---------------------
def run_s6_attribution_heywood(n_reps: int = 40) -> tuple[pd.DataFrame, dict]:
    print(f"[S6] Global/Branch/Leaf Attribution & D=16 Heywood Barrier ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 6)
    l1_list, l2_list = _make_6x4_tree_labels()
    tree, _ = CellTypeTree.from_obs(pd.DataFrame({"L1": l1_list, "L2": l2_list}), ["L1", "L2"])
    l_n = tree.n_leaves
    pi_bar = np.full(l_n, 1.0 / l_n)
    lin0_node = int(np.flatnonzero(tree.node_names == "Lin0")[0])
    lin0_leaves = tree.leaf_indices[lin0_node]

    rows = []
    # Regimes (i)-(iii): D=48, check BIC global selection + variance share attribution
    reg_specs = [
        ("i_pan_lineage_global", 48, 0.85, 0.15, 0.15),
        ("ii_myeloid_branch_only", 48, 0.0, 1.0, 0.15),
        ("iii_single_leaf_pb", 48, 0.0, 0.0, 1.0),
        ("iv_D16_heywood_stress", 16, 1.2, 0.0, 0.0),
    ]
    for reg, d_n, g_sd, b_sd, l_sd in reg_specs:
        sel_glob = []
        g_share_est, b_share_est, l_share_est = [], [], []
        g_share_true, b_share_true, l_share_true = [], [], []
        heywood_chung, heywood_uncon = [], []

        for _rep in range(n_reps):
            v_l1 = np.full((d_n, l_n), 0.03)
            eps = rng.normal(0.0, np.sqrt(0.03), size=(d_n, l_n))
            xi = rng.normal(0.0, 1.0, size=(d_n, 1))
            y = eps.copy()

            g_var = np.zeros(l_n)
            b_var = np.zeros(l_n)
            l_var = np.zeros(l_n)

            if reg == "i_pan_lineage_global":
                y += xi * g_sd
                g_var[:] = g_sd**2
                for a in tree.children[tree.root]:
                    lf_a = tree.leaf_indices[int(a)]
                    y[:, lf_a] += rng.normal(0.0, b_sd, size=(d_n, 1))
                    b_var[lf_a] = b_sd**2
                y += rng.normal(0.0, l_sd, size=(d_n, l_n))
                l_var[:] = l_sd**2
            elif reg == "ii_myeloid_branch_only":
                y[:, lin0_leaves] += rng.normal(0.0, b_sd, size=(d_n, 1))
                b_var[lin0_leaves] = b_sd**2
                y += rng.normal(0.0, l_sd, size=(d_n, l_n))
                l_var[:] = l_sd**2
            elif reg == "iii_single_leaf_pb":
                y[:, 0] += rng.normal(0.0, l_sd, size=d_n)
                l_var[0] = l_sd**2
                y[:, 1:] += rng.normal(0.0, 0.15, size=(d_n, l_n - 1))
                l_var[1:] = 0.15**2
            else:  # iv_D16_heywood_stress: zero true tau_sq!
                y += xi * g_sd
                g_var[:] = g_sd**2

            tot_t = float(np.sum(g_var + b_var + l_var))
            g_share_true.append(float(np.sum(g_var)) / tot_t)
            b_share_true.append(float(np.sum(b_var)) / tot_t)
            l_share_true.append(float(np.sum(l_var)) / tot_t)

            fit = fit_activity_tree(tree, y, v_l1, pi_bar)
            sel_glob.append(float(fit.global_axis_selected))
            g_e = float(np.sum(fit.gamma**2))
            b_e = sum(
                float(fit.omega_sq[int(a)]) * len(tree.leaf_indices[int(a)])
                for a in range(l_n, tree.n_nodes - 1)
            )
            l_e = float(np.sum(fit.tau_sq))
            tot_e = max(g_e + b_e + l_e, 1e-12)
            g_share_est.append(g_e / tot_e)
            b_share_est.append(b_e / tot_e)
            l_share_est.append(l_e / tot_e)

            if reg == "iv_D16_heywood_stress":
                heywood_chung.append(float(np.any(fit.tau_sq <= 1e-6)))
                prec = 1.0 / v_l1
                fit_unc = _fit_activity_em(
                    tree, y, prec, pi_bar, use_global=True, chung_eta=0.0, max_iter=80
                )
                heywood_uncon.append(float(np.any(fit_unc.tau_sq <= 1e-6)))

        rows.append(
            {
                "regime": reg,
                "D": d_n,
                "bic_global_select_rate": float(np.mean(sel_glob)),
                "true_global_share": float(np.mean(g_share_true)),
                "est_global_share": float(np.mean(g_share_est)),
                "true_branch_share": float(np.mean(b_share_true)),
                "est_branch_share": float(np.mean(b_share_est)),
                "true_leaf_share": float(np.mean(l_share_true)),
                "est_leaf_share": float(np.mean(l_share_est)),
                "chung_heywood_collapse_rate": (
                    float(np.mean(heywood_chung)) if heywood_chung else np.nan
                ),
                "unconstrained_heywood_collapse_rate": (
                    float(np.mean(heywood_uncon)) if heywood_uncon else np.nan
                ),
            }
        )

    df = pd.DataFrame(rows)
    r_i = df.loc[df["regime"] == "i_pan_lineage_global"].iloc[0]
    r_ii = df.loc[df["regime"] == "ii_myeloid_branch_only"].iloc[0]
    r_iii = df.loc[df["regime"] == "iii_single_leaf_pb"].iloc[0]
    r_iv = df.loc[df["regime"] == "iv_D16_heywood_stress"].iloc[0]
    max_share_err = max(
        abs(float(r["est_global_share"]) - float(r["true_global_share"]))
        for _, r in df.iloc[:3].iterrows()
    )
    gate = {
        "S6_i_global_select_rate": float(r_i["bic_global_select_rate"]),
        "S6_i_pass": bool(r_i["bic_global_select_rate"] >= 0.90),
        "S6_ii_iii_reject_min": float(
            min(1.0 - r_ii["bic_global_select_rate"], 1.0 - r_iii["bic_global_select_rate"])
        ),
        "S6_ii_iii_pass": bool(
            (1.0 - r_ii["bic_global_select_rate"]) >= 0.85
            and (1.0 - r_iii["bic_global_select_rate"]) >= 0.85
        ),
        "S6_iv_chung_heywood_rate": float(r_iv["chung_heywood_collapse_rate"]),
        "S6_iv_uncon_heywood_rate": float(r_iv["unconstrained_heywood_collapse_rate"]),
        "S6_iv_heywood_pass": bool(r_iv["chung_heywood_collapse_rate"] == 0.0),
        "S6_max_global_share_err": float(max_share_err),
        "S6_share_err_pass": bool(max_share_err <= 0.12),
    }
    return df, gate


# S7: Longitudinal (1|donor) & Continuous Simpson's Cancellation ---------------
def run_s7_longitudinal_continuous(
    n_reps_null: int = 80, n_reps_alt: int = 60
) -> tuple[pd.DataFrame, dict]:
    print(
        f"[S7] Longitudinal (1|donor) & Continuous Cancellation "
        f"(null={n_reps_null}, alt={n_reps_alt})..."
    )
    rng = np.random.default_rng(SEED + 7)
    lin_defs = [("T", ["T1", "T2"]), ("M", ["M1", "M2"]), ("B", ["B1", "B2"])]
    l1_list = [p for p, subs in lin_defs for _ in subs]
    l2_list = [s for _, subs in lin_defs for s in subs]
    k_n = len(l2_list)
    base_eta = np.array([1.2, 0.8, -0.9, -1.1, 0.1, -0.2])

    scenarios = [
        ("A1_paired_null_U10_webb6", True, 10, False, n_reps_null),
        ("A2_paired_shift_U12", True, 12, False, n_reps_alt),
        ("B1_continuous_null_D40", False, 40, True, n_reps_null),
        ("B2_continuous_cancellation_D40", False, 40, True, n_reps_alt),
    ]
    rows = []
    for scen, is_paired, n_subj, _is_cont, reps in scenarios:
        p_bulk, p_tot, p_comp, p_act, p_dir, p_ind, p_int = [], [], [], [], [], [], []
        for rep in range(reps):
            obs_rows, sc_list, sf_list = [], [], []
            if is_paired:
                # 2 visits per donor (D0 vs D28), strong donor random intercept.
                u_pi = rng.normal(0.0, 0.55, size=(n_subj, k_n))
                u_mu = rng.normal(0.0, 0.55, size=(n_subj, k_n))
                for u in range(n_subj):
                    for v in range(2):
                        s_id = f"U{u:02d}_V{v}"
                        arm = "post" if v == 1 else "pre"
                        is_alt = (scen == "A2_paired_shift_U12") and (v == 1)
                        log_p = u_pi[u] + rng.normal(0.0, 0.15, size=k_n)
                        if is_alt:
                            log_p[0] += 0.7
                            log_p[2] -= 0.7
                        pr = np.exp(log_p - log_p.max())
                        pr /= pr.sum()
                        cnt = np.maximum(rng.multinomial(160, pr), 1)
                        dlib = float(rng.lognormal(0.0, 0.2))
                        for k in range(k_n):
                            nc = int(cnt[k])
                            eta = (
                                base_eta[k]
                                + u_mu[u, k]
                                + (0.65 if is_alt else 0.0)
                                + rng.normal(0.0, 0.12)
                            )
                            clib = dlib * rng.lognormal(0.0, 0.2, size=nc)
                            sc, sf = _nb_cell_scores_and_sf(rng, np.full(nc, eta), clib)
                            sc_list.append(sc)
                            sf_list.append(sf)
                            for _ in range(nc):
                                obs_rows.append(
                                    {
                                        "donor": f"U{u:02d}",
                                        "sample": s_id,
                                        "exp": arm,
                                        "L1": l1_list[k],
                                        "L2": l2_list[k],
                                    }
                                )
                obs_df = pd.DataFrame(obs_rows)
                st = stream_from_scores(
                    np.concatenate(sc_list)[:, None],
                    obs_df,
                    "donor",
                    ["L1", "L2"],
                    sample_key="sample",
                    meta_cols=("exp",),
                    size_factors=np.concatenate(sf_list),
                    normalized=False,
                )
                con = fit_tree_contrast(st, "exp", reference="pre", n_permutations=199, seed=rep)
                # Bulk paired t-test
                nc, ns, _, _ = st.roll_up()
                yb = ns[:, st.tree.root, 0] / nc[:, st.tree.root]
                pre_m = st.sample_obs["exp"].to_numpy() == "pre"
                _, pb = sps.ttest_rel(yb[~pre_m], yb[pre_m])
                p_bulk.append(float(pb))
            else:
                z_exp = rng.normal(0.0, 1.0, size=n_subj)
                for d in range(n_subj):
                    log_p = rng.normal(0.0, 0.3, size=k_n)
                    if scen == "B2_continuous_cancellation_D40":
                        # High-expr T1/T2 drop with z, low-expr M1/M2 rise -> negative C.
                        log_p[0:2] -= 0.55 * z_exp[d]
                        log_p[2:4] += 0.55 * z_exp[d]
                    pr = np.exp(log_p - log_p.max())
                    pr /= pr.sum()
                    cnt = np.maximum(rng.multinomial(180, pr), 1)
                    dlib = float(rng.lognormal(0.0, 0.2))
                    for k in range(k_n):
                        nc = int(cnt[k])
                        # Opposing positive activity cancels negative composition in bulk.
                        a_shift = (
                            0.28 * z_exp[d] if scen == "B2_continuous_cancellation_D40" else 0.0
                        )
                        eta = base_eta[k] + a_shift + rng.normal(0.0, 0.2)
                        clib = dlib * rng.lognormal(0.0, 0.2, size=nc)
                        sc, sf = _nb_cell_scores_and_sf(rng, np.full(nc, eta), clib)
                        sc_list.append(sc)
                        sf_list.append(sf)
                        for _ in range(nc):
                            obs_rows.append(
                                {
                                    "donor": f"D{d:02d}",
                                    "exp": float(z_exp[d]),
                                    "L1": l1_list[k],
                                    "L2": l2_list[k],
                                }
                            )
                obs_df = pd.DataFrame(obs_rows)
                st = stream_from_scores(
                    np.concatenate(sc_list)[:, None],
                    obs_df,
                    "donor",
                    ["L1", "L2"],
                    meta_cols=("exp",),
                    size_factors=np.concatenate(sf_list),
                    normalized=False,
                )
                con = fit_tree_contrast(
                    st, "exp", exposure_type="continuous", n_permutations=199, seed=rep
                )
                nc, ns, _, _ = st.roll_up()
                yb = ns[:, st.tree.root, 0] / nc[:, st.tree.root]
                _, pb = sps.pearsonr(st.sample_obs["exp"].to_numpy(float), yb)
                p_bulk.append(float(pb))

            r0 = con.donor_split.iloc[0]
            p_tot.append(float(r0["total_p"]))
            p_comp.append(float(r0["composition_p"]))
            p_act.append(float(r0["activity_p"]))
            p_dir.append(float(r0["direct_ref_p"]))
            p_ind.append(float(r0["indirect_ref_p"]))
            p_int.append(float(r0["interaction_shift_p"]))

        rows.append(
            {
                "scenario": scen,
                "n_reps": reps,
                "bulk_rej05": float(np.mean(np.array(p_bulk) < 0.05)),
                "total_rej05": float(np.mean(np.array(p_tot) < 0.05)),
                "composition_rej05": float(np.mean(np.array(p_comp) < 0.05)),
                "activity_rej05": float(np.mean(np.array(p_act) < 0.05)),
                "direct_ref_rej05": float(np.mean(np.array(p_dir) < 0.05)),
                "indirect_ref_rej05": float(np.mean(np.array(p_ind) < 0.05)),
                "interaction_rej05": float(np.mean(np.array(p_int) < 0.05)),
            }
        )

    df = pd.DataFrame(rows)
    null_rows = df[df["scenario"].str.contains("null")]
    null_max = float(
        null_rows[
            [
                "total_rej05",
                "composition_rej05",
                "activity_rej05",
                "direct_ref_rej05",
                "indirect_ref_rej05",
            ]
        ]
        .max()
        .max()
    )
    cancel_r = df.loc[df["scenario"] == "B2_continuous_cancellation_D40"].iloc[0]
    gate = {
        "S7_null_max_fpr05": null_max,
        "S7_null_pass": bool(null_max <= 0.09),
        "S7_cancel_comp_power": float(cancel_r["composition_rej05"]),
        "S7_cancel_act_power": float(cancel_r["activity_rej05"]),
        "S7_cancel_bulk_power": float(cancel_r["bulk_rej05"]),
        "S7_cancel_pass": bool(
            cancel_r["composition_rej05"] >= 0.90
            and cancel_r["activity_rej05"] >= 0.90
            and cancel_r["bulk_rej05"] < 0.25
        ),
    }
    return df, gate


# S8: Clash 4 Annotation Uncertainty Adversarial Audit -------------------------
def run_s8_annotation_audit(n_reps: int = 60) -> tuple[pd.DataFrame, dict]:
    print(f"[S8] Clash 4 Annotation Uncertainty Audit & Soft/Hard Bias ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 8)
    d_n = 40
    lin_defs = [
        ("CD8_T", ["CD8_Naive", "CD8_Mem", "CD8_Eff"]),
        ("CD4_T", ["CD4_Naive", "CD4_Mem", "CD4_Treg"]),
        ("Myeloid", ["CD14_Mono", "CD16_Mono", "cDC2"]),
    ]
    l1_list = [p for p, subs in lin_defs for _ in subs]
    l2_list = [s for _, subs in lin_defs for s in subs]
    k_n = len(l2_list)  # 9 leaves
    tree, _ = CellTypeTree.from_obs(pd.DataFrame({"L1": l1_list, "L2": l2_list}), ["L1", "L2"])
    idx_naive = int(np.flatnonzero(tree.leaf_names == "CD8_Naive")[0])
    idx_mem = int(np.flatnonzero(tree.leaf_names == "CD8_Mem")[0])

    # True biology: ZERO composition shift (all proportions constant!), ZERO CD8_Naive DE,
    # pure difference in baseline means (CD8_Naive=-1.0, CD8_Mem=+1.5), and in CASE arm,
    # Inflamed CD8_Naive cells drop confidence 0.95 -> 0.65 (bleeding 0.35 into CD8_Mem).
    audit_p_vals, audit_flag_rate = [], []
    hard_tree_da_shift, promo_fake_da_shift = [], []
    hard_tree_act_shift, soft_avg_fake_act_shift = [], []

    for _rep in range(n_reps):
        obs_rows, sc_list, probs_list = [], [], []
        for d in range(d_n):
            arm = "case" if d >= d_n // 2 else "ctrl"
            # True counts per leaf: identical proportions in ctrl & case!
            cnt = rng.multinomial(270, np.full(k_n, 1.0 / k_n))
            for k in range(k_n):
                nc = int(cnt[k])
                if nc == 0:
                    continue
                lf_name = str(tree.leaf_names[k])
                par_name = str(tree.node_names[int(tree.parent[k])])
                base_m = -1.0 if k == idx_naive else (1.5 if k == idx_mem else 0.0)
                sc = rng.normal(base_m, 0.35, size=nc)
                sc_list.append(sc)
                q_block = np.full((nc, k_n), 0.005, dtype=np.float64)
                if k == idx_naive and arm == "case":
                    # Disease-differential confidence drop: 0.95 -> 0.65, bleeding into CD8_Mem!
                    conf = np.clip(rng.normal(0.65, 0.08, size=nc), 0.51, 0.85)
                    q_block[:, idx_naive] = conf
                    q_block[:, idx_mem] = 1.0 - conf - 0.005 * (k_n - 2)
                else:
                    conf = np.clip(rng.normal(0.95, 0.02, size=nc), 0.85, 0.99)
                    q_block[:, k] = conf
                    rem = (1.0 - conf) / (k_n - 1)
                    for j in range(k_n):
                        if j != k:
                            q_block[:, j] = rem
                q_block = np.clip(q_block, 1e-4, 1.0)
                q_block /= q_block.sum(axis=1, keepdims=True)
                probs_list.append(q_block)
                for _ in range(nc):
                    obs_rows.append(
                        {"donor": f"D{d:02d}", "arm": arm, "L1": par_name, "L2": lf_name}
                    )

        obs_df = pd.DataFrame(obs_rows)
        sc_vec = np.concatenate(sc_list)
        q_mat = np.vstack(probs_list)
        leaf_codes = np.array(
            [int(np.flatnonzero(tree.leaf_names == v)[0]) for v in obs_df["L2"].astype(str)]
        )

        # 1. v1.0 Hard tree + annotation_audit()
        aud = annotation_audit(
            obs_df, tree, leaf_codes, "donor", probs=q_mat, exposure_key="arm", reference="ctrl"
        )
        r_aud = aud.nodes.loc[aud.nodes["node"] == "CD8_Naive"].iloc[0]
        audit_p_vals.append(float(r_aud["exposure_conf_p"]))
        audit_flag_rate.append(float(r_aud["differential_drop_flag"]))

        st_hard = stream_from_scores(
            sc_vec[:, None], obs_df, "donor", ["L1", "L2"], meta_cols=("arm",)
        )
        con_hard = fit_tree_contrast(st_hard, "arm", reference="ctrl", n_permutations=0)
        r_h = con_hard.celltypes.loc[con_hard.celltypes["node"] == "CD8_Naive"].iloc[0]
        hard_tree_da_shift.append(float(r_h["prop_shift"]))
        hard_tree_act_shift.append(float(r_h["activity_shift"]))

        # 2. Naive soft-averaging (anti-pattern): cell weighted into CD8_Mem by Q -> fake DE shift!
        s_codes = obs_df["donor"].str.slice(1).astype(int).to_numpy()
        arm_d = np.array([1 if d >= d_n // 2 else 0 for d in range(d_n)])
        m_soft = np.zeros((d_n, k_n))
        for d in range(d_n):
            m_d = s_codes == d
            num = q_mat[m_d].T @ sc_vec[m_d]
            den = np.maximum(q_mat[m_d].sum(axis=0), 1e-12)
            m_soft[d] = num / den
        # Fake CD8_Mem activity shift fabricated solely by CD8_Naive bleeding into CD8_Mem in case!
        soft_avg_fake_act_shift.append(
            float(m_soft[arm_d == 1, idx_mem].mean() - m_soft[arm_d == 0, idx_mem].mean())
        )

        # 3. Hard confidence promotion (anti-pattern): drop/promote cells with max_q < 0.80!
        keep_hi = q_mat.max(axis=1) >= 0.80
        p_promo = np.zeros(d_n)
        for d in range(d_n):
            m_d = s_codes == d
            p_promo[d] = float(
                np.sum(m_d & keep_hi & (leaf_codes == idx_naive)) / max(np.sum(m_d), 1)
            )
        promo_fake_da_shift.append(float(p_promo[arm_d == 1].mean() - p_promo[arm_d == 0].mean()))

    df = pd.DataFrame(
        [
            {
                "method": "v1_hard_tree_plus_audit",
                "audit_power_p01": float(np.mean(np.array(audit_p_vals) < 0.01)),
                "audit_flag_rate": float(np.mean(audit_flag_rate)),
                "CD8_Naive_prop_shift": float(np.mean(hard_tree_da_shift)),
                "CD8_Mem_or_Naive_act_bias": float(np.mean(hard_tree_act_shift)),
            },
            {
                "method": "anti_pattern_naive_soft_avg",
                "audit_power_p01": np.nan,
                "audit_flag_rate": np.nan,
                "CD8_Naive_prop_shift": np.nan,
                "CD8_Mem_or_Naive_act_bias": float(np.mean(soft_avg_fake_act_shift)),
            },
            {
                "method": "anti_pattern_hard_conf_promotion",
                "audit_power_p01": np.nan,
                "audit_flag_rate": np.nan,
                "CD8_Naive_prop_shift": float(np.mean(promo_fake_da_shift)),
                "CD8_Mem_or_Naive_act_bias": np.nan,
            },
        ]
    )
    aud_pow = float(df.loc[0, "audit_power_p01"])
    gate = {
        "S8_audit_power_p01": aud_pow,
        "S8_audit_pass": bool(aud_pow >= 0.90),
        "S8_soft_avg_fake_act_bias": float(df.loc[1, "CD8_Mem_or_Naive_act_bias"]),
        "S8_hard_promo_fake_da_shift": float(df.loc[2, "CD8_Naive_prop_shift"]),
    }
    return df, gate


# Entrypoint -------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--exps", type=str, default="S1,S2,S3,S4,S5,S6,S7,S8")
    parser.add_argument("--reps-scale", type=float, default=1.0)
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    exps = {e.strip().upper() for e in args.exps.split(",") if e.strip()}
    sc = args.reps_scale

    t0 = time.perf_counter()
    gates: dict = {}

    if "S1" in exps:
        df1, g1 = run_s1_sparsity_closure(
            n_reps=max(10, int(round(30 * sc))), n_reps_h0=max(20, int(round(60 * sc)))
        )
        df1.to_csv(out / "s1_sparsity_closure.csv", index=False)
        gates.update(g1)
        print("  S1 gate:", json.dumps(g1))
    if "S2" in exps:
        df2, g2 = run_s2_sparse_contrasts(n_reps=max(15, int(round(60 * sc))))
        df2.to_csv(out / "s2_sparse_contrasts.csv", index=False)
        gates.update(g2)
        print("  S2 gate:", json.dumps(g2))
    if "S3" in exps:
        df3, g3 = run_s3_level1_endogeneity(n_reps=max(30, int(round(120 * sc))))
        df3.to_csv(out / "s3_level1_endogeneity.csv", index=False)
        gates.update(g3)
        print("  S3 gate:", json.dumps(g3))
    if "S4" in exps:
        df4, g4 = run_s4_telescoping(n_reps=max(15, int(round(40 * sc))))
        df4.to_csv(out / "s4_telescoping.csv", index=False)
        gates.update(g4)
        print("  S4 gate:", json.dumps(g4))
    if "S5" in exps:
        df5, g5 = run_s5_tln_vs_dm(n_reps=max(15, int(round(40 * sc))))
        df5.to_csv(out / "s5_tln_vs_dm.csv", index=False)
        gates.update(g5)
        print("  S5 gate:", json.dumps(g5))
    if "S6" in exps:
        df6, g6 = run_s6_attribution_heywood(n_reps=max(15, int(round(40 * sc))))
        df6.to_csv(out / "s6_attribution_heywood.csv", index=False)
        gates.update(g6)
        print("  S6 gate:", json.dumps(g6))
    if "S7" in exps:
        df7, g7 = run_s7_longitudinal_continuous(
            n_reps_null=max(25, int(round(80 * sc))), n_reps_alt=max(20, int(round(60 * sc)))
        )
        df7.to_csv(out / "s7_longitudinal_cont.csv", index=False)
        gates.update(g7)
        print("  S7 gate:", json.dumps(g7))
    if "S8" in exps:
        df8, g8 = run_s8_annotation_audit(n_reps=max(20, int(round(60 * sc))))
        df8.to_csv(out / "s8_annotation_audit.csv", index=False)
        gates.update(g8)
        print("  S8 gate:", json.dumps(g8))

    elapsed = time.perf_counter() - t0
    pass_keys = [k for k in gates if k.endswith("_pass")]
    all_passed = all(bool(gates[k]) for k in pass_keys)
    summary = {
        "elapsed_s": round(elapsed, 2),
        "reps_scale": sc,
        "all_gates_passed": all_passed,
        "n_gates_passed": sum(bool(gates[k]) for k in pass_keys),
        "n_gates_total": len(pass_keys),
        "gates": gates,
    }
    (out / "v1_nb_gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n[DONE] Tier 2 NB suite finished in {elapsed:.1f}s | "
        f"PASSED {summary['n_gates_passed']}/{summary['n_gates_total']} gates"
    )
    if not all_passed:
        failed = [k for k in pass_keys if not gates[k]]
        print(f"FAILED GATES: {failed}")


if __name__ == "__main__":
    main()
