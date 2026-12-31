#!/usr/bin/env python3
"""Genuine Negative Binomial (NB) count calibration, EB shrinkage, and co-variation benchmarks.

Purpose:
  Evaluate braidlet v0.9.0 end-to-end from raw Gamma-Poisson (NB) counts across:
    1. Contrast marginal-null Type I error & power (7 regimes, 120 NB reps each;
       raw counts -> log1p CP10k -> sample-estimated donor moments -> WLS/LMM).
    2. Within-stratum EB shrinkage retention, C/A/Delta accuracy, analytical
       attenuation gamma_p*gamma_m, and 95% oracle CI coverage across 1%-58%
       sparsity (40 NB reps per (D, sparsity), exact NB->log1p oracle curve).
    3. Composition- and depth-deconfounded donor co-variation on a 220-gene NB
       count panel scaled to ~1,100 UMIs/cell (so target genes are <2% of total
       library size, avoiding small-panel CPM closure; 20 reps, 5x donor depth
       spread, matched BH FDR < 0.05 against bulk, single-lineage raw/depth-
       adjusted, and cell-level Pearson baselines).

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      benchmarks/01_nb_calibration_and_eb.py runs/benchmarks

Inputs:
  None (self-contained seeded NB count simulations).

Outputs (in <out_dir>):
  nb_contrast_calibration.csv     Type I error & power across 7 NB regimes
  nb_eb_bias_coverage.csv         EB retention, bias, attenuation, 95% CI coverage
  nb_coexpression_benchmark.csv   AUROC, TPR, comp/depth FPR on 2,000-gene NB counts
  nb_benchmark_summary.json       Consolidated benchmark metadata & tables
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import braidlet as bl  # noqa: E402
from braidlet._contrast import contrast_tables  # noqa: E402
from braidlet._core import aggregate_donor_moments, bh_fdr  # noqa: E402
from braidlet.stats import decompose  # noqa: E402

# Parameters -------------------------------------------------------------------
SEED = 2026
NB_DISP = 0.25  # Negative Binomial overdispersion (var = mu + disp * mu^2)
N_REPS_CONTRAST = 120  # Monte Carlo NB replicates per contrast scenario
N_BOOT_CONTRAST = 199  # Wild-cluster bootstrap draws per replicate
N_REPS_EB = 40  # Monte Carlo NB replicates per (D, sparsity) regime
N_REPS_COEXP = 20  # Monte Carlo NB replicates for 2,000-gene co-variation benchmark
G_PANEL_CONTRAST = 30  # 15 programme genes + 15 housekeeping genes per cell
G_PANEL_COEXP = 220  # 20 target + 200 background NB genes (~1,100 UMIs/cell)


# Helpers ----------------------------------------------------------------------
def _sample_nb_counts(
    rng: np.random.Generator, mu: np.ndarray, disp: float = NB_DISP
) -> np.ndarray:
    """Exact Gamma-Poisson Negative Binomial count sampler."""
    shape = 1.0 / disp
    lam = rng.gamma(shape, scale=np.clip(mu, 1e-8, None) / shape)
    return rng.poisson(lam)


def _nb_programme_scores(
    rng: np.random.Generator,
    eta_cells: np.ndarray,
    *,
    cell_lib: np.ndarray,
    n_prog: int = 15,
    n_hk: int = 15,
    hk_rate: float = 12.0,
    disp: float = NB_DISP,
) -> np.ndarray:
    """Draw raw NB counts for n_prog + n_hk genes and return cell log1p-CP10k programme score."""
    prog_mu = (cell_lib * np.exp(np.clip(eta_cells, -4.0, 4.0)))[:, None] * np.ones(
        (1, n_prog), dtype=np.float64
    )
    hk_mu = (cell_lib * hk_rate)[:, None] * np.ones((1, n_hk), dtype=np.float64)
    prog_c = _sample_nb_counts(rng, prog_mu, disp=disp)
    hk_c = _sample_nb_counts(rng, hk_mu, disp=disp)
    tot = np.maximum(prog_c.sum(axis=1) + hk_c.sum(axis=1), 1.0)
    log_prog = np.log1p(1e4 * prog_c / tot[:, None])
    return log_prog.mean(axis=1)


def _build_nb_oracle_curve(seed: int = SEED + 99) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact expected log1p-CP10k score E[score | eta] over a dense eta grid."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(-3.0, 3.0, 121)
    n_mc = 4000
    vals = np.empty_like(grid)
    for i, eta_val in enumerate(grid):
        lib = rng.lognormal(0.0, 0.25, size=n_mc)
        sc = _nb_programme_scores(rng, np.full(n_mc, eta_val), cell_lib=lib)
        vals[i] = float(sc.mean())
    return grid, vals


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels]
    neg = scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = sps.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


# Benchmark 1: End-to-End NB Count Contrast Calibration ------------------------
def run_contrast_calibration() -> pd.DataFrame:
    print("[Bench 1] End-to-end NB count contrast calibration (7 regimes, 120 reps)...")
    rng = np.random.default_rng(SEED)
    K = 4
    idents = np.array([f"K{k}" for k in range(K)])
    # Baseline log-rates per identity (K0 highest -> strong lineage contrast)
    base_eta = np.array([1.7, 0.9, 0.1, -0.7], dtype=np.float64)
    # 7 realistic NB scenarios
    scenarios = [
        ("Global null (D=40)", 40, False, 0.0, 0.0, 0.0),
        ("Localized DE only (D=40)", 40, False, 0.0, 0.70, 0.0),
        ("Strong DA only (D=40)", 40, False, 0.22, 0.0, 0.0),
        ("Simpson cancellation (D=40)", 40, False, 0.22, -0.78, 0.0),
        ("Paired LMM null (U=14)", 28, True, 0.0, 0.0, 0.0),
        ("Paired LMM shift (U=14)", 28, True, 0.18, 0.70, 0.0),
        ("Pure coupling shift (D=40)", 40, False, 0.0, 0.0, 4.5),
    ]
    terms = [
        "total",
        "composition",
        "activity",
        "direct_ref",
        "indirect_ref",
        "interaction_shift",
    ]
    rows = []

    for sc_name, D, paired, da_shift, de_k0_shift, coupling_shift in scenarios:
        half = D // 2
        donors = np.array([f"S{i:03d}" for i in range(D)])
        groups = pd.Series(["ctrl"] * half + ["case"] * half, index=donors)
        subjects = {donors[i]: f"U{i % half:02d}" for i in range(D)} if paired else None
        pvals = np.full((N_REPS_CONTRAST, len(terms)), np.nan)
        bulk_p = np.full(N_REPS_CONTRAST, np.nan)
        bulk_diffs = np.full(N_REPS_CONTRAST, np.nan)
        pair_covs = np.full(N_REPS_CONTRAST, np.nan)

        for rep in range(N_REPS_CONTRAST):
            if paired:
                u_p = rng.normal(0.0, 0.30, size=(half, K))
                u_m = rng.normal(0.0, 0.22, size=(half, K))
            cell_d_list, cell_k_list, cell_eta_list, cell_lib_list = [], [], [], []
            donor_lib = rng.lognormal(0.0, 0.25, size=D)

            for d in range(D):
                is_case = d >= half
                p0 = np.array([0.22, 0.28, 0.26, 0.24], dtype=np.float64)
                if is_case and da_shift != 0.0:
                    p0 = np.array(
                        [
                            0.22 + da_shift,
                            0.28 - da_shift / 3,
                            0.26 - da_shift / 3,
                            0.24 - da_shift / 3,
                        ]
                    )
                if paired:
                    u = d % half
                    logits = np.log(p0) + u_p[u] + rng.normal(0.0, 0.14, size=K)
                    pi_d = np.exp(logits - logits.max())
                    pi_d /= pi_d.sum()
                    eta_dk = base_eta + u_m[u] + rng.normal(0.0, 0.14, size=K)
                else:
                    pi_d = rng.dirichlet(24.0 * p0)
                    eta_dk = base_eta + rng.normal(0.0, 0.20, size=K)

                if is_case and de_k0_shift != 0.0:
                    eta_dk[0] += de_k0_shift
                if is_case and coupling_shift != 0.0:
                    # Pure coupling: zero marginal shift in E[pi], E[eta]; positive Cov(p_0, eta_0)
                    eta_dk[0] += coupling_shift * (pi_d[0] - p0[0])

                cnt = np.maximum(rng.multinomial(220, pi_d), 3)
                for k in range(K):
                    nk = int(cnt[k])
                    cell_d_list.append(np.full(nk, d, dtype=np.int64))
                    cell_k_list.append(np.full(nk, k, dtype=np.int64))
                    cell_eta_list.append(np.full(nk, eta_dk[k], dtype=np.float64))
                    cell_lib_list.append(donor_lib[d] * rng.lognormal(0.0, 0.25, size=nk))

            c_d = np.concatenate(cell_d_list)
            c_k = np.concatenate(cell_k_list)
            c_eta = np.concatenate(cell_eta_list)
            c_lib = np.concatenate(cell_lib_list)
            # Raw NB counts -> log1p CP10k -> programme score
            c_score = _nb_programme_scores(rng, c_eta, cell_lib=c_lib)

            # Sample-estimated donor moments (NO oracle variance)
            d_lev, k_lev, n_mat, m_mat, mv_mat = aggregate_donor_moments(
                c_score[:, None], donors[c_d], idents[c_k], identity_levels=idents
            )
            p_mat = n_mat / n_mat.sum(axis=1, keepdims=True)
            y_bulk = (p_mat * m_mat[:, :, 0]).sum(axis=1)
            if paired:
                _, bp = sps.ttest_rel(y_bulk[half:], y_bulk[:half])
            else:
                _, bp = sps.ttest_ind(y_bulk[half:], y_bulk[:half], equal_var=False)
            bulk_p[rep] = float(bp)

            res = contrast_tables(
                d_lev,
                k_lev,
                n_mat,
                m_mat,
                groups,
                m_var=mv_mat,
                subjects=subjects,
                reference="ctrl",
                names=["P1"],
                n_permutations=N_BOOT_CONTRAST,
                seed=rep,
            )
            r0 = res.split.iloc[0]
            for ti, t in enumerate(terms):
                pvals[rep, ti] = float(r0[f"{t}_p"])
            bulk_diffs[rep] = float(r0["bulk_shift"])
            pair_covs[rep] = float(r0["pairing_cov_shift"])

        rec = {
            "scenario": sc_name,
            "n_samples": D,
            "n_subjects": D // 2 if paired else D,
            "paired": paired,
            "n_reps": N_REPS_CONTRAST,
            "bulk_ttest_rej05": float(np.nanmean(bulk_p < 0.05)),
            "mean_bulk_shift": float(np.nanmean(bulk_diffs)),
            "mean_pairing_cov_shift": float(np.nanmean(pair_covs)),
        }
        for ti, t in enumerate(terms):
            rec[f"{t}_rej05"] = float(np.nanmean(pvals[:, ti] < 0.05))
        rows.append(rec)
    return pd.DataFrame(rows)


# Benchmark 2: End-to-End NB Count EB Shrinkage Bias & Coverage ----------------
def run_eb_bias_and_coverage() -> pd.DataFrame:
    print("[Bench 2] End-to-end NB count EB shrinkage retention, accuracy, and 95% CI coverage...")
    rng = np.random.default_rng(SEED + 1)
    eta_grid, mu_grid = _build_nb_oracle_curve()
    K = 12
    configs = [
        ("Low (1% <2 cells)", np.full(K, 1.0 / K), 600),
        ("Moderate (29% <2)", np.array([0.22, 0.20, 0.18, 0.15] + [0.25 / 8] * 8), 140),
        ("High (48% <2)", np.array([0.25, 0.23, 0.20, 0.18] + [0.14 / 8] * 8), 90),
        ("Extreme (60% <2)", np.array([0.28, 0.25, 0.22, 0.18] + [0.07 / 8] * 8), 70),
    ]
    base_eta = np.linspace(1.4, -1.2, K)
    rows = []
    for D in (30, 80):
        for label, base_p, n_cells in configs:
            cc_ret, eb_ret, sparse_f = [], [], []
            tc, ta, td = [], [], []
            ec, ea, ed, att_est = [], [], [], []
            cov_c, cov_a, cov_d = [], [], []
            for rep in range(N_REPS_EB):
                pi = rng.dirichlet(18.0 * base_p, size=D)
                # Coupled donor-identity log-rates -> nonlinear NB->log1p oracle expectation
                c_lat = (pi - pi.mean(axis=0)) @ base_eta
                eta = np.clip(
                    base_eta[None, :] + 1.0 * c_lat[:, None] + rng.normal(0.0, 0.28, size=(D, K)),
                    -2.9,
                    2.9,
                )
                mu_oracle = np.interp(eta, eta_grid, mu_grid)
                t_row = decompose(pi, mu_oracle[:, :, None]).iloc[0]

                counts = np.array([rng.multinomial(n_cells, pi[d]) for d in range(D)])
                sparse_f.append(float(np.mean(counts < 2)))
                cc_ret.append(float(np.mean((counts >= 2).all(axis=1))))
                eb_ret.append(float(np.mean(counts.sum(axis=1) >= 2)))

                # Generate genuine raw NB counts per cell -> log1p CP10k -> programme score
                cell_d, cell_k = np.divmod(np.repeat(np.arange(counts.size), counts.ravel()), K)
                donor_lib = rng.lognormal(0.0, 0.20, size=D)
                cell_lib = donor_lib[cell_d] * rng.lognormal(0.0, 0.25, size=len(cell_d))
                cell_scores = _nb_programme_scores(rng, eta[cell_d, cell_k], cell_lib=cell_lib)

                res_eb = bl.estimate(
                    cell_scores[:, None],
                    np.array([f"D{i:03d}" for i in cell_d]),
                    np.array([f"K{k:02d}" for k in cell_k]),
                    names=["P1"],
                    eb_shrink=True,
                    n_permutations=0,
                    seed=rep,
                )
                r0 = res_eb.components.iloc[0]
                tc.append(float(t_row["composition"]))
                ta.append(float(t_row["activity"]))
                td.append(float(t_row["delta"]))
                ec.append(float(r0["composition"]))
                ea.append(float(r0["activity"]))
                ed.append(float(r0["delta"]))
                att_est.append(float(r0["eb_delta_attenuation"]))
                cov_c.append(
                    float(r0["composition_low"] <= t_row["composition"] <= r0["composition_high"])
                )
                cov_a.append(float(r0["activity_low"] <= t_row["activity"] <= r0["activity_high"]))
                cov_d.append(float(r0["delta_low"] <= t_row["delta"] <= r0["delta_high"]))

            rows.append(
                {
                    "D": D,
                    "sparsity_regime": label,
                    "actual_sparse_lt2": float(np.mean(sparse_f)),
                    "complete_case_retention": float(np.mean(cc_ret)),
                    "eb_retention": float(np.mean(eb_ret)),
                    "C_ratio_est_true": float(np.mean(ec) / np.mean(tc)),
                    "A_ratio_est_true": float(np.mean(ea) / np.mean(ta)),
                    "Delta_ratio_est_true": float(np.mean(ed) / np.mean(td)),
                    "predicted_attenuation_gamma": float(np.mean(att_est)),
                    "ci95_coverage_C": float(np.mean(cov_c)),
                    "ci95_coverage_A": float(np.mean(cov_a)),
                    "ci95_coverage_Delta": float(np.mean(cov_d)),
                }
            )
    return pd.DataFrame(rows)


# Benchmark 3: Realistic 2,000-Gene NB Co-Variation De-Confounding -------------
def run_coexpression_benchmark() -> pd.DataFrame:
    print("[Bench 3] 220-gene (~1,100 UMI/cell) NB co-variation de-confounding (matched FDR)...")
    rng = np.random.default_rng(SEED + 2)
    D, K = 40, 4
    G_EVAL = 20
    n_bg_cols = 200
    # 20 target genes + 200 background NB genes scaled to ~1,100 total UMIs/cell:
    #   G0..G5:   6 pure lineage markers (3 K0, 3 K1) -> pure compositional Simpson's paradox
    #   G6..G11:  6 intra-lineage co-varying genes inside K0 (shared donor latent factor)
    #   G12..G19: 8 independent null genes subject to 5x donor sequencing-depth spread
    #   BG000..BG199: 200 background genes (~1,100 UMIs/cell -> target genes <2% of total UMI)
    eval_names = [f"G{g:04d}" for g in range(G_EVAL)]
    raw_bg = rng.lognormal(-0.7, 0.5, size=n_bg_cols)
    bg_col_rates = raw_bg * (1100.0 / raw_bg.sum())
    col_names = eval_names + [f"BG{b:03d}" for b in range(n_bg_cols)]

    pairs_ij = [(i, j) for i in range(G_EVAL) for j in range(i + 1, G_EVAL)]
    is_comp_pair = np.array([(i < 3 and j < 3) or (3 <= i < 6 and 3 <= j < 6) for i, j in pairs_ij])
    is_reg_pair = np.array([(6 <= i < 12 and 6 <= j < 12) for i, j in pairs_ij])
    is_null_pair = np.array([(i >= 12 and j >= 12) for i, j in pairs_ij])

    method_recs = []
    for rep in range(N_REPS_COEXP):
        donor_depth = rng.lognormal(0.0, 0.55, size=D)  # ~5x spread in sequencing depth
        tf_lat = rng.normal(0.0, 0.75, size=D)

        rows_x, dons, ids = [], [], []
        for d in range(D):
            pi_d = rng.dirichlet([3.0, 3.0, 3.0, 3.0])
            cnt = np.maximum(rng.multinomial(200, pi_d), 5)
            for k in range(K):
                rates = np.empty(G_EVAL + n_bg_cols, dtype=np.float64)
                rates[:G_EVAL] = 0.8
                if k == 0:
                    rates[0:3] = 8.0
                    rates[6:12] = 2.0 * np.exp(tf_lat[d])
                elif k == 1:
                    rates[3:6] = 8.0
                    rates[6:12] = 1.2
                else:
                    rates[6:12] = 1.2
                rates[12:20] = np.linspace(0.4, 3.5, 8)
                rates[G_EVAL:] = bg_col_rates
                cell_d = donor_depth[d] * rng.lognormal(0.0, 0.25, size=cnt[k])
                counts_dk = _sample_nb_counts(rng, cell_d[:, None] * rates[None, :], disp=NB_DISP)
                rows_x.append(counts_dk)
                dons.extend([f"D{d:02d}"] * int(cnt[k]))
                ids.extend([f"K{k}"] * int(cnt[k]))

        X_full = np.vstack(rows_x)
        X_csr = sparse.csr_matrix(X_full)
        adata = ad.AnnData(
            X=X_csr,
            obs=pd.DataFrame(
                {"donor": dons, "identity": ids},
                index=[f"c{i}" for i in range(len(dons))],
            ),
            var=pd.DataFrame(index=col_names),
        )

        # 1. braidlet.coexpression (depth-adjusted, default; uses full-transcriptome cell totals)
        co = bl.coexpression(
            adata,
            eval_names,
            donor_key="donor",
            identity_key="identity",
            n_permutations=0,
            seed=rep,
        )
        p_bl = co.pairs
        bl_score = p_bl["r_A"].abs().fillna(0.0).to_numpy()
        bl_sig = (p_bl["r_A_fdr"] < 0.05).fillna(False).to_numpy()
        bl_comp_called = (p_bl["regime"] == "compositional").to_numpy()

        # 2. Bulk pseudobulk log-CPM Pearson (full-transcriptome library totals)
        # 3. Single-lineage K0 log-CPM Pearson (full-transcriptome library totals)
        # 4. Single-lineage K0 depth-adjusted Pearson (linear+quad donor log-depth residualized)
        don_arr = np.array(dons)
        id_arr = np.array(ids)
        bulk_mat = np.zeros((D, G_EVAL))
        k0_mat = np.zeros((D, G_EVAL))
        k0_log_depth = np.zeros(D)
        cell_tot = np.maximum(X_full.sum(axis=1).astype(float), 1.0)
        for d_i in range(D):
            dm = don_arr == f"D{d_i:02d}"
            tot_all = float(cell_tot[dm].sum())
            s_all = X_full[dm, :G_EVAL].sum(axis=0).astype(float)
            bulk_mat[d_i] = np.log1p(1e4 * s_all / max(tot_all, 1.0))

            dm0 = dm & (id_arr == "K0")
            tot_0 = float(cell_tot[dm0].sum())
            s0 = X_full[dm0, :G_EVAL].sum(axis=0).astype(float)
            k0_mat[d_i] = np.log1p(1e4 * s0 / max(tot_0, 1.0))
            k0_log_depth[d_i] = float(np.mean(np.log(cell_tot[dm0])))

        # Depth-adjusted single-lineage K0 (fair quadratic log-depth residualization)
        zc = k0_log_depth - k0_log_depth.mean()
        z_des = np.column_stack([np.ones(D), zc, zc * zc - np.mean(zc * zc)])
        coef_k0, *_ = np.linalg.lstsq(z_des, k0_mat, rcond=None)
        k0_adj_mat = k0_mat - z_des @ coef_k0

        def _pearson_fdr(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            r_vals, p_vals = [], []
            for gi, hi in pairs_ij:
                r, pv = sps.pearsonr(mat[:, gi], mat[:, hi])
                r_vals.append(r)
                p_vals.append(pv)
            r_arr = np.array(r_vals)
            fdr = bh_fdr(np.array(p_vals))
            return np.abs(r_arr), fdr < 0.05

        bulk_r, bulk_sig = _pearson_fdr(bulk_mat)
        k0_r, k0_sig = _pearson_fdr(k0_mat)
        k0_adj_r, k0_adj_sig = _pearson_fdr(k0_adj_mat)

        # 5. Cell-level log-normalized Pearson with matched BH FDR < 0.05 (full cell totals)
        sc_log = np.log1p(1e4 * X_full[:, :G_EVAL] / cell_tot[:, None])
        sc_r, sc_sig = _pearson_fdr(sc_log)

        for mname, sc_v, sig_v in [
            ("braidlet (r_A, depth-adj)", bl_score, bl_sig),
            ("Bulk pseudobulk Pearson", bulk_r, bulk_sig),
            ("Single-lineage K0 Pearson", k0_r, k0_sig),
            ("Single-lineage K0 (depth-adj)", k0_adj_r, k0_adj_sig),
            ("Cell-level Pearson (BH FDR)", sc_r, sc_sig),
        ]:
            method_recs.append(
                {
                    "rep": rep,
                    "method": mname,
                    "auroc_regulatory_vs_rest": _auroc(sc_v, is_reg_pair),
                    "tpr_regulatory": float(sig_v[is_reg_pair].mean()),
                    "fpr_compositional_markers": float(sig_v[is_comp_pair].mean()),
                    "fpr_depth_null": float(sig_v[is_null_pair].mean()),
                    "comp_markers_identified_as_comp": (
                        float(bl_comp_called[is_comp_pair].mean())
                        if mname.startswith("braidlet")
                        else float("nan")
                    ),
                }
            )

    df = pd.DataFrame(method_recs)
    return (
        df.groupby("method", sort=False)
        .agg(
            auroc_mean=("auroc_regulatory_vs_rest", "mean"),
            auroc_sd=("auroc_regulatory_vs_rest", "std"),
            tpr_regulatory=("tpr_regulatory", "mean"),
            fpr_compositional=("fpr_compositional_markers", "mean"),
            fpr_depth_null=("fpr_depth_null", "mean"),
            comp_markers_flagged=("comp_markers_identified_as_comp", "mean"),
        )
        .reset_index()
    )


# Benchmark 4: Round-2 Audit Regression Guards (EB off-diag + Cross-fit center)
def run_audit_regression_checks() -> pd.DataFrame:
    print("[Bench 4] Audit regression guards (EB off-diag null FPR & centered cross-fit null)...")
    rng = np.random.default_rng(SEED + 77)
    rows = []

    # 4a. EB co-variation under zero donor cov + strong within-cell correlation (r_cell=0.7)
    n_reps_eb = 30
    sig_count, tested_count = 0, 0
    for rep in range(n_reps_eb):
        n_d, n_k, cpd = 28, 3, 60
        donors, idents, x_rows = [], [], []
        cov_c = np.array([[1.0, 0.7], [0.7, 1.0]])
        chol = np.linalg.cholesky(cov_c)
        for d in range(n_d):
            for k in range(n_k):
                nk = 0 if (k == 2 and d % 4 == 0) else cpd // n_k
                if nk == 0:
                    continue
                vals = rng.normal(0.0, 1.0, size=(nk, 2)) @ chol.T
                x_rows.append(vals)
                donors.extend([f"D{d:02d}"] * nk)
                idents.extend([f"K{k}"] * nk)
        mat = np.vstack(x_rows)
        cid = [f"c{i}" for i in range(len(donors))]
        ad_null = ad.AnnData(
            sparse.csr_matrix(rng.poisson(3, size=(len(donors), 4)).astype(np.int32)),
            obs=pd.DataFrame({"donor": donors, "identity": idents}, index=cid),
            var=pd.DataFrame(index=[f"G{i}" for i in range(4)]),
            obsm={"pair": pd.DataFrame(mat, index=cid, columns=["F0", "F1"])},
        )
        co_eb = bl.coexpression(
            ad_null,
            None,
            "donor",
            "identity",
            scores_obsm="pair",
            eb_shrink=True,
            n_permutations=0,
            seed=rep,
        )
        p_val = float(co_eb.pairs["r_A_p"].iloc[0])
        if np.isfinite(p_val):
            tested_count += 1
            sig_count += int(p_val < 0.05)
    rows.append(
        {
            "check": "eb_coexpression_zero_donor_cov_within_cell_r07",
            "metric": "type1_error_p05",
            "value": float(sig_count / max(tested_count, 1)),
            "n_tested": int(tested_count),
            "target": "<= 0.10",
        }
    )

    # 4b. Fold-centered cross-fit null activity under screen_in_folds=True
    null_acts = []
    for rep in range(10):
        n_d, cpd, g_n = 28, 60, 160
        n_c = n_d * cpd
        d_arr = np.repeat([f"D{i:02d}" for i in range(n_d)], cpd)
        k_arr = np.tile(["K0", "K1", "K2"], n_c // 3 + 1)[:n_c]
        lam = np.where(k_arr == "K0", 2.0, np.where(k_arr == "K1", 1.5, 1.0))[:, None]
        x_null = sparse.csr_matrix(rng.poisson(lam, size=(n_c, g_n)).astype(np.int32))
        ad_cf = ad.AnnData(
            x_null,
            obs=pd.DataFrame({"donor": d_arr, "identity": k_arr}, index=[f"c{i}" for i in range(n_c)]),
            var=pd.DataFrame(index=[f"G{i}" for i in range(g_n)]),
        )
        res_cf = bl.analyse(
            ad_cf,
            donor_key="donor",
            identity_key="identity",
            n_programmes=2,
            n_genes=60,
            species="none",
            n_permutations=0,
            seed=rep,
        )
        null_acts.extend(res_cf.components["activity"].to_numpy(dtype=float).tolist())
    rows.append(
        {
            "check": "crossfit_centered_null_activity",
            "metric": "mean_null_activity",
            "value": float(np.mean(null_acts)),
            "n_tested": int(len(null_acts)),
            "target": "< 0.15",
        }
    )
    return pd.DataFrame(rows)


# Main -------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    out_dir = Path(argv[1]) if len(argv) > 1 else Path("runs/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    df_contrast = run_contrast_calibration()
    df_contrast.to_csv(out_dir / "nb_contrast_calibration.csv", index=False)

    df_eb = run_eb_bias_and_coverage()
    df_eb.to_csv(out_dir / "nb_eb_bias_coverage.csv", index=False)

    df_coexp = run_coexpression_benchmark()
    df_coexp.to_csv(out_dir / "nb_coexpression_benchmark.csv", index=False)

    df_reg = run_audit_regression_checks()
    df_reg.to_csv(out_dir / "nb_audit_regression_checks.csv", index=False)

    elapsed = time.perf_counter() - t0
    summary = {
        "braidlet_version": bl.__version__,
        "seed": SEED,
        "nb_dispersion": NB_DISP,
        "simulation_pipeline": (
            "End-to-end Gamma-Poisson (NB) counts -> log1p CP10k -> sample-estimated moments"
        ),
        "elapsed_sec": round(elapsed, 2),
        "contrast_calibration": df_contrast.to_dict(orient="records"),
        "eb_bias_coverage": df_eb.to_dict(orient="records"),
        "coexpression_benchmark": df_coexp.to_dict(orient="records"),
        "audit_regression_checks": df_reg.to_dict(orient="records"),
    }
    (out_dir / "nb_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved end-to-end NB calibration benchmarks in {elapsed:.2f}s -> {out_dir}")
    print("\n--- Contrast Calibration (End-to-End NB Counts) ---")
    print(df_contrast.to_string(index=False))
    print("\n--- EB Bias & Coverage (End-to-End NB Counts) ---")
    print(df_eb.to_string(index=False))
    print("\n--- Co-Variation De-Confounding (Full-Transcriptome NB Counts) ---")
    print(df_coexp.to_string(index=False))
    print("\n--- Audit Regression Checks ---")
    print(df_reg.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
