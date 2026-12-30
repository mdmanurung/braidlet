#!/usr/bin/env python3
"""Overdispersed Negative-Binomial Monte Carlo calibration, EB bias, and co-expression benchmarks.

Purpose:
  Quantify empirical Type I error, power, 95% jackknife CI coverage, EB Delta attenuation,
  and co-expression false-positive control for braidlet 0.9.0 across realistic NB cohorts.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
      benchmarks/01_nb_calibration_and_eb.py runs/benchmarks

Outputs (in <out_dir>):
  nb_contrast_calibration.csv     Type I error & power across 6 contrast regimes (WLS & LMM)
  nb_eb_bias_coverage.csv         Retention, C/A/Delta bias & 95% CI coverage vs sparsity
  nb_coexpression_benchmark.csv   FPR/TPR/AUROC vs bulk Pearson & single-lineage Pearson
  nb_benchmark_summary.json       Run metadata & headline metrics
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
from braidlet.stats import decompose  # noqa: E402

# Parameters -------------------------------------------------------------------
SEED = 2026
N_REPS_CONTRAST = 120  # Monte Carlo replicates per contrast scenario
N_BOOT_CONTRAST = 199  # Wild-cluster bootstrap draws per replicate
N_REPS_EB = 40  # Monte Carlo replicates per sparsity level
N_REPS_COEXP = 20  # Monte Carlo replicates for co-expression benchmark


def _sample_nb_counts(rng: np.random.Generator, mean: np.ndarray, disp: float = 0.25) -> np.ndarray:
    """Draw Negative Binomial counts with variance = mean + disp * mean^2."""
    shape = 1.0 / disp
    scale = disp * np.maximum(mean, 1e-8)
    lam = rng.gamma(shape, scale)
    return rng.poisson(lam).astype(np.int32)


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (no sklearn dependency required)."""
    ok = np.isfinite(scores)
    s = scores[ok]
    y = labels[ok].astype(bool)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = sps.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# Benchmark 1: Contrast marginal-null calibration, cancellation & LMM ----------
def run_contrast_calibration() -> pd.DataFrame:
    print("[Bench 1] NB contrast calibration (global null, marginal nulls, cancellation, LMM)...")
    rng = np.random.default_rng(SEED)
    K = 6
    base_p = np.array([0.30, 0.24, 0.16, 0.12, 0.10, 0.08])
    base_m = np.array([2.2, 0.6, -0.8, 1.4, -0.4, 0.2])

    scenarios = [
        # (name, D, paired, da_vec, de_vec, coupling)
        ("Global null (D=40)", 40, False, np.zeros(K), np.zeros(K), 0.0),
        (
            "Localized DE only (D=40)",
            40,
            False,
            np.zeros(K),
            np.array([2.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
            0.0,
        ),
        (
            "Strong DA only (D=40)",
            40,
            False,
            np.array([0.20, -0.12, -0.08, 0.0, 0.0, 0.0]),
            np.zeros(K),
            0.0,
        ),
        (
            "Simpson cancellation (D=40)",
            40,
            False,
            np.array([-0.15, 0.09, 0.06, 0.0, 0.0, 0.0]),
            np.array([0.38, 0.38, 0.38, 0.38, 0.38, 0.38]),
            0.0,
        ),
        ("Paired LMM null (U=14)", 28, True, np.zeros(K), np.zeros(K), 0.0),
        (
            "Paired LMM shift (U=14)",
            28,
            True,
            np.array([0.14, -0.08, -0.06, 0.0, 0.0, 0.0]),
            np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9]),
            0.0,
        ),
        ("Pure coupling shift (D=40)", 40, False, np.zeros(K), np.zeros(K), 4.0),
    ]

    rows = []
    terms = ["total", "composition", "activity", "direct_ref", "indirect_ref", "interaction_shift"]
    for sc_name, D, paired, da_vec, de_vec, coup in scenarios:
        pvals = np.full((N_REPS_CONTRAST, len(terms)), np.nan)
        bulk_diffs = np.full(N_REPS_CONTRAST, np.nan)
        pair_covs = np.full(N_REPS_CONTRAST, np.nan)
        bulk_p = np.full(N_REPS_CONTRAST, np.nan)
        for rep in range(N_REPS_CONTRAST):
            half = D // 2
            donors = np.array([f"S{i:03d}" for i in range(D)])
            idents = np.array([f"K{k}" for k in range(K)])
            groups = pd.Series(["ctrl"] * half + ["case"] * (D - half), index=donors)
            if paired:
                n_u = half
                subjects = pd.Series([f"U{i % n_u:02d}" for i in range(D)], index=donors)
                subj_eff = rng.normal(0.0, 0.75, size=(n_u, K))
            else:
                subjects = None
                subj_eff = None

            n = np.zeros((D, K), dtype=np.float64)
            m = np.zeros((D, K, 1), dtype=np.float64)
            mv = np.zeros((D, K, 1), dtype=np.float64)
            y_bulk = np.zeros(D, dtype=np.float64)
            for d in range(D):
                is_case = d >= half
                mu_p = np.clip(base_p + (da_vec if is_case else 0.0), 0.01, 0.90)
                mu_p /= mu_p.sum()
                pi_d = rng.dirichlet(32.0 * mu_p)
                nd = int(rng.integers(250, 550))
                cnt = np.maximum(rng.multinomial(nd, pi_d), 2)
                n[d] = cnt
                p_d = cnt / cnt.sum()
                u_shift = subj_eff[d % half] if paired else 0.0
                # Overdispersed donor-identity signal + cell sampling noise
                c_shift = coup * (p_d - base_p) if (is_case and coup != 0.0) else 0.0
                mu_dk = base_m + (de_vec if is_case else 0.0) + u_shift + c_shift
                bio_noise = rng.normal(0.0, 0.35, size=K)
                cell_sd = 0.85
                m_dk = mu_dk + bio_noise + rng.normal(0.0, cell_sd / np.sqrt(cnt))
                m[d, :, 0] = m_dk
                mv[d, :, 0] = (cell_sd**2) / cnt
                y_bulk[d] = float(np.dot(p_d, m_dk))

            # Naive bulk two-sample/paired t-test baseline
            if paired:
                _, bp = sps.ttest_rel(y_bulk[half:], y_bulk[:half])
            else:
                _, bp = sps.ttest_ind(y_bulk[half:], y_bulk[:half], equal_var=False)
            bulk_p[rep] = float(bp)

            res = contrast_tables(
                donors,
                idents,
                n,
                m,
                groups,
                m_var=mv,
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


# Benchmark 2: EB shrinkage retention, bias, attenuation & 95% CI coverage -----
def run_eb_bias_and_coverage() -> pd.DataFrame:
    print("[Bench 2] EB shrinkage retention, C/A/Delta accuracy, and jackknife CI coverage...")
    rng = np.random.default_rng(SEED + 1)
    K = 12
    configs = [
        ("Low (1% <2 cells)", np.full(K, 1.0 / K), 600),
        ("Moderate (29% <2)", np.array([0.22, 0.20, 0.18, 0.15] + [0.25 / 8] * 8), 140),
        ("High (48% <2)", np.array([0.25, 0.23, 0.20, 0.18] + [0.14 / 8] * 8), 90),
        ("Extreme (60% <2)", np.array([0.28, 0.25, 0.22, 0.18] + [0.07 / 8] * 8), 70),
    ]
    rows = []
    for D in (30, 80):
        for label, base_p, n_cells in configs:
            cc_ret, eb_ret, sparse_f = [], [], []
            tc, ta, td = [], [], []
            ec, ea, ed, att_est = [], [], [], []
            cov_c, cov_a, cov_d = [], [], []
            for rep in range(N_REPS_EB):
                pi = rng.dirichlet(18.0 * base_p, size=D)
                base_m = np.linspace(1.2, -1.2, K)
                c_d = (pi - pi.mean(axis=0)) @ base_m
                mu = base_m[None, :] + 1.2 * c_d[:, None] + rng.normal(0.0, 0.35, size=(D, K))
                t_row = decompose(pi, mu[:, :, None]).iloc[0]

                counts = np.array([rng.multinomial(n_cells, pi[d]) for d in range(D)])
                sparse_f.append(float(np.mean(counts < 2)))
                cc_ret.append(float(np.mean((counts >= 2).all(axis=1))))
                eb_ret.append(float(np.mean(counts.sum(axis=1) >= 2)))

                # Generate cell-level scores to exercise full bl.estimate(..., eb_shrink=True)
                cell_d, cell_k = np.divmod(np.repeat(np.arange(counts.size), counts.ravel()), K)
                cell_scores = mu[cell_d, cell_k] + rng.normal(0.0, 1.0, size=len(cell_d))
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


# Benchmark 3: Co-variation de-confounding vs bulk & single-lineage Pearson ----
def run_coexpression_benchmark() -> pd.DataFrame:
    print("[Bench 3] Co-variation de-confounding vs bulk Pearson & single-lineage Pearson...")
    rng = np.random.default_rng(SEED + 2)
    D, K = 40, 4
    # 20 genes:
    #   G0..G5:   6 pure lineage markers (3 K0, 3 K1) -> pure compositional Simpson's paradox
    #   G6..G11:  6 true intra-lineage co-regulated genes inside K0 (shared TF latent factor)
    #   G12..G19: 8 independent null genes subject to 5x donor sequencing-depth variation
    G = 20
    gene_names = [f"G{g:02d}" for g in range(G)]
    is_comp_pair, is_reg_pair, is_null_pair = [], [], []
    pairs_ij = [(i, j) for i in range(G) for j in range(i + 1, G)]
    for i, j in pairs_ij:
        if (i < 3 and j < 3) or (3 <= i < 6 and 3 <= j < 6):
            is_comp_pair.append(True)
            is_reg_pair.append(False)
            is_null_pair.append(False)
        elif 6 <= i < 12 and 6 <= j < 12:
            is_comp_pair.append(False)
            is_reg_pair.append(True)
            is_null_pair.append(False)
        elif i >= 12 and j >= 12:
            is_comp_pair.append(False)
            is_reg_pair.append(False)
            is_null_pair.append(True)
        else:
            is_comp_pair.append(False)
            is_reg_pair.append(False)
            is_null_pair.append(False)
    is_comp_pair = np.array(is_comp_pair)
    is_reg_pair = np.array(is_reg_pair)
    is_null_pair = np.array(is_null_pair)

    method_recs = []
    for rep in range(N_REPS_COEXP):
        donor_depth = rng.lognormal(0.0, 0.55, size=D)
        tf_lat = rng.normal(0.0, 0.75, size=D)
        rows_x, dons, ids = [], [], []
        for d in range(D):
            pi_d = rng.dirichlet([3.0, 3.0, 3.0, 3.0])
            cnt = np.maximum(rng.multinomial(200, pi_d), 5)
            for k in range(K):
                rates = np.full(G, 0.8, dtype=np.float64)
                # Pure lineage markers
                if k == 0:
                    rates[0:3] = 8.0
                elif k == 1:
                    rates[3:6] = 8.0
                # True intra-lineage co-regulation in K0 only
                if k == 0:
                    rates[6:12] = 2.0 * np.exp(tf_lat[d])
                else:
                    rates[6:12] = 1.2
                # Independent baseline rates for null genes
                rates[12:20] = np.linspace(0.4, 3.5, 8)
                cell_d = donor_depth[d] * rng.lognormal(0.0, 0.25, size=cnt[k])
                counts_dk = _sample_nb_counts(rng, cell_d[:, None] * rates[None, :], disp=0.25)
                rows_x.append(counts_dk)
                dons.extend([f"D{d:02d}"] * cnt[k])
                ids.extend([f"K{k}"] * cnt[k])

        X = sparse.csr_matrix(np.vstack(rows_x))
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                {"donor": dons, "identity": ids},
                index=[f"c{i}" for i in range(len(dons))],
            ),
            var=pd.DataFrame(index=gene_names),
        )

        # 1. braidlet.coexpression (depth-adjusted, default)
        co = bl.coexpression(
            adata,
            gene_names,
            donor_key="donor",
            identity_key="identity",
            n_permutations=0,
            seed=rep,
        )
        p_bl = co.pairs
        bl_score = p_bl["r_A"].abs().fillna(0.0).to_numpy()
        bl_sig = (p_bl["r_A_fdr"] < 0.05).fillna(False).to_numpy()
        bl_comp_called = (p_bl["regime"] == "compositional").to_numpy()

        # 2. Naive bulk pseudobulk log-CPM Pearson (confounded by composition & depth)
        don_arr = np.array(dons)
        id_arr = np.array(ids)
        bulk_mat = np.zeros((D, G))
        k0_mat = np.zeros((D, G))
        X_arr = X.toarray().astype(float)
        for d_i in range(D):
            dm = don_arr == f"D{d_i:02d}"
            s_all = X_arr[dm].sum(axis=0)
            bulk_mat[d_i] = np.log1p(1e4 * s_all / max(s_all.sum(), 1.0))
            dm0 = dm & (id_arr == "K0")
            s0 = X_arr[dm0].sum(axis=0)
            k0_mat[d_i] = np.log1p(1e4 * s0 / max(s0.sum(), 1.0))

        def _pearson_stats(mat):
            r_vals, p_vals = [], []
            for gi, hi in pairs_ij:
                r, pv = sps.pearsonr(mat[:, gi], mat[:, hi])
                r_vals.append(r)
                p_vals.append(pv)
            r_arr = np.array(r_vals)
            fdr = bl._core.bh_fdr(np.array(p_vals))
            return np.abs(r_arr), fdr < 0.05

        bulk_r, bulk_sig = _pearson_stats(bulk_mat)
        k0_r, k0_sig = _pearson_stats(k0_mat)

        # 3. Single-cell raw Pearson (classic scRNA-seq dropout/composition artifact)
        tot = np.maximum(X_arr.sum(axis=1, keepdims=True), 1.0)
        sc_log = np.log1p(1e4 * X_arr / tot)
        sc_corr = np.corrcoef(sc_log, rowvar=False)
        sc_r = np.array([abs(sc_corr[i, j]) for i, j in pairs_ij])
        sc_sig = sc_r >= 0.25

        for mname, sc_v, sig_v in [
            ("braidlet (r_A, depth-adj)", bl_score, bl_sig),
            ("Bulk pseudobulk Pearson", bulk_r, bulk_sig),
            ("Single-lineage K0 Pearson", k0_r, k0_sig),
            ("Cell-level Pearson (|r|>=0.25)", sc_r, sc_sig),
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


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    df_con = run_contrast_calibration()
    df_con.to_csv(out_dir / "nb_contrast_calibration.csv", index=False)

    df_eb = run_eb_bias_and_coverage()
    df_eb.to_csv(out_dir / "nb_eb_bias_coverage.csv", index=False)

    df_co = run_coexpression_benchmark()
    df_co.to_csv(out_dir / "nb_coexpression_benchmark.csv", index=False)

    summary = {
        "braidlet_version": bl.__version__,
        "seed": SEED,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "contrast_calibration": df_con.to_dict(orient="records"),
        "eb_bias_coverage": df_eb.to_dict(orient="records"),
        "coexpression_benchmark": df_co.to_dict(orient="records"),
    }
    (out_dir / "nb_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved NB calibration benchmarks in {summary['elapsed_sec']}s -> {out_dir}")
    print("\n--- Contrast Calibration ---")
    print(df_con.to_string(index=False))
    print("\n--- EB Bias & Coverage ---")
    print(df_eb.to_string(index=False))
    print("\n--- Co-Expression De-Confounding ---")
    print(df_co.to_string(index=False))


if __name__ == "__main__":
    main()
