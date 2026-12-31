#!/usr/bin/env python3
"""Head-to-head competitor benchmarks for braidlet against MOFA2, PyDESeq2, and pertpy Milo.

Purpose:
  Evaluate braidlet v1.0.0 (Tree-BHDM) head-to-head against real offline Python single-cell
  competitors (mofapy2 multi-view pseudobulk / MOFAcellulaR paradigm, bulk and
  per-lineage PyDESeq2 NB-GLM DE, and pertpy pt.tl.Milo kNN-graph DA) across:
    1. Multi-donor factor recovery and sparse-subtype scaling (simulated NB +
       Stephenson 2021 COVID-19 PBMCs, 6 lineages and 42 fine subtypes).
    2. Simpson's cancellation and compositional false-positive control
       (simulated NB 4-class gene cohort across 5 replicates).
    3. Real-data COVID-19 synthesis and InterpretationBridge integration on
       Stephenson 2021 (57,146 cells, 113 donors: 90 Covid vs 23 Healthy).

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl_braidlet \
  UV_LINK_MODE=copy PYTHONPATH=src uv run --offline --no-project \
    --with scanpy --with pydeseq2==0.5.4 --with pertpy --with mofapy2 --with anndata \
    python benchmarks/02_head_to_head_competitors.py runs/benchmarks

Inputs:
  data/stephenson_2021_clean.h5ad  57,146 cells x 16,299 genes, 113 donors

Outputs (in <out_dir>):
  h2h_factor_recovery.csv          braidlet vs MOFA2 on simulated & Stephenson 2021
  h2h_cancellation_contrast.csv    braidlet vs Bulk/Lineage PyDESeq2 vs pertpy Milo
  h2h_stephenson_lineage_bridge.csv per-lineage PyDESeq2 + pertpy Milo + braidlet CLR/Shapley
  h2h_stephenson_discordance.csv   real COVID-19 Bulk-only artifacts & Bulk-masked DE resolved
  h2h_summary.json                 consolidated benchmark summary and package versions
"""

from __future__ import annotations

import contextlib
import importlib.metadata as im
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pertpy as pt
import scanpy as sc
from mofapy2.run.entry_point import entry_point
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy import sparse
from scipy import stats as sps
from scipy.optimize import linear_sum_assignment

import braidlet as bl
from braidlet._core import bh_fdr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Parameters -------------------------------------------------------------------
SEED = 0  # fixed seed across all simulations, MOFA2, Milo, and braidlet runs
N_REPS_MOFA = 4  # replicates per sparsity regime in Track 1 simulated factor recovery
N_REPS_CANCEL = 5  # replicates in Track 2 Simpson's cancellation head-to-head
MIN_CELLS_PB = 2  # minimum cells per donor-identity for MOFA2 view & braidlet
MIN_CELLS_DESEQ = 10  # canonical pseudobulk-de min-cells threshold on Stephenson 2021
MIN_FRAC_DESEQ = 0.10  # canonical pseudobulk-de min-frac detection filter on Stephenson
MILO_K = 30  # kNN neighborhood size for pertpy Milo
MILO_PROP_SIM = 0.10  # Milo index-cell fraction on simulated 9,600-cell cohorts
MILO_PROP_REAL = 0.025  # Milo index-cell fraction on 57,146-cell Stephenson (~1,430 nhoods)
MILO_SPATIAL_FDR = 0.10  # canonical Milo SpatialFDR significance cutoff
ALPHA = 0.05  # FDR significance cutoff for DE and contrast tests

SIG_SETS = {
    "ISG_IFN": ["ISG15", "IFI6", "IFIT1", "IFIT3", "IFI44L", "MX1", "OAS1", "IFITM1", "IFITM3"],
    "Myeloid_Alarmin": ["S100A8", "S100A9", "S100A12", "LYZ", "VCAN", "FCGR1A", "CD14"],
    "Cytotoxic": ["NKG7", "GNLY", "GZMB", "GZMH", "PRF1", "CST7", "CCL5"],
    "Plasmablast": ["MZB1", "JCHAIN", "IGKC", "XBP1", "TXNDC5", "IGHG1"],
}


# Helpers ----------------------------------------------------------------------
def _sample_nb(rng: np.random.Generator, mu: np.ndarray, disp: float = 0.25) -> np.ndarray:
    """Exact Gamma-Poisson Negative Binomial sampler with variance = mu + disp * mu^2."""
    shape = 1.0 / disp
    lam = rng.gamma(shape, scale=np.clip(mu, 1e-8, None) / shape)
    return rng.poisson(lam)


def _hungarian_abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Mean optimal-matched absolute Pearson correlation between columns of a and b."""
    r = min(a.shape[1], b.shape[1])
    cor = np.zeros((a.shape[1], b.shape[1]), dtype=float)
    for i in range(a.shape[1]):
        for j in range(b.shape[1]):
            if np.std(a[:, i]) > 1e-12 and np.std(b[:, j]) > 1e-12:
                cor[i, j] = abs(float(np.corrcoef(a[:, i], b[:, j])[0, 1]))
    ri, ci = linear_sum_assignment(-cor)
    return float(np.mean(cor[ri[:r], ci[:r]]))


def _hungarian_abs_cos(v_true: np.ndarray, v_est: np.ndarray) -> float:
    """Mean optimal-matched absolute cosine similarity between loading matrices."""
    vn1 = v_true / np.maximum(np.linalg.norm(v_true, axis=0, keepdims=True), 1e-12)
    vn2 = v_est / np.maximum(np.linalg.norm(v_est, axis=0, keepdims=True), 1e-12)
    sim = np.abs(vn1.T @ vn2)
    ri, ci = linear_sum_assignment(-sim)
    return float(np.mean(sim[ri, ci]))


def _run_mofa_multiview(
    views: dict[str, pd.DataFrame],
    samples: list[str],
    *,
    n_factors: int,
    convergence_mode: str = "medium",
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """Fit canonical mofapy2 multi-view Gaussian model with missing-view NaN handling."""
    ordered_views = sorted(views.keys())
    mats = [[views[v].reindex(samples).to_numpy(dtype=float)] for v in ordered_views]
    feat_names = [list(views[v].columns) for v in ordered_views]
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "mofa.hdf5"
        with contextlib.redirect_stdout(sys.stderr):
            ent = entry_point()
            ent.set_data_options(scale_groups=False, scale_views=True)
            ent.set_data_matrix(
                mats,
                likelihoods=["gaussian"] * len(ordered_views),
                views_names=ordered_views,
                samples_names=[samples],
                features_names=feat_names,
            )
            ent.set_model_options(factors=n_factors)
            ent.set_train_options(
                convergence_mode=convergence_mode,
                seed=seed,
                dropR2=None,
                gpu_mode=False,
                quiet=True,
            )
            ent.build()
            ent.run()
            ent.save(str(model_path))

        with h5py.File(model_path, "r") as h5:
            grp = h5["groups/groups"][0].decode()
            z = h5[f"expectations/Z/{grp}"][:]
            f_names = [f"Factor{k + 1}" for k in range(z.shape[0])]
            s_out = [s.decode() for s in h5[f"samples/{grp}"][:]]
            z_df = pd.DataFrame(z.T, index=s_out, columns=f_names).reindex(samples)
            w_by_view = {}
            for v in ordered_views:
                feats = [f.decode() for f in h5[f"features/{v}"][:]]
                w_by_view[v] = pd.DataFrame(
                    h5[f"expectations/W/{v}"][:].T, index=feats, columns=f_names
                )
            v_order = [v.decode() for v in h5["views/views"][:]]
            r2_df = pd.DataFrame(
                h5[f"variance_explained/r2_per_factor/{grp}"][:],
                index=v_order,
                columns=f_names,
            )
    return z_df, w_by_view, r2_df


def _run_pydeseq2(
    counts_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    *,
    design: str,
    contrast: list[str],
) -> pd.DataFrame:
    """Run canonical single-CPU PyDESeq2 Wald test with default independent filtering."""
    inference = DefaultInference(n_cpus=1)
    dds = DeseqDataSet(
        counts=counts_df.astype(int),
        metadata=meta_df.loc[counts_df.index].copy(),
        design=design,
        inference=inference,
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=contrast, alpha=ALPHA, inference=inference, quiet=True)
    ds.summary()
    return ds.results_df.copy()


def _build_multiview_log2cpm(
    X_csr: sparse.csr_matrix,
    gene_names: np.ndarray,
    donors: np.ndarray,
    identities: np.ndarray,
    *,
    min_cells: int = 2,
    min_donors_view: int = 8,
    top_hvg: int | None = None,
) -> tuple[dict[str, pd.DataFrame], list[str], float]:
    """Aggregate raw counts into per-identity donor log2-CPM views (MOFAcellulaR style)."""
    d_levels, d_code = np.unique(donors, return_inverse=True)
    k_levels, k_code = np.unique(identities, return_inverse=True)
    n_d, n_k = len(d_levels), len(k_levels)
    dk = d_code * n_k + k_code
    cell_counts = np.bincount(dk, minlength=n_d * n_k).reshape(n_d, n_k)
    sparse_frac = float(np.mean(cell_counts < min_cells))

    oh = sparse.csr_matrix(
        (np.ones(len(dk), dtype=np.float64), (dk, np.arange(len(dk)))),
        shape=(n_d * n_k, len(dk)),
    )
    pb = oh @ X_csr  # (n_d * n_k, G)

    views: dict[str, pd.DataFrame] = {}
    for ki, k_name in enumerate(k_levels):
        valid_d = np.flatnonzero(cell_counts[:, ki] >= min_cells)
        if len(valid_d) < min_donors_view:
            continue
        sub = pb[valid_d * n_k + ki].toarray()
        lib = sub.sum(axis=1, keepdims=True)
        ok = lib.ravel() > 0
        if ok.sum() < min_donors_view:
            continue
        valid_d, sub, lib = valid_d[ok], sub[ok], lib[ok]
        y = np.log2(sub / lib * 1e6 + 1.0)
        v_var = y.var(axis=0)
        if top_hvg is not None and top_hvg < y.shape[1]:
            keep = np.argsort(v_var)[::-1][:top_hvg]
            keep = keep[v_var[keep] > 1e-8]
        else:
            keep = np.flatnonzero(v_var > 1e-8)
        if len(keep) < 5:
            continue
        full = np.full((n_d, len(keep)), np.nan, dtype=np.float64)
        full[valid_d] = y[:, keep]
        # Prefix feature names by view as required by mofapy2 when genes repeat across views
        cols = [f"{k_name}::{gene_names[g]}" for g in keep]
        views[str(k_name)] = pd.DataFrame(full, index=d_levels.tolist(), columns=cols)
    return views, d_levels.tolist(), sparse_frac


# Track 1: Multi-Donor Factor Recovery (braidlet vs MOFA2) ---------------------
def run_track1_factor_recovery(steph_path: Path) -> pd.DataFrame:
    print("[Track 1] Factor recovery & sparsity scaling: braidlet vs MOFA2 (mofapy2)...")
    rows = []

    # 1A. Simulated ground-truth multi-donor NB cohorts (Balanced vs Sparse)
    D, K, G, R = 40, 8, 400, 3
    gene_names = np.array([f"G{g:03d}" for g in range(G)])
    # Disjoint loading blocks for 3 true donor programmes
    V_true = np.zeros((G, R), dtype=float)
    V_true[0:40, 0] = 1.0  # pan-lineage factor
    V_true[40:80, 1] = 1.0  # myeloid/rare-enriched factor
    V_true[80:120, 2] = 1.0  # lymphoid-enriched factor
    V_true /= np.linalg.norm(V_true, axis=0, keepdims=True)
    # Factor expression weights per identity (K x R)
    W_id = np.array(
        [
            [0.8, 0.2, 0.2],
            [0.8, 0.2, 0.9],
            [0.8, 0.2, 0.9],
            [0.8, 0.9, 0.2],
            [0.8, 1.0, 0.1],
            [0.8, 1.0, 0.1],
            [0.8, 0.1, 1.0],
            [0.8, 0.9, 0.1],
        ],
        dtype=float,
    )

    sim_regimes = [
        ("Sim Balanced (~0% <2 cells)", np.full(K, 1.0 / K), 480),
        (
            "Sim Sparse (~40% <2 cells)",
            np.array([0.27, 0.24, 0.21, 0.17, 0.03, 0.03, 0.03, 0.02]),
            110,
        ),
    ]

    for regime_name, base_p, n_cells_d in sim_regimes:
        bl_z, bl_v, bl_t, bl_ret = [], [], [], []
        mf_z, mf_v_mean, mf_v_best, mf_t, mf_views, sparse_fs = [], [], [], [], [], []

        for rep in range(N_REPS_MOFA):
            rng = np.random.default_rng(SEED + 100 * rep + (0 if "Balanced" in regime_name else 17))
            Z_true = rng.normal(0.0, 0.65, size=(D, R))
            # Orthogonalize Z_true slightly for clean identifiability
            Z_true -= Z_true.mean(axis=0, keepdims=True)
            # Baseline lineage markers (G120..G199)
            base_rate = np.full((K, G), 0.7, dtype=float)
            for k in range(K):
                base_rate[k, 120 + 10 * k : 120 + 10 * (k + 1)] = 6.0

            x_chunks, dons, ids = [], [], []
            for d in range(D):
                pi_d = rng.dirichlet(16.0 * base_p)
                cnt = rng.multinomial(n_cells_d, pi_d)
                for k in range(K):
                    if cnt[k] == 0:
                        continue
                    lin_pred = np.zeros(G, dtype=float)
                    for r in range(R):
                        # Scale by sqrt(40) so per-gene log-effect is ~0.55 SD
                        lin_pred += W_id[k, r] * Z_true[d, r] * (V_true[:, r] * np.sqrt(40.0))
                    mu_dk = base_rate[k] * np.exp(np.clip(lin_pred, -2.5, 2.5))
                    cell_lib = rng.lognormal(0.0, 0.25, size=cnt[k])
                    x_chunks.append(_sample_nb(rng, cell_lib[:, None] * mu_dk[None, :], disp=0.25))
                    dons.extend([f"D{d:02d}"] * int(cnt[k]))
                    ids.extend([f"K{k}"] * int(cnt[k]))

            X_csr = sparse.csr_matrix(np.vstack(x_chunks))
            don_arr = np.array(dons)
            id_arr = np.array(ids)
            adata_sim = ad.AnnData(
                X=X_csr,
                obs=pd.DataFrame(
                    {"donor": don_arr, "identity": id_arr},
                    index=[f"c{i}" for i in range(len(don_arr))],
                ),
                var=pd.DataFrame(index=gene_names),
            )
            d_order = [f"D{d:02d}" for d in range(D)]

            # 1. braidlet v1.0.0 (Tree-BHDM)
            t0 = time.perf_counter()
            m_bl = bl.fit(
                adata_sim,
                donor_key="donor",
                identity_key="identity",
                programmes=R,
                n_genes_screen=G,
                size_factors="library",
                seed=rep,
            )
            m_bl.variance(n_permutations=0, max_exact_loo=0, n_delete_d_folds=0, seed=rep)
            bl_t.append(time.perf_counter() - t0)
            bl_ret.append(m_bl.n_donors / D)

            # Extract donor activity component scores & gene loadings
            dc_bl = m_bl.donors()
            piv_act = (
                dc_bl.pivot(index="donor_id", columns="feature", values="activity_coord")
                .reindex(d_order)
                .to_numpy(dtype=float)
            )
            bl_z.append(_hungarian_abs_corr(Z_true, piv_act))
            prog_obj = m_bl.programmes
            assert prog_obj is not None
            ld = prog_obj.loadings
            ld_gr = ld if ld.shape[0] == len(prog_obj.genes) else ld.T
            v_est = np.zeros((G, ld_gr.shape[1]), dtype=float)
            g_pos = {g: i for i, g in enumerate(gene_names)}
            for j_g, gname in enumerate(prog_obj.genes):
                if gname in g_pos:
                    v_est[g_pos[gname]] = ld_gr[j_g]
            bl_v.append(_hungarian_abs_cos(V_true, v_est))

            # 2. MOFA2 (mofapy2 multi-view pseudobulk)
            t0 = time.perf_counter()
            views, s_list, sp_frac = _build_multiview_log2cpm(
                X_csr, gene_names, don_arr, id_arr, min_cells=MIN_CELLS_PB, min_donors_view=5
            )
            z_mf, w_mf, _ = _run_mofa_multiview(
                views, d_order, n_factors=R, convergence_mode="medium", seed=rep
            )
            mf_t.append(time.perf_counter() - t0)
            sparse_fs.append(sp_frac)
            mf_views.append(len(views) / K)
            mf_z.append(_hungarian_abs_corr(Z_true, z_mf.to_numpy(dtype=float)))

            # Reconstruct mean-across-views and best-view gene loading matrices for MOFA2
            w_stack = []
            best_c = 0.0
            for _v_name, w_df in w_mf.items():
                w_mat = np.zeros((G, R), dtype=float)
                for feat_nm, row_vals in zip(w_df.index, w_df.to_numpy(dtype=float), strict=True):
                    g_raw = feat_nm.split("::", 1)[1]
                    if g_raw in g_pos:
                        w_mat[g_pos[g_raw]] = row_vals
                w_stack.append(w_mat)
                best_c = max(best_c, _hungarian_abs_cos(V_true, w_mat))
            # Consensus loading: L2-normalize each view then take mean absolute/signed
            w_mean = np.mean(w_stack, axis=0)
            mf_v_mean.append(_hungarian_abs_cos(V_true, w_mean))
            mf_v_best.append(best_c)

        rows.append(
            {
                "dataset": regime_name,
                "method": "braidlet v1.0 (Tree-BHDM)",
                "n_donors": D,
                "n_identities": K,
                "sparse_lt2_frac": float(np.mean(sparse_fs)),
                "donor_retention": float(np.mean(bl_ret)),
                "donor_factor_r": float(np.mean(bl_z)),
                "gene_loading_cos_consensus": float(np.mean(bl_v)),
                "gene_loading_cos_best_view": float(np.mean(bl_v)),
                "covid_max_auroc": float("nan"),
                "cca_with_other_r1": float("nan"),
                "runtime_sec": float(np.mean(bl_t)),
                "decomposes_C_A_Delta": True,
            }
        )
        rows.append(
            {
                "dataset": regime_name,
                "method": "MOFA2 (mofapy2 multi-view)",
                "n_donors": D,
                "n_identities": K,
                "sparse_lt2_frac": float(np.mean(sparse_fs)),
                "donor_retention": 1.0,
                "donor_factor_r": float(np.mean(mf_z)),
                "gene_loading_cos_consensus": float(np.mean(mf_v_mean)),
                "gene_loading_cos_best_view": float(np.mean(mf_v_best)),
                "covid_max_auroc": float("nan"),
                "cca_with_other_r1": float("nan"),
                "runtime_sec": float(np.mean(mf_t)),
                "decomposes_C_A_Delta": False,
            }
        )

    # 1B. Real Stephenson 2021 COVID-19 PBMC (6 coarse lineages & 42 fine subtypes)
    print("  Running Stephenson 2021 factor benchmark (6 lineages & 42 fine subtypes)...")
    adata_st = ad.read_h5ad(steph_path)
    X_st = sparse.csr_matrix(adata_st.X)
    g_st = adata_st.var["gene_name"].astype(str).to_numpy()
    don_st = adata_st.obs["patient_id"].astype(str).to_numpy()
    status_by_d = (
        adata_st.obs[["patient_id", "Status"]]
        .astype(str)
        .drop_duplicates("patient_id")
        .set_index("patient_id")["Status"]
    )
    d_all = sorted(status_by_d.index.tolist())
    y_covid = (status_by_d.reindex(d_all) == "Covid").to_numpy(dtype=int)

    def _max_auroc(mat: np.ndarray, y: np.ndarray) -> float:
        best = 0.5
        for j in range(mat.shape[1]):
            v = mat[:, j]
            ok = np.isfinite(v)
            if ok.sum() < 10 or len(np.unique(y[ok])) < 2:
                continue
            u, _ = sps.mannwhitneyu(v[ok & (y == 1)], v[ok & (y == 0)])
            auc = u / (np.sum(ok & (y == 1)) * np.sum(ok & (y == 0)))
            best = max(best, max(auc, 1.0 - auc))
        return float(best)

    def _top_canonical_corr(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - np.nanmean(a, axis=0, keepdims=True)
        b0 = b - np.nanmean(b, axis=0, keepdims=True)
        qa, _ = np.linalg.qr(a0)
        qb, _ = np.linalg.qr(b0)
        s = np.linalg.svd(qa.T @ qb, compute_uv=False)
        return float(s[0])

    for res_label, id_col, top_hvg_v in [
        ("Stephenson 2021 (6 lineages)", "pbmc_lineage", 2000),
        ("Stephenson 2021 (42 subtypes)", "author_cell_type", 500),
    ]:
        id_st = adata_st.obs[id_col].astype(str).to_numpy()
        n_id = len(np.unique(id_st))

        # Unsupervised braidlet v1.0 (no Status label, Tree-BHDM, 6 programmes; matches MOFA2)
        t0 = time.perf_counter()
        id_spec = ["pbmc_lineage", "author_cell_type"] if id_col == "author_cell_type" else id_col
        m_bl = bl.fit(
            adata_st,
            donor_key="patient_id",
            identity_key=id_spec,
            gene_symbol_col="gene_name",
            programmes=6,
            n_genes_screen=3000,
            size_factors="library",
            seed=SEED,
        )
        m_bl.variance(n_permutations=0, max_exact_loo=0, n_delete_d_folds=0, seed=SEED)
        t_bl = time.perf_counter() - t0
        bl_act = (
            m_bl.donors()
            .pivot(index="donor_id", columns="feature", values="activity_coord")
            .reindex(d_all)
            .to_numpy(dtype=float)
        )
        auc_bl = _max_auroc(bl_act, y_covid)

        # MOFA2 (mofapy2 multi-view pseudobulk on same identity resolution)
        t0 = time.perf_counter()
        views_st, _, sp_st = _build_multiview_log2cpm(
            X_st,
            g_st,
            don_st,
            id_st,
            min_cells=MIN_CELLS_PB,
            min_donors_view=15,
            top_hvg=top_hvg_v,
        )
        z_mf, _, _ = _run_mofa_multiview(
            views_st, d_all, n_factors=6, convergence_mode="fast", seed=SEED
        )
        t_mf = time.perf_counter() - t0
        mf_mat = z_mf.reindex(d_all).to_numpy(dtype=float)
        auc_mf = _max_auroc(mf_mat, y_covid)
        cca1 = _top_canonical_corr(bl_act, mf_mat)

        rows.append(
            {
                "dataset": res_label,
                "method": "braidlet v1.0 (Tree-BHDM)",
                "n_donors": len(d_all),
                "n_identities": n_id,
                "sparse_lt2_frac": sp_st,
                "donor_retention": m_bl.n_donors / len(d_all),
                "donor_factor_r": float("nan"),
                "gene_loading_cos_consensus": float("nan"),
                "gene_loading_cos_best_view": float("nan"),
                "covid_max_auroc": auc_bl,
                "cca_with_other_r1": cca1,
                "runtime_sec": t_bl,
                "decomposes_C_A_Delta": True,
            }
        )
        rows.append(
            {
                "dataset": res_label,
                "method": f"MOFA2 ({len(views_st)}/{n_id} views)",
                "n_donors": len(d_all),
                "n_identities": len(views_st),
                "sparse_lt2_frac": sp_st,
                "donor_retention": 1.0,
                "donor_factor_r": float("nan"),
                "gene_loading_cos_consensus": float("nan"),
                "gene_loading_cos_best_view": float("nan"),
                "covid_max_auroc": auc_mf,
                "cca_with_other_r1": cca1,
                "runtime_sec": t_mf,
                "decomposes_C_A_Delta": False,
            }
        )

    return pd.DataFrame(rows)


# Track 2: Simpson's Cancellation (braidlet vs PyDESeq2 vs pertpy Milo) --------
def run_track2_cancellation() -> pd.DataFrame:
    print("[Track 2] Simpson's cancellation: braidlet vs Bulk/Lineage PyDESeq2 vs pertpy Milo...")
    D = 30  # 15 ctrl, 15 case
    half = D // 2
    K = 4
    k_names = ["T_cell", "Mono", "B_cell", "NK"]
    G = 240
    gene_names = np.array([f"G{g:03d}" for g in range(G)])
    # 4 gene classes:
    #   0..29:   Simpson-cancelled (Mono 4.5x marker; Mono doubles 18%->36%, Mono expr drops 0.48x)
    #   30..59:  Pure-activity DE (uniform baseline; Mono expr rises 2.0x in case)
    #   60..89:  Pure-composition markers (Mono 5.0x marker; ZERO intrinsic change)
    #   90..239: Null background genes (plus 4 lineage identity genes per non-Mono type for kNN)
    idx_cancel = np.arange(0, 30)
    idx_act = np.arange(30, 60)
    idx_comp = np.arange(60, 90)
    idx_null = np.arange(90, 210)  # true null (210..239 = T/B/NK lineage markers for kNN geometry)

    gs_dict = {
        "Cancelled_Sig": gene_names[idx_cancel].tolist(),
        "PureActivity_Sig": gene_names[idx_act].tolist(),
        "PureComp_Sig": gene_names[idx_comp].tolist(),
        "Null_Sig": gene_names[idx_null[:30]].tolist(),
    }

    recs = []
    for rep in range(N_REPS_CANCEL):
        rng = np.random.default_rng(SEED + 500 + rep)
        x_chunks, dons, ids, conds = [], [], [], []
        for d in range(D):
            is_case = d >= half
            cond = "case" if is_case else "ctrl"
            # Mono expands from 18% -> 36% in case
            base_p = (
                np.array([0.32, 0.36, 0.16, 0.16])
                if is_case
                else np.array([0.42, 0.18, 0.20, 0.20])
            )
            pi_d = rng.dirichlet(45.0 * base_p)
            cnt = np.maximum(rng.multinomial(320, pi_d), 5)
            # Mild donor random effect
            donor_re = rng.normal(0.0, 0.12, size=G)
            for k in range(K):
                rates = np.full(G, 1.0, dtype=float)
                # Lineage markers so PCA/kNN graph faithfully separates the 4 cell types
                if k == 0:
                    rates[210:220] = 7.0
                elif k == 2:
                    rates[220:230] = 7.0
                elif k == 3:
                    rates[230:240] = 7.0
                if k == 1:  # Mono
                    rates[idx_cancel] = 4.5 * (0.48 if is_case else 1.0)
                    rates[idx_act] = 1.5 * (2.0 if is_case else 1.0)
                    rates[idx_comp] = 5.0
                else:
                    rates[idx_act] = 1.5
                mu_dk = rates * np.exp(donor_re)
                cell_lib = rng.lognormal(0.0, 0.20, size=cnt[k])
                x_chunks.append(_sample_nb(rng, cell_lib[:, None] * mu_dk[None, :], disp=0.20))
                dons.extend([f"D{d:02d}"] * int(cnt[k]))
                ids.extend([k_names[k]] * int(cnt[k]))
                conds.extend([cond] * int(cnt[k]))

        X_csr = sparse.csr_matrix(np.vstack(x_chunks))
        don_arr = np.array(dons)
        id_arr = np.array(ids)
        cond_arr = np.array(conds)
        d_order = [f"D{d:02d}" for d in range(D)]
        meta_d = pd.DataFrame(
            {"condition": ["case" if d >= half else "ctrl" for d in range(D)]}, index=d_order
        )

        # 1. Bulk PyDESeq2
        t0 = time.perf_counter()
        bulk_mat = np.zeros((D, G), dtype=int)
        mono_mat = np.zeros((D, G), dtype=int)
        for d in range(D):
            dm = don_arr == f"D{d:02d}"
            bulk_mat[d] = np.asarray(X_csr[dm].sum(axis=0)).ravel().astype(int)
            mono_mat[d] = np.asarray(X_csr[dm & (id_arr == "Mono")].sum(axis=0)).ravel().astype(int)
        res_bulk = _run_pydeseq2(
            pd.DataFrame(bulk_mat, index=d_order, columns=gene_names),
            meta_d,
            design="~condition",
            contrast=["condition", "case", "ctrl"],
        )
        t_bulk = time.perf_counter() - t0
        bulk_sig = (res_bulk["padj"] < ALPHA).fillna(False).to_numpy()

        # 2. Per-lineage PyDESeq2 (Mono)
        t0 = time.perf_counter()
        res_mono = _run_pydeseq2(
            pd.DataFrame(mono_mat, index=d_order, columns=gene_names),
            meta_d,
            design="~condition",
            contrast=["condition", "case", "ctrl"],
        )
        t_mono = time.perf_counter() - t0
        mono_sig = (res_mono["padj"] < ALPHA).fillna(False).to_numpy()

        # 3. pertpy Milo (solver="pydeseq2")
        t0 = time.perf_counter()
        adata_m = ad.AnnData(
            X=X_csr.copy(),
            obs=pd.DataFrame(
                {"donor": don_arr, "cell_type": id_arr, "condition": cond_arr},
                index=[f"c{i}" for i in range(len(don_arr))],
            ),
            var=pd.DataFrame(index=gene_names),
        )
        for col in ("donor", "cell_type", "condition"):
            adata_m.obs[col] = adata_m.obs[col].astype("category")
        sc.pp.normalize_total(adata_m, target_sum=1e4)
        sc.pp.log1p(adata_m)
        sc.pp.pca(adata_m, n_comps=15, random_state=rep)
        sc.pp.neighbors(adata_m, n_neighbors=MILO_K, use_rep="X_pca", random_state=rep)
        milo = pt.tl.Milo()
        mdata = milo.load(adata_m)
        milo.make_nhoods(mdata["rna"], prop=MILO_PROP_SIM, seed=rep)
        mdata = milo.count_nhoods(mdata, sample_col="donor")
        milo.da_nhoods(
            mdata,
            design="~condition",
            model_contrasts="conditioncase-conditionctrl",
            solver="pydeseq2",
        )
        milo.annotate_nhoods(mdata, anno_col="cell_type")
        t_milo = time.perf_counter() - t0
        mv = mdata["milo"].var
        mono_nh = mv[mv["nhood_annotation"] == "Mono"]
        milo_mono_da = float(
            ((mono_nh["SpatialFDR"] < MILO_SPATIAL_FDR) & (mono_nh["logFC"] > 0)).mean()
        )
        milo_mono_lfc = float(mono_nh["logFC"].median())

        # 4. braidlet (per-gene contrast + signature contrast)
        t0 = time.perf_counter()
        adata_bl = ad.AnnData(
            X=X_csr,
            obs=pd.DataFrame(
                {"donor": don_arr, "cell_type": id_arr, "condition": cond_arr},
                index=[f"c{i}" for i in range(len(don_arr))],
            ),
            var=pd.DataFrame(index=gene_names),
        )
        # Score all 240 genes normalized log1p-CP10k for exact gene-level comparison with PyDESeq2
        lib_c = np.maximum(np.asarray(X_csr.sum(axis=1)).ravel(), 1.0)
        x_norm = np.log1p(X_csr.toarray() * (1e4 / lib_c[:, None]))
        st_g = bl.tl.stream_from_scores(
            x_norm,
            adata_bl.obs,
            "donor",
            "cell_type",
            feature_names=gene_names.tolist(),
            meta_cols=("condition",),
            size_factors=lib_c / float(np.median(lib_c)),
            normalized=False,
        )
        c_res = bl.Braidlet(st_g, donor_key="donor", identity_key="cell_type").contrast(
            "condition", ref="ctrl", n_permutations=199, seed=rep
        )
        t_bl = time.perf_counter() - t0
        sp = c_res.donor_split.set_index("feature").loc[gene_names]
        bl_act_sig = bh_fdr(sp["activity_p"].to_numpy()) < ALPHA
        bl_comp_sig = bh_fdr(sp["composition_p"].to_numpy()) < ALPHA
        bl_cancel_det = (
            bl_act_sig
            & bl_comp_sig
            & (sp["activity"].to_numpy() < 0)
            & (sp["composition"].to_numpy() > 0)
        )
        bl_tot_sig = bh_fdr(sp["total_p"].to_numpy()) < ALPHA

        # Also check signature-level analysis (exact bl.fit user workflow)
        m_sig = bl.fit(
            adata_bl,
            donor_key="donor",
            identity_key="cell_type",
            gene_sets=gs_dict,
            size_factors="library",
        )
        sp_sig = m_sig.contrast("condition", ref="ctrl", n_permutations=199, seed=rep).donor_split
        sp_sig = sp_sig.set_index("feature")
        sig_cancel_ok = float(
            sp_sig.loc["Cancelled_Sig", "composition_p"] < ALPHA
            and sp_sig.loc["Cancelled_Sig", "activity_p"] < ALPHA
            and sp_sig.loc["Cancelled_Sig", "composition"] > 0
            and sp_sig.loc["Cancelled_Sig", "activity"] < 0
        )

        recs.append(
            {
                "rep": rep,
                "method": "Bulk PyDESeq2",
                "tpr_simpson_cancelled": float(bulk_sig[idx_cancel].mean()),
                "tpr_pure_activity": float(bulk_sig[idx_act].mean()),
                "fpr_pure_composition": float(bulk_sig[idx_comp].mean()),
                "fpr_null": float(bulk_sig[idx_null].mean()),
                "da_mono_detected": float("nan"),
                "cancellation_decomposed_rate": 0.0,
                "runtime_sec": t_bulk,
            }
        )
        recs.append(
            {
                "rep": rep,
                "method": "Per-lineage PyDESeq2 (Mono)",
                "tpr_simpson_cancelled": float(mono_sig[idx_cancel].mean()),
                "tpr_pure_activity": float(mono_sig[idx_act].mean()),
                "fpr_pure_composition": float(mono_sig[idx_comp].mean()),
                "fpr_null": float(mono_sig[idx_null].mean()),
                "da_mono_detected": float("nan"),
                "cancellation_decomposed_rate": 0.0,
                "runtime_sec": t_mono,
            }
        )
        recs.append(
            {
                "rep": rep,
                "method": "pertpy Milo (pydeseq2)",
                "tpr_simpson_cancelled": float("nan"),
                "tpr_pure_activity": float("nan"),
                "fpr_pure_composition": float("nan"),
                "fpr_null": float("nan"),
                "da_mono_detected": milo_mono_da,
                "cancellation_decomposed_rate": 0.0,
                "runtime_sec": t_milo,
                "milo_mono_median_logFC": milo_mono_lfc,
            }
        )
        recs.append(
            {
                "rep": rep,
                "method": "braidlet (activity axis)",
                "tpr_simpson_cancelled": float(bl_act_sig[idx_cancel].mean()),
                "tpr_pure_activity": float(bl_act_sig[idx_act].mean()),
                "fpr_pure_composition": float(bl_act_sig[idx_comp].mean()),
                "fpr_null": float(bl_act_sig[idx_null].mean()),
                "da_mono_detected": float(bl_comp_sig[idx_comp].mean()),
                "cancellation_decomposed_rate": float(bl_cancel_det[idx_cancel].mean()),
                "runtime_sec": t_bl,
                "bulk_total_cancelled_tpr": float(bl_tot_sig[idx_cancel].mean()),
                "sig_cancel_detected": sig_cancel_ok,
            }
        )

    df = pd.DataFrame(recs)
    return (
        df.groupby("method", sort=False)
        .agg(
            n_reps=("rep", "count"),
            tpr_simpson_cancelled=("tpr_simpson_cancelled", "mean"),
            tpr_pure_activity=("tpr_pure_activity", "mean"),
            fpr_pure_composition=("fpr_pure_composition", "mean"),
            fpr_null=("fpr_null", "mean"),
            da_mono_detected=("da_mono_detected", "mean"),
            cancellation_decomposed_rate=("cancellation_decomposed_rate", "mean"),
            runtime_sec=("runtime_sec", "mean"),
        )
        .reset_index()
    )


# Track 3: Real-Data Stephenson 2021 Synthesis & Bridge ------------------------
def run_track3_stephenson_bridge(steph_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    print("[Track 3] Real-data Stephenson 2021 synthesis: PyDESeq2 + pertpy Milo + braidlet...")
    adata = ad.read_h5ad(steph_path)
    X_csr = sparse.csr_matrix(adata.X)
    g_raw = adata.var["gene_name"].astype(str).to_numpy()
    # Keep first/highest-count occurrence of any duplicate gene symbol
    totals_g = np.asarray(X_csr.sum(axis=0)).ravel()
    seen: dict[str, int] = {}
    for idx_g, nm in enumerate(g_raw):
        if nm not in seen or totals_g[idx_g] > totals_g[seen[nm]]:
            seen[nm] = idx_g
    keep_g = np.array(sorted(seen.values()), dtype=int)
    X_csr = X_csr[:, keep_g].tocsr()
    g_names = g_raw[keep_g]

    don_arr = adata.obs["patient_id"].astype(str).to_numpy()
    id_arr = adata.obs["pbmc_lineage"].astype(str).to_numpy()
    meta_d = (
        adata.obs[["patient_id", "Status", "Site", "sex"]]
        .astype(str)
        .drop_duplicates("patient_id")
        .set_index("patient_id")
        .sort_index()
    )
    d_levels = meta_d.index.to_numpy()
    k_levels = np.unique(id_arr)
    d_map = {d: i for i, d in enumerate(d_levels)}
    k_map = {k: i for i, k in enumerate(k_levels)}
    d_code = np.array([d_map[d] for d in don_arr], dtype=int)
    k_code = np.array([k_map[k] for k in id_arr], dtype=int)

    # 3A. Bulk PyDESeq2 across all 113 donors (~Site + sex + Status)
    print("  [3A] Bulk PyDESeq2 (113 donors, ~Site + sex + Status)...")
    t0 = time.perf_counter()
    oh_d = sparse.csr_matrix(
        (np.ones(len(d_code)), (d_code, np.arange(len(d_code)))),
        shape=(len(d_levels), len(d_code)),
    )
    bulk_pb = (oh_d @ X_csr).toarray().astype(int)
    det_bulk = np.asarray((X_csr > 0).mean(axis=0)).ravel() >= 0.05
    bulk_df = pd.DataFrame(bulk_pb[:, det_bulk], index=d_levels, columns=g_names[det_bulk])
    bulk_de = _run_pydeseq2(
        bulk_df, meta_d, design="~Site + sex + Status", contrast=["Status", "Covid", "Healthy"]
    )
    t_bulk_de = time.perf_counter() - t0
    bulk_de = bulk_de.rename_axis("gene").reset_index()

    # 3B. Per-lineage PyDESeq2 across all 6 PBMC lineages
    print("  [3B] Per-lineage PyDESeq2 (6 PBMC lineages, ~Site + sex + Status)...")
    t0 = time.perf_counter()
    dk = d_code * len(k_levels) + k_code
    cell_counts = np.bincount(dk, minlength=len(d_levels) * len(k_levels)).reshape(
        len(d_levels), len(k_levels)
    )
    oh_dk = sparse.csr_matrix(
        (np.ones(len(dk)), (dk, np.arange(len(dk)))),
        shape=(len(d_levels) * len(k_levels), len(dk)),
    )
    pb_dk = oh_dk @ X_csr

    lin_de_parts = []
    for ki, k_name in enumerate(k_levels):
        valid_d = np.flatnonzero(cell_counts[:, ki] >= MIN_CELLS_DESEQ)
        sub_c = pb_dk[valid_d * len(k_levels) + ki].toarray().astype(int)
        # Filter genes detected in >= MIN_FRAC_DESEQ of cells in this lineage
        lin_mask = k_code == ki
        det_k = np.asarray((X_csr[lin_mask] > 0).mean(axis=0)).ravel() >= MIN_FRAC_DESEQ
        counts_k = pd.DataFrame(sub_c[:, det_k], index=d_levels[valid_d], columns=g_names[det_k])
        res_k = _run_pydeseq2(
            counts_k,
            meta_d.loc[counts_k.index],
            design="~Site + sex + Status",
            contrast=["Status", "Covid", "Healthy"],
        )
        res_k = res_k.rename_axis("gene").reset_index()
        res_k["identity"] = k_name
        res_k["log2fc"] = res_k["log2FoldChange"]
        res_k["fdr"] = res_k["padj"]
        lin_de_parts.append(res_k)
    t_lin_de = time.perf_counter() - t0
    lin_de = pd.concat(lin_de_parts, ignore_index=True)

    # 3C. pertpy Milo on Stephenson 2021 (57,146 cells, solver="pydeseq2")
    print("  [3C] pertpy Milo (57,146 cells, k=30, prop=0.025, solver=pydeseq2)...")
    t0 = time.perf_counter()
    ad_milo = ad.AnnData(
        X=X_csr.copy(),
        obs=adata.obs[["patient_id", "Status", "Site", "sex", "pbmc_lineage"]].copy(),
        var=pd.DataFrame(index=g_names),
    )
    for col in ("patient_id", "Status", "Site", "sex", "pbmc_lineage"):
        ad_milo.obs[col] = ad_milo.obs[col].astype(str).astype("category")
    sc.pp.normalize_total(ad_milo, target_sum=1e4)
    sc.pp.log1p(ad_milo)
    sc.pp.highly_variable_genes(ad_milo, n_top_genes=2000, flavor="seurat")
    ad_hvg = ad_milo[:, ad_milo.var["highly_variable"]].copy()
    sc.pp.pca(ad_hvg, n_comps=30, random_state=SEED)
    ad_milo.obsm["X_pca"] = ad_hvg.obsm["X_pca"]
    sc.pp.neighbors(ad_milo, n_neighbors=MILO_K, use_rep="X_pca", random_state=SEED)
    milo = pt.tl.Milo()
    mdata = milo.load(ad_milo)
    milo.make_nhoods(mdata["rna"], prop=MILO_PROP_REAL, seed=SEED)
    mdata = milo.count_nhoods(mdata, sample_col="patient_id")
    # Put Status first or test ~Site + sex + Status cleanly
    milo_formula = "~Site + sex + Status"
    try:
        milo.da_nhoods(
            mdata,
            design=milo_formula,
            model_contrasts="StatusCovid-StatusHealthy",
            solver="pydeseq2",
        )
    except ValueError:
        milo_formula = "~Status + Site + sex"
        milo.da_nhoods(
            mdata,
            design=milo_formula,
            model_contrasts="StatusCovid-StatusHealthy",
            solver="pydeseq2",
        )
    milo.annotate_nhoods(mdata, anno_col="pbmc_lineage")
    t_milo = time.perf_counter() - t0
    milo_var = mdata["milo"].var.copy()
    milo_var["nhood_annotation"] = milo_var["nhood_annotation"].astype(str)

    # 3D. braidlet v1.0 unsupervised + contrast + direct bridge with real PyDESeq2 & Milo
    print("  [3D] braidlet v1.0 unsupervised + contrast + PyDESeq2/Milo bridge...")
    t0 = time.perf_counter()
    m_bl = bl.fit(
        adata,
        donor_key="patient_id",
        identity_key="pbmc_lineage",
        batch_key="Site",
        gene_symbol_col="gene_name",
        programmes=6,
        n_genes_screen=3000,
        size_factors="library",
        seed=SEED,
    )
    m_bl.variance(
        batch_mode="adjust", n_permutations=49, max_exact_loo=0, n_delete_d_folds=0, seed=SEED
    )
    con_bl = m_bl.contrast(
        "Status", ref="Healthy", covariates=("Site", "sex"), n_permutations=299, seed=SEED
    )
    t_bl = time.perf_counter() - t0

    # Feed REAL PyDESeq2 DE & pertpy Milo tables directly into braidlet v1.0 bridge()
    bridge_pydeseq2 = m_bl.bridge(
        de=lin_de[["identity", "gene", "log2fc", "fdr"]],
        milo=milo_var,
    )

    # Lineage-level comparison table: Milo vs braidlet TLN CLR DA vs PyDESeq2 DE counts
    lin_rows = []
    first_feat = m_bl.feature_names[0]
    da_idx = con_bl.celltypes[con_bl.celltypes["feature"] == first_feat].set_index("node")
    for k_name in k_levels:
        m_sub = milo_var[
            (milo_var["nhood_annotation"] == k_name) & (milo_var["nhood_annotation_frac"] >= 0.6)
        ]
        m_sig = m_sub["SpatialFDR"] < MILO_SPATIAL_FDR
        d_sub = lin_de[lin_de["identity"] == k_name]
        d_sig = (d_sub["padj"] < ALPHA) & (d_sub["log2FoldChange"].abs() >= 0.5)
        dr = da_idx.loc[k_name]
        lin_rows.append(
            {
                "lineage": k_name,
                "milo_n_nhoods": int(len(m_sub)),
                "milo_n_sig": int(m_sig.sum()),
                "milo_frac_sig": float(m_sig.mean()) if len(m_sub) else np.nan,
                "milo_median_logFC": float(m_sub["logFC"].median()) if len(m_sub) else np.nan,
                "braidlet_clr_shift": float(dr["clr_shift"]),
                "braidlet_clr_fdr": float(dr["clr_fdr"]),
                "braidlet_prop_diff": float(dr["prop_shift"]),
                "pydeseq2_n_tested": int(len(d_sub)),
                "pydeseq2_n_de_lfc05": int(d_sig.sum()),
            }
        )
    lineage_df = pd.DataFrame(lin_rows)
    r_milo_clr, p_milo_clr = sps.pearsonr(
        lineage_df["milo_median_logFC"], lineage_df["braidlet_clr_shift"]
    )

    # 3E. Quantify Bulk PyDESeq2 vs Per-Lineage PyDESeq2 discordance & resolve via braidlet
    bulk_idx = bulk_de.set_index("gene")
    lin_best = (
        lin_de.assign(abs_lfc=lin_de["log2FoldChange"].abs())
        .sort_values("padj", na_position="last")
        .groupby("gene", as_index=False)
        .agg(
            min_lin_padj=("padj", "min"),
            n_lin_sig=("padj", lambda s: int((s < ALPHA).sum())),
            max_abs_lin_lfc=("abs_lfc", "max"),
            top_lineage=("identity", "first"),
            top_lin_lfc=("log2FoldChange", "first"),
        )
        .set_index("gene")
    )
    common_genes = sorted(set(bulk_idx.index) & set(lin_best.index))
    cmp = bulk_idx.loc[common_genes, ["log2FoldChange", "padj"]].join(
        lin_best.loc[common_genes], how="inner"
    )
    cmp = cmp.rename(columns={"log2FoldChange": "bulk_lfc", "padj": "bulk_padj"})

    # Category 1: Bulk-only artifacts (Bulk padj<0.05 & |lfc|>=0.5, 0 lineage padj<0.05)
    bulk_only = cmp[
        (cmp["bulk_padj"] < ALPHA) & (cmp["bulk_lfc"].abs() >= 0.5) & (cmp["n_lin_sig"] == 0)
    ].sort_values("bulk_padj")

    # Category 2: Bulk-masked lineage DE (lineage padj<0.01 & |lfc|>=1.0, Bulk padj>=0.10)
    bulk_masked = cmp[
        (cmp["min_lin_padj"] < 0.01)
        & (cmp["max_abs_lin_lfc"] >= 1.0)
        & (cmp["bulk_padj"].fillna(1.0) >= 0.10)
    ].sort_values("min_lin_padj")

    # Category 3: Concordant DE (both Bulk padj<0.01 & lineage padj<0.01)
    concordant = cmp[(cmp["bulk_padj"] < 0.01) & (cmp["min_lin_padj"] < 0.01)].sort_values(
        "bulk_padj"
    )

    # Run braidlet v1.0 contrast on top 20 genes per category for composition vs activity shares
    sel_genes = (
        bulk_only.head(20).index.tolist()
        + bulk_masked.head(20).index.tolist()
        + concordant.head(20).index.tolist()
    )
    sel_genes = list(dict.fromkeys(sel_genes))
    g_lookup = {g: i for i, g in enumerate(g_names)}
    sel_idx = np.array([g_lookup[g] for g in sel_genes], dtype=int)
    lib_c = np.maximum(np.asarray(X_csr.sum(axis=1)).ravel(), 1.0)
    x_sel = np.log1p(X_csr[:, sel_idx].toarray() * (1e4 / lib_c[:, None]))
    st_sel = bl.tl.stream_from_scores(
        x_sel,
        adata.obs,
        "patient_id",
        "pbmc_lineage",
        feature_names=sel_genes,
        meta_cols=("Status", "Site", "sex"),
        size_factors=lib_c / float(np.median(lib_c)),
        normalized=False,
    )
    c_sel = bl.Braidlet(st_sel, donor_key="patient_id", identity_key="pbmc_lineage").contrast(
        "Status",
        ref="Healthy",
        covariates=("Site", "sex"),
        n_permutations=299,
        seed=SEED,
    )
    sp_sel = c_sel.donor_split.set_index("feature").reindex(sel_genes)

    cat_map = {}
    for g in bulk_only.head(20).index:
        cat_map[g] = "Bulk-only (0 lineage DE)"
    for g in bulk_masked.head(20).index:
        cat_map[g] = "Bulk-masked (lineage DE missed)"
    for g in concordant.head(20).index:
        cat_map[g] = "Concordant (Bulk + lineage DE)"

    disc_rows = []
    for g in sel_genes:
        r_c = cmp.loc[g]
        r_b = sp_sel.loc[g]
        tot_abs = abs(float(r_b["composition"])) + abs(float(r_b["activity"]))
        comp_frac_abs = abs(float(r_b["composition"])) / tot_abs if tot_abs > 1e-12 else np.nan
        opposing = bool(float(r_b["composition"]) * float(r_b["activity"]) < 0)
        disc_rows.append(
            {
                "gene": g,
                "category": cat_map[g],
                "bulk_lfc": float(r_c["bulk_lfc"]),
                "bulk_padj": float(r_c["bulk_padj"]),
                "top_lineage": str(r_c["top_lineage"]),
                "top_lin_lfc": float(r_c["top_lin_lfc"]),
                "min_lin_padj": float(r_c["min_lin_padj"]),
                "braidlet_total": float(r_b["total"]),
                "braidlet_composition": float(r_b["composition"]),
                "braidlet_activity": float(r_b["activity"]),
                "braidlet_comp_p": float(r_b["composition_p"]),
                "braidlet_act_p": float(r_b["activity_p"]),
                "braidlet_comp_fdr": float(r_b["composition_fdr"]),
                "braidlet_act_fdr": float(r_b["activity_fdr"]),
                "braidlet_comp_abs_share": comp_frac_abs,
                "opposing_axes": opposing,
            }
        )
    discordance_df = pd.DataFrame(disc_rows)

    meta_out = {
        "n_common_genes_tested": int(len(common_genes)),
        "n_bulk_sig_lfc05": int(
            ((cmp["bulk_padj"] < ALPHA) & (cmp["bulk_lfc"].abs() >= 0.5)).sum()
        ),
        "n_bulk_only_artifacts": int(len(bulk_only)),
        "n_bulk_masked_lineage_de": int(len(bulk_masked)),
        "n_concordant_de": int(len(concordant)),
        "milo_formula": milo_formula,
        "milo_n_nhoods_total": int(len(milo_var)),
        "milo_n_nhoods_sig": int((milo_var["SpatialFDR"] < MILO_SPATIAL_FDR).sum()),
        "milo_vs_braidlet_clr_r": float(r_milo_clr),
        "milo_vs_braidlet_clr_p": float(p_milo_clr),
        "bridge_pydeseq2_max_overlap": float(
            bridge_pydeseq2.summary["max_de_overlap_frac"].max()
        ),
        "bridge_pydeseq2_de_coverage_by_lineage": bridge_pydeseq2.identity_de_coverage.to_dict(
            orient="records"
        ),
        "runtimes_sec": {
            "bulk_pydeseq2": t_bulk_de,
            "per_lineage_pydeseq2_6x": t_lin_de,
            "pertpy_milo_pydeseq2": t_milo,
            "braidlet_full_6prog_baselines": t_bl,
        },
        "discordance_category_medians": (
            discordance_df.groupby("category")
            .agg(
                n=("gene", "count"),
                median_comp_abs_share=("braidlet_comp_abs_share", "median"),
                frac_opposing=("opposing_axes", "mean"),
                frac_comp_p05=("braidlet_comp_p", lambda s: float((s < ALPHA).mean())),
                frac_act_p05=("braidlet_act_p", lambda s: float((s < ALPHA).mean())),
                frac_comp_fdr05=("braidlet_comp_fdr", lambda s: float((s < ALPHA).mean())),
                frac_act_fdr05=("braidlet_act_fdr", lambda s: float((s < ALPHA).mean())),
            )
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    return lineage_df, discordance_df, meta_out


# Main -------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    reuse_t1 = "--reuse-track1" in argv
    reuse_t2 = "--reuse-track2" in argv
    pos_args = [a for a in argv[1:] if not a.startswith("--")]
    out_dir = Path(pos_args[0]) if pos_args else Path("runs/benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    steph_path = Path("data/stephenson_2021_clean.h5ad")
    if not steph_path.exists():
        raise FileNotFoundError(f"Missing {steph_path}")

    t_all = time.perf_counter()
    t1_path = out_dir / "h2h_factor_recovery.csv"
    if reuse_t1 and t1_path.exists():
        print(f"[Track 1] Reusing cached {t1_path}...")
        df_t1 = pd.read_csv(t1_path)
    else:
        df_t1 = run_track1_factor_recovery(steph_path)
        df_t1.to_csv(t1_path, index=False)

    t2_path = out_dir / "h2h_cancellation_contrast.csv"
    if reuse_t2 and t2_path.exists():
        print(f"[Track 2] Reusing cached {t2_path}...")
        df_t2 = pd.read_csv(t2_path)
    else:
        df_t2 = run_track2_cancellation()
        df_t2.to_csv(t2_path, index=False)

    df_lin, df_disc, meta_t3 = run_track3_stephenson_bridge(steph_path)
    df_lin.to_csv(out_dir / "h2h_stephenson_lineage_bridge.csv", index=False)
    df_disc.to_csv(out_dir / "h2h_stephenson_discordance.csv", index=False)

    elapsed = time.perf_counter() - t_all
    versions = {}
    for pkg in ("braidlet", "scanpy", "pydeseq2", "pertpy", "mofapy2", "anndata", "mudata"):
        try:
            versions[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            versions[pkg] = bl.__version__ if pkg == "braidlet" else "unknown"

    summary = {
        "seed": SEED,
        "elapsed_sec": elapsed,
        "versions": versions,
        "r_competitors_status": (
            "R/Bioconductor-only packages (dreamlet, crumblr, LEMUR, CS-CORE) were not executed "
            "in this offline Python sandbox; see manuscript [EVIDENCE NEEDED] notes."
        ),
        "track1_factor_recovery": df_t1.to_dict(orient="records"),
        "track2_cancellation": df_t2.to_dict(orient="records"),
        "track3_stephenson": meta_t3,
    }
    (out_dir / "h2h_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nSaved head-to-head benchmarks in {elapsed:.2f}s -> {out_dir}")
    print("\n--- Track 1: Factor Recovery (braidlet vs MOFA2) ---")
    print(df_t1.to_string(index=False))
    print("\n--- Track 2: Simpson's Cancellation (braidlet vs PyDESeq2 vs Milo) ---")
    print(df_t2.to_string(index=False))
    print("\n--- Track 3: Stephenson 2021 Lineage Bridge ---")
    print(df_lin.to_string(index=False))
    print("\n--- Track 3: Discordance Summary ---")
    print(json.dumps(meta_t3["discordance_category_medians"], indent=2))
    print(
        f"Bulk-only artifacts: {meta_t3['n_bulk_only_artifacts']}, "
        f"Bulk-masked lineage DE: {meta_t3['n_bulk_masked_lineage_de']}, "
        f"Milo vs CLR r={meta_t3['milo_vs_braidlet_clr_r']:.3f} "
        f"(p={meta_t3['milo_vs_braidlet_clr_p']:.4g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
