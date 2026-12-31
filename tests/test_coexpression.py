"""Tests for bilinear co-expression and GRN decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

import braidlet as bl
from braidlet._coexpression import _pair_identity_attribution, decompose_coexpression
from braidlet.cli import main as cli_main
from braidlet.stats import fraction_covariance


def test_decompose_coexpression_matches_exact_polarization_equal_and_weighted():
    rng = np.random.default_rng(21)
    d_n, k_n, g_n = 24, 4, 5
    counts = rng.integers(5, 40, size=(d_n, k_n))
    p = counts / counts.sum(axis=1, keepdims=True)
    m = rng.normal(1.5, 0.8, size=(d_n, k_n, g_n))
    noise_cov = np.zeros((d_n, k_n, g_n, g_n))
    for di in range(d_n):
        for ki in range(k_n):
            a = rng.normal(0.0, 0.25, size=(12, g_n))
            noise_cov[di, ki] = (a.T @ a) / (counts[di, ki] * 11)
    fc = fraction_covariance(counts)
    w_uneq = rng.uniform(0.5, 2.5, size=d_n)

    for w in (None, w_uneq):
        mat = bl.tl.decompose_coexpression(p, m, noise_cov, fc, weights=w)
        assert np.allclose(mat["obs"], mat["C"] + mat["A"] + mat["I"] + mat["Delta"], atol=1e-12)
        assert np.allclose(mat["A"], mat["A_intra"] + mat["A_inter"], atol=1e-12)
        for gi, hi in [(0, 1), (0, 4), (2, 3)]:
            m_uv = np.stack([m[:, :, gi] + m[:, :, hi], m[:, :, gi] - m[:, :, hi]], axis=2)
            t_gg, t_hh, t_gh = (
                noise_cov[:, :, gi, gi],
                noise_cov[:, :, hi, hi],
                noise_cov[:, :, gi, hi],
            )
            t_uv = np.stack([t_gg + t_hh + 2.0 * t_gh, t_gg + t_hh - 2.0 * t_gh], axis=2)
            dec = bl.tl.decompose(p, m_uv, t_uv, weights=w, fraction_cov=fc)
            for col_name, key in [
                ("observed", "obs"),
                ("composition", "C"),
                ("activity", "A"),
                ("interaction", "I"),
                ("delta", "Delta"),
            ]:
                pol = 0.25 * (float(dec.loc[0, col_name]) - float(dec.loc[1, col_name]))
                assert np.isclose(pol, float(mat[key][gi, hi]), atol=1e-12)


def test_coexpression_end_to_end_simpsons_vs_grn_differential_and_plot(tmp_path):
    rng = np.random.default_rng(33)
    n_d, n_k, cells = 48, 3, 180
    probs = rng.dirichlet([2.5, 2.5, 2.5], size=n_d)
    counts = np.vstack([rng.multinomial(cells, p) for p in probs])
    for i in range(n_d):
        while (counts[i] < 4).any():
            counts[i] = rng.multinomial(cells, probs[i])
    d_idx, k_idx = np.divmod(np.repeat(np.arange(counts.size), counts.ravel()), n_k)
    n_c = len(d_idx)
    strata_d = np.where(np.arange(n_d) >= n_d // 2, "disease", "healthy")

    means = np.zeros((n_d, n_k, 6), dtype=np.float64)
    means[:, :, 0] = np.array([3.0, 0.3, 0.3])[None, :] + rng.normal(0, 0.12, (n_d, n_k))
    means[:, :, 1] = np.array([2.8, 0.3, 0.3])[None, :] + rng.normal(0, 0.12, (n_d, n_k))
    z_grn = rng.normal(0, 1.0, n_d)
    means[:, :, 2] = 1.0 + rng.normal(0, 0.15, (n_d, n_k))
    means[:, :, 3] = 1.0 + rng.normal(0, 0.15, (n_d, n_k))
    dis = strata_d == "disease"
    means[dis, 0, 2] += 1.2 * z_grn[dis]
    means[dis, 0, 3] += 1.2 * z_grn[dis]
    z_para = rng.normal(0, 1.0, n_d)
    means[:, :, 4] = 1.0 + rng.normal(0, 0.15, (n_d, n_k))
    means[:, :, 5] = 1.0 + rng.normal(0, 0.15, (n_d, n_k))
    means[dis, 0, 4] += 1.2 * z_para[dis]
    means[dis, 1, 5] += 1.0 * z_para[dis]
    means[dis, 2, 5] += 1.0 * z_para[dis]

    feat_mat = means[d_idx, k_idx] + rng.normal(0, 0.45, (n_c, 6))
    feat_names = ["M1", "M2", "TF1", "TGT1", "LIG1", "REC1"]
    x_raw = sparse.csr_matrix(rng.poisson(3.0, size=(n_c, 12)).astype(np.int32))
    adata = AnnData(
        x_raw,
        obs=pd.DataFrame(
            {
                "donor": [f"D{i:02d}" for i in d_idx],
                "identity": [["L0", "L1", "L2"][k] for k in k_idx],
                "stratum": strata_d[d_idx],
                "batch": ["B0" if i % 2 == 0 else "B1" for i in d_idx],
            },
            index=[f"c{i}" for i in range(n_c)],
        ),
        var=pd.DataFrame(index=[f"G{g}" for g in range(12)]),
        obsm={
            "regulons": pd.DataFrame(
                feat_mat, index=[f"c{i}" for i in range(n_c)], columns=feat_names
            )
        },
    )

    co = bl.coexpression(
        adata,
        None,
        "donor",
        "identity",
        stratum_key="stratum",
        batch_key="batch",
        scores_obsm="regulons",
        contrast_groups=("healthy", "disease"),
        n_permutations=49,
        seed=0,
    )
    dis_p = co.pairs[co.pairs["stratum"] == "disease"].set_index(["feature_a", "feature_b"])
    assert dis_p.loc[("M1", "M2"), "regime"] == "compositional"
    assert dis_p.loc[("M1", "M2"), "r_C"] > 0.80
    assert abs(dis_p.loc[("M1", "M2"), "r_A"]) < 0.10

    assert dis_p.loc[("TF1", "TGT1"), "regime"] == "intrinsic"
    assert dis_p.loc[("TF1", "TGT1"), "r_A_intra"] > 0.50
    assert abs(dis_p.loc[("TF1", "TGT1"), "r_C"]) < 0.10

    assert dis_p.loc[("LIG1", "REC1"), "r_A_inter"] > 0.50
    assert abs(dis_p.loc[("LIG1", "REC1"), "r_A_intra"]) < 0.15

    assert co.differential is not None
    diff_idx = co.differential.set_index(["feature_a", "feature_b"])
    assert diff_idx.loc[("TF1", "TGT1"), "diff_r_A"] > 0.40
    assert diff_idx.loc[("TF1", "TGT1"), "diff_driver"] == "intrinsic"

    co_gs = bl.coexpression(
        adata,
        {"S1": ["G0", "G1", "G2"], "S2": ["G3", "G4", "G5"], "S3": ["G6", "G7"]},
        "donor",
        "identity",
        n_permutations=19,
        seed=0,
    )
    assert len(co_gs.pairs) == 3

    out_dir = tmp_path / "co_out"
    co.write(out_dir)
    assert (out_dir / "coexpression_pairs.csv").exists()
    assert (out_dir / "coexpression_differential.csv").exists()
    assert (out_dir / "matrices" / "disease_r_A.csv").exists()

    fig, src = co.plot(out_path=tmp_path / "co_fig", formats=("png",))
    assert (tmp_path / "co_fig.png").exists()
    assert len(src["pairs"]) > 0
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_coexpression_fdr_attribution_batch_pool_df_pairs_and_cli(tmp_path):
    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=90, seed=13)
    genes = list(adata.var_names[:10])
    rng = np.random.default_rng(13)
    p = rng.dirichlet([3.0, 4.0, 2.0], size=20)
    m = rng.normal(size=(20, 3, 4))
    fc = fraction_covariance(np.round(p * 200))
    dc = decompose_coexpression(p, m, None, fc)
    gs = np.array([0, 0, 1])
    hs = np.array([1, 2, 3])
    top_id, top_r, top_ip, top_ir = _pair_identity_attribution(
        p, m, None, fc, np.array(["L0", "L1", "L2"]), gs, hs, np.diag(dc["obs"])
    )
    assert len(top_id) == 3 and all(x in {"L0", "L1", "L2"} for x in top_id)
    assert len(top_ip) == 3 and all(" <-> " in x for x in top_ip)
    assert np.isfinite(top_r).all() and np.isfinite(top_ir).all()

    edge_df = pd.DataFrame({"source": genes[:4], "target": genes[4:8]})
    co = bl.coexpression(
        adata,
        pairs=edge_df,
        donor_key="donor",
        identity_key="identity",
        stratum_key="stratum",
        batch_key="batch",
        n_permutations=49,
        seed=13,
    )
    assert len(co.pairs) == 8
    for col in (
        "r_obs_se",
        "r_obs_p",
        "r_obs_fdr",
        "r_A_se",
        "r_A_p",
        "r_A_fdr",
        "r_Delta_se",
        "r_Delta_p",
        "r_Delta_fdr",
        "top_intra_identity",
        "top_inter_pair",
    ):
        assert col in co.pairs.columns
    assert co.differential is not None
    for col in ("diff_r_obs_fdr", "diff_r_C_fdr", "diff_r_A_fdr", "diff_r_Delta_fdr"):
        assert col in co.differential.columns

    co_pool = bl.coexpression(
        adata,
        features=genes[:6],
        donor_key="donor",
        identity_key="identity",
        stratum_key="stratum",
        batch_key="batch",
        batch_mode="pool",
        min_donors=3,
        n_permutations=0,
    )
    assert co_pool.diagnostics["batch_mode"] == "pool"
    fin = np.isfinite(co_pool.pairs["r_obs"])
    assert np.allclose(
        co_pool.pairs.loc[fin, ["r_C", "r_A", "r_I", "r_Delta"]].sum(axis=1),
        co_pool.pairs.loc[fin, "r_obs"],
        atol=1e-12,
    )

    norm_a = adata.copy()
    norm_a.raw = norm_a.copy()
    x_log = norm_a.X.toarray().astype(np.float64)
    norm_a.X = sparse.csr_matrix(np.log1p(x_log))
    co_norm = bl.coexpression(
        norm_a,
        features=genes[:5],
        donor_key="donor",
        identity_key="identity",
        normalized=True,
        n_permutations=0,
    )
    assert co_norm.diagnostics["normalized"] is True
    assert len(co_norm.pairs) == 10
    co_raw = bl.coexpression(
        norm_a,
        features=genes[:5],
        donor_key="donor",
        identity_key="identity",
        use_raw=True,
        n_permutations=0,
    )
    assert co_raw.diagnostics["use_raw"] is True

    h5 = tmp_path / "co_in.h5ad"
    pairs_csv = tmp_path / "edges.csv"
    out_dir = tmp_path / "co_out"
    adata.write_h5ad(h5)
    edge_df.to_csv(pairs_csv, index=False)
    cli_main(
        [
            "coexpression",
            str(h5),
            "--donor",
            "donor",
            "--identity-key",
            "identity",
            "--stratum",
            "stratum",
            "--pairs-csv",
            str(pairs_csv),
            "--n-permutations",
            "19",
            "--out",
            str(out_dir),
        ]
    )
    assert (out_dir / "coexpression_pairs.csv").exists()
    assert (out_dir / "coexpression_differential.csv").exists()


def test_paired_coexpression_and_duplicate_gene_symbols():
    adata = bl.simulate("longitudinal", n_donors=14, cells_per_donor=80, seed=31)
    active_idx = np.flatnonzero(adata.uns["true_loadings"].sum(axis=0) > 0)[:6]
    bg_idx = int(np.flatnonzero(adata.uns["true_loadings"].sum(axis=0) == 0)[-1])
    syms = adata.var_names.astype(str).to_numpy().copy()
    syms[bg_idx] = syms[active_idx[0]]
    adata.var["feature_name"] = syms

    co_dup = bl.coexpression(
        adata,
        features=syms[active_idx].tolist(),
        donor_key="donor",
        sample_key="sample",
        stratum_key="stratum",
        identity_key="identity",
        gene_symbol_col="feature_name",
        n_permutations=19,
        seed=31,
    )
    assert co_dup.differential is not None
    assert len(co_dup.differential) == 15
    assert np.isfinite(co_dup.differential["diff_r_A_se"]).any()
    assert np.isfinite(co_dup.differential["diff_r_A_fdr"]).any()
