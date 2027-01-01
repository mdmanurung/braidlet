"""Tier 1 deterministic algebraic & identifiability invariant tests (U1-U7) for braidlet v1.0."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy import stats as sps

from braidlet._audit import annotate_telescoping_qc
from braidlet._model import (
    _fit_activity_em,
    aggregate_tier_posteriors,
    annotation_audit,
    decompose_full_posterior,
    fit_activity_tree,
    fit_stratum_variance,
    fit_stratum_variance_batch,
    fit_tln_tree,
    fit_tree_contrast,
    tree_bp_full_cov,
    tree_bp_grouped_full_cov,
    tree_bp_solve,
    tree_bp_solve_grouped,
)
from braidlet._stream import (
    ROOT_NAME,
    CellTypeTree,
    SufficientStats,
    compute_level1_variance,
    helmert_basis,
    stream_from_anndata,
    stream_from_scores,
)
from braidlet.donor import _screen_decompose


def _make_unbalanced_3tier_adata(rng: np.random.Generator, n_donors: int = 18):
    """Build synthetic raw-count AnnData with a 3-tier unbalanced tree (including singleton)."""
    # L1 -> L2 -> L3 (leaves):
    #   T_cell -> CD4_T -> (CD4_Naive, CD4_Mem)
    #   T_cell -> CD8_T -> (CD8_Naive, CD8_TEM)
    #   Myeloid -> Mono -> (CD14_Mono, CD16_Mono)
    #   Myeloid -> DC   -> (cDC2,)              <-- singleton branch!
    #   B_cell  -> B_lin -> (B_Naive, B_Mem, Plasmablast)
    hierarchy = [
        ("T_cell", "CD4_T", "CD4_Naive"),
        ("T_cell", "CD4_T", "CD4_Mem"),
        ("T_cell", "CD8_T", "CD8_Naive"),
        ("T_cell", "CD8_T", "CD8_TEM"),
        ("Myeloid", "Mono", "CD14_Mono"),
        ("Myeloid", "Mono", "CD16_Mono"),
        ("Myeloid", "DC", "cDC2"),
        ("B_cell", "B_lin", "B_Naive"),
        ("B_cell", "B_lin", "B_Mem"),
        ("B_cell", "B_lin", "Plasmablast"),
    ]
    n_genes = 24
    gene_names = [f"G{i}" for i in range(n_genes)]
    rows_obs = []
    counts_blocks = []

    for d_i in range(n_donors):
        donor = f"D{d_i:02d}"
        arm = "case" if d_i >= n_donors // 2 else "ctrl"
        batch = f"B{d_i % 3}"
        depth_mult = float(rng.uniform(0.5, 2.5))
        for l_idx, (l1, l2, l3) in enumerate(hierarchy):
            # Make Plasmablast absent in ctrl arm for frontier roll-up testing if desired elsewhere;
            # here keep mostly present with some zeros.
            n_c = int(rng.integers(0, 12)) if l3 == "Plasmablast" else int(rng.integers(3, 18))
            if n_c == 0:
                continue
            base_rate = np.full(n_genes, 0.5 + 0.15 * l_idx) * depth_mult
            if arm == "case":
                base_rate[:6] *= 1.6
            cell_depth = rng.lognormal(0.0, 0.3, size=(n_c, 1))
            mat = rng.poisson(base_rate[None, :] * cell_depth)
            counts_blocks.append(mat)
            for _ in range(n_c):
                rows_obs.append(
                    {"donor": donor, "arm": arm, "batch": batch, "L1": l1, "L2": l2, "L3": l3}
                )

    x_dense = np.vstack(counts_blocks).astype(np.float32)
    obs = pd.DataFrame(rows_obs)
    obs.index = [f"cell_{i}" for i in range(len(obs))]
    var = pd.DataFrame(index=gene_names)
    adata = ad.AnnData(X=sparse.csr_matrix(x_dense), obs=obs, var=var)
    gene_sets = {
        "IFN": [f"G{i}" for i in range(6)],
        "House": [f"G{i}" for i in range(6, 14)],
    }
    return adata, gene_sets


# U1. Sufficiency & Tree Roll-up -----------------------------------------------
def test_u1_streaming_backed_and_parallel_axis_rollup(tmp_path):
    rng = np.random.default_rng(101)
    adata, gene_sets = _make_unbalanced_3tier_adata(rng, n_donors=14)
    h5_path = tmp_path / "u1_test.h5ad"
    adata.write_h5ad(h5_path)

    st_dense = stream_from_anndata(
        adata,
        "donor",
        ["L1", "L2", "L3"],
        gene_sets=gene_sets,
        meta_cols=("arm", "batch"),
        chunk_size=10_000,
    )
    backed = ad.read_h5ad(h5_path, backed="r")
    try:
        st_backed = stream_from_anndata(
            backed,
            "donor",
            ["L1", "L2", "L3"],
            gene_sets=gene_sets,
            meta_cols=("arm", "batch"),
            chunk_size=37,  # tiny chunk size to stress Chan parallel-batch merge
        )
    finally:
        backed.file.close()

    np.testing.assert_array_equal(st_dense.counts, st_backed.counts)
    np.testing.assert_allclose(st_dense.sums, st_backed.sums, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(st_dense.sse, st_backed.sse, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(st_dense.sum_inv_lib, st_backed.sum_inv_lib, atol=1e-12, rtol=1e-12)

    # Verify exact parallel-axis upward roll-up against direct cell-level L1 & root aggregation.
    node_n, node_t, node_q, node_inv = st_dense.roll_up()
    st_l1_direct = stream_from_anndata(
        adata, "donor", "L1", gene_sets=gene_sets, meta_cols=("arm", "batch"), chunk_size=10_000
    )
    tree = st_dense.tree
    for i_dir, l1_name in enumerate(st_l1_direct.tree.leaf_names):
        v_idx = int(np.flatnonzero(tree.node_names == l1_name)[0])
        np.testing.assert_array_equal(node_n[:, v_idx], st_l1_direct.counts[:, i_dir])
        np.testing.assert_allclose(node_t[:, v_idx, :], st_l1_direct.sums[:, i_dir, :], atol=1e-12)
        np.testing.assert_allclose(node_q[:, v_idx, :], st_l1_direct.sse[:, i_dir, :], atol=1e-12)
        np.testing.assert_allclose(
            node_inv[:, v_idx], st_l1_direct.sum_inv_lib[:, i_dir], atol=1e-12
        )

    # Verify root roll-up equals direct donor-wide aggregation across all cells.
    adata_root = adata.copy()
    adata_root.obs["__all__"] = "ALL"
    st_root = stream_from_anndata(adata_root, "donor", "__all__", gene_sets=gene_sets)
    np.testing.assert_array_equal(node_n[:, tree.root], st_root.counts[:, 0])
    np.testing.assert_allclose(node_t[:, tree.root, :], st_root.sums[:, 0, :], atol=1e-12)
    np.testing.assert_allclose(node_q[:, tree.root, :], st_root.sse[:, 0, :], atol=1e-12)


# U2. Exogenous Level-1 Variance -----------------------------------------------
def test_u2_exogenous_level1_variance_no_endogeneity_and_singletons():
    rng = np.random.default_rng(202)
    s_n, m_n, r_n = 40, 3, 2
    counts = rng.integers(1, 20, size=(s_n, m_n))
    counts[0, 0] = 1  # singleton cell!
    counts[1, 0] = 2  # all-zero SSE cell!
    counts[2, 0] = 3  # identical (n, depth) to donor 3, radically different SSE!
    counts[3, 0] = 3
    counts[4, 0] = 0  # missing!

    inv_lib_mean = rng.uniform(0.3, 3.0, size=(s_n, m_n))
    inv_lib_mean[3, 0] = inv_lib_mean[2, 0]  # exact same depth as donor 2
    sum_inv_lib = inv_lib_mean * counts

    # True cell variance = a_true * (1/l) + b_true.
    a_true, b_true = 0.8, 0.2
    sse = np.zeros((s_n, m_n, r_n), dtype=np.float64)
    for s in range(s_n):
        for v in range(m_n):
            n_sv = counts[s, v]
            if n_sv >= 2:
                var_sv = a_true * inv_lib_mean[s, v] + b_true
                sse[s, v, :] = (n_sv - 1) * var_sv * rng.chisquare(n_sv - 1, size=r_n) / (n_sv - 1)
    sse[0, 0, :] = 0.0  # singleton
    sse[1, 0, :] = 0.0  # zero SSE at n=2
    sse[2, 0, :] = 0.0  # extreme low SSE
    sse[3, 0, :] = 50.0  # extreme high SSE with identical (n=3, depth)

    v_mat, a_mat, b_mat = compute_level1_variance(counts, sse, sum_inv_lib, normalized=False)

    # 1. Exact zero dependence on individual donor SSE_sk for equal (n, depth):
    np.testing.assert_allclose(v_mat[2, 0, :], v_mat[3, 0, :], atol=1e-15)
    # 2. Singleton n=1 and zero-SSE n=2 retained with strictly finite positive variance:
    assert np.all(np.isfinite(v_mat[0, 0, :]) & (v_mat[0, 0, :] > 0.0))
    assert np.all(np.isfinite(v_mat[1, 0, :]) & (v_mat[1, 0, :] > 0.0))
    # 3. Missing n=0 has inf variance:
    assert np.all(np.isinf(v_mat[4, 0, :]))
    # 4. Positive slope & intercept recovered on clean node v=1:
    assert a_mat[1, 0] > 0.3 and b_mat[1, 0] >= 0.0
    # 5. Normalized fallback sets a == 0 and collapses to pooled b / n:
    v_norm, a_norm, b_norm = compute_level1_variance(counts, sse, sum_inv_lib, normalized=True)
    np.testing.assert_array_equal(a_norm, 0.0)
    pos = counts >= 1
    for v in range(m_n):
        for r in range(r_n):
            np.testing.assert_allclose(v_norm[pos[:, v], v, r], b_norm[v, r] / counts[pos[:, v], v])


# U3. TLN Basis & Simplex Invariance -------------------------------------------
def test_u3_tln_helmert_and_permutation_invariance():
    for b in (2, 3, 5, 9):
        q = helmert_basis(b)
        np.testing.assert_allclose(q.T @ q, np.eye(b - 1), atol=1e-14)
        np.testing.assert_allclose(q.T @ np.ones(b), np.zeros(b - 1), atol=1e-14)

    rng = np.random.default_rng(303)
    # Build 2-tier tree with 3 lineages x 3 leaves = 9 leaves, plus empty branches in donors 0, 1!
    n_donors = 24
    lineages = [("M", ["M_a", "M_b", "M_c"]), ("T", ["T_a", "T_b", "T_c"]), ("B", ["B_a", "B_b"])]
    leaves = [lf for _, ch in lineages for lf in ch]
    obs_rows = []
    scores_rows = []
    for d_i in range(n_donors):
        arm = "case" if d_i >= n_donors // 2 else "ctrl"
        for par, ch_list in lineages:
            if d_i in (0, 1) and par == "B":
                continue  # empty branch n_{s, B} == 0!
            for idx_c, lf in enumerate(ch_list):
                lam = 12 if (arm == "ctrl" or idx_c != 0) else 22
                n_c = int(rng.poisson(lam))
                if n_c == 0:
                    continue
                sc = rng.normal(
                    loc=0.5 * idx_c + (0.4 if arm == "case" else 0.0), scale=0.6, size=(n_c, 2)
                )
                scores_rows.append(sc)
                for _ in range(n_c):
                    obs_rows.append({"donor": f"D{d_i:02d}", "arm": arm, "L1": par, "L2": lf})

    obs_a = pd.DataFrame(obs_rows)
    scores_a = np.vstack(scores_rows)
    st_a = stream_from_scores(scores_a, obs_a, "donor", ["L1", "L2"], meta_cols=("arm",))

    # Permute every lineage and leaf label order by prefixing reversed sort keys!
    l1_map = {"M": "Z_M", "T": "A_T", "B": "K_B"}
    l2_map = {lf: f"{chr(90 - i)}_{lf}" for i, lf in enumerate(leaves)}
    obs_b = obs_a.copy()
    obs_b["L1"] = obs_b["L1"].map(l1_map)
    obs_b["L2"] = obs_b["L2"].map(l2_map)
    st_b = stream_from_scores(scores_a, obs_b, "donor", ["L1", "L2"], meta_cols=("arm",))

    nc_a, _, _, _ = st_a.roll_up()
    nc_b, _, _, _ = st_b.roll_up()
    tln_a = fit_tln_tree(st_a.tree, nc_a)
    tln_b = fit_tln_tree(st_b.tree, nc_b)

    # Exact simplex sum-to-1, nonnegativity, PSD covariance, zero row sums, NaN-free empty branch:
    assert np.all(np.isfinite(tln_a.pi_hat)) and np.all(np.isfinite(tln_a.v_pi))
    assert np.all(tln_a.pi_hat >= 0.0)
    np.testing.assert_allclose(tln_a.pi_hat.sum(axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(tln_a.v_pi.sum(axis=2), 0.0, atol=1e-13)
    for s in range(n_donors):
        eigs = np.linalg.eigvalsh(tln_a.v_pi[s])
        assert float(eigs.min()) >= -1e-13

    # Exact leaf-permutation invariance between st_a and st_b!
    perm_idx = np.array(
        [int(np.flatnonzero(st_b.tree.leaf_names == l2_map[lf])[0]) for lf in st_a.tree.leaf_names]
    )
    np.testing.assert_allclose(tln_a.pi_hat, tln_b.pi_hat[:, perm_idx], atol=1e-8)
    np.testing.assert_allclose(tln_a.v_pi, tln_b.v_pi[:, perm_idx, :][:, :, perm_idx], atol=1e-8)

    # Verify variance C & contrast indirect_ref are also permutation-invariant!
    est_a, _, _ = fit_stratum_variance(st_a, 0, n_permutations=0)
    est_b, _, _ = fit_stratum_variance(st_b, 0, n_permutations=0)
    np.testing.assert_allclose(est_a["composition"], est_b["composition"], atol=1e-7)
    con_a = fit_tree_contrast(st_a, "arm", reference="ctrl", n_permutations=0)
    con_b = fit_tree_contrast(st_b, "arm", reference="ctrl", n_permutations=0)
    np.testing.assert_allclose(
        con_a.donor_split["indirect_ref"].to_numpy(),
        con_b.donor_split["indirect_ref"].to_numpy(),
        atol=1e-7,
    )

    # Verify longitudinal (1|donor) TLN converges with positive ICC on correlated visits.
    u_n = 12
    n_visits = 2
    s_long = u_n * n_visits
    donor_codes = np.repeat(np.arange(u_n), n_visits)
    u_eff = rng.normal(0.0, 1.0, size=(u_n, 2))
    eps = rng.normal(0.0, 0.2, size=(s_long, 2))
    theta_true = u_eff[donor_codes] + eps
    q3 = helmert_basis(3)
    eta = theta_true @ q3.T
    probs = np.exp(eta - eta.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    cnt_long = np.array([rng.multinomial(60, p) for p in probs], dtype=np.int64)
    tree3, _ = CellTypeTree.from_obs(pd.DataFrame({"ct": ["A", "B", "C"]}), "ct")
    nc_l = np.hstack([cnt_long, cnt_long.sum(axis=1, keepdims=True)])
    tln_long = fit_tln_tree(tree3, nc_l, donor_codes=donor_codes)
    nf_root = tln_long.node_fits[tree3.root]
    assert nf_root.rho_donor > 0.4
    assert np.all(np.isfinite(tln_long.pi_hat))
    np.testing.assert_allclose(tln_long.pi_hat.sum(axis=1), 1.0, atol=1e-13)


# U4. O(L) Tree-BP + Woodbury Exactness ----------------------------------------
def test_u4_tree_bp_woodbury_matches_dense_and_em_monotone():
    rng = np.random.default_rng(404)
    adata, _ = _make_unbalanced_3tier_adata(rng, n_donors=10)
    tree, _ = CellTypeTree.from_obs(adata.obs, ["L1", "L2", "L3"])
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    s_n = 12

    omega_sq = np.zeros(m_n, dtype=np.float64)
    for a in range(l_n, m_n - 1):
        if len(tree.children[a]) >= 2:
            omega_sq[a] = float(rng.uniform(0.15, 0.9))
    tau_sq = rng.uniform(0.1, 0.8, size=l_n)
    gamma = rng.normal(0.0, 0.6, size=l_n)

    # Exact dense prior Sigma_tree[i, j] = sum_{a in anc(i) cap anc(j)} omega_a^2 + tau_i^2 I[i=j]
    sigma_tree = np.diag(tau_sq)
    for i in range(l_n):
        for j in range(l_n):
            common = set(tree.ancestors[i].tolist()) & set(tree.ancestors[j].tolist())
            for a in common:
                sigma_tree[i, j] += omega_sq[a]
    sigma_tot = sigma_tree + np.outer(gamma, gamma)

    r_obs = rng.normal(0.0, 1.2, size=(s_n, l_n))
    prec_obs = rng.uniform(0.5, 5.0, size=(s_n, l_n))
    # Inject 30% exact missing leaves (prec_obs == 0), including an entire missing branch!
    miss = rng.random(size=(s_n, l_n)) < 0.30
    miss[0, tree.leaf_indices[tree.children[tree.root][0]]] = True
    prec_obs[miss] = 0.0
    r_obs[miss] = 0.0

    # 1. Tree-only (gamma = 0) exact check vs dense inversion & multivariate_normal.logpdf:
    bp = tree_bp_solve(tree, r_obs, prec_obs, omega_sq, tau_sq)
    v_bp = tree_bp_full_cov(tree, bp)

    sig_tree_inv = np.linalg.inv(sigma_tree)
    for s in range(s_n):
        p_s = np.diag(prec_obs[s])
        v_dense = np.linalg.inv(sig_tree_inv + p_s)
        mu_dense = v_dense @ (prec_obs[s] * r_obs[s])
        np.testing.assert_allclose(bp.mu_hat[s], mu_dense, atol=1e-11)
        np.testing.assert_allclose(v_bp[s], v_dense, atol=1e-11)

        obs_i = prec_obs[s] > 0.0
        if obs_i.any():
            cov_y = sigma_tree[np.ix_(obs_i, obs_i)] + np.diag(1.0 / prec_obs[s, obs_i])
            ll_dense = float(sps.multivariate_normal.logpdf(r_obs[s, obs_i], cov=cov_y))
            n_o = int(obs_i.sum())
            log_p = float(np.log(prec_obs[s, obs_i]).sum())
            quad = float(r_obs[s] @ (prec_obs[s] * (r_obs[s] - bp.mu_hat[s])))
            ll_bp = -0.5 * (n_o * np.log(2.0 * np.pi) - log_p + bp.logdet[s] + quad)
            np.testing.assert_allclose(ll_bp, ll_dense, atol=1e-10)

    # 2. Tree + Rank-1 Woodbury global factor exact check vs dense inversion:
    gam_mat = np.broadcast_to(gamma[None, :], (s_n, l_n))
    bp_g = tree_bp_solve(tree, gam_mat, prec_obs, omega_sq, tau_sq)
    diff_g = gam_mat - bp_g.mu_hat
    xi_var = 1.0 / (1.0 + np.einsum("sl,sl->s", gam_mat, prec_obs * diff_g))
    xi_hat = xi_var * np.einsum("sl,sl->s", gam_mat, prec_obs * (r_obs - bp.mu_hat))
    mu_wood = bp.mu_hat + diff_g * xi_hat[:, None]
    v_wood = v_bp + xi_var[:, None, None] * np.einsum("si,sj->sij", diff_g, diff_g)

    sig_tot_inv = np.linalg.inv(sigma_tot)
    for s in range(s_n):
        p_s = np.diag(prec_obs[s])
        v_dense = np.linalg.inv(sig_tot_inv + p_s)
        mu_dense = v_dense @ (prec_obs[s] * r_obs[s])
        np.testing.assert_allclose(mu_wood[s], mu_dense, atol=1e-11)
        np.testing.assert_allclose(v_wood[s], v_dense, atol=1e-11)

        obs_i = prec_obs[s] > 0.0
        if obs_i.any():
            cov_y = sigma_tot[np.ix_(obs_i, obs_i)] + np.diag(1.0 / prec_obs[s, obs_i])
            ll_dense = float(sps.multivariate_normal.logpdf(r_obs[s, obs_i], cov=cov_y))
            n_o = int(obs_i.sum())
            log_p = float(np.log(prec_obs[s, obs_i]).sum())
            quad = float(r_obs[s] @ (prec_obs[s] * (r_obs[s] - mu_wood[s])))
            ll_wood = -0.5 * (
                n_o * np.log(2.0 * np.pi) - log_p + bp.logdet[s] - np.log(xi_var[s]) + quad
            )
            np.testing.assert_allclose(ll_wood, ll_dense, atol=1e-10)

    # 3. Verify EM loglik at convergence matches dense multivariate_normal.logpdf!
    pi_bar = np.full(l_n, 1.0 / l_n)
    fit_g = _fit_activity_em(tree, r_obs, prec_obs, pi_bar, use_global=True, max_iter=30)
    sig_hat = np.diag(fit_g.tau_sq) + np.outer(fit_g.gamma, fit_g.gamma)
    for i in range(l_n):
        for j in range(l_n):
            for a in set(tree.ancestors[i].tolist()) & set(tree.ancestors[j].tolist()):
                sig_hat[i, j] += fit_g.omega_sq[a]
    ll_check = 0.0
    for s in range(s_n):
        obs_i = prec_obs[s] > 0.0
        if obs_i.any():
            cov_y = sig_hat[np.ix_(obs_i, obs_i)] + np.diag(1.0 / prec_obs[s, obs_i])
            ll_check += float(
                sps.multivariate_normal.logpdf(r_obs[s, obs_i], mean=fit_g.mu0[obs_i], cov=cov_y)
            )
    np.testing.assert_allclose(fit_g.loglik, ll_check, atol=1e-9)


# U5. Identifiability & Boundary Guards ----------------------------------------
def test_u5_identifiability_and_chung_heywood_guard():
    rng = np.random.default_rng(505)
    # 1. Singleton branch omega_sq == 0 and root omega_sq == 0:
    adata, _ = _make_unbalanced_3tier_adata(rng, n_donors=20)
    tree, _ = CellTypeTree.from_obs(adata.obs, ["L1", "L2", "L3"])
    l_n = tree.n_leaves
    dc_node = int(np.flatnonzero(tree.node_names == "DC")[0])
    assert len(tree.children[dc_node]) == 1

    # Strong pan-lineage signal across all 3 top lineages -> BIC selects global axis.
    s_n = 40
    xi = rng.normal(0.0, 1.0, size=(s_n, 1))
    gam_true = np.full((1, l_n), 1.2)
    y_glob = xi @ gam_true + rng.normal(0.0, 0.25, size=(s_n, l_n))
    v_l1 = np.full((s_n, l_n), 0.04)
    fit_glob = fit_activity_tree(tree, y_glob, v_l1, np.full(l_n, 1.0 / l_n))
    assert fit_glob.global_axis_selected is True
    assert fit_glob.omega_sq[dc_node] == 0.0
    assert fit_glob.omega_sq[tree.root] == 0.0

    # Pure independent leaf noise -> BIC rejects global axis.
    y_leaf = rng.normal(0.0, 0.8, size=(s_n, l_n))
    fit_leaf = fit_activity_tree(tree, y_leaf, v_l1, np.full(l_n, 1.0 / l_n))
    assert fit_leaf.global_axis_selected is False
    np.testing.assert_array_equal(fit_leaf.gamma, 0.0)

    # 2. Only 2 top-level lineages -> gamma strictly forced to 0 (identifiability guard):
    obs_2 = pd.DataFrame({"L1": ["A", "A", "B", "B"], "L2": ["A1", "A2", "B1", "B2"]})
    tree2, _ = CellTypeTree.from_obs(obs_2, ["L1", "L2"])
    y2 = xi @ np.ones((1, 4)) + rng.normal(0.0, 0.1, size=(s_n, 4))
    fit_2 = fit_activity_tree(tree2, y2, np.full((s_n, 4), 0.02), np.full(4, 0.25))
    assert fit_2.global_axis_selected is False
    np.testing.assert_array_equal(fit_2.gamma, 0.0)

    # 3. Small-D (D=12) Heywood stress test (zero true tau_c^2) -> Chung barrier keeps tau_sq > 0:
    xi_sm = rng.normal(0.0, 1.0, size=(12, 1))
    y_hey = xi_sm @ np.full((1, l_n), 1.5) + rng.normal(0.0, 0.05, size=(12, l_n))
    fit_hey = fit_activity_tree(tree, y_hey, np.full((12, l_n), 0.0025), np.full(l_n, 1.0 / l_n))
    assert np.all(fit_hey.tau_sq > 1e-6)


# U6. Multi-Tier Telescoping & Frontier Closure --------------------------------
def test_u6_multitier_conservation_and_frontier_closure():
    rng = np.random.default_rng(606)
    adata, gene_sets = _make_unbalanced_3tier_adata(rng, n_donors=24)

    # Make Plasmablast strictly absent in ctrl arm so adaptive frontier rolls up B_lin!
    drop_pb = (adata.obs["arm"] == "ctrl") & (adata.obs["L3"] == "Plasmablast")
    adata = adata[~drop_pb].copy()
    adata.obs["age"] = adata.obs["donor"].str.slice(1).astype(float)

    st = stream_from_anndata(
        adata,
        "donor",
        ["L1", "L2", "L3"],
        gene_sets=gene_sets,
        meta_cols=("arm", "batch", "age"),
    )

    # 1. Exact V_obs conservation across tiers L1, L2, L3 & exact V_obs = C + A + I + Delta:
    est_l3, tln_fit, act_fit = fit_stratum_variance(st, 0, tier="L3", n_permutations=0)
    est_l2, _, _ = fit_stratum_variance(st, 0, tier="L2", n_permutations=0)
    est_l1, _, _ = fit_stratum_variance(st, 0, tier="L1", n_permutations=0)

    np.testing.assert_allclose(est_l3["observed"], est_l2["observed"], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(est_l3["observed"], est_l1["observed"], atol=1e-10, rtol=1e-10)
    for est in (est_l1, est_l2, est_l3):
        total_sum = est["composition"] + est["activity"] + est["interaction"] + est["delta"]
        np.testing.assert_allclose(est["observed"], total_sum, atol=1e-12)

    # Also verify direct aggregate_tier_posteriors conserves per-sample Y_s identically:
    y_l3 = np.einsum("sl,sl->s", tln_fit.pi_hat, act_fit.mu_hat)
    pi_l1, _, mu_l1, _ = aggregate_tier_posteriors(
        st.tree, tln_fit, act_fit.mu_hat, act_fit.v_mu, st.tree.tier_nodes["L1"]
    )
    y_l1 = np.einsum("st,st->s", pi_l1, mu_l1)
    np.testing.assert_allclose(y_l3, y_l1, atol=1e-12)

    # 2. Verify decompose_full_posterior matches braidlet.stats._weighted identically when diagonal!
    v_mu_diag = np.diagonal(act_fit.v_mu, axis1=1, axis2=2)
    v_mu_only_diag = np.zeros_like(act_fit.v_mu)
    idx_l = np.arange(st.tree.n_leaves)
    v_mu_only_diag[:, idx_l, idx_l] = v_mu_diag
    w_eq = np.full(st.n_samples, 1.0 / st.n_samples)
    dec_new = decompose_full_posterior(
        tln_fit.pi_hat, tln_fit.v_pi, act_fit.mu_hat, v_mu_only_diag, w_eq
    )
    dec_old = _screen_decompose(
        tln_fit.pi_hat,
        act_fit.mu_hat[:, :, None],
        v_mu_diag[:, :, None],
        fraction_cov=tln_fit.v_pi,
        posterior=True,
    )
    for key in ("observed", "composition", "activity", "interaction", "delta"):
        np.testing.assert_allclose(dec_new[key], float(dec_old[key].iloc[0]), atol=1e-12)

    # 3. Binary contrast with arm-absent Plasmablast -> frontier rolls up B_lin, 0% lost mass!
    con = fit_tree_contrast(
        st, "arm", reference="ctrl", covariates=("batch",), n_permutations=99, seed=7
    )
    assert con.rolled_up_map.get("Plasmablast") == "B_lin"
    assert con.diagnostics["excluded_fraction_mass"] < 1e-12

    sp = con.donor_split
    np.testing.assert_allclose(
        sp["total"], sp["direct_ref"] + sp["indirect_ref"] + sp["interaction_shift"], atol=1e-12
    )
    np.testing.assert_allclose(sp["total"], sp["composition"] + sp["activity"], atol=1e-12)
    np.testing.assert_allclose(sp["bulk_shift"], sp["total"] + sp["pairing_cov_shift"], atol=1e-12)

    # Frontier celltype attribution closure:
    ct = con.celltypes
    for feat, sub in ct[ct["in_frontier"]].groupby("feature"):
        row = sp.loc[sp["feature"] == feat].iloc[0]
        np.testing.assert_allclose(sub["q_ref"].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(sub["q_alt"].sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(sub["direct_ref_contrib"].sum(), row["direct_ref"], atol=1e-12)
        np.testing.assert_allclose(
            sub["indirect_ref_contrib"].sum(), row["indirect_ref"], atol=1e-12
        )
        np.testing.assert_allclose(
            sub["interaction_contrib"].sum(), row["interaction_shift"], atol=1e-12
        )

    # Exact bottom-up branch telescoping closure on every estimable internal branch:
    assert not con.telescoping.empty
    np.testing.assert_allclose(con.telescoping["closure_residual"], 0.0, atol=1e-12)

    # 4. Continuous exposure mode closure:
    con_cont = fit_tree_contrast(st, "age", covariates=("batch",), n_permutations=49, seed=11)
    sp_c = con_cont.donor_split
    np.testing.assert_allclose(sp_c["interaction_shift"], 0.0, atol=1e-12)
    np.testing.assert_allclose(sp_c["total"], sp_c["composition"] + sp_c["activity"], atol=1e-12)
    np.testing.assert_allclose(sp_c["total"], sp_c["direct_ref"] + sp_c["indirect_ref"], atol=1e-12)

    # 5. Annotation audit smoke test:
    tree = st.tree
    leaf_codes = np.array(
        [int(np.flatnonzero(tree.leaf_names == v)[0]) for v in adata.obs["L3"].astype(str)]
    )
    probs = np.full((len(adata), tree.n_leaves), 0.02 / (tree.n_leaves - 1))
    for i, lc in enumerate(leaf_codes):
        conf = 0.65 if (adata.obs["arm"].iloc[i] == "case" and lc == 0) else 0.95
        probs[i, :] = (1.0 - conf) / (tree.n_leaves - 1)
        probs[i, lc] = conf
    aud = annotation_audit(
        adata.obs, tree, leaf_codes, "donor", probs=probs, exposure_key="arm", reference="ctrl"
    )
    row0 = aud.nodes.loc[aud.nodes["node"] == tree.leaf_names[0]].iloc[0]
    assert bool(row0["differential_drop_flag"]) is True
    assert float(row0["exposure_conf_shift"]) < -0.2


# U7. Extract-and-Detach Lifecycle ---------------------------------------------
def test_u7_extract_detach_save_load_offline_contrast(tmp_path):
    rng = np.random.default_rng(707)
    adata, gene_sets = _make_unbalanced_3tier_adata(rng, n_donors=16)
    h5_path = tmp_path / "u7_ephemeral.h5ad"
    adata.write_h5ad(h5_path)

    backed = ad.read_h5ad(h5_path, backed="r")
    st = stream_from_anndata(
        backed, "donor", ["L1", "L2", "L3"], gene_sets=gene_sets, meta_cols=("arm", "batch")
    )
    backed.file.close()
    h5_path.unlink()  # Delete the .h5ad completely!
    assert not h5_path.exists()

    save_dir = tmp_path / "detached_model"
    st.save(save_dir)
    st_loaded = SufficientStats.load(save_dir)

    est1, _, _ = fit_stratum_variance(st, 0, n_permutations=49, seed=42)
    est2, _, _ = fit_stratum_variance(st_loaded, 0, n_permutations=49, seed=42)
    for key in ("observed", "composition", "activity", "interaction", "delta", "delta_perm_p"):
        np.testing.assert_allclose(est1[key], est2[key], atol=1e-14)

    con1 = fit_tree_contrast(
        st, "arm", reference="ctrl", covariates=("batch",), n_permutations=99, seed=42
    )
    con2 = fit_tree_contrast(
        st_loaded, "arm", reference="ctrl", covariates=("batch",), n_permutations=99, seed=42
    )
    pd.testing.assert_frame_equal(con1.donor_split, con2.donor_split)
    pd.testing.assert_frame_equal(con1.celltypes, con2.celltypes)
    pd.testing.assert_frame_equal(con1.telescoping, con2.telescoping)


# U8. Messy Real Ontologies (B1, B2, B4) ---------------------------------------
def test_u8_messy_real_ontologies():
    # 1. Self-parent "NK": "NK" (OneK1K/Indonesia pattern) -> no infinite hang!
    obs_nk_lone = pd.DataFrame({"ct": ["NK", "CD14_Mono", "CD16_Mono", "CD4_T", "CD8_T"]})
    tree_lone, _ = CellTypeTree.from_obs(
        obs_nk_lone,
        "ct",
        identity_tree={
            "NK": "NK",
            "CD14_Mono": "Myeloid",
            "CD16_Mono": "Myeloid",
            "CD4_T": "T_cell",
            "CD8_T": "T_cell",
        },
    )
    nk_idx = int(np.flatnonzero(tree_lone.leaf_names == "NK")[0])
    assert int(tree_lone.parent[nk_idx]) == tree_lone.root

    # Self-parent with siblings ("NK" is parent of both "NK" and "NK_CD56bright"):
    obs_nk_sib = pd.DataFrame({"ct": ["NK", "NK_CD56bright", "CD4_T", "CD8_T"]})
    tree_sib, _ = CellTypeTree.from_obs(
        obs_nk_sib,
        "ct",
        identity_tree={"NK": "NK", "NK_CD56bright": "NK", "CD4_T": "T_cell", "CD8_T": "T_cell"},
    )
    assert "coarse::NK" in set(tree_sib.node_names.tolist())
    assert "NK" in set(tree_sib.leaf_names.tolist())

    # 2. 5-tier HLCA NaN/"None" early-terminating leaf + partially refined ::unspecified + hole err
    obs_hlca = pd.DataFrame(
        {
            "t1": ["Immune", "Immune", "Immune", "Immune", "Epithelial"],
            "t2": ["Myeloid", "Myeloid", "Lymphoid", "Lymphoid", "None"],
            "t3": ["Mono", "Mono", "T_cell", "None", "None"],
            "t4": ["CD14_Mono", "CD16_Mono", "CD4_T", np.nan, ""],
            "t5": ["CD14_Mono", "CD16_Mono", "CD4_Naive", "NA", "None"],
        }
    )
    tree_hlca, lc_hlca = CellTypeTree.from_obs(obs_hlca, ["t1", "t2", "t3", "t4", "t5"])
    assert "Epithelial" in set(tree_hlca.leaf_names.tolist())
    assert "Lymphoid::unspecified" in set(tree_hlca.leaf_names.tolist())
    assert len(lc_hlca) == 5
    # Verify every tier forms an exact antichain covering every leaf exactly once:
    for t_nm, t_nds in tree_hlca.tier_nodes.items():
        cov = np.zeros(tree_hlca.n_leaves, dtype=int)
        for nd in t_nds:
            cov[tree_hlca.leaf_indices[int(nd)]] += 1
        np.testing.assert_array_equal(cov, 1, err_msg=f"Tier {t_nm} is not an antichain")

    # Interior missing hole ("Immune" -> NaN -> "CD4_T") MUST raise ValueError!
    obs_hole = pd.DataFrame({"t1": ["Immune", "Immune"], "t2": [np.nan, "T"], "t3": ["CD4", "CD8"]})
    with pytest.raises(ValueError, match="Interior missing"):
        CellTypeTree.from_obs(obs_hole, ["t1", "t2", "t3"])

    # 3. Same-raw-label b=1 chain contraction while preserving distinct-label DC -> cDC2!
    obs_chain = pd.DataFrame(
        {
            "L1": ["NK", "Myeloid", "Myeloid", "Myeloid"],
            "L2": ["NK", "DC", "Mono", "Mono"],
            "L3": ["NK", "cDC2", "CD14_Mono", "CD16_Mono"],
        }
    )
    tree_ch, _ = CellTypeTree.from_obs(obs_chain, ["L1", "L2", "L3"])
    assert "DC" in set(tree_ch.node_names.tolist())
    assert "cDC2" in set(tree_ch.leaf_names.tolist())
    # NK should NOT create redundant unary internal nodes "NK" -> "NK" -> "NK":
    assert list(tree_ch.node_names).count("NK") == 1

    # 4. DAG collision handling: on_collision="error" vs "disambiguate"
    obs_dag = pd.DataFrame(
        {"L1": ["CD4_T", "CD8_T", "CD4_T", "CD8_T"], "L2": ["Prolif", "Prolif", "Naive", "TEM"]}
    )
    with pytest.raises(ValueError, match="not a strict tree"):
        CellTypeTree.from_obs(obs_dag, ["L1", "L2"], on_collision="error")
    tree_dag, _ = CellTypeTree.from_obs(obs_dag, ["L1", "L2"], on_collision="disambiguate")
    assert {"CD4_T::Prolif", "CD8_T::Prolif"}.issubset(set(tree_dag.leaf_names.tolist()))

    # 5. Multi-level identity_tree antichains + aggregate_tier_posteriors antichain guard!
    obs_flat = pd.DataFrame({"ct": ["A1", "A2", "B1", "C1"]})
    tree_id, _ = CellTypeTree.from_obs(
        obs_flat,
        "ct",
        identity_tree={"A1": "SubA", "A2": "SubA", "SubA": "TopAB", "B1": "TopAB", "C1": ROOT_NAME},
    )
    for t_nm, t_nds in tree_id.tier_nodes.items():
        cov = np.zeros(tree_id.n_leaves, dtype=int)
        for nd in t_nds:
            cov[tree_id.leaf_indices[int(nd)]] += 1
        np.testing.assert_array_equal(cov, 1, err_msg=f"identity_tree tier {t_nm} not antichain")

    # Non-antichain (mixing ancestor TopAB and its descendant A1) must raise ValueError!
    nc_dummy = np.full((6, tree_id.n_nodes), 5, dtype=np.int64)
    tln_d = fit_tln_tree(tree_id, nc_dummy, compute_se=False)
    top_ab = int(np.flatnonzero(tree_id.node_names == "TopAB")[0])
    a1_nd = int(np.flatnonzero(tree_id.node_names == "A1")[0])
    with pytest.raises(ValueError, match="antichain"):
        aggregate_tier_posteriors(
            tree_id,
            tln_d,
            np.zeros((6, tree_id.n_leaves)),
            np.broadcast_to(
                np.eye(tree_id.n_leaves) * 0.1, (6, tree_id.n_leaves, tree_id.n_leaves)
            ),
            np.array([top_ab, a1_nd], dtype=np.int64),
        )

    # 6. Singleton tot_df == 0 ancestor-variance inheritance (never 1e-12 prec explosion!)
    rng = np.random.default_rng(808)
    s_n = 12
    # Leaf 0 ("A1") has n <= 1 everywhere (tot_df == 0); sibling "A2" has healthy cell variance ~2.0
    counts_s = np.zeros((s_n, tree_id.n_nodes), dtype=np.int64)
    sse_s = np.zeros((s_n, tree_id.n_nodes, 1), dtype=np.float64)
    a2_nd = int(np.flatnonzero(tree_id.node_names == "A2")[0])
    suba_nd = int(np.flatnonzero(tree_id.node_names == "SubA")[0])
    counts_s[:5, a1_nd] = 1
    counts_s[:, a2_nd] = 10
    sse_s[:, a2_nd, 0] = 9.0 * 2.0  # cell variance = 2.0
    counts_s[:, suba_nd] = counts_s[:, a1_nd] + counts_s[:, a2_nd]
    sse_s[:, suba_nd, 0] = sse_s[:, a2_nd, 0] + rng.uniform(0.0, 0.1, size=s_n)
    v_mat, _, b_mat = compute_level1_variance(counts_s, sse_s, normalized=True, tree=tree_id)
    assert b_mat[a1_nd, 0] > 1.5  # inherited from SubA, NOT 1e-12!
    assert np.all(np.isfinite(v_mat[:5, a1_nd, 0]) & (v_mat[:5, a1_nd, 0] > 1.5))

    # 7. CellTypeTree to_dict / from_dict exact round-trip
    rt = CellTypeTree.from_dict(tree_hlca.to_dict())
    np.testing.assert_array_equal(rt.node_names, tree_hlca.node_names)
    np.testing.assert_array_equal(rt.parent, tree_hlca.parent)
    assert rt.tier_names == tree_hlca.tier_names


# U9. Frontier Root Guard, Unique Donors, P::other & df Alignment (B3, Spec 1) -
def test_u9_frontier_root_guard_and_p_other():
    rng = np.random.default_rng(909)
    # 1. Flat tree with 1 arm-absent leaf -> root NEVER in frontier, zero NaN donor_split!
    rows, scores = [], []
    for d_i in range(20):
        arm = "case" if d_i >= 10 else "ctrl"
        for ct in ("A", "B", "C", "Rare"):
            if ct == "Rare" and arm == "ctrl":
                continue
            n_c = 12
            scores.append(
                rng.normal(0.5 if ct == "A" and arm == "case" else 0.0, 0.5, size=(n_c, 2))
            )
            for _ in range(n_c):
                rows.append({"donor": f"D{d_i:02d}", "arm": arm, "ct": ct})
    st_flat = stream_from_scores(
        np.vstack(scores), pd.DataFrame(rows), "donor", "ct", meta_cols=("arm",)
    )
    con_flat = fit_tree_contrast(st_flat, "arm", reference="ctrl", n_permutations=49, seed=1)
    assert st_flat.tree.root not in set(con_flat.frontier_nodes.tolist())
    assert con_flat.donor_split["total"].notna().all()
    assert con_flat.rolled_up_map.get("Rare") == "__unestimable__"

    # 2. Unique biological donor counting (2 donors x 3 visits = 6 rows in arm -> fails min=3!)
    rows_l, sc_l = [], []
    for d_i in range(12):
        arm = "case" if d_i >= 6 else "ctrl"
        for v_i in range(3):
            for ct in ("T1", "T2", "RareVisit"):
                # Only 2 donors in ctrl have RareVisit (6 rows total, but only 2 unique donors!)
                if ct == "RareVisit" and arm == "ctrl" and d_i >= 2:
                    continue
                sc_l.append(rng.normal(0.0, 0.5, size=(8, 1)))
                for _ in range(8):
                    rows_l.append(
                        {
                            "donor": f"D{d_i:02d}",
                            "sample": f"D{d_i:02d}_v{v_i}",
                            "arm": arm,
                            "ct": ct,
                        }
                    )
    st_long = stream_from_scores(
        np.vstack(sc_l),
        pd.DataFrame(rows_l),
        "donor",
        "ct",
        sample_key="sample",
        meta_cols=("arm",),
    )
    con_long = fit_tree_contrast(
        st_long, "arm", reference="ctrl", min_donors_per_arm=3, n_permutations=0
    )
    assert con_long.rolled_up_map.get("RareVisit") == "__unestimable__"

    # 3. P::other residual pooling (|E_P|>=2, |U_P|>=2 passing support) + F1b zero named leakage!
    rows_p, sc_p = [], []
    for d_i in range(24):
        arm = "case" if d_i >= 12 else "ctrl"
        for par, lf in (
            ("Myeloid", "CD14"),
            ("Myeloid", "CD16"),
            ("Myeloid", "Rare1"),
            ("Myeloid", "Rare2"),
            ("Lymph", "T_a"),
            ("Lymph", "T_b"),
        ):
            # Rare1 only in ctrl donors 0..1; Rare2 only in ctrl donors 2..3 -> individually fail
            # min_donors=3, TOGETHER have 4 ctrl donors & 12 case donors -> Myeloid::other PASSES!
            if lf == "Rare1" and arm == "ctrl" and d_i not in (0, 1):
                continue
            if lf == "Rare2" and arm == "ctrl" and d_i not in (2, 3):
                continue
            # Pure DE on CD14 ONLY (+1.5); CD16, Rare1, Rare2 are strictly null!
            shift = 1.5 if (lf == "CD14" and arm == "case") else 0.0
            sc_p.append(rng.normal(shift, 0.4, size=(12, 1)))
            for _ in range(12):
                rows_p.append({"donor": f"D{d_i:02d}", "arm": arm, "L1": par, "L2": lf})
    st_p = stream_from_scores(
        np.vstack(sc_p), pd.DataFrame(rows_p), "donor", ["L1", "L2"], meta_cols=("arm",)
    )
    con_p = fit_tree_contrast(
        st_p, "arm", reference="ctrl", min_donors_per_arm=3, n_permutations=49
    )
    assert "Myeloid::other" in con_p.diagnostics["composite_nodes"]
    assert set(con_p.diagnostics["composite_nodes"]["Myeloid::other"]) == {"Rare1", "Rare2"}
    assert con_p.diagnostics["excluded_fraction_mass"] < 1e-12
    ct = con_p.celltypes
    oth_row = ct[ct["node"] == "Myeloid::other"].iloc[0]
    assert bool(oth_row["is_leaf"]) is False and bool(oth_row["is_composite"]) is True
    assert pd.isna(oth_row["activity_fdr"])  # excluded from leaf BH-FDR denominator!
    assert "Myeloid" in set(con_p.telescoping["parent"].tolist())
    assert bool(
        con_p.telescoping.loc[con_p.telescoping["parent"] == "Myeloid", "has_residual_other"].iloc[
            0
        ]
    )
    np.testing.assert_allclose(con_p.telescoping["closure_residual"], 0.0, atol=1e-12)
    # Untouched sibling CD16 has no leakage from CD14 DE or Rare1/Rare2 pooling:
    cd16_row = ct[ct["node"] == "CD16"].iloc[0]
    assert abs(float(cd16_row["activity_shift"])) < 0.35

    # 4. S = 6 df-guard alignment (p_eff=5, n_ok=6 <= p_eff+1 -> unestimable, no NaN crash)
    rows_s6, sc_s6 = [], []
    for d_i in range(8):
        arm = "case" if d_i >= 4 else "ctrl"
        for ct_nm in ("Full", "Tight6"):
            if ct_nm == "Tight6" and d_i in (0, 4):
                continue  # Only 6 samples observe Tight6
            sc_s6.append(rng.normal(0.0, 0.5, size=(10, 1)))
            for _ in range(10):
                rows_s6.append(
                    {
                        "donor": f"D{d_i}",
                        "arm": arm,
                        "c1": float(d_i % 2),
                        "c2": float(d_i % 3),
                        "c3": float(d_i),
                        "ct": ct_nm,
                    }
                )
    st_s6 = stream_from_scores(
        np.vstack(sc_s6),
        pd.DataFrame(rows_s6),
        "donor",
        "ct",
        meta_cols=("arm", "c1", "c2", "c3"),
    )
    con_s6 = fit_tree_contrast(
        st_s6,
        "arm",
        reference="ctrl",
        covariates=("c1", "c2", "c3"),
        min_donors_per_arm=3,
        n_permutations=0,
    )
    assert con_s6.donor_split["total"].notna().all()


# U10. Multi-Tier Cascading Telescoping, Continuous Scale & Global Gate (B5, B7)
def test_u10_multitier_telescoping_and_identifiability():
    rng = np.random.default_rng(1010)
    adata, gene_sets = _make_unbalanced_3tier_adata(rng, n_donors=24)
    adata.obs["sev"] = adata.obs["donor"].str.slice(1).astype(float)
    st = stream_from_anndata(
        adata, "donor", ["L1", "L2", "L3"], gene_sets=gene_sets, meta_cols=("arm", "batch", "sev")
    )

    # 1. 3-tier binary bottom-up cascading telescoping (T_cell -> CD4_T/CD8_T, Myeloid -> Mono/DC):
    con_bin = fit_tree_contrast(st, "arm", reference="ctrl", n_permutations=0)
    tele = con_bin.telescoping
    assert {"T_cell", "CD4_T", "CD8_T", "Myeloid", "Mono"}.issubset(set(tele["parent"].tolist()))
    np.testing.assert_allclose(tele["closure_residual"], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        tele["parent_pairing_gap"],
        tele["direct_gls_parent_shift"] - tele["parent_activity_shift"],
        atol=1e-12,
    )

    # 2. Continuous telescoping exact quotient rule + z -> 10z exact scale invariance!
    adata10 = adata.copy()
    adata10.obs["sev"] = adata.obs["sev"] * 10.0
    st10 = stream_from_anndata(
        adata10, "donor", ["L1", "L2", "L3"], gene_sets=gene_sets, meta_cols=("arm", "batch", "sev")
    )
    con_c1 = fit_tree_contrast(st, "sev", n_permutations=0)
    con_c10 = fit_tree_contrast(st10, "sev", n_permutations=0)
    np.testing.assert_allclose(con_c1.telescoping["closure_residual"], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        con_c1.telescoping["parent_activity_shift"].to_numpy(),
        10.0 * con_c10.telescoping["parent_activity_shift"].to_numpy(),
        atol=1e-7,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        con_c1.telescoping["turnover_abs_share"].to_numpy(),
        con_c10.telescoping["turnover_abs_share"].to_numpy(),
        atol=1e-7,
        rtol=1e-6,
    )

    # 3. Active-lineage global-axis gate (N_eff^top >= 2.2) + co-observation guard!
    obs4 = pd.DataFrame(
        {
            "L1": ["T1", "T1", "T2", "T2", "T3", "T3", "T4", "T4"],
            "L2": ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"],
        }
    )
    tree4, _ = CellTypeTree.from_obs(obs4, ["L1", "L2"])
    s_n = 40
    xi = rng.normal(0.0, 1.0, size=(s_n, 1))
    # Load ONLY on top lineages T1 & T2 (N_eff^top <= 2.0 < 2.2 -> global axis MUST be rejected!):
    gam_2lin = np.array([[1.4, 1.4, 1.4, 1.4, 0.0, 0.0, 0.0, 0.0]])
    y_2lin = xi @ gam_2lin + rng.normal(0.0, 0.25, size=(s_n, 8))
    v_l1 = np.full((s_n, 8), 0.04)
    fit_2lin = fit_activity_tree(tree4, y_2lin, v_l1, np.full(8, 0.125))
    assert fit_2lin.global_axis_selected is False

    # Co-observation guard: make A1 and A2 mutually exclusive across donors (0 co-observed donors!)
    v_coobs = v_l1.copy()
    v_coobs[:20, 0] = np.inf
    v_coobs[20:, 1] = np.inf
    t1_node = int(np.flatnonzero(tree4.node_names == "T1")[0])
    fit_coobs = fit_activity_tree(tree4, y_2lin, v_coobs, np.full(8, 0.125), allow_global=False)
    assert fit_coobs.omega_sq[t1_node] == 0.0

    # 4. Non-destructive annotate_telescoping_qc bleed fragility guard!
    tree = st.tree
    leaf_codes = np.array([int(np.flatnonzero(tree.leaf_names == v)[0]) for v in adata.obs["L3"]])
    cd4_n = int(np.flatnonzero(tree.leaf_names == "CD4_Naive")[0])
    cd4_m = int(np.flatnonzero(tree.leaf_names == "CD4_Mem")[0])
    probs = np.full((len(adata), tree.n_leaves), 0.01 / (tree.n_leaves - 1))
    for i, lc in enumerate(leaf_codes):
        probs[i, lc] = 0.99
        if lc == cd4_n and adata.obs["arm"].iloc[i] == "case":
            probs[i, cd4_n] = 0.65
            probs[i, cd4_m] = 0.34
    aud = annotation_audit(
        adata.obs, tree, leaf_codes, "donor", probs=probs, exposure_key="arm", reference="ctrl"
    )
    tele_qc = annotate_telescoping_qc(con_bin.telescoping, con_bin.celltypes, aud)
    np.testing.assert_allclose(
        tele_qc["parent_activity_shift"].to_numpy(),
        con_bin.telescoping["parent_activity_shift"].to_numpy(),
        atol=1e-15,
    )
    cd4_status = set(tele_qc.loc[tele_qc["parent"] == "CD4_T", "telescoping_qc_status"].tolist())
    assert cd4_status.issubset({"caution_bleed", "artifact_risk"})


# U11. Exact 4-Term Tier Transfer & 4-Mode Chunked Audit (B8, B9) --------------
def test_u11_tier_transfer_and_4mode_chunked_audit():
    rng = np.random.default_rng(1111)
    adata, gene_sets = _make_unbalanced_3tier_adata(rng, n_donors=20)
    st = stream_from_anndata(
        adata, "donor", ["L1", "L2", "L3"], gene_sets=gene_sets, meta_cols=("arm", "batch")
    )

    # 1. Exact 4-term multi-tier transfer dC + dA + dI + dDelta == 0!
    vdf, _, _ = fit_stratum_variance_batch(st, tier="all", batch_col=None, n_permutations=0, seed=5)
    assert set(vdf["tier"].unique()) == {"L1", "L2", "L3"}
    transfer_sum = (
        vdf["delta_comp_from_coarse"]
        + vdf["delta_act_from_coarse"]
        + vdf["delta_int_from_coarse"]
        + vdf["delta_delta_from_coarse"]
    )
    np.testing.assert_allclose(transfer_sum.to_numpy(), 0.0, atol=1e-11)

    # 2. 4-mode chunked annotation_audit():
    tree = st.tree
    n_c = len(adata)
    lc = np.array([int(np.flatnonzero(tree.leaf_names == v)[0]) for v in adata.obs["L3"]])
    probs = np.full((n_c, tree.n_leaves), 0.02 / (tree.n_leaves - 1))
    for i, c_i in enumerate(lc):
        conf = 0.60 if (adata.obs["arm"].iloc[i] == "case" and c_i == 0) else 0.95
        probs[i, :] = (1.0 - conf) / (tree.n_leaves - 1)
        probs[i, c_i] = conf

    # Mode A: Permuted DataFrame columns + tiny chunk_size + cell_scores margin gradient + batch!
    perm_cols = list(tree.leaf_names[::-1])
    probs_df = pd.DataFrame(probs[:, ::-1], columns=perm_cols, index=adata.obs_names)
    cell_scores = rng.normal(0.0, 1.0, size=(n_c, 2))
    aud_a = annotation_audit(
        adata.obs,
        tree,
        lc,
        "donor",
        probs=probs_df,
        cell_scores=cell_scores,
        feature_names=("F1", "F2"),
        exposure_key="arm",
        reference="ctrl",
        batch_key="batch",
        chunk_size=64,
    )
    r0 = aud_a.nodes.loc[aud_a.nodes["node"] == tree.leaf_names[0]].iloc[0]
    assert bool(r0["differential_drop_flag"]) is True
    assert aud_a.tiers["mean_entropy"].iloc[-1] >= aud_a.tiers["mean_entropy"].iloc[0] - 1e-12
    assert aud_a.margin_gradients is not None and not aud_a.margin_gradients.empty
    assert not aud_a.recommended_frontier.empty

    # Mode B: Per-tier Azimuth scalar confidence columns
    obs_b = adata.obs.copy()
    obs_b["c_l1"] = 0.98
    obs_b["c_l2"] = 0.92
    obs_b["c_l3"] = np.where((obs_b["arm"] == "case") & (lc == 0), 0.55, 0.95)
    aud_b = annotation_audit(
        obs_b,
        tree,
        lc,
        "donor",
        conf_obs_keys={"L1": "c_l1", "L2": "c_l2", "L3": "c_l3"},
        exposure_key="arm",
        reference="ctrl",
        chunk_size=64,
    )
    assert aud_b.diagnostics["mode"] == "conf_obs_keys"
    assert bool(
        aud_b.nodes.loc[aud_b.nodes["node"] == tree.leaf_names[0], "differential_drop_flag"].iloc[0]
    )

    # Mode C: schist per-tier marginals + coherence warning when parent != sum(children)!
    p_l1 = np.full((n_c, len(tree.tier_nodes["L1"])), 1.0 / len(tree.tier_nodes["L1"]))
    tier_p = {
        "L1": pd.DataFrame(p_l1, columns=tree.node_names[tree.tier_nodes["L1"]]),
        "L3": probs_df,
    }
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        aud_c = annotation_audit(
            adata.obs, tree, lc, "donor", tier_probs_obsm=tier_p, chunk_size=64
        )
    assert aud_c.diagnostics["mode"] == "tier_probs_obsm"
    assert aud_c.diagnostics["marginal_coherence_l1"] > 0.05
    assert any("coherence" in str(w.message) for w in wrec)

    # Mode D: Graph-only zero-diagonal kNN connectivities SpMM (self-loops stripped!)
    # Connect every cell to itself (diag=1.0) and a neighbor of the same leaf!
    nbr = np.roll(np.arange(n_c), -1)
    rows_w = np.concatenate([np.arange(n_c), np.arange(n_c)])
    cols_w = np.concatenate([np.arange(n_c), nbr])
    w_csr = sparse.csr_matrix((np.ones(len(rows_w)), (rows_w, cols_w)), shape=(n_c, n_c))
    aud_d = annotation_audit(
        adata.obs,
        tree,
        lc,
        "donor",
        connectivities=w_csr,
        exposure_key="arm",
        reference="ctrl",
        chunk_size=64,
    )
    assert aud_d.diagnostics["mode"] == "connectivities_spmm"
    assert aud_d.diagnostics["calibrated_probs"] is False
    assert not aud_d.nodes.empty


# U12. Louis Bootstrap, Matrix Tree-BP, Batch Adjust & Edge Round-Trip ---------
def test_u12_louis_longitudinal_batch_and_edge_roundtrip(tmp_path):
    rng = np.random.default_rng(1212)

    # 1. Exact mixed-m matrix Tree-BP vs dense (mL x mL) inversion (< 1e-10)!
    adata, _ = _make_unbalanced_3tier_adata(rng, n_donors=10)
    tree, _ = CellTypeTree.from_obs(adata.obs, ["L1", "L2", "L3"])
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    m_g = 3
    rho = 0.62
    omega_sq = np.zeros(m_n, dtype=np.float64)
    for a in range(l_n, m_n - 1):
        if len(tree.children[a]) >= 2:
            omega_sq[a] = float(rng.uniform(0.15, 0.7))
    tau_sq = rng.uniform(0.1, 0.6, size=l_n)
    r_g = rng.normal(0.0, 1.0, size=(m_g, l_n))
    p_g = rng.uniform(0.5, 4.0, size=(m_g, l_n))
    p_g[0, [0, 1]] = 0.0
    p_g[2, [4, 5]] = 0.0
    r_g[p_g == 0.0] = 0.0

    bp_g = tree_bp_solve_grouped(tree, r_g, p_g, omega_sq, tau_sq, rho)
    v_bp_g = tree_bp_grouped_full_cov(tree, bp_g)  # (m, m, L, L)

    # Build exact dense (mL x mL) prior R_m(rho) kron Sigma_tree
    sig_tree = np.diag(tau_sq)
    for i in range(l_n):
        for j in range(l_n):
            for a in set(tree.ancestors[i].tolist()) & set(tree.ancestors[j].tolist()):
                sig_tree[i, j] += omega_sq[a]
    r_corr = (1.0 - rho) * np.eye(m_g) + rho * np.ones((m_g, m_g))
    sig_big = np.kron(r_corr, sig_tree)
    p_vec = p_g.reshape(-1)
    r_vec = r_g.reshape(-1)
    v_dense = np.linalg.inv(np.linalg.inv(sig_big) + np.diag(p_vec))
    mu_dense = (v_dense @ (p_vec * r_vec)).reshape(m_g, l_n)

    np.testing.assert_allclose(bp_g.mu_hat, mu_dense, atol=1e-10)
    v_bp_flat = np.transpose(v_bp_g, (0, 2, 1, 3)).reshape(m_g * l_n, m_g * l_n)
    np.testing.assert_allclose(v_bp_flat, v_dense, atol=1e-10)

    # Exact marginal log-likelihood match!
    obs_idx = p_vec > 0.0
    cov_y = sig_big[np.ix_(obs_idx, obs_idx)] + np.diag(1.0 / p_vec[obs_idx])
    ll_dense = float(sps.multivariate_normal.logpdf(r_vec[obs_idx], cov=cov_y))
    quad_bp = float(np.sum(r_g * p_g * (r_g - bp_g.mu_hat)))
    ll_bp = -0.5 * (
        int(obs_idx.sum()) * np.log(2.0 * np.pi)
        - float(np.log(p_vec[obs_idx]).sum())
        + bp_g.logdet
        + quad_bp
    )
    np.testing.assert_allclose(ll_bp, ll_dense, atol=1e-10)

    # 2. Longitudinal fit_activity_tree recovers positive rho_donor + n_exch_blocks==0 -> NaN!
    u_n = 16
    s_l = 2 * u_n
    d_codes = np.repeat(np.arange(u_n), 2)
    u_eff = rng.normal(0.0, 1.0, size=(u_n, l_n))
    y_long = u_eff[d_codes] + rng.normal(0.0, 0.25, size=(s_l, l_n))
    fit_l = fit_activity_tree(
        tree, y_long, np.full((s_l, l_n), 0.04), np.full(l_n, 1.0 / l_n), donor_codes=d_codes
    )
    assert fit_l.rho_donor > 0.5

    # Unique batch per donor (0 exchangeable blocks) -> delta_perm_p must be NaN (never 1.0)!
    obs_uniq = adata.obs.copy()
    obs_uniq["uniq_b"] = obs_uniq["donor"]
    st_u = stream_from_scores(
        rng.normal(0.0, 1.0, size=(len(obs_uniq), 1)),
        obs_uniq,
        "donor",
        ["L1", "L2", "L3"],
        meta_cols=("uniq_b",),
    )
    est_u, _, _ = fit_stratum_variance(
        st_u, 0, batch_col="uniq_b", batch_mode="unadjusted", n_permutations=29
    )
    assert pd.isna(est_u["delta_perm_p"])

    # 3. Louis wild-cluster continuous z -> 100z exact scale invariance!
    obs_z = adata.obs.copy()
    obs_z["z1"] = obs_z["donor"].str.slice(1).astype(float)
    obs_z["z100"] = obs_z["z1"] * 100.0
    sc_z = rng.normal(0.0, 1.0, size=(len(obs_z), 2))
    st_z = stream_from_scores(
        sc_z, obs_z, "donor", ["L1", "L2", "L3"], meta_cols=("z1", "z100", "batch")
    )
    c1 = fit_tree_contrast(st_z, "z1", covariates=("batch",), n_permutations=99, seed=13)
    c100 = fit_tree_contrast(st_z, "z100", covariates=("batch",), n_permutations=99, seed=13)
    for col in ("composition_p", "activity_p", "total_p", "direct_ref_p", "indirect_ref_p"):
        np.testing.assert_allclose(
            c1.donor_split[col].to_numpy(), c100.donor_split[col].to_numpy(), atol=1e-10
        )

    # 4. batch_mode="adjust" on small batches (m_b = 2..4, Indonesia-like, 3 lineages):
    #    (a) zero batch effect -> NO small-batch deflation, exact < 1e-12 tier invariance!
    #    (b) large batch effect -> removes inflated batch variance while preserving true bio var!
    rng_b = np.random.default_rng(2026)
    b_sizes = [2, 3, 4] * 6  # 54 donors in 18 tiny batches (m_b in {2,3,4})
    n_b = len(b_sizes)
    rows_b0, sc_b0, sc_b1 = [], [], []
    b_shift = rng_b.normal(0.0, 1.5, size=n_b)
    d_idx = 0
    for bi, m_b in enumerate(b_sizes):
        for _ in range(m_b):
            bio = float(rng_b.normal(0.0, 0.7))
            for l1, l2 in (
                ("M", "M1"),
                ("M", "M2"),
                ("T", "T1"),
                ("T", "T2"),
                ("B", "B1"),
                ("B", "B2"),
            ):
                n_cell = 15
                sc_b0.append(rng_b.normal(bio, 0.4, size=(n_cell, 1)))
                sc_b1.append(rng_b.normal(bio + b_shift[bi], 0.4, size=(n_cell, 1)))
                for _ in range(n_cell):
                    rows_b0.append(
                        {"donor": f"D{d_idx:03d}", "batch": f"B{bi:02d}", "L1": l1, "L2": l2}
                    )
            d_idx += 1
    df_b = pd.DataFrame(rows_b0)
    st_b0 = stream_from_scores(np.vstack(sc_b0), df_b, "donor", ["L1", "L2"], meta_cols=("batch",))
    st_b1 = stream_from_scores(np.vstack(sc_b1), df_b, "donor", ["L1", "L2"], meta_cols=("batch",))

    v_b0, _, _ = fit_stratum_variance_batch(
        st_b0,
        tier="all",
        batch_col="batch",
        batch_mode="adjust",
        n_permutations=0,
        max_exact_loo=0,
        n_delete_d_folds=0,
    )
    # Tier invariance under batch_mode="adjust" (< 1e-11)!
    np.testing.assert_allclose(v_b0["observed"].iloc[0], v_b0["observed"].iloc[1], atol=1e-11)
    # Zero small-batch deflation when true batch variance = 0!
    ratio_b0 = float(v_b0["observed"].iloc[0] / v_b0["v_obs_unadjusted"].iloc[0])
    assert 0.85 <= ratio_b0 <= 1.15

    v_b1, _, _ = fit_stratum_variance_batch(
        st_b1,
        tier="all",
        batch_col="batch",
        batch_mode="adjust",
        n_permutations=0,
        max_exact_loo=0,
        n_delete_d_folds=0,
    )
    np.testing.assert_allclose(v_b1["observed"].iloc[0], v_b1["observed"].iloc[1], atol=1e-11)
    # Strong batch inflation is cleanly removed while keeping biological variance intact!
    assert float(v_b1["observed"].iloc[0]) < 0.40 * float(v_b1["v_obs_unadjusted"].iloc[0])
    assert float(v_b1["observed"].iloc[0]) > 0.25

    # 5. save()/load() leading-zero IDs ("001"), NaN metadata, manifest.json, K=1, totals==0!
    obs_edge = pd.DataFrame(
        {
            "donor": ["001"] * 10 + ["002"] * 10 + ["003"] * 10 + ["004"] * 10,
            "ct": ["OnlyOne"] * 40,
            "arm": ["ctrl"] * 10 + ["ctrl"] * 10 + ["case"] * 10 + [np.nan] * 10,
        },
        index=[f"c{i}" for i in range(40)],
    )
    x_edge = np.ones((40, 6), dtype=np.float32) * 3.0
    x_edge[0, :] = 0.0  # totals == 0 cell must be dropped with warning!
    ad_edge = ad.AnnData(
        X=sparse.csr_matrix(x_edge),
        obs=obs_edge,
        var=pd.DataFrame(index=[f"G{i}" for i in range(6)]),
    )
    with warnings.catch_warnings(record=True) as w_tot:
        warnings.simplefilter("always")
        st_edge = stream_from_anndata(
            ad_edge, "donor", "ct", gene_sets={"S": ["G0", "G1"]}, meta_cols="auto"
        )
    assert any("zero total counts" in str(w.message) for w in w_tot)
    assert int(st_edge.counts.sum()) == 39

    sdir = tmp_path / "edge_rt"
    st_edge.save(sdir)
    assert (sdir / "manifest.json").exists()
    st_rt = SufficientStats.load(sdir)
    assert list(st_rt.sample_ids) == ["001", "002", "003", "004"]
    assert pd.isna(st_rt.sample_obs.loc["004", "arm"])

    # K = 1 variance decomposition works cleanly without crashing!
    est_k1, _, _ = fit_stratum_variance(st_rt, 0, n_permutations=0)
    assert np.isfinite(est_k1["observed"])
    assert abs(est_k1["composition"]) < 1e-12


def test_batched_grouped_tree_bp_and_n_jobs_determinism():
    """Batched multi-RHS grouped Tree-BP matches single-group solves and n_jobs>1 is exact."""
    import braidlet as bl
    from braidlet._model import _build_group_buckets, _tree_bp_grouped_batch, _tree_level_plan

    rng = np.random.default_rng(77)
    # 4-tier nested tree: l1(3) -> l2(6) -> l3(9) -> l4(12)
    l4_to_l3 = [i % 9 for i in range(12)]
    l3_to_l2 = [i % 6 for i in range(9)]
    l2_to_l1 = [i % 3 for i in range(6)]
    donor_list = ["D0"] * 1 + ["D1"] * 2 + ["D2"] * 2 + ["D3"] * 3 + ["D4"] * 3 + ["D5"] * 3
    n_s = len(donor_list)
    s_arr = np.repeat(np.arange(n_s), 60)
    l4 = rng.integers(0, 12, size=len(s_arr))
    # Drop partial donor-leaf entries to exercise all observation mask branches
    keep = ~(((s_arr % 3 == 0) & (l4 < 2)) | ((s_arr == 4) & (l4 == 5)))
    s_arr, l4 = s_arr[keep], l4[keep]
    l3 = np.array([l4_to_l3[x] for x in l4])
    l2 = np.array([l3_to_l2[x] for x in l3])
    l1 = np.array([l2_to_l1[x] for x in l2])
    obs = pd.DataFrame(
        {
            "donor": [donor_list[i] for i in s_arr],
            "sample": [f"S{i:02d}" for i in s_arr],
            "batch": [f"B{i % 3}" for i in s_arr],
            "l1": [f"L1_{x}" for x in l1],
            "l2": [f"L2_{x}" for x in l2],
            "l3": [f"L3_{x}" for x in l3],
            "l4": [f"L4_{x}" for x in l4],
        }
    )
    scores = rng.normal(size=(len(obs), 3))
    scores[:, 0] += 0.7 * (l1 == 0) + 0.4 * (
        np.array([int(donor_list[i][1:]) for i in s_arr]) / 5.0
    )
    scores[:, 1] += 0.5 * (l2 == 1)

    m = bl.Braidlet.from_scores(
        scores,
        obs,
        donor_key="donor",
        sample_key="sample",
        identity_key=["l1", "l2", "l3", "l4"],
        batch_key="batch",
    )

    # 1. Direct parity between batched multi-RHS engine and single-group tree_bp_solve_grouped
    tree = m.tree
    plan = _tree_level_plan(tree)
    l_n, m_n = tree.n_leaves, tree.n_nodes
    omega_sq = np.zeros(m_n, dtype=np.float64)
    omega_sq[l_n : m_n - 1] = rng.uniform(0.05, 0.3, size=m_n - 1 - l_n)
    omega_sq[l_n] = 0.0  # exercise zero-variance internal branch
    tau_sq = rng.uniform(0.05, 0.4, size=l_n)
    prec_obs = rng.uniform(1.0, 20.0, size=(n_s, l_n))
    prec_obs[0, 0] = 0.0
    prec_obs[1, 1:3] = 0.0
    prec_obs[5:8, 4] = 0.0  # full missing leaf inside an m=3 group
    r_all = rng.normal(size=(n_s, l_n))
    gamma = rng.normal(size=l_n)
    groups = [np.flatnonzero(np.array(donor_list) == f"D{u}") for u in range(6)]
    buckets = _build_group_buckets(groups, prec_obs)

    for b in buckets:
        mm = b.m
        rhs = np.zeros((len(b.groups), mm, l_n, 1 + mm), dtype=np.float64)
        rhs[:, :, :, 0] = r_all[b.idx_mat]
        rhs[:, np.arange(mm), :, 1 + np.arange(mm)] = gamma[None, :]
        res_cov = _tree_bp_grouped_batch(
            tree, plan, b, rhs, omega_sq, tau_sq, 0.42, need_cov=True, need_diff_res=True
        )
        res_fast = _tree_bp_grouped_batch(
            tree, plan, b, rhs, omega_sq, tau_sq, 0.42, need_cov=False, need_diff_res=False
        )
        np.testing.assert_allclose(res_fast["logdet_v"], res_cov["logdet_v"], atol=1e-13)
        np.testing.assert_allclose(res_fast["p_resid"], res_cov["p_resid"], atol=1e-13)
        for gi, grp in enumerate(b.groups):
            ref = tree_bp_solve_grouped(tree, r_all[grp], prec_obs[grp], omega_sq, tau_sq, 0.42)
            np.testing.assert_allclose(res_cov["logdet_v"][gi], ref.logdet_v, atol=1e-13)
            np.testing.assert_allclose(res_cov["p_resid"][gi, :, :, 0], ref.p_resid, atol=1e-13)
            np.testing.assert_allclose(res_cov["diff_res"][gi, :, :, 0], ref.diff_res, atol=1e-13)
            np.testing.assert_allclose(res_cov["delta_var"][gi], ref.delta_var, atol=1e-13)
            np.testing.assert_allclose(res_cov["eta_var"][gi], ref.eta_var, atol=1e-13)

    # 2. Exact determinism between n_jobs=1 and n_jobs=2 on multi-tier longitudinal variance
    v1 = m.variance(tier="all", n_permutations=19, max_exact_loo=6, seed=3, n_jobs=1)
    v2 = m.variance(tier="all", n_permutations=19, max_exact_loo=6, seed=3, n_jobs=2)
    pd.testing.assert_frame_equal(v1, v2, check_exact=False, rtol=1e-14, atol=1e-14)

    with pytest.raises(ValueError, match="n_jobs"):
        m.variance(tier="l4", n_permutations=0, max_exact_loo=0, n_delete_d_folds=0, n_jobs=0)
