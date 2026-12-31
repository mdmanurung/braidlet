"""Regression tests for audit-driven cross-fitting and co-variation patches."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import braidlet as bl
from braidlet._coexpression import (
    _jackknife_coexpression,
    _stratum_moments_cov,
    decompose_coexpression,
)
from braidlet.donor import DonorProgrammes, _align, discover_programmes


def test_align_renormalizes_partial_gene_intersection() -> None:
    """_align() computes unit-normalized cosine similarity on overlapping screened genes."""
    g_ref = np.array([f"G{i}" for i in range(10)])
    g_oth = np.array([f"G{i}" for i in range(5, 15)])
    w_ref = np.zeros((2, 10), dtype=np.float64)
    w_ref[0, :10] = 1.0 / np.sqrt(10.0)
    w_ref[1, 5:10] = np.array([1.0, -1.0, 1.0, -1.0, 0.0])
    w_ref[1] /= np.linalg.norm(w_ref[1])

    # Swap order and flip sign on other; identical direction on overlapping G5..G9
    w_oth = np.zeros((2, 10), dtype=np.float64)
    w_oth[0, :5] = -w_ref[1, 5:10]
    w_oth[0, 5:] = 0.25
    w_oth[0] /= np.linalg.norm(w_oth[0])
    w_oth[1, :5] = w_ref[0, 5:10]
    w_oth[1, 5:] = 0.5
    w_oth[1] /= np.linalg.norm(w_oth[1])

    p_ref = DonorProgrammes(
        genes=g_ref,
        loadings=w_ref,
        scale=np.ones(10),
        eigenvalues=np.array([2.0, 1.0]),
        explained=np.array([0.6, 0.4]),
    )
    p_oth = DonorProgrammes(
        genes=g_oth,
        loadings=w_oth,
        scale=np.ones(10),
        eigenvalues=np.array([2.0, 1.0]),
        explained=np.array([0.6, 0.4]),
    )

    col, sign, sim = _align(p_ref, p_oth)
    assert col.tolist() == [1, 0]
    assert sign.tolist() == [1.0, -1.0]
    # Exact 1.0 cosine on intersection (unnormalized inner product would be < 0.71)
    assert np.allclose(sim, [1.0, 1.0], atol=1e-10)


def test_reproducibility_screen_in_folds_and_crossfit_warning() -> None:
    """Fold-screened cross-fitting flags low half_fit_cosine with an explicit warning."""
    rng = np.random.default_rng(123)
    d_n, k_n, g_n = 24, 3, 60
    z_strong = rng.normal(0.0, 1.1, size=d_n)
    rows, dons, ids = [], [], []
    for d in range(d_n):
        for k in range(k_n):
            rates = np.full(g_n, 1.5, dtype=np.float64)
            # Only 1 true donor programme (G0..G14); asking for rank 3 forces 2 noise axes
            rates[:15] = 2.0 * np.exp(0.8 * z_strong[d])
            counts = rng.poisson(rates[None, :], size=(25, g_n))
            rows.append(counts)
            dons.extend([f"D{d:02d}"] * 25)
            ids.extend([f"K{k}"] * 25)

    x_csr = sparse.csr_matrix(np.vstack(rows))
    genes = np.array([f"GENE{i:02d}" for i in range(g_n)])
    adata = ad.AnnData(
        X=x_csr,
        obs=pd.DataFrame({"donor": dons, "ident": ids}, index=[f"c{i}" for i in range(len(dons))]),
        var=pd.DataFrame(index=genes),
    )

    found = discover_programmes(
        x_csr,
        genes,
        np.array(dons),
        np.array(ids),
        n_programmes=3,
        n_genes=30,
        species="none",
        size_factors="library",
        screen_in_folds=True,
        seed=0,
    )
    assert "crossfit_min_cosine" in found.diagnostics
    assert "crossfit_unreproduced" in found.diagnostics
    assert len(found.diagnostics["crossfit_min_cosine"]) == 3
    # At least one noise axis must fail min half_fit_cosine < 0.8 and trigger a warning
    assert len(found.diagnostics["crossfit_unreproduced"]) >= 1
    for p_bad in found.diagnostics["crossfit_unreproduced"]:
        assert p_bad in found.diagnostics["unreproduced"]
    assert any("cross-fit half alignment" in w for w in found.diagnostics["warnings"])

    res = bl.analyse(
        adata,
        donor_key="donor",
        identity_key="ident",
        n_programmes=3,
        n_genes=30,
        species="none",
        size_factors="library",
        screen_in_folds=True,
        n_permutations=0,
        seed=0,
    )
    assert any("cross-fit half alignment" in w for w in res.diagnostics["warnings"])
    assert res.programme_checks is not None
    assert "crossfit_min_cosine" in res.programme_checks.columns
    assert np.allclose(
        res.programme_checks["crossfit_min_cosine"].to_numpy(),
        res.diagnostics["discovery"]["crossfit_min_cosine"],
    )


def test_coexpression_batch_pool_pools_identity_attribution_and_block_warns() -> None:
    """batch_mode='pool' pools top_intra_identity across ALL batches, not only the largest."""
    rng = np.random.default_rng(77)
    # Batch B1 (largest: 12 donors) has weak K0 co-variation;
    # Batches B2 (10 donors) & B3 (10 donors) have strong K1 co-variation.
    batch_specs = [("B1", 12, "K0", 0.35), ("B2", 10, "K1", 1.15), ("B3", 10, "K1", 1.15)]
    rows, dons, ids, bats = [], [], [], []
    d_counter = 0
    for b_name, n_d, active_k, strength in batch_specs:
        for _ in range(n_d):
            d_id = f"D{d_counter:03d}"
            d_counter += 1
            lat = rng.normal(0.0, strength)
            for k_name in ("K0", "K1", "K2"):
                # 2 target genes + 8 background genes
                mu = np.full(10, 4.0, dtype=np.float64)
                if k_name == active_k:
                    mu[0] = 4.0 * np.exp(lat)
                    mu[1] = 4.0 * np.exp(lat)
                cnt = rng.poisson(mu[None, :], size=(30, 10))
                rows.append(cnt)
                dons.extend([d_id] * 30)
                ids.extend([k_name] * 30)
                bats.extend([b_name] * 30)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(rows)),
        obs=pd.DataFrame(
            {"donor": dons, "ident": ids, "batch": bats},
            index=[f"c{i}" for i in range(len(dons))],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )

    co_pool = bl.coexpression(
        adata,
        ["G0", "G1"],
        donor_key="donor",
        identity_key="ident",
        batch_key="batch",
        batch_mode="pool",
        adjust_depth=False,
        n_permutations=0,
        seed=0,
    )
    row = co_pool.pairs.iloc[0]
    # Single-largest-batch B1 would wrongly pick K0; pooled across B1+B2+B3 picks K1!
    assert row["top_intra_identity"] == "K1"
    assert np.isfinite(row["r_A_se"]) and row["r_A_se"] > 0.0

    co_block = bl.coexpression(
        adata,
        ["G0", "G1"],
        donor_key="donor",
        identity_key="ident",
        batch_key="batch",
        batch_mode="block",
        adjust_depth=False,
        n_permutations=0,
        seed=0,
    )
    assert any("unadjusted for batch confounding" in w for w in co_block.diagnostics["warnings"])


def test_coexpression_jackknife_refits_eb_and_depth_in_folds() -> None:
    """_jackknife_coexpression refits EB shrinkage & quadratic depth inside LOO folds."""
    rng = np.random.default_rng(2026)
    d_n, k_n, g_n = 25, 4, 6
    donor_depth = rng.lognormal(0.0, 0.55, size=d_n)
    tf = rng.normal(0.0, 0.7, size=d_n)
    rows, dons, ids = [], [], []
    for d in range(d_n):
        pi = rng.dirichlet([4.0, 4.0, 2.0, 0.6])  # K3 sparse (<2 cells in some donors)
        cnt = rng.multinomial(60, pi)
        for k in range(k_n):
            if cnt[k] == 0:
                continue
            rates = np.full(g_n, 2.0, dtype=np.float64)
            if k == 0:
                rates[0:2] = 3.0 * np.exp(tf[d])
            x_dk = rng.poisson((donor_depth[d] * rates)[None, :], size=(int(cnt[k]), g_n))
            rows.append(x_dk)
            dons.extend([f"D{d:02d}"] * int(cnt[k]))
            ids.extend([f"K{k}"] * int(cnt[k]))

    x_full = np.vstack(rows).astype(np.float64)
    totals = np.maximum(x_full.sum(axis=1), 1.0)
    log_totals = np.log(totals)
    x_norm = np.log1p(x_full * (float(np.median(totals)) / totals[:, None]))
    dons_arr = np.array(dons)
    ids_arr = np.array(ids)

    mom = _stratum_moments_cov(
        x_norm,
        dons_arr,
        ids_arr,
        min_cells=2,
        eb_shrink=True,
        log_totals=log_totals,
        adjust_depth=True,
    )
    res = decompose_coexpression(
        mom["props"], mom["means"], mom["noise_cov"], mom["fraction_cov"], posterior=True
    )
    gs = np.array([0, 2], dtype=np.int64)
    hs = np.array([1, 3], dtype=np.int64)

    se_refit, _, _ = _jackknife_coexpression(
        mom["props"],
        mom["means"],
        mom["noise_cov"],
        mom["fraction_cov"],
        gs,
        hs,
        res,
        posterior=True,
        mom=mom,
    )
    se_fixed, _, _ = _jackknife_coexpression(
        mom["props"],
        mom["means"],
        mom["noise_cov"],
        mom["fraction_cov"],
        gs,
        hs,
        res,
        posterior=True,
        mom=None,
    )
    assert np.all(np.isfinite(se_refit["r_A"])) and np.all(se_refit["r_A"] > 0.0)
    # Refitting EB + depth inside LOO folds must genuinely differ from holding them fixed
    assert not np.allclose(se_refit["r_A"], se_fixed["r_A"], rtol=1e-6)


def test_coexpression_batch_pool_min_donors_2_jackknife_not_collapsed() -> None:
    """_jackknife_pooled_batches handles 2-donor batches instead of skipping them."""
    rng = np.random.default_rng(99)
    rows, dons, ids, bats = [], [], [], []
    d_idx = 0
    # 10 batches of 2 donors + 1 batch of 3 donors (like 8-plex stratified communities)
    for b_i in range(11):
        n_d = 3 if b_i == 0 else 2
        for _ in range(n_d):
            d_id = f"D{d_idx:03d}"
            d_idx += 1
            # Independent donor-level biological variance per gene (clears 5% SNR floor, true r=0)
            gene_eff = rng.normal(0.0, 0.5, size=8)
            for k_name in ("K0", "K1"):
                mu = 3.0 * np.exp(gene_eff)
                cnt = rng.poisson(mu[None, :], size=(25, 8))
                rows.append(cnt)
                dons.extend([d_id] * 25)
                ids.extend([k_name] * 25)
                bats.extend([f"B{b_i:02d}"] * 25)

    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(rows)),
        obs=pd.DataFrame(
            {"donor": dons, "ident": ids, "batch": bats},
            index=[f"c{i}" for i in range(len(dons))],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(8)]),
    )
    co = bl.coexpression(
        adata,
        [f"G{i}" for i in range(6)],
        donor_key="donor",
        identity_key="ident",
        batch_key="batch",
        batch_mode="pool",
        min_donors=2,
        adjust_depth=False,
        n_permutations=0,
        seed=0,
    )
    # Without the 2-donor batch LOO fix, only 3 donors contribute and SE collapses to ~0.003
    assert co.pairs["r_A_se"].notna().all()
    assert float(co.pairs["r_A_se"].median()) > 0.05
    # Pure independent null genes must not explode in false positives
    assert int((co.pairs["r_A_fdr"] < 0.05).sum()) == 0
