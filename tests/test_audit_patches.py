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


def test_coexpression_eb_offdiagonal_noise_sign_zero_donor_cov() -> None:
    """EB coexpression subtracts gamma_g*gamma_h*V off-diagonal (eliminates 93% FPR bug)."""
    import pytest

    rng = np.random.default_rng(2027)
    d_n, k_n, n_cells_dk = 40, 3, 12
    # Independent donor effects (true donor r_A = 0) + strong shared within-cell noise (rho ~ 0.9)
    r_a_vals = []
    fp_cnt = 0
    for rep in range(15):
        rows, dons, ids = [], [], []
        for d in range(d_n):
            g_don = rng.normal(0.0, 0.35, size=2)
            for k in range(k_n):
                shared_cell = rng.normal(0.0, 1.0, size=n_cells_dk)
                x0 = g_don[0] + 0.9 * shared_cell + 0.25 * rng.normal(size=n_cells_dk)
                x1 = g_don[1] + 0.9 * shared_cell + 0.25 * rng.normal(size=n_cells_dk)
                rows.append(np.column_stack([x0, x1]))
                dons.extend([f"D{d:02d}"] * n_cells_dk)
                ids.extend([f"K{k}"] * n_cells_dk)
        adata = ad.AnnData(
            X=np.vstack(rows),
            obs=pd.DataFrame(
                {"donor": dons, "ident": ids}, index=[f"c{i}" for i in range(len(dons))]
            ),
            var=pd.DataFrame(index=["G0", "G1"]),
        )
        co = bl.coexpression(
            adata,
            ["G0", "G1"],
            donor_key="donor",
            identity_key="ident",
            normalized=True,
            eb_shrink=True,
            n_permutations=0,
            seed=rep,
        )
        row = co.pairs.iloc[0]
        r_a_vals.append(float(row["r_A"]))
        if np.isfinite(row["r_A_p"]) and float(row["r_A_p"]) < 0.05:
            fp_cnt += 1
    assert abs(float(np.nanmean(r_a_vals))) < 0.15
    assert fp_cnt / 15.0 < 0.25
    # Verify default batch_mode='pool' when batch_key is provided & .isna() guard works.
    adata.obs["batch"] = np.where(
        adata.obs["donor"].astype(str).str.slice(1).astype(int) < 20, "B0", "B1"
    )
    co_def = bl.coexpression(
        adata,
        ["G0", "G1"],
        donor_key="donor",
        identity_key="ident",
        batch_key="batch",
        normalized=True,
        n_permutations=0,
    )
    assert co_def.diagnostics["batch_mode"] == "pool"
    adata.obs.loc[adata.obs.index[0], "batch"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        bl.coexpression(
            adata,
            ["G0", "G1"],
            donor_key="donor",
            identity_key="ident",
            batch_key="batch",
            normalized=True,
            n_permutations=0,
        )


def test_crossfit_centered_scoring_prevents_null_activity_inflation() -> None:
    """Centered DonorProgrammes.score eliminates baseline shifts between cross-fit halves."""
    rng = np.random.default_rng(42)
    d_n, k_n, g_n = 30, 3, 40
    # Pure null: identical cell count rates across all donors and genes, no donor signal
    rows, dons, ids = [], [], []
    base_rates = rng.uniform(0.5, 4.0, size=g_n)
    for d in range(d_n):
        for k in range(k_n):
            cnt = rng.poisson(base_rates[None, :], size=(30, g_n))
            rows.append(cnt)
            dons.extend([f"D{d:02d}"] * 30)
            ids.extend([f"K{k}"] * 30)
    adata = ad.AnnData(
        X=sparse.csr_matrix(np.vstack(rows)),
        obs=pd.DataFrame({"donor": dons, "ident": ids}, index=[f"c{i}" for i in range(len(dons))]),
        var=pd.DataFrame(index=[f"G{i:02d}" for i in range(g_n)]),
    )
    res = bl.analyse(
        adata,
        donor_key="donor",
        identity_key="ident",
        n_programmes=2,
        n_genes=20,
        species="none",
        size_factors="library",
        screen_in_folds=True,
        n_permutations=0,
        seed=0,
    )
    # Previously uncentered cross-fit injected activity > 2.0 on pure null!
    assert float(res.components["activity"].max()) < 0.25
    assert res.programmes is not None and res.programmes.center is not None
    # Verify DonorProgrammes.save/load preserves center accurately.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        p_path = res.programmes.save(Path(td) / "prog.npz")
        reloaded = DonorProgrammes.load(p_path)
        assert reloaded.center is not None
        assert np.allclose(reloaded.center, res.programmes.center)


def test_contrast_nuisance_pruning_rescues_empty_batch_and_rejects_confounded() -> None:
    """_prune_design_cols drops empty batch dummies per identity without ignoring confounders."""
    rng = np.random.default_rng(7)
    d_n = 36
    donors = [f"D{i:02d}" for i in range(d_n)]
    groups = pd.Series(["Ctrl"] * 18 + ["Case"] * 18, index=donors)
    # 3 batches balanced across Case/Ctrl; rare K2 is absent from batch B2 only -> STILL estimable!
    batches = pd.Series(["B0", "B1", "B2"] * 12, index=donors)
    cov_df = pd.DataFrame({"batch": batches})

    n = np.full((d_n, 3), 20.0)
    n[batches.to_numpy() == "B2", 2] = 0.0  # K2 absent in B2, present in B0 & B1 across both groups
    m = rng.normal(0.0, 0.2, size=(d_n, 3, 1))
    m[18:, 0, 0] += 1.0  # true Case shift in K0
    m[batches.to_numpy() == "B2", 2, 0] = np.nan

    from braidlet._contrast import contrast_tables

    con = contrast_tables(
        donors,
        ["K0", "K1", "K2"],
        n,
        m,
        groups,
        covariates=cov_df,
        n_permutations=49,
        seed=0,
    )
    # K2 must be rescued (all 3 identities estimable, excluded_fraction_mass == 0.0)
    assert int(con.split.loc[0, "n_estimable_identities"]) == 3
    assert float(con.split.loc[0, "excluded_fraction_mass"]) == 0.0

    # Now make K2 present ONLY in B0 for Ctrl and ONLY in B1 for Case -> truly confounded!
    n_conf = n.copy()
    m_conf = m.copy()
    for i in range(d_n):
        if (groups.iloc[i] == "Ctrl" and batches.iloc[i] != "B0") or (
            groups.iloc[i] == "Case" and batches.iloc[i] != "B1"
        ):
            n_conf[i, 2] = 0.0
            m_conf[i, 2, 0] = np.nan
    con_conf = contrast_tables(
        donors,
        ["K0", "K1", "K2"],
        n_conf,
        m_conf,
        groups,
        covariates=cov_df,
        n_permutations=49,
        seed=0,
    )
    # Truly confounded K2 must still be excluded!
    assert int(con_conf.split.loc[0, "n_estimable_identities"]) == 2
    assert "K2" in con_conf.diagnostics["excluded_identities"]


def test_contrast_bulk_shift_matched_wls_zero_spurious_pairing_shift() -> None:
    """Under zero pairing + yield-linked expression, WLS pairing_cov_shift stays near zero."""
    rng = np.random.default_rng(11)
    d_n = 60
    donors = [f"D{i:02d}" for i in range(d_n)]
    groups = pd.Series(["Ctrl"] * 30 + ["Case"] * 30, index=donors)
    # Cell yield varies strongly across donors and correlates with expression, independent of p
    yields = np.tile(np.array([10.0, 200.0]), d_n // 2)
    p = rng.dirichlet([5.0, 5.0, 5.0], size=d_n)
    n = np.maximum(np.round(p * yields[:, None]), 3.0)
    m = np.zeros((d_n, 3, 1))
    # Yield-linked expression (higher yield -> +0.8), NO proportion-activity pairing!
    for i in range(d_n):
        shift = 0.8 if yields[i] > 50 else 0.0
        m[i, :, 0] = shift + rng.normal(0.0, 0.1, size=3)
    m_var = np.full((d_n, 3, 1), 1.0) / n[:, :, None]

    from braidlet._contrast import contrast_tables

    con = contrast_tables(
        donors,
        ["K0", "K1", "K2"],
        n,
        m,
        groups,
        m_var=m_var,
        precision_weights=True,
        n_permutations=49,
        seed=0,
    )
    assert abs(float(con.split.loc[0, "pairing_cov_shift"])) < 0.08


def test_adapters_unnamed_pydeseq2_and_explicit_sccoda_and_numeric_stratum_guard() -> None:
    """Verify PyDESeq2 unnamed index, explicit scCODA fdr_col inversion, and continuous guard."""
    import pytest

    de_raw = pd.DataFrame(
        {"log2FoldChange": [1.5, -0.8], "padj": [0.001, 0.4]},
        index=["ISG15", "FOS"],  # unnamed index!
    )
    de_ad = bl.tl.adapt_de(de_raw)
    assert de_ad["gene"].tolist() == ["ISG15", "FOS"]

    da_raw = pd.DataFrame(
        {
            "Cell Type": ["CD4", "CD8"],
            "Final Parameter": [0.4, -0.3],
            "Inclusion probability": [0.98, 0.20],
        }
    )
    da_ad = bl.tl.adapt_da(da_raw, fdr_col="Inclusion probability")
    assert np.allclose(da_ad["clr_fdr"].to_numpy(), [0.02, 0.80])

    adata = bl.simulate("amplify", n_donors=30, cells_per_donor=80, seed=0)
    rng = np.random.default_rng(0)
    ages = {d: float(rng.uniform(20, 80)) for d in adata.obs["donor"].unique()}
    adata.obs["age_num"] = adata.obs["donor"].map(ages).astype(float)
    with pytest.raises(ValueError, match="continuous numeric variable"):
        bl.analyse(adata, donor_key="donor", identity_key="identity", stratum_key="age_num")
