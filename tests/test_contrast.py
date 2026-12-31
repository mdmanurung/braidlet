"""Tests for Shapley and Kitagawa-Oaxaca contrasts, WLS weighting, and continuous exposures."""

from __future__ import annotations

import numpy as np
import pandas as pd

import braidlet as bl
from braidlet._contrast import _dl_weights, _ols_coef, contrast_tables


def test_shapley_split_exact_and_no_zero_filling():
    d_levels = np.array([f"D{i:02d}" for i in range(16)])
    k_levels = np.array(["A", "B", "C"])
    groups = {d: ("control" if i < 8 else "case") for i, d in enumerate(d_levels)}

    rng = np.random.default_rng(5)
    n = np.full((16, 3), 20.0)
    n[8:, 2] = 0.0
    n[:8, 2] = 15.0

    m = np.full((16, 3, 1), 100.0)
    m[:, 0, 0] = 100.0 + rng.normal(0.0, 0.05, size=16)
    m[:, 1, 0] = 100.0 + rng.normal(0.0, 0.05, size=16)
    m[:8, 2, 0] = 100.0
    m[8:, 2, 0] = np.nan

    res = contrast_tables(
        d_levels,
        k_levels,
        n,
        m,
        groups,
        reference="control",
        n_permutations=99,
        seed=0,
    )
    row = res.split.iloc[0]
    assert abs(row["total"]) < 0.2
    assert abs(row["composition"]) < 0.2
    assert np.isclose(row["composition"] + row["activity"], row["total"], atol=1e-12)
    assert res.diagnostics["excluded_identities"] == ["C"]
    assert res.diagnostics["estimable_identities"] == ["A", "B"]
    assert res.diagnostics["excluded_fraction_mass"] > 0.1
    assert any("Excluded 1 non-estimable identity" in w for w in res.diagnostics["warnings"])


def test_contrast_covariate_removes_confounded_batch():
    rng = np.random.default_rng(11)
    d = 24
    d_levels = np.array([f"D{i:02d}" for i in range(d)])
    k_levels = np.array(["A", "B"])
    groups = {d_levels[i]: ("case" if i >= d // 2 else "control") for i in range(d)}
    batches = pd.DataFrame(
        {"batch": ["B0" if i % 2 == 0 else "B1" for i in range(d)]}, index=d_levels
    )
    n = np.full((d, 2), 25.0)
    m = np.zeros((d, 2, 1))
    for i in range(d):
        grp = 1.0 if groups[d_levels[i]] == "case" else 0.0
        b = 1.0 if batches.iloc[i, 0] == "B1" else 0.0
        m[i, :, 0] = 2.0 + 0.8 * grp + 1.5 * b + rng.normal(0.0, 0.05, size=2)

    res = contrast_tables(
        d_levels,
        k_levels,
        n,
        m,
        groups,
        covariates=batches,
        reference="control",
        n_permutations=99,
        seed=0,
    )
    row = res.split.iloc[0]
    assert np.isclose(row["total"], 0.8, atol=0.1)
    assert np.isclose(row["activity"], 0.8, atol=0.1)
    assert abs(row["composition"]) < 0.05
    assert np.isclose(row["composition"] + row["activity"], row["total"], atol=1e-12)


def test_dl_precision_weights_split_fdr_and_screen_in_folds():
    rng = np.random.default_rng(42)
    x = np.column_stack([np.ones(20), np.r_[np.zeros(10), np.ones(10)]])
    y = rng.normal(0.0, 1.0, size=(20, 1))
    sv = np.r_[np.full(10, 0.002), np.full(10, 0.05)][:, None]
    w = _dl_weights(x, y, sv).ravel()
    assert np.isfinite(w).all() and (w > 0).all()
    assert float(w.max() / w.min()) < 1.5

    adata = bl.simulate("two_group", n_donors=24, cells_per_donor=60, seed=11)
    res = bl.analyse(
        adata,
        donor_key="donor",
        stratum_key="stratum",
        identity_key="identity",
        n_programmes=2,
        n_genes=60,
        screen_in_folds=True,
        species="none",
        n_permutations=19,
        seed=11,
    )
    assert res.diagnostics["discovery"]["screen_in_folds"] is True
    assert res.contrast is not None
    sp = res.contrast.split[res.contrast.split["resolution"] == "identity"]
    for col in ("total_fdr", "composition_fdr", "activity_fdr"):
        assert col in sp.columns
        assert ((sp[col] >= 0.0) & (sp[col] <= 1.0)).all()
    np.testing.assert_allclose(sp["composition"] + sp["activity"], sp["total"], atol=1e-10)


def test_dl_weights_guard_against_zero_var_two_cell_donor():
    x = np.column_stack([np.ones(12), np.r_[np.zeros(6), np.ones(6)]])
    y = np.zeros((12, 1))
    sv = np.full((12, 1), 0.1)
    sv[0, 0] = 0.0
    w = _dl_weights(x, y, sv).ravel()
    assert float(w.max() / np.median(w)) <= 100.0 + 1e-9

    d_levels = np.array([f"D{i:02d}" for i in range(16)])
    groups = {d: ("control" if i < 8 else "case") for i, d in enumerate(d_levels)}
    n = np.full((16, 2), 50.0)
    n[0, 0] = 2.0
    m = np.zeros((16, 2, 1))
    m[8:, :, 0] = 1.0
    m[0, 0, 0] = 5.0
    m_var = np.full((16, 2, 1), 0.02)
    m_var[0, 0, 0] = 0.0
    res = contrast_tables(
        d_levels, ["A", "B"], n, m, groups, m_var=m_var, reference="control", n_permutations=19
    )
    assert res.split.loc[0, "activity"] > 0.6


def test_ols_coef_rank_deficient_and_singleton_covariate_loo():
    e = np.r_[np.zeros(5), np.ones(5)]
    y = np.arange(20, dtype=float).reshape(10, 2)
    # Exposure collinear with nuisance must remain unidentifiable (NaN).
    x_conf = np.column_stack([np.ones(10), e, e])
    b_conf, a_conf = _ols_coef(x_conf, y)
    assert np.isnan(b_conf).all() and np.isnan(a_conf).all()
    # Redundant constant nuisance column is pruned cleanly while exposure stays identifiable.
    x_const_nuis = np.column_stack([np.ones(10), e, np.ones(10)])
    b_ok, a_ok = _ols_coef(x_const_nuis, y)
    np.testing.assert_allclose(b_ok, [10.0, 10.0], atol=1e-10)
    assert np.isfinite(a_ok).all()

    d_levels = np.array([f"D{i:02d}" for i in range(12)])
    groups = {d: ("control" if i < 6 else "case") for i, d in enumerate(d_levels)}
    cov = pd.DataFrame({"site": ["S0"] * 5 + ["S1"] * 6 + ["S2"]}, index=d_levels)
    rng = np.random.default_rng(0)
    n = np.full((12, 2), 20.0)
    m = rng.normal(0.0, 0.1, size=(12, 2, 1))
    m[6:, :, 0] += 1.0
    res = contrast_tables(
        d_levels,
        ["A", "B"],
        n,
        m,
        groups,
        covariates=cov,
        precision_weights=False,
        reference="control",
        n_permutations=19,
        seed=0,
    )
    assert res.diagnostics["model"] == "ols"
    assert np.isfinite(res.split.loc[0, "total_se"])
    assert res.split.loc[0, "total_se"] < 1.0


def test_vanderweele_4way_exact_identities_cross_sectional_and_longitudinal():
    adata = bl.simulate("two_group", n_donors=30, cells_per_donor=120, seed=7)
    res = bl.analyse(
        adata,
        "donor",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        coarse_identities={"A": "M1", "B": "M1", "C": "M2"},
        n_programmes=2,
        n_genes=100,
        n_permutations=49,
        seed=0,
    )
    sp = res.contrast.split
    for col in (
        "bulk_shift",
        "pairing_cov_shift",
        "direct_ref",
        "indirect_ref",
        "interaction_shift",
        "interaction_share",
    ):
        assert col in sp.columns
    assert "int_ref" not in sp.columns
    for _, row in sp.iterrows():
        assert np.isclose(
            row["direct_ref"] + row["indirect_ref"] + row["interaction_shift"],
            row["total"],
            atol=1e-12,
        )
        assert np.isclose(
            row["direct_ref"] + 0.5 * row["interaction_shift"], row["activity"], atol=1e-12
        )
        assert np.isclose(
            row["indirect_ref"] + 0.5 * row["interaction_shift"], row["composition"], atol=1e-12
        )
        assert np.isclose(row["total"] + row["pairing_cov_shift"], row["bulk_shift"], atol=1e-12)

    ad_long = bl.simulate("longitudinal", n_donors=30, cells_per_donor=90, seed=5)
    res_l = bl.analyse(
        ad_long,
        "donor",
        sample_key="sample",
        stratum_key="stratum",
        identity_key="identity",
        covariate_keys=["batch"],
        n_programmes=2,
        n_genes=100,
        n_permutations=49,
        seed=0,
    )
    sp_l = res_l.contrast.split[res_l.contrast.split["resolution"] == "identity"]
    assert np.allclose(
        sp_l["direct_ref"] + sp_l["indirect_ref"] + sp_l["interaction_shift"],
        sp_l["total"],
        atol=1e-12,
    )
    assert np.allclose(
        sp_l["direct_ref"] + 0.5 * sp_l["interaction_shift"], sp_l["activity"], atol=1e-12
    )
    assert np.allclose(sp_l["total"] + sp_l["pairing_cov_shift"], sp_l["bulk_shift"], atol=1e-12)


def test_continuous_exposure_and_kitagawa_oaxaca_inference():
    rng = np.random.default_rng(21)
    d_n, k_n, j_n = 36, 3, 2
    donors = np.array([f"D{i:02d}" for i in range(d_n)])
    idents = np.array(["A", "B", "C"])
    age = np.linspace(20.0, 80.0, d_n)
    z = age - age.mean()
    p = np.column_stack(
        [
            np.clip(0.30 + 0.004 * z + rng.normal(0, 0.02, d_n), 0.05, 0.8),
            np.clip(0.40 - 0.002 * z + rng.normal(0, 0.02, d_n), 0.05, 0.8),
            np.full(d_n, 0.30),
        ]
    )
    p = p / p.sum(axis=1, keepdims=True)
    n = np.round(p * 300).astype(float)
    m = np.zeros((d_n, k_n, j_n))
    m[:, :, 0] = 0.05 * z[:, None] + rng.normal(0, 0.15, size=(d_n, k_n))
    m[:, :, 1] = np.array([10.0, 0.0, 0.0])[None, :] + rng.normal(0, 0.15, size=(d_n, k_n))

    c_cont = contrast_tables(
        donors,
        idents,
        n,
        m,
        pd.Series(age, index=donors),
        names=["P1", "P2"],
        n_permutations=199,
        seed=21,
    )
    assert c_cont.diagnostics["exposure_type"] == "continuous"
    assert c_cont.diagnostics["inference"] == "wild_cluster_rademacher"
    sp = c_cont.split
    assert np.allclose(sp["composition"] + sp["activity"], sp["total"], atol=1e-12)
    assert np.isclose(sp.loc[0, "activity"], 0.05, atol=0.015)
    assert sp.loc[0, "activity_p"] < 0.05
    assert sp.loc[1, "composition"] > 0.02
    assert sp.loc[1, "composition_p"] < 0.05

    grp3 = pd.Series(
        ["G0" if i < 12 else ("G1" if i < 24 else "G2") for i in range(d_n)], index=donors
    )
    c_bin = contrast_tables(
        donors,
        idents,
        n,
        m,
        grp3,
        contrast_groups=("G0", "G2"),
        names=["P1", "P2"],
        n_permutations=199,
        seed=21,
    )
    sb = c_bin.split
    for col in (
        "bulk_shift_se",
        "pairing_cov_shift_se",
        "direct_ref_se",
        "direct_ref_p",
        "direct_ref_fdr",
        "indirect_ref_se",
        "indirect_ref_p",
        "indirect_ref_fdr",
        "interaction_shift_se",
        "interaction_shift_p",
        "interaction_shift_fdr",
    ):
        assert col in sb.columns
        assert np.isfinite(sb[col]).all()
    assert np.allclose(
        sb["direct_ref"] + sb["indirect_ref"] + sb["interaction_shift"], sb["total"], atol=1e-12
    )
    assert np.allclose(sb["total"] + sb["pairing_cov_shift"], sb["bulk_shift"], atol=1e-12)
