"""Tests for repeated-measures and longitudinal estimation."""

from __future__ import annotations

import numpy as np

import braidlet as bl
from braidlet._contrast import _lmm_gls, _ols, contrast_tables
from braidlet.donor import donor_moments, split_donors


def test_split_donors_never_leaks_subject_across_halves():
    adata = bl.simulate("longitudinal", n_donors=32, cells_per_donor=60, seed=0)
    mom = donor_moments(
        adata.X,
        adata.obs["sample"],
        adata.obs["identity"],
        gene_names=adata.var_names,
        seed=0,
    )
    smap = (
        adata.obs[["sample", "donor"]]
        .drop_duplicates("sample")
        .set_index("sample")["donor"]
        .astype(str)
        .to_dict()
    )
    st_map = (
        adata.obs[["sample", "stratum"]]
        .drop_duplicates("sample")
        .set_index("sample")["stratum"]
        .astype(str)
        .to_dict()
    )
    a, b = split_donors(mom, strata=st_map, subjects=smap, seed=0)
    subj_a = {smap[s] for s in mom.donors[a]}
    subj_b = {smap[s] for s in mom.donors[b]}
    assert len(subj_a) > 0 and len(subj_b) > 0
    assert subj_a.isdisjoint(subj_b)


def test_lmm_gls_tighter_se_than_unpaired_and_handles_unbalanced():
    rng = np.random.default_rng(7)
    n_paired = 15
    subj_eff = rng.normal(0.0, 5.0, size=n_paired + 4)
    rows_g, rows_s, rows_y = [], [], []
    for u in range(n_paired):
        for g in (0.0, 1.0):
            rows_g.append(g)
            rows_s.append(f"U{u:02d}")
            rows_y.append(subj_eff[u] + 1.0 * g + rng.normal(0.0, 0.2))
    for k, u in enumerate(range(n_paired, n_paired + 4)):
        g = float(k % 2)
        rows_g.append(g)
        rows_s.append(f"U{u:02d}")
        rows_y.append(subj_eff[u] + 1.0 * g + rng.normal(0.0, 0.2))

    x = np.column_stack([np.ones(len(rows_g)), np.array(rows_g)])
    y = np.array(rows_y)[:, None]
    subj = np.array(rows_s)

    _, se_ols, _, _ = _ols(x, y)
    b_lmm, se_lmm, _, dof_lmm = _lmm_gls(x, y, subj)
    assert np.isclose(b_lmm[0], 1.0, atol=0.15)
    assert se_lmm[0] < se_ols[0] / 3.0
    assert (n_paired - 1) - 0.5 <= dof_lmm[0] <= (n_paired + 4) - 2


def test_lmm_gls_unbalanced_noiseless_weighted_and_nested_cases():
    rng = np.random.default_rng(42)
    n_p, n_u = 10, 10
    b = rng.normal(0.0, 10.0, n_p + n_u)
    g, s, y = [], [], []
    for u in range(n_p):
        for gv in (0.0, 1.0):
            g.append(gv)
            s.append(f"P{u}")
            y.append(b[u] + 1.0 * gv + rng.normal(0.0, 0.1))
    for u in range(n_u):
        gv = float(u % 2)
        g.append(gv)
        s.append(f"U{u}")
        y.append(b[n_p + u] + 1.0 * gv + rng.normal(0.0, 0.1))
    x = np.column_stack([np.ones(len(g)), np.array(g)])
    y_mat = np.column_stack([np.array(y), np.array(y) * 2.0 + 3.0])
    s_arr = np.array(s)

    b_lmm, se_lmm, a_lmm, _ = _lmm_gls(x, y_mat, s_arr)
    assert np.isclose(b_lmm[0], 1.0, atol=0.1)
    assert se_lmm[0] < 0.08
    b_w1, se_w1, a_w1, _ = _lmm_gls(x, y_mat, s_arr, w=np.ones_like(y_mat))
    np.testing.assert_allclose(b_lmm, b_w1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(se_lmm, se_w1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(a_lmm, a_w1, rtol=1e-11, atol=1e-11)

    y2 = np.array([100.0 + b[u] * 100.0 + 1.0 * gv for u in range(n_p) for gv in (0.0, 1.0)])
    x2 = np.column_stack([np.ones(2 * n_p), np.tile([0.0, 1.0], n_p)])
    s2 = np.repeat([f"P{u}" for u in range(n_p)], 2)
    b2, se2, a2, _ = _lmm_gls(x2, y2[:, None], s2)
    assert np.isclose(b2[0], 1.0, atol=1e-7)
    assert np.isclose(a2[0], 100.0 + 100.0 * b[:n_p].mean(), rtol=1e-7)
    assert se2[0] < 1e-2

    n_nest = 12
    b_nest = rng.normal(0.0, 3.0, n_nest)
    g_n = np.repeat(np.r_[np.zeros(n_nest // 2), np.ones(n_nest // 2)], 3)
    s_n = np.repeat([f"N{u}" for u in range(n_nest)], 3)
    y_n = np.repeat(b_nest, 3) + 1.0 * g_n + rng.normal(0.0, 0.2, size=3 * n_nest)
    x_n = np.column_stack([np.ones(len(g_n)), g_n])
    _, se_ols_n, _, _ = _ols(x_n, y_n[:, None])
    _, se_lmm_n, _, _ = _lmm_gls(x_n, y_n[:, None], s_n)
    assert se_lmm_n[0] > se_ols_n[0] * 1.3

    g4 = np.array([0.0, 1.0] + [float(i % 2) for i in range(19)])
    s4 = np.array(["U0", "U0"] + [f"S{i}" for i in range(19)])
    y4 = 2.0 + 1.0 * g4 + rng.normal(0.0, 0.5, size=21)
    x4 = np.column_stack([np.ones(21), g4])
    b4_ols, se4_ols, _, _ = _ols(x4, y4[:, None])
    b4_lmm, se4_lmm, _, _ = _lmm_gls(x4, y4[:, None], s4)
    np.testing.assert_allclose(b4_lmm, b4_ols, rtol=1e-12)
    np.testing.assert_allclose(se4_lmm, se4_ols, rtol=1e-12)


def test_satterthwaite_df_within_and_between_subjects():
    rng = np.random.default_rng(17)
    n_u = 8
    subj_covs = rng.normal(size=(n_u, 5))
    subj_eff = rng.normal(0.0, 4.0, size=n_u)
    x_rows, y_rows, s_rows = [], [], []
    for u in range(n_u):
        for g in (0.0, 1.0):
            x_rows.append([1.0, g, *subj_covs[u]])
            y_rows.append(subj_eff[u] + 1.5 * g + rng.normal(0.0, 0.25))
            s_rows.append(f"U{u:02d}")
    b, _, _, dof = _lmm_gls(
        np.asarray(x_rows, dtype=np.float64),
        np.asarray(y_rows, dtype=np.float64)[:, None],
        np.asarray(s_rows),
    )
    assert np.isclose(b[0], 1.5, atol=0.3)
    assert np.isclose(dof[0], float(n_u - 1), atol=1e-6)

    x_b, y_b, s_b = [], [], []
    for u in range(10):
        g = float(u % 2)
        for _ in range(2):
            x_b.append([1.0, g])
            y_b.append(rng.normal(0.0, 2.0) + 0.5 * g)
            s_b.append(f"B{u:02d}")
    _, _, _, dof_b = _lmm_gls(np.asarray(x_b), np.asarray(y_b)[:, None], np.asarray(s_b))
    assert np.isclose(dof_b[0], 8.0, atol=1e-6)


def test_paired_contrast_tables_exact_shapley_and_within_donor_perms():
    rng = np.random.default_rng(11)
    n_u = 12
    samples = [f"U{u:02d}_{v}" for u in range(n_u) for v in ("Pre", "Post")]
    groups = {s: ("Post" if s.endswith("Post") else "Pre") for s in samples}
    subjects = {s: s.split("_")[0] for s in samples}
    n = np.full((2 * n_u, 2), 30.0)
    m = np.zeros((2 * n_u, 2, 1))
    base = rng.normal(0.0, 4.0, size=n_u)
    for idx, s in enumerate(samples):
        u = idx // 2
        is_post = float(groups[s] == "Post")
        m[idx, :, 0] = base[u] + 0.9 * is_post + rng.normal(0.0, 0.08, size=2)

    res = contrast_tables(
        samples,
        ["A", "B"],
        n,
        m,
        groups,
        subjects=subjects,
        reference="Pre",
        n_permutations=99,
        seed=0,
    )
    assert res.diagnostics["model"] == "lmm_random_intercept"
    assert res.diagnostics["paired_donors"] == n_u
    row = res.split.iloc[0]
    assert np.isclose(row["activity"], 0.9, atol=0.1)
    assert np.isclose(row["composition"] + row["activity"], row["total"], atol=1e-12)
    assert row["total_p"] <= 0.02


def test_longitudinal_end_to_end_analyse_baselines_and_plots(tmp_path):
    adata = bl.simulate("longitudinal", n_donors=32, cells_per_donor=60, seed=3)
    res = bl.analyse(
        adata,
        donor_key="donor",
        sample_key="sample",
        stratum_key="stratum",
        identity_key="identity",
        batch_key="batch",
        covariate_keys=["batch"],
        centre_within_donor=True,
        n_programmes=2,
        species="none",
        baselines=True,
        n_permutations=19,
        seed=3,
    )
    assert res.contrast is not None
    assert res.contrast.diagnostics["model"] == "lmm_random_intercept"
    assert res.contrast.diagnostics["paired_donors"] == 16
    sp = res.contrast.split[res.contrast.split["resolution"] == "identity"]
    np.testing.assert_allclose(sp["composition"] + sp["activity"], sp["total"], atol=1e-10)
    assert res.de is not None and len(res.de) > 0
    assert res.da is not None and len(res.da) == 3
    assert res.bridge is not None

    out = tmp_path / "long_out"
    res.write(out)
    loaded = bl.DonorProgrammes.load(out / "programmes.npz")
    s_live = res.programmes.score(adata.X, adata.var_names, identities=adata.obs["identity"])
    s_load = loaded.score(adata.X, adata.var_names, identities=adata.obs["identity"])
    assert np.allclose(s_live, s_load, atol=1e-12)

    written = res.plot(out / "figures", formats=("png",))
    assert {"decomposition.png", "pairing.png", "contrast.png", "bridge.png"}.issubset(
        {p.name for p in written}
    )

    ad_odd = bl.simulate("longitudinal", n_donors=15, cells_per_donor=40, seed=0)
    assert ad_odd.obs["sample"].nunique() == 15
    assert set(ad_odd.obs["stratum"].unique()) == {"Pre", "Post"}
