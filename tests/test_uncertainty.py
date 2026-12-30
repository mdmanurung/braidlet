"""Tests for jackknife uncertainty and pairing permutation inference."""

from __future__ import annotations

import numpy as np

from braidlet.stats import decompose, fraction_covariance
from braidlet.uncertainty import (
    _LOO_COMPONENTS,
    _leave_components,
    _literal_leave,
    jackknife,
    pairing_permutation_test,
)


def test_vectorized_loo_matches_literal_with_large_offset():
    rng = np.random.default_rng(19)
    d, k, j = 10, 4, 3
    counts = rng.integers(5, 40, size=(d, k))
    p = counts / counts.sum(axis=1, keepdims=True)
    m = rng.normal(1000.0, 1.5, size=(d, k, j))
    noise = rng.uniform(0.01, 0.2, size=(d, k, j))
    fc = fraction_covariance(counts)

    for use_noise in (False, True):
        for use_fc in (False, True):
            t = noise if use_noise else None
            s = fc if use_fc else None
            vec = _leave_components(p, m, t, s)
            lit = _literal_leave(p, m, t, None, s)
            assert vec.shape == (len(_LOO_COMPONENTS), d, j)
            assert np.allclose(vec, lit, rtol=1e-11, atol=1e-11)


def test_jackknife_outputs_all_components_and_shares():
    rng = np.random.default_rng(23)
    d, k, j = 12, 3, 2
    counts = rng.integers(8, 30, size=(d, k))
    p = counts / counts.sum(axis=1, keepdims=True)
    m = rng.normal(0.0, 1.0, size=(d, k, j))
    noise = rng.uniform(0.01, 0.05, size=(d, k, j))
    fc = fraction_covariance(counts)

    jk, loo = jackknife(p, m, noise, fraction_cov=fc, return_loo=True)
    assert loo.shape == (d, j)
    expected_cols = {
        "delta_se",
        "delta_low",
        "delta_high",
        "max_influence",
        "sign_flip",
        "degenerate",
        "delta_bc",
        "delta_bc_low",
        "delta_bc_high",
        "observed_se",
        "composition_se",
        "composition_low",
        "composition_high",
        "activity_se",
        "activity_low",
        "activity_high",
        "interaction_se",
        "interaction_low",
        "interaction_high",
        "composition_share_se",
        "activity_share_se",
        "interaction_share_se",
        "delta_share_se",
        "delta_share_low",
        "delta_share_high",
    }
    assert expected_cols.issubset(jk.columns)
    assert np.all(jk["composition_low"] <= jk["composition_high"])
    assert np.all(jk["activity_low"] <= jk["activity_high"])
    assert np.all(jk["delta_share_low"] <= jk["delta_share_high"])


def test_jackknife_unequal_weights_sets_delta_bc_nan():
    rng = np.random.default_rng(29)
    p = rng.dirichlet(np.ones(3), size=8)
    m = rng.normal(size=(8, 3, 2))
    w = np.array([1, 2, 1, 1, 3, 1, 1, 1], dtype=float)
    jk = jackknife(p, m, weights=w)
    assert jk["delta_bc"].isna().all()
    assert np.isfinite(jk["delta_se"]).all()


def test_pairing_permutation_matches_decompose_and_detects_amplification():
    rng = np.random.default_rng(7)
    d, k = 24, 3
    counts = np.zeros((d, k), dtype=int)
    major = np.arange(d) % 2
    sign = 1 - 2 * ((np.arange(d) // 2) % 2)
    counts[:] = 20
    counts[np.arange(d), major] = 80
    p = counts / counts.sum(axis=1, keepdims=True)
    m = np.full((d, k, 2), 1.0)
    m[np.arange(d), major, 0] += 0.8 * sign
    m[:, :, 1] += rng.normal(0.0, 0.2, size=(d, k))
    noise = np.full_like(m, 0.01)
    fc = fraction_covariance(counts)

    res = pairing_permutation_test(p, m, noise, fraction_cov=fc, n_permutations=299, seed=0)
    assert len(res) == 2
    assert ((res["perm_p"] > 0) & (res["perm_p"] <= 1)).all()
    assert res.loc[0, "perm_p"] < 0.05
    assert res.loc[0, "n_blocks"] == 1

    perm = rng.permutation(d)
    ref = decompose(p[perm], m, noise, fraction_cov=fc[perm])["delta"].to_numpy()
    m_shift = m - m[0, 0]
    y_perm = np.einsum("dk,dkj->dj", p[perm], m_shift)
    c_wt = (d - 1) / d**2
    sd = np.einsum("dkk->dk", fc[perm])
    q_perm = (
        np.einsum("dk,dkj->dj", p[perm] ** 2, noise)
        + np.einsum("dkj,dkl,dlj->dj", m_shift, fc[perm], m_shift)
        - np.einsum("dk,dkj->dj", sd, noise)
    )
    fast = (
        y_perm.var(axis=0)
        - c_wt * q_perm.sum(axis=0)
        - decompose(p, m, noise, fraction_cov=fc)["independent"].to_numpy()
    )
    assert np.allclose(fast, ref, atol=1e-13)


def test_pairing_permutation_respects_batch_blocks_weights_and_subjects():
    rng = np.random.default_rng(13)
    d, k = 16, 3
    p = rng.dirichlet(np.ones(k), size=d)
    m = rng.normal(size=(d, k, 1))
    batches = np.array(["B0"] * 8 + ["B1"] * 8)
    res = pairing_permutation_test(p, m, batches=batches, n_permutations=99, seed=0)
    assert int(res.loc[0, "n_blocks"]) == 2
    assert 0.0 < float(res.loc[0, "perm_p"]) <= 1.0

    w = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    p10 = rng.dirichlet([2.0, 2.0, 2.0], size=10)
    m10 = rng.normal(0.0, 1.0, size=(10, 3, 2))
    dec = decompose(p10, m10, weights=w)
    pt_w = pairing_permutation_test(p10, m10, weights=w, n_permutations=49, seed=0)
    np.testing.assert_allclose(pt_w["delta"].to_numpy(), dec["delta"].to_numpy(), atol=1e-12)

    subj_rep = np.repeat([f"S{u}" for u in range(10)], 2)
    p20 = rng.dirichlet([3.0, 3.0, 3.0], size=20)
    m20 = rng.normal(size=(20, 3, 2))
    pt_s = pairing_permutation_test(p20, m20, subjects=subj_rep, n_permutations=49, seed=0)
    assert pt_s["n_blocks"].iloc[0] == 1
    assert np.isfinite(pt_s["perm_p"]).all()
    assert ((pt_s["perm_p"] > 0.0) & (pt_s["perm_p"] <= 1.0)).all()
