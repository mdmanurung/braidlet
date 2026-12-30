"""Tests for core variance decomposition, shares, and empirical-Bayes posterior expectations."""

from __future__ import annotations

import numpy as np
import pytest

from braidlet._coexpression import decompose_coexpression
from braidlet.analysis import _eb_shrink_stratum
from braidlet.stats import component_shares, decompose, fraction_covariance
from braidlet.uncertainty import _literal_leave, jackknife


def test_exact_identity_and_product_reference():
    rng = np.random.default_rng(7)
    d, k, j = 10, 4, 3
    p = rng.dirichlet(np.ones(k), size=d)
    m = rng.normal(5.0, 2.0, size=(d, k, j))
    out = decompose(p, m)

    paired = np.einsum("ik,jkx->ijx", p, m)
    v_obs = np.einsum("dk,dkx->dx", p, m).var(axis=0)
    v_prod = paired.var(axis=(0, 1))
    assert np.allclose(out["observed"], v_obs, atol=1e-12)
    assert np.allclose(out["independent"], v_prod, atol=1e-12)
    assert np.allclose(
        out["observed"],
        out["composition"] + out["activity"] + out["interaction"] + out["delta"],
        atol=1e-12,
    )
    assert np.allclose(out["delta"], v_obs - v_prod, atol=1e-12)


def test_component_shares_and_zero_observed():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(3), size=8)
    m = rng.normal(size=(8, 3, 2))
    m[:, :, 1] = 3.0
    out = decompose(p, m)
    shares = component_shares(out)
    total_share = (
        shares["composition_share"]
        + shares["activity_share"]
        + shares["interaction_share"]
        + shares["delta_share"]
    )
    assert np.isclose(total_share.iloc[0], 1.0, atol=1e-12)
    assert np.isnan(shares["delta_share"].iloc[1])


def test_multinomial_fraction_covariance_unbiased():
    rng = np.random.default_rng(12)
    d, k = 6, 3
    p_true = rng.dirichlet([3.0, 2.0, 2.0], size=d)
    m_true = rng.normal(0.0, 1.0, size=(d, k, 1))
    truth = decompose(p_true, m_true).iloc[0]

    n_cells = np.full(d, 12)
    noise_sd = 0.4
    trials = 4000
    est_rows = []
    for _ in range(trials):
        counts = np.array([rng.multinomial(n_cells[i], p_true[i]) for i in range(d)])
        p_hat = counts / n_cells[:, None]
        m_hat = m_true + rng.normal(0.0, noise_sd, size=m_true.shape)
        t_var = np.full_like(m_hat, noise_sd**2)
        fc = fraction_covariance(counts)
        est_rows.append(
            decompose(p_hat, m_hat, t_var, fraction_cov=fc)[
                ["observed", "composition", "activity", "interaction", "delta"]
            ]
            .iloc[0]
            .to_numpy()
        )
    mean_est = np.mean(est_rows, axis=0)
    expected = truth[["observed", "composition", "activity", "interaction", "delta"]].to_numpy(
        dtype=float
    )
    assert np.allclose(mean_est, expected, atol=0.03)


def test_validation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        decompose(np.array([[0.5, 0.2], [0.5, 0.5]]), np.zeros((2, 2, 1)))
    with pytest.raises(ValueError):
        fraction_covariance(np.array([[1, 0], [5, 5]]))


def test_eb_posterior_unbiased_nonnegative_and_exact_polarization():
    rng = np.random.default_rng(42)
    d, k = 40, 3
    counts = rng.integers(1, 4, size=(d, k))
    tau2_true = 0.5
    s2_true = 4.5
    mu_true = rng.normal(0.0, np.sqrt(tau2_true), size=(d, k, 2))
    means = mu_true + rng.normal(0.0, np.sqrt(s2_true / counts[:, :, None]))
    raw_var = np.where(counts[:, :, None] >= 2, s2_true / counts[:, :, None], np.nan)
    counts[0, 0] = 0
    means[0, 0] = np.nan
    raw_var[0, 0] = np.nan

    p_eb, m_eb, v_eb, fc_eb, info = _eb_shrink_stratum(counts, means, raw_var, min_cells=2)
    assert info["imputed_cell_frac"] > 0.0
    assert (v_eb[0, 0] > 0.0).all()

    est_post = decompose(p_eb, m_eb, v_eb, fraction_cov=fc_eb, posterior=True)
    for col in ("observed", "composition", "activity", "interaction"):
        assert (est_post[col].to_numpy() >= -1e-12).all()

    noise_cov = np.zeros((d, k, 2, 2))
    for di in range(d):
        for ki in range(k):
            v0, v1 = v_eb[di, ki, 0], v_eb[di, ki, 1]
            c01 = 0.3 * np.sqrt(v0 * v1)
            noise_cov[di, ki] = [[v0, c01], [c01, v1]]
    m_sum = (m_eb[:, :, 0] + m_eb[:, :, 1])[:, :, None]
    m_dif = (m_eb[:, :, 0] - m_eb[:, :, 1])[:, :, None]
    t_sum = (noise_cov[:, :, 0, 0] + noise_cov[:, :, 1, 1] + 2 * noise_cov[:, :, 0, 1])[:, :, None]
    t_dif = (noise_cov[:, :, 0, 0] + noise_cov[:, :, 1, 1] - 2 * noise_cov[:, :, 0, 1])[:, :, None]
    d_sum = decompose(p_eb, m_sum, t_sum, fraction_cov=fc_eb, posterior=True).iloc[0]
    d_dif = decompose(p_eb, m_dif, t_dif, fraction_cov=fc_eb, posterior=True).iloc[0]
    co_post = decompose_coexpression(p_eb, m_eb, noise_cov, fc_eb, posterior=True)
    for k_d, k_c in (
        ("observed", "obs"),
        ("composition", "C"),
        ("activity", "A"),
        ("interaction", "I"),
        ("delta", "Delta"),
    ):
        assert np.isclose(0.25 * (d_sum[k_d] - d_dif[k_d]), co_post[k_c][0, 1], atol=1e-12)

    jk_fast, loo_fast = jackknife(
        p_eb, m_eb, v_eb, fraction_cov=fc_eb, posterior=True, return_loo=True
    )
    loo_lit = _literal_leave(p_eb, m_eb, v_eb, None, fc_eb, posterior=True)
    assert np.allclose(loo_fast, loo_lit[4], atol=1e-12)
    assert np.isfinite(jk_fast["delta_se"]).all()

    def _refit(keep):
        return _eb_shrink_stratum(counts[keep], means[keep], raw_var[keep], min_cells=2)[:4]

    jk_refit = jackknife(p_eb, m_eb, v_eb, fraction_cov=fc_eb, posterior=True, refit_fn=_refit)
    assert np.isfinite(jk_refit["delta_se"]).all()
    assert not np.allclose(jk_refit["delta_se"], jk_fast["delta_se"])
