"""Empirical donor variance components, conditional on composition and score scale."""

from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENT_NAMES = ("observed", "independent", "composition", "activity", "interaction", "delta")
SHARE_NAMES = ("composition", "activity", "interaction", "delta")


def _array(x, name: str) -> np.ndarray:
    if np.ma.isMaskedArray(x) and np.ma.getmask(x).any():
        raise ValueError(f"{name} contains masked values")
    a = np.asarray(x)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(np.float64, copy=False)


def _components(observed, composition, activity, interaction) -> dict[str, np.ndarray]:
    independent = composition + activity + interaction
    return {
        "observed": observed,
        "independent": independent,
        "composition": composition,
        "activity": activity,
        "interaction": interaction,
        "delta": observed - independent,
    }


def component_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalized shares of observed variance for each component (NaN where observed <= 0)."""
    obs = np.asarray(frame["observed"], dtype=np.float64)
    valid = np.isfinite(obs) & (obs > 0)
    data = {}
    for col in SHARE_NAMES:
        vals = np.asarray(frame[col], dtype=np.float64)
        out = np.full_like(vals, np.nan, dtype=np.float64)
        np.divide(vals, obs, out=out, where=valid)
        data[f"{col}_share"] = out
    return pd.DataFrame(data, index=frame.index)


def fraction_covariance(counts) -> np.ndarray:
    """Unbiased per-donor covariance of captured fractions under multinomial sampling."""
    c = _array(counts, "counts")
    if c.ndim != 2 or (c < 0).any():
        raise ValueError("counts must be a nonnegative (donors, groups) array")
    n = c.sum(axis=1)
    if (n < 2).any():
        raise ValueError("every donor needs at least two cells to estimate fraction noise")
    p = c / n[:, None]
    cov = np.einsum("dk,kl->dkl", p, np.eye(p.shape[1])) - np.einsum("dk,dl->dkl", p, p)
    return cov / (n - 1)[:, None, None]


def _weighted(p, m, noise, weights, fraction_cov, *, posterior: bool = False):
    """Exact weighted variance decomposition with frequentist or Bayesian posterior correction.

    When ``posterior=False`` (frequentist plug-in estimates), subtracts expected sampling bias.
    When ``posterior=True`` (Empirical-Bayes posterior means & variances), adds expected
    posterior variance so ``E[V(pi, mu) | data] = V(p_eb, m_eb) + B_post`` is unbiased and PSD.
    """
    w = weights / weights.sum()
    k = p.shape[1]
    p_bar = w @ p
    pc = p - p_bar
    cov_p = (pc * w[:, None]).T @ pc
    m = m - m[0, 0]
    m_bar = np.einsum("d,dkj->kj", w, m)
    mc = m - m_bar
    y = np.einsum("dk,dkj->dj", p, m)
    yc = y - w @ y
    c = pc @ m_bar
    a = np.einsum("k,dkj->dj", p_bar, mc)
    observed = w @ yc**2
    composition = w @ c**2
    activity = w @ a**2
    interaction = np.einsum("d,dkj,kl,dlj->j", w, mc, cov_p, mc, optimize=True)
    raw = _components(observed, composition, activity, interaction)
    if noise is None and fraction_cov is None:
        return raw, raw
    sgn = 1.0 if posterior else -1.0
    t = np.zeros_like(m) if noise is None else noise
    centring = w - w**2
    kt = np.einsum("d,dkj->kj", centring, t)
    mean_noise = np.einsum("d,dkj->kj", w**2, t)
    obs_b = centring @ np.einsum("dk,dkj->dj", p**2, t)
    comp_b = cov_p.diagonal() @ mean_noise
    act_b = centring @ np.einsum("k,dkj->dj", p_bar**2, t)
    int_b = cov_p.diagonal() @ kt
    if fraction_cov is not None:
        s = fraction_cov
        if s.shape != (len(p), k, k):
            raise ValueError("fraction_cov must have shape (donors, groups, groups)")
        ks = np.einsum("d,dkl->kl", centring, s)
        pbar_cov = np.einsum("d,dkl->kl", w**2, s)
        sd = np.einsum("dkk->dk", s)
        quad = np.einsum("dkj,dkl,dlj->dj", m, s, m, optimize=True) + sgn * np.einsum(
            "dk,dkj->dj", sd, t
        )
        obs_b = obs_b + centring @ quad
        comp_b = (
            comp_b
            + np.einsum("kj,kl,lj->j", m_bar, ks, m_bar, optimize=True)
            + sgn * (ks.diagonal() @ mean_noise)
        )
        act_b = act_b + (
            np.einsum("d,dkj,dlj,kl->j", w, mc, mc, pbar_cov, optimize=True)
            + sgn * (pbar_cov.diagonal() @ kt)
        )
        int_b = (
            int_b
            + np.einsum("d,dkj,kl,dlj->j", w, mc, ks, mc, optimize=True)
            + sgn * (ks.diagonal() @ kt)
        )
    est = _components(
        observed + sgn * obs_b,
        composition + sgn * comp_b,
        activity + sgn * act_b,
        interaction + sgn * int_b,
    )
    return est, raw


def decompose(
    p,
    m,
    noise=None,
    *,
    weights=None,
    fraction_cov=None,
    posterior: bool = False,
) -> pd.DataFrame:
    """Decompose one complete donor stratum on a common set of identity groups.

    Pass ``posterior=True`` when ``p, m, noise, fraction_cov`` are Empirical-Bayes posterior
    means and posterior variances (adds posterior variance rather than subtracting sampling noise).
    """
    p = _array(p, "p")
    m = _array(m, "m")
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 1:
        raise ValueError("p must have shape (donors >= 2, groups >= 1)")
    if m.ndim != 3 or m.shape[:2] != p.shape or m.shape[2] == 0:
        raise ValueError("m must have shape (donors, groups, programmes >= 1)")
    totals = p.sum(axis=1, keepdims=True)
    if (p < 0).any() or not np.allclose(totals, 1, rtol=0, atol=1e-6):
        raise ValueError("p rows must be nonnegative and sum to one")
    p = p / totals
    if noise is not None:
        noise = _array(noise, "noise")
        if noise.shape != m.shape or (noise < 0).any():
            raise ValueError("noise must be nonnegative and have the same shape as m")
    if weights is None:
        w = np.ones(len(p), dtype=np.float64)
    else:
        w = _array(weights, "weights")
        if w.shape != (len(p),) or (w < 0).any() or (w > 0).sum() < 2:
            raise ValueError("weights must be nonnegative, one per donor, with two positive")
    if fraction_cov is not None:
        fraction_cov = _array(fraction_cov, "fraction_cov")
    est, raw = _weighted(p, m, noise, w, fraction_cov, posterior=posterior)
    frame = pd.DataFrame({**est, **{k + "_raw": v for k, v in raw.items()}})
    if not np.isfinite(frame.to_numpy()).all():
        raise FloatingPointError("Non-finite variance estimate. Check the score scale.")
    return frame
