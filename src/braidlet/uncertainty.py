"""Delete-one-donor jackknife uncertainty for all variance components and shares."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .stats import component_shares, decompose

_LOO_COMPONENTS = ("observed", "composition", "activity", "interaction", "delta")
_CI_COMPONENTS = ("composition", "activity", "interaction")
_SHARE_COMPONENTS = ("composition", "activity", "interaction", "delta")


def _leave_components(p, m, noise, fraction_cov=None, *, posterior: bool = False) -> np.ndarray:
    """Vectorized delete-one-donor estimates for all five components in O(D K^2 J).

    Matches refitting ``decompose(..., fraction_cov=..., posterior=...)`` without each donor
    (``_literal_leave``) using centred full-sample sums so large offsets do not
    lose precision. Returns shape (5, D, J) ordered as ``_LOO_COMPONENTS``.
    """
    d = len(p)
    n = d - 1
    # Shift m once before squaring or forming quadratic terms (matches stats.py).
    m = m - m[0, 0]
    t = np.zeros_like(m) if noise is None else noise
    c = (n - 1) / n**2  # w - w^2 for equal weights w = 1/n

    pc = p - p.mean(axis=0)
    rc = m - m.mean(axis=0)
    y = np.einsum("dk,dkj->dj", p, m)
    yc = y - y.mean(axis=0)
    observed = (np.sum(yc**2, axis=0) - yc**2) / n - (yc / n) ** 2

    sp = pc.T @ pc
    outer_pc = np.einsum("ik,il->ikl", pc, pc)
    cov_p = (sp - outer_pc) / n - outer_pc / n**2
    p_bar = p.mean(axis=0) - pc / n
    m_bar = m.mean(axis=0) - rc / n
    tq = np.einsum("dkj,dlj->klj", rc, rc)

    def cov_m(weights):
        quad_term = np.einsum("ikj,ikl,ilj->ij", rc, weights, rc, optimize=True)
        return (
            np.einsum("ikl,klj->ij", weights, tq, optimize=True) - quad_term
        ) / n - quad_term / n**2

    outer_pbar = np.einsum("ik,il->ikl", p_bar, p_bar)
    composition = np.einsum("ikj,ikl,ilj->ij", m_bar, cov_p, m_bar, optimize=True)
    activity = cov_m(outer_pbar)
    interaction = cov_m(cov_p)

    if noise is not None or fraction_cov is not None:
        sgn = 1.0 if posterior else -1.0

        def kept(x):
            return x.sum(axis=0)[None] - x

        st = kept(t)
        kt = c * st
        mean_noise = st / n**2
        diag_cov = np.einsum("ikk->ik", cov_p)
        obs_b = c * kept(np.einsum("dk,dkj->dj", p**2, t))
        comp_b = np.einsum("ik,ikj->ij", diag_cov, mean_noise)
        act_b = c * np.einsum("ik,ikj->ij", p_bar**2, st)
        int_b = np.einsum("ik,ikj->ij", diag_cov, kt)

        if fraction_cov is not None:
            s = fraction_cov
            ss = kept(s)
            ks = c * ss
            pbar_cov = ss / n**2
            sd = np.einsum("dkk->dk", s)
            quad = np.einsum("dkj,dkl,dlj->dj", m, s, m, optimize=True) + sgn * np.einsum(
                "dk,dkj->dj", sd, t
            )
            obs_b = obs_b + c * kept(quad)
            comp_b = (
                comp_b
                + np.einsum("ikj,ikl,ilj->ij", m_bar, ks, m_bar, optimize=True)
                + sgn * np.einsum("ikk,ikj->ij", ks, mean_noise)
            )
            act_b = act_b + cov_m(pbar_cov) + sgn * np.einsum("ikk,ikj->ij", pbar_cov, kt)
            int_b = int_b + cov_m(ks) + sgn * np.einsum("ikk,ikj->ij", ks, kt)

        observed = observed + sgn * obs_b
        composition = composition + sgn * comp_b
        activity = activity + sgn * act_b
        interaction = interaction + sgn * int_b

    delta = observed - composition - activity - interaction
    return np.stack([observed, composition, activity, interaction, delta], axis=0)


def _leave_masks(
    p, m, noise, weights, fraction_cov, masks, *, posterior: bool = False, refit_fn=None
) -> np.ndarray:
    """Refit decompose() over each boolean keep-mask; returns shape (5, len(masks), J)."""
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    cols = list(_LOO_COMPONENTS)
    out = []
    for keep in masks:
        if refit_fn is not None:
            pk, mk, tk, fck = refit_fn(keep)
        else:
            pk, mk = p[keep], m[keep]
            tk = None if noise is None else noise[keep]
            fck = None if fraction_cov is None else fraction_cov[keep]
        est = decompose(
            pk,
            mk,
            tk,
            weights=None if w is None else w[keep],
            fraction_cov=fck,
            posterior=posterior,
        )
        out.append(est[cols].to_numpy().T)
    return np.transpose(np.array(out), (1, 0, 2))


def _literal_leave(
    p, m, noise, weights, fraction_cov, *, posterior: bool = False, refit_fn=None
) -> np.ndarray:
    """Delete each positive-weight donor by refitting; returns shape (5, D_pos, J)."""
    w = np.ones(len(p)) if weights is None else np.asarray(weights, dtype=np.float64)
    idx = np.arange(len(p))
    masks = [idx != i for i in np.flatnonzero(w > 0)]
    return _leave_masks(
        p, m, noise, weights, fraction_cov, masks, posterior=posterior, refit_fn=refit_fn
    )


def _jackknife_se(values: np.ndarray) -> np.ndarray:
    """Equal-weight jackknife SE along axis 0, tolerating non-finite entries for shares."""
    ok = np.isfinite(values)
    k = ok.sum(axis=0)
    out = np.full(values.shape[1:], np.nan, dtype=np.float64)
    for j in range(values.shape[1]):
        if k[j] >= 2:
            v = values[ok[:, j], j]
            out[j] = np.sqrt(k[j] - 1) * v.std(ddof=0)
    return out


def _subject_leave(p, m, t, w, s, subjects, *, posterior: bool = False, refit_fn=None):
    """Leave-one-subject-out estimates for repeated-measures / longitudinal designs."""
    subj = np.asarray(subjects).astype(str)
    uniq = np.unique(subj[np.asarray(w, dtype=np.float64) > 0] if w is not None else subj)
    masks = [subj != su for su in uniq]
    return _leave_masks(p, m, t, w, s, masks, posterior=posterior, refit_fn=refit_fn)


def jackknife(
    p,
    m,
    noise=None,
    *,
    weights=None,
    fraction_cov=None,
    subjects=None,
    posterior: bool = False,
    refit_fn=None,
    return_loo: bool = False,
):
    """Return delete-one-donor (or leave-one-subject-out) jackknife SEs and t_{U-1} 95% CIs.

    Inputs follow ``decompose()``. Requires at least three independent donors
    (or subjects when ``subjects`` is passed for repeated visits) with positive
    weight. Pass ``refit_fn(keep_mask) -> (p, m, noise, fc)`` to refit within-stratum
    Empirical-Bayes hyperparameters inside each leave-one-out fold.
    """
    full = decompose(p, m, noise, weights=weights, fraction_cov=fraction_cov, posterior=posterior)
    shares = component_shares(full)
    n = len(p)
    if n < 3:
        raise ValueError("jackknife requires at least three independent donors")
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    m = np.asarray(m, dtype=np.float64)
    scale = np.ptp(m, axis=(0, 1)) ** 2
    if noise is not None:
        noise = np.asarray(noise, dtype=np.float64)
        scale = np.maximum(scale, noise.max(axis=(0, 1)))
    if fraction_cov is not None:
        fraction_cov = np.asarray(fraction_cov, dtype=np.float64)

    clustered = False
    if subjects is not None:
        subj_arr = np.asarray(subjects).astype(str)
        if len(subj_arr) != n:
            raise ValueError("subjects must align with donor rows")
        if weights is not None:
            wv = np.asarray(weights, dtype=np.float64)
            u_clusters = len(np.unique(subj_arr[wv > 0]))
            n_pos = int((wv > 0).sum())
        else:
            u_clusters = len(np.unique(subj_arr))
            n_pos = n
        if u_clusters < 3:
            raise ValueError("jackknife requires at least three independent subjects")
        clustered = u_clusters < n_pos

    if clustered:
        loo_all = _subject_leave(
            p, m, noise, weights, fraction_cov, subjects, posterior=posterior, refit_fn=refit_fn
        )
        n = loo_all.shape[1]
    elif weights is None and refit_fn is None:
        loo_all = _leave_components(p, m, noise, fraction_cov, posterior=posterior)
    else:
        loo_all = _literal_leave(
            p, m, noise, weights, fraction_cov, posterior=posterior, refit_fn=refit_fn
        )
        n = loo_all.shape[1]
        if n < 3:
            raise ValueError("jackknife requires at least three independent donors")

    idx = {name: i for i, name in enumerate(_LOO_COMPONENTS)}
    estimates = loo_all[idx["delta"]]
    delta = full["delta"].to_numpy()
    se = np.sqrt(n - 1) * estimates.std(axis=0, ddof=0)
    if not np.isfinite(se).all():
        raise FloatingPointError("Non-finite jackknife spread. Check the score scale.")

    tolerance = 128 * np.finfo(float).eps * scale
    degenerate = np.ptp(estimates, axis=0) <= tolerance
    flipped = ((estimates.min(axis=0) < -tolerance) & (delta > tolerance)) | (
        (estimates.max(axis=0) > tolerance) & (delta < -tolerance)
    )
    t95 = float(student_t.ppf(0.975, n - 1))
    width = np.where(degenerate, np.nan, t95 * se)
    bc = n * delta - (n - 1) * estimates.mean(axis=0)
    unequal_weights = False
    if weights is not None:
        wv = np.asarray(weights, dtype=np.float64)
        unequal_weights = np.ptp(wv[wv > 0]) > 0
    if unequal_weights or clustered:
        bc = np.full_like(delta, np.nan)
    t_width = np.where(degenerate, np.nan, t95 * se)

    cols = {
        "delta_se": se,
        "delta_low": delta - width,
        "delta_high": delta + width,
        "max_influence": np.abs(estimates - delta).max(axis=0),
        "sign_flip": flipped,
        "degenerate": degenerate,
        "delta_bc": bc,
        "delta_bc_low": bc - t_width,
        "delta_bc_high": bc + t_width,
    }

    # Component SEs and t_{n-1} 95% CIs for observed, composition, activity, interaction.
    obs_loo = loo_all[idx["observed"]]
    cols["observed_se"] = np.sqrt(n - 1) * obs_loo.std(axis=0, ddof=0)
    for name in _CI_COMPONENTS:
        comp_loo = loo_all[idx[name]]
        comp_val = full[name].to_numpy()
        comp_se = np.sqrt(n - 1) * comp_loo.std(axis=0, ddof=0)
        comp_deg = np.ptp(comp_loo, axis=0) <= tolerance
        comp_w = np.where(comp_deg, np.nan, t95 * comp_se)
        cols[f"{name}_se"] = comp_se
        cols[f"{name}_low"] = comp_val - comp_w
        cols[f"{name}_high"] = comp_val + comp_w

    # Normalized share SEs (and t_{n-1} 95% CI for delta_share).
    obs_valid = np.isfinite(obs_loo) & (obs_loo > 0)
    for name in _SHARE_COMPONENTS:
        comp_loo = loo_all[idx[name]]
        share_loo = np.full_like(comp_loo, np.nan, dtype=np.float64)
        np.divide(comp_loo, obs_loo, out=share_loo, where=obs_valid)
        s_se = _jackknife_se(share_loo)
        cols[f"{name}_share_se"] = s_se
        if name == "delta":
            ds = shares["delta_share"].to_numpy()
            ds_w = np.where(degenerate | ~np.isfinite(ds), np.nan, t95 * s_se)
            cols["delta_share_low"] = ds - ds_w
            cols["delta_share_high"] = ds + ds_w

    table = pd.DataFrame(cols)
    return (table, estimates) if return_loo else table


def _build_perm_blocks(d: int, batches=None, subjects=None):
    """Build exchangeable permutation blocks (rows or subject clusters by batch & visits)."""
    b = None
    if batches is not None:
        b = np.asarray(batches).astype(str)
        if b.shape != (d,):
            raise ValueError("batches must have one entry per donor")
    if subjects is not None:
        subj = np.asarray(subjects).astype(str)
        if subj.shape != (d,):
            raise ValueError("subjects must have one entry per donor")
        uniq_u = np.unique(subj)
        if len(uniq_u) < d:
            groups: dict[tuple[str, int], list[np.ndarray]] = {}
            for su in uniq_u:
                rows_u = np.flatnonzero(subj == su)
                b_sig = "all" if b is None else "|".join(b[rows_u])
                groups.setdefault((b_sig, len(rows_u)), []).append(rows_u)
            return "subjects", list(groups.values())
    if b is None:
        return "rows", [np.arange(d)]
    return "rows", [np.flatnonzero(b == level) for level in np.unique(b)]


def _draw_permutation(row_idx: np.ndarray, mode: str, blocks, rng) -> np.ndarray:
    perm = row_idx.copy()
    if mode == "subjects":
        for grp in blocks:
            if len(grp) > 1:
                order = rng.permutation(len(grp))
                for dst, src_i in zip(grp, order, strict=True):
                    perm[dst] = grp[src_i]
    else:
        for blk in blocks:
            if len(blk) > 1:
                perm[blk] = rng.permutation(blk)
    return perm


def pairing_permutation_test(
    p,
    m,
    noise=None,
    *,
    weights=None,
    fraction_cov=None,
    batches=None,
    subjects=None,
    posterior: bool = False,
    n_permutations: int = 999,
    seed: int = 0,
) -> pd.DataFrame:
    """Exact finite-sample permutation test for pairing gap Delta within batch/subject blocks.

    Permutes donor mixtures ``p`` (and ``fraction_cov`` when provided) jointly against
    fixed donor activity profiles ``m`` (and ``noise``), preserving the marginal
    distributions of mixtures and profiles and (under equal weights) the exact sum
    of independent terms ``C + A + I``. When ``subjects`` has repeated visits, permutes
    whole subjects stratified by ``(batch, visit_count)`` to respect subject clustering.

    Returns one row per programme with ``delta``, ``perm_mean``, ``perm_sd``,
    ``delta_vs_perm``, ``perm_p``, ``n_permutations``, and ``n_blocks``.
    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")
    full = decompose(p, m, noise, weights=weights, fraction_cov=fraction_cov, posterior=posterior)
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    m = np.asarray(m, dtype=np.float64)
    d, _, j = m.shape
    if d < 3:
        raise ValueError("pairing_permutation_test requires at least three donors")

    # Shift m once before forming pairing sums and quadratic terms (matches stats.py).
    m_shift = m - m[0, 0]
    t = None if noise is None else np.asarray(noise, dtype=np.float64)
    s = None if fraction_cov is None else np.asarray(fraction_cov, dtype=np.float64)
    if s is not None and s.shape != (d, p.shape[1], p.shape[1]):
        raise ValueError("fraction_cov must have shape (donors, groups, groups)")
    w_arr = None
    nonuniform_w = False
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / w_arr.sum()
        nonuniform_w = bool(np.ptp(w_arr) > 1e-12)

    mode, block_indices = _build_perm_blocks(d, batches=batches, subjects=subjects)
    obs_delta = full["delta"].to_numpy(dtype=np.float64)
    n_exch_blocks = sum(1 for blk in block_indices if len(blk) > 1)
    if n_exch_blocks == 0:
        return pd.DataFrame(
            {
                "delta": obs_delta,
                "perm_mean": np.full(j, np.nan, dtype=np.float64),
                "perm_sd": np.full(j, np.nan, dtype=np.float64),
                "delta_vs_perm": np.full(j, np.nan, dtype=np.float64),
                "perm_p": np.full(j, np.nan, dtype=np.float64),
                "n_permutations": 0,
                "n_blocks": 0,
            }
        )

    f_pair = np.einsum("ik,rkj->irj", p, m_shift)
    row_idx = np.arange(d)
    rng = np.random.default_rng(seed)
    perm_deltas = np.empty((n_permutations, j), dtype=np.float64)

    if nonuniform_w:
        for it in range(n_permutations):
            perm = _draw_permutation(row_idx, mode, block_indices, rng)
            est_p = decompose(
                p[perm],
                m,
                t,
                weights=w_arr,
                fraction_cov=None if s is None else s[perm],
                posterior=posterior,
            )
            perm_deltas[it] = est_p["delta"].to_numpy(dtype=np.float64)
    else:
        # Fast O(D^2 J) path: permuting (p, s) leaves C, A, I invariant under equal weights.
        sgn = 1.0 if posterior else -1.0
        c_wt = (d - 1) / d**2
        if t is None and s is None:
            q_pair = None
        else:
            q_pair = np.zeros((d, d, j), dtype=np.float64)
            if t is not None:
                q_pair += np.einsum("ik,rkj->irj", p**2, t)
            if s is not None:
                q_pair += np.einsum("rkj,ikl,rlj->irj", m_shift, s, m_shift, optimize=True)
                if t is not None:
                    sd = np.einsum("ikk->ik", s)
                    q_pair += sgn * np.einsum("ik,rkj->irj", sd, t)
        indep = full["independent"].to_numpy(dtype=np.float64)
        for it in range(n_permutations):
            perm = _draw_permutation(row_idx, mode, block_indices, rng)
            y_perm = f_pair[perm, row_idx]
            v_obs = y_perm.var(axis=0)
            if q_pair is not None:
                v_obs = v_obs + sgn * c_wt * q_pair[perm, row_idx].sum(axis=0)
            perm_deltas[it] = v_obs - indep

    perm_mean = perm_deltas.mean(axis=0)
    perm_sd = perm_deltas.std(axis=0, ddof=0)
    delta_vs_perm = obs_delta - perm_mean
    # Floating-point tolerance scaled to donor score range.
    tol = 128 * np.finfo(float).eps * np.maximum(np.ptp(f_pair, axis=(0, 1)) ** 2, 1e-30)
    exceed = (np.abs(perm_deltas - perm_mean) >= np.abs(delta_vs_perm) - tol).sum(axis=0)
    perm_p = (exceed + 1) / (n_permutations + 1)

    return pd.DataFrame(
        {
            "delta": obs_delta,
            "perm_mean": perm_mean,
            "perm_sd": perm_sd,
            "delta_vs_perm": delta_vs_perm,
            "perm_p": perm_p,
            "n_permutations": int(n_permutations),
            "n_blocks": int(len(block_indices)),
        }
    )
