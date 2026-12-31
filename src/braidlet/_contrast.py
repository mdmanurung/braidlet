"""Group & continuous exposure contrasts: Kitagawa-Oaxaca & Shapley splits.

For identity k and programme j, donor fractions p_dk and donor mean scores m_dkj
are regressed on the exposure (two-group indicator or continuous numeric predictor)
and centred covariates via DerSimonian-Laird WLS or 1-random-intercept GLS ``(1|subject)``
with closed-form Satterthwaite degrees of freedom.

Over the estimable identities (those with finite adjusted estimates, zero-fill-free):
- Binary exposure (Shapley 2-way + Kitagawa-Oaxaca 3-way split + pairing covariance closure):
    total             = sum_k (q1_k m1_kj - q0_k m0_kj)
    composition       = sum_k (q1_k - q0_k) (m1_kj + m0_kj) / 2
    activity          = sum_k (m1_kj - m0_kj) (q1_k + q0_k) / 2
    direct_ref        = sum_k q0_k (m1_kj - m0_kj)
    indirect_ref      = sum_k (q1_k - q0_k) m0_kj
    interaction_shift = sum_k (q1_k - q0_k) (m1_kj - m0_kj)
    bulk_shift        = total + pairing_cov_shift
- Continuous exposure (product-rule slope split at mean exposure):
    total             = sum_k (beta_{q,k} m_bar_kj + q_k beta_{m,kj})
    composition       = sum_k beta_{q,k} m_bar_kj
    activity          = sum_k q_k beta_{m,kj}
    bulk_shift        = total + pairing_cov_shift

Inference uses leave-one-donor/subject-out jackknife SEs and a vectorized
marginal-null Rademacher/Webb wild-cluster GEMM bootstrap preserving exact
within-subject and cross-identity correlation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from ._core import aggregate_donor_moments, bh_fdr

_bh = bh_fdr

_WEBB6 = np.array(
    [
        -np.sqrt(1.5),
        -np.sqrt(1.0),
        -np.sqrt(0.5),
        np.sqrt(0.5),
        np.sqrt(1.0),
        np.sqrt(1.5),
    ],
    dtype=np.float64,
)


@dataclass
class Contrast:
    """Result container returned by :func:`braidlet.contrast` (and ``Analysis.contrast``).

    Attributes
    ----------
    split
        Zero-fill-free Shapley and Kitagawa–Oaxaca 3-way decomposition table containing
        ``bulk_shift``, ``pairing_cov_shift``, ``total``, ``composition``, ``activity``,
        ``direct_ref``, ``indirect_ref``, ``interaction_shift``, ``interaction_share``,
        leave-one-subject-out jackknife SEs, and wild-cluster bootstrap ``p``/FDR values.
    composition
        Per-identity abundance shift table (proportions and CLR shifts).
    shift
        Per-identity within-cell-type activity shift table with WLS/GLS standard errors
        and Satterthwaite degrees of freedom.
    diagnostics
        Model metadata (``model``, ``inference``, ``exposure_type``, estimable identity
        counts, excluded fraction mass, and warnings).
    adjusted
        Optional covariate-adjusted per-identity contribution table.
    """

    split: pd.DataFrame
    composition: pd.DataFrame
    shift: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    adjusted: pd.DataFrame | None = None

    def write(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.split.to_csv(directory / "contrast_split.csv", index=False)
        self.composition.to_csv(directory / "contrast_composition.csv", index=False)
        self.shift.to_csv(directory / "contrast_shift.csv", index=False)
        if self.adjusted is not None:
            self.adjusted.to_csv(directory / "contrast_adjusted.csv", index=False)
        (directory / "contrast_diagnostics.json").write_text(
            json.dumps(self.diagnostics, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return directory


def _group_masks(ok_mat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group columns sharing an identical boolean observation mask (<= K groups)."""
    if ok_mat.shape[1] == 0:
        return []
    uniq_masks, inv = np.unique(ok_mat.T, axis=0, return_inverse=True)
    return [(uniq_masks[m], np.flatnonzero(inv == m)) for m in range(len(uniq_masks))]


def _dl_weights(z_null: np.ndarray, y: np.ndarray, samp_var: np.ndarray, *, subjects=None):
    """Leak-free DerSimonian-Laird precision weights from null-model residuals ``Z``.

    Estimates residual variance from the nuisance design ``z_null`` (excluding exposure)
    so weights never peek at the exposure column and remain invariant under wild-cluster
    bootstrap draws. Groups columns by shared missingness masks for vectorized solves.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    sv = np.asarray(samp_var, dtype=np.float64)
    if sv.ndim == 1:
        sv = sv[:, None]
    if sv.shape[1] == 1 and y.shape[1] > 1:
        sv = np.broadcast_to(sv, y.shape)

    w = np.full_like(y, np.nan, dtype=np.float64)
    ok_mat = np.isfinite(y) & np.isfinite(sv) & (sv >= 0.0)
    subj_arr = None if subjects is None else np.asarray(subjects).astype(str)
    p_z = z_null.shape[1]

    for ok, cols in _group_masks(ok_mat):
        n_ok = int(ok.sum())
        if n_ok == 0:
            continue
        if n_ok <= 2:
            w[np.ix_(ok, cols)] = 1.0
            continue
        zo = z_null[ok]
        yo = y[np.ix_(ok, cols)]
        svo = sv[np.ix_(ok, cols)]

        # Use within-subject residuals when repeated visits give within-subject df >= 1.
        use_within = False
        if subj_arr is not None:
            so = subj_arr[ok]
            uniq_u, inv_u, cnt_u = np.unique(so, return_inverse=True, return_counts=True)
            if len(uniq_u) < n_ok:
                n_u = len(uniq_u)
                w_sum = cnt_u.astype(np.float64)
                zbar = np.column_stack(
                    [
                        np.bincount(inv_u, weights=zo[:, c], minlength=n_u) / w_sum
                        for c in range(p_z)
                    ]
                )
                zt = zo - zbar[inv_u]
                u_z, s_z, _ = np.linalg.svd(zt, full_matrices=False)
                tol_z = max(zt.shape) * np.finfo(float).eps * max(np.linalg.norm(zo, ord=2), 1.0)
                u_zk = u_z[:, s_z > tol_z]
                df_w = int(np.sum(cnt_u - 1)) - u_zk.shape[1]
                if df_w >= 1:
                    ybar = np.zeros((n_u, len(cols)), dtype=np.float64)
                    np.add.at(ybar, inv_u, yo)
                    ybar /= w_sum[:, None]
                    yt = yo - ybar[inv_u]
                    rw = yt - u_zk @ (u_zk.T @ yt) if u_zk.shape[1] > 0 else yt
                    mse = np.sum(rw * rw, axis=0) / df_w
                    use_within = True

        if not use_within:
            u_z, s_z, _ = np.linalg.svd(zo, full_matrices=False)
            tol_z = max(zo.shape) * np.finfo(float).eps * max(s_z[0] if len(s_z) else 1.0, 1.0)
            u_zk = u_z[:, s_z > tol_z]
            df = n_ok - u_zk.shape[1]
            if df < 1:
                w[np.ix_(ok, cols)] = 1.0
                continue
            resid = yo - u_zk @ (u_zk.T @ yo)
            mse = np.sum(resid * resid, axis=0) / df

        tau2 = np.maximum(0.0, mse - np.mean(svo, axis=0))
        denom = tau2[None, :] + svo
        # Per-column positive median floor guards against zero-variance edge cases.
        floors = np.empty(len(cols), dtype=np.float64)
        for ci in range(len(cols)):
            pos = denom[:, ci][denom[:, ci] > 0.0]
            floors[ci] = max(float(np.median(pos)) * 1e-2, 1e-12) if pos.size > 0 else 1.0
        w[np.ix_(ok, cols)] = 1.0 / np.maximum(denom, floors[None, :])
    return w


def _design(exposure, covariates, donors, *, exposure_name: str = "group"):
    g = np.asarray(exposure, dtype=np.float64)
    parts = [np.ones((len(donors), 1), dtype=np.float64), g[:, None]]
    names = ["intercept", exposure_name]
    if covariates is not None:
        cov = covariates.reindex(donors)
        if cov.isna().any().any():
            raise ValueError("Covariates are missing for some donors")
        for c in cov:
            col = cov[c]
            if col.dtype.kind in "biuf":
                parts.append((col.to_numpy(float) - col.mean())[:, None])
                names.append(c)
            else:
                dummies = pd.get_dummies(col.astype(str), drop_first=True, prefix=c)
                vals = dummies.to_numpy(float)
                parts.append(vals - vals.mean(axis=0))
                names += list(dummies.columns)
    x = np.hstack(parts)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError(
            "The exposure is collinear with the covariates; the contrast is not identified"
        )
    return x, names


def _prep_weights(w, shape):
    if w is None:
        return None
    w_arr = np.asarray(w, dtype=np.float64)
    if w_arr.ndim == 1:
        w_arr = w_arr[:, None]
    if w_arr.shape[1] == 1 and shape[1] > 1:
        w_arr = np.broadcast_to(w_arr, shape)
    return w_arr


def _solve_equilibrated(a_mat: np.ndarray, b_rhs: np.ndarray):
    """Solve symmetric PSD A beta = b with diagonal equilibration; returns (beta, A^{-1})."""
    d = np.sqrt(np.maximum(np.diag(a_mat), 1e-300))
    outer_d = np.outer(d, d)
    a_eq = a_mat / outer_d
    b_eq = b_rhs / d
    try:
        a_inv_eq = np.linalg.inv(a_eq)
        beta = (a_inv_eq @ b_eq) / d
        a_inv = a_inv_eq / outer_d
    except np.linalg.LinAlgError:
        a_pinv = np.linalg.pinv(a_eq)
        beta = (a_pinv @ b_eq) / d
        a_inv = a_pinv / outer_d
    return beta, a_inv


def _satterthwaite_df(
    a_inv: np.ndarray,
    a_w: np.ndarray,
    a_b: np.ndarray,
    df_w: int,
    df_b: int,
    df_max: int,
) -> float:
    """Closed-form Satterthwaite df for beta[1] combining orthogonal within & between precision."""
    c = a_inv[:, 1]
    vw = max(float(c @ (a_w @ c)), 0.0)
    vb = max(float(c @ (a_b @ c)), 0.0)
    vtot = vw + vb
    if vtot <= 1e-30:
        return float(max(df_max, 1))
    denom = 0.0
    if vw > 1e-15 * vtot:
        denom += (vw * vw) / max(float(df_w), 1.0)
    if vb > 1e-15 * vtot:
        denom += (vb * vb) / max(float(df_b), 1.0)
    eff = (vtot * vtot) / denom if denom > 0.0 else float(max(df_max, 1))
    return float(np.clip(eff, 1.0, max(float(df_max), 1.0)))


def _prune_design_cols(xo: np.ndarray) -> tuple[np.ndarray, list[int]] | None:
    """Prune empty/redundant nuisance columns while preserving exposure confounder checks."""
    n_ok, p_dim = xo.shape
    if n_ok <= 3 or np.ptp(xo[:, 1]) <= 1e-12:
        return None
    if p_dim == 2:
        if np.linalg.matrix_rank(xo) < 2:
            return None
        return xo, [0]
    if n_ok > p_dim + 1 and np.linalg.matrix_rank(xo) == p_dim:
        return xo, [0, *range(2, p_dim)]
    keep_z = [0]
    cur_z = xo[:, :1]
    for c in range(2, p_dim):
        col = xo[:, c]
        if np.ptp(col) <= 1e-12:
            continue
        cand = np.column_stack([cur_z, col])
        if np.linalg.matrix_rank(cand) > len(keep_z):
            keep_z.append(c)
            cur_z = cand
    if n_ok <= len(keep_z) + 2:
        return None
    if np.linalg.matrix_rank(np.column_stack([cur_z, xo[:, 1]])) <= len(keep_z):
        return None
    keep_cols = [0, 1, *keep_z[1:]]
    return xo[:, keep_cols], [0, *range(2, len(keep_cols))]


def _ols(x, y, w=None, *, need_se: bool = True, return_ops: bool = False):
    """Vectorized OLS/WLS grouped by shared observation masks.

    Returns ``(beta1, se, beta0, dof)`` when ``return_ops=False``, or additionally
    ``(L0, L1, a_null, e0_scaled, e1_scaled)`` for batched wild-cluster bootstrap.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n_obs, n_col = y.shape
    w_arr = _prep_weights(w, y.shape)

    b1 = np.full(n_col, np.nan, dtype=np.float64)
    se = np.full(n_col, np.nan, dtype=np.float64)
    b0 = np.full(n_col, np.nan, dtype=np.float64)
    dof = np.full(n_col, np.nan, dtype=np.float64)

    if return_ops:
        l0_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        l1_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        a_null = np.full(n_col, np.nan, dtype=np.float64)
        e0_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        e1_mat = np.zeros((n_col, n_obs), dtype=np.float64)

    ok_mat = np.isfinite(y)
    if w_arr is not None:
        ok_mat = ok_mat & np.isfinite(w_arr) & (w_arr > 0.0)

    for ok, cols in _group_masks(ok_mat):
        n_ok = int(ok.sum())
        pruned = _prune_design_cols(x[ok])
        if pruned is None:
            continue
        xo, z_cols_eff = pruned
        p_eff = xo.shape[1]
        yo = y[np.ix_(ok, cols)]
        df = n_ok - p_eff
        if w_arr is None:
            xtx_inv = np.linalg.inv(xo.T @ xo)
            l_mat = xtx_inv @ xo.T  # (p_eff, n_ok)
            betas = l_mat @ yo  # (p_eff, C)
            b0[cols] = betas[0]
            b1[cols] = betas[1]
            dof[cols] = df
            if need_se or return_ops:
                resid = yo - xo @ betas
                if need_se:
                    s2 = np.sum(resid * resid, axis=0) / df
                    se[cols] = np.sqrt(np.maximum(s2 * xtx_inv[1, 1], 0.0))
                if return_ops:
                    zo = xo[:, z_cols_eff]
                    g0 = np.linalg.lstsq(zo, yo, rcond=None)[0]
                    r0 = yo - zo @ g0
                    r0_scale = np.sqrt(n_ok / max(n_ok - zo.shape[1], 1))
                    r1_scale = np.sqrt(n_ok / max(df, 1))
                    l0_mat[np.ix_(cols, ok)] = l_mat[0][None, :]
                    l1_mat[np.ix_(cols, ok)] = l_mat[1][None, :]
                    a_null[cols] = g0[0]
                    e0_mat[np.ix_(cols, ok)] = (r0 * r0_scale).T
                    e1_mat[np.ix_(cols, ok)] = (resid * r1_scale).T
        else:
            wj = w_arr[np.ix_(ok, cols)]
            wj = wj / np.maximum(wj.mean(axis=0, keepdims=True), 1e-300)
            if n_ok * p_eff * p_eff <= 30_000_000:
                xtwx = (
                    wj.T @ (xo[:, :, None] * xo[:, None, :]).reshape(n_ok, p_eff * p_eff)
                ).reshape(len(cols), p_eff, p_eff)
            else:
                xtwx = np.einsum("di,dj,dc->cij", xo, xo, wj, optimize=True)
            xtwy = (wj * yo).T @ xo
            try:
                inv_xtwx = np.linalg.inv(xtwx)
            except np.linalg.LinAlgError:
                inv_xtwx = np.array([np.linalg.pinv(m) for m in xtwx])
            betas = np.einsum("cij,cj->ci", inv_xtwx, xtwy)  # (C, p_eff)
            b0[cols] = betas[:, 0]
            b1[cols] = betas[:, 1]
            dof[cols] = df
            if need_se or return_ops:
                resid = yo - xo @ betas.T  # (n_ok, C)
                if need_se:
                    s2 = np.sum(wj * resid * resid, axis=0) / df
                    se[cols] = np.sqrt(np.maximum(s2 * inv_xtwx[:, 1, 1], 0.0))
                if return_ops:
                    zo = xo[:, z_cols_eff]
                    p_z = zo.shape[1]
                    if n_ok * p_z * p_z <= 30_000_000:
                        ztwz = (
                            wj.T @ (zo[:, :, None] * zo[:, None, :]).reshape(n_ok, p_z * p_z)
                        ).reshape(len(cols), p_z, p_z)
                    else:
                        ztwz = np.einsum("di,dj,dc->cij", zo, zo, wj, optimize=True)
                    ztwy = (wj * yo).T @ zo
                    try:
                        g0 = np.linalg.solve(ztwz, ztwy[:, :, None])[:, :, 0]  # (C, p_z)
                    except np.linalg.LinAlgError:
                        g0 = np.array(
                            [np.linalg.pinv(m) @ rhs for m, rhs in zip(ztwz, ztwy, strict=True)]
                        )
                    r0 = yo - zo @ g0.T
                    r0_scale = np.sqrt(n_ok / max(n_ok - zo.shape[1], 1))
                    r1_scale = np.sqrt(n_ok / max(df, 1))
                    l0_grp = (inv_xtwx[:, 0, :] @ xo.T) * wj.T
                    l1_grp = (inv_xtwx[:, 1, :] @ xo.T) * wj.T
                    l0_mat[np.ix_(cols, ok)] = l0_grp
                    l1_mat[np.ix_(cols, ok)] = l1_grp
                    a_null[cols] = g0[:, 0]
                    e0_mat[np.ix_(cols, ok)] = (r0 * r0_scale).T
                    e1_mat[np.ix_(cols, ok)] = (resid * r1_scale).T

    if return_ops:
        return b1, se, b0, dof, l0_mat, l1_mat, a_null, e0_mat, e1_mat
    return b1, se, b0, dof


def _ols_coef(x, y, w=None):
    """Fast batched (beta1, beta0) wrapper around unified ``_ols``."""
    b1, _, b0, _ = _ols(x, y, w=w, need_se=False, return_ops=False)
    return b1, b0


def _lmm_gls(x, y, subjects, w=None, *, need_se: bool = True, return_ops: bool = False):
    """Unified 1-random-intercept GLS ``(1|subject)`` via Woodbury + Satterthwaite df.

    Groups columns by shared missingness masks and handles both unweighted and weighted
    columns through one exact orthogonal within+between formulation. When ``return_ops=True``,
    also returns the exact per-observation GLS linear operators ``(L0, L1)`` and scaled
    null/full residuals for single-GEMM wild-cluster bootstrap inference.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    subj = np.asarray(subjects).astype(str)
    n_obs, n_col = y.shape
    w_arr = _prep_weights(w, y.shape)

    b1 = np.full(n_col, np.nan, dtype=np.float64)
    se = np.full(n_col, np.nan, dtype=np.float64)
    b0 = np.full(n_col, np.nan, dtype=np.float64)
    dof = np.full(n_col, np.nan, dtype=np.float64)

    if return_ops:
        l0_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        l1_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        a_null = np.full(n_col, np.nan, dtype=np.float64)
        e0_mat = np.zeros((n_col, n_obs), dtype=np.float64)
        e1_mat = np.zeros((n_col, n_obs), dtype=np.float64)

    ok_mat = np.isfinite(y)
    if w_arr is not None:
        ok_mat = ok_mat & np.isfinite(w_arr) & (w_arr > 0.0)

    for ok, cols in _group_masks(ok_mat):
        n_ok = int(ok.sum())
        pruned = _prune_design_cols(x[ok])
        if pruned is None:
            continue
        xo, z_cols_eff = pruned
        p_eff = xo.shape[1]
        yo = y[np.ix_(ok, cols)]
        so = subj[ok]
        uniq_u, inv_u, cnt_u = np.unique(so, return_inverse=True, return_counts=True)
        n_u = len(uniq_u)
        df_ols = n_ok - p_eff
        zo = xo[:, z_cols_eff] if return_ops else None

        # Precompute shared unweighted design projections when w_arr is None.
        if w_arr is None:
            w_sum_u = cnt_u.astype(np.float64)
            xbar_u_s = np.column_stack(
                [
                    np.bincount(inv_u, weights=xo[:, c], minlength=n_u) / w_sum_u
                    for c in range(p_eff)
                ]
            )
            xt_s = xo - xbar_u_s[inv_u]
            a_w_s = xt_s.T @ xt_s
            u_w, s_w, _ = np.linalg.svd(xt_s, full_matrices=False)
            tol_w = max(xt_s.shape) * np.finfo(float).eps * np.linalg.norm(xo, ord=2)
            u_wk_s = u_w[:, s_w > tol_w]
            df_w_s = int(np.sum(cnt_u - 1)) - u_wk_s.shape[1]

            u_b, s_b, _ = np.linalg.svd(xbar_u_s, full_matrices=False)
            tol_b = max(xbar_u_s.shape) * np.finfo(float).eps * (s_b[0] if len(s_b) else 1.0)
            u_bk_s = u_b[:, s_b > tol_b]
            df_b_s = n_u - u_bk_s.shape[1]
            tr_term_s = float(np.sum((1.0 - np.sum(u_bk_s * u_bk_s, axis=1)) / w_sum_u))

            xtx_inv_s = np.linalg.inv(xo.T @ xo)
            beta_ols_s = xtx_inv_s @ (xo.T @ yo)
            resid_ols_s = yo - xo @ beta_ols_s
            s2_ols_s = np.sum(resid_ols_s * resid_ols_s, axis=0) / df_ols

            if df_w_s < 1:
                b0[cols] = beta_ols_s[0]
                b1[cols] = beta_ols_s[1]
                if need_se:
                    se[cols] = np.sqrt(np.maximum(s2_ols_s * xtx_inv_s[1, 1], 0.0))
                dof[cols] = df_ols
                if return_ops:
                    l_ols = xtx_inv_s @ xo.T
                    g0 = np.linalg.lstsq(zo, yo, rcond=None)[0]
                    r0 = yo - zo @ g0
                    r0_s = np.sqrt(n_u / max(n_u - zo.shape[1], 1))
                    r1_s = np.sqrt(n_u / max(n_u - p_eff, 1))
                    l0_mat[np.ix_(cols, ok)] = l_ols[0][None, :]
                    l1_mat[np.ix_(cols, ok)] = l_ols[1][None, :]
                    a_null[cols] = g0[0]
                    e0_mat[np.ix_(cols, ok)] = (r0 * r0_s).T
                    e1_mat[np.ix_(cols, ok)] = (resid_ols_s * r1_s).T
                continue

            ybar_u_all = np.zeros((n_u, len(cols)), dtype=np.float64)
            np.add.at(ybar_u_all, inv_u, yo)
            ybar_u_all /= w_sum_u[:, None]
            yt_all = yo - ybar_u_all[inv_u]
            rw_all = yt_all - u_wk_s @ (u_wk_s.T @ yt_all)
            se2_all = np.sum(rw_all * rw_all, axis=0) / df_w_s
            if df_b_s >= 1:
                rb_all = ybar_u_all - u_bk_s @ (u_bk_s.T @ ybar_u_all)
                sb2_all = np.maximum(
                    0.0, (np.sum(rb_all * rb_all, axis=0) - se2_all * tr_term_s) / df_b_s
                )
            else:
                sb2_all = np.maximum(0.0, s2_ols_s - se2_all)
            bw_all = xt_s.T @ yt_all
            if return_ops:
                zbar_u_s = xbar_u_s[:, z_cols_eff]
                zt_s = xt_s[:, z_cols_eff]
                a_wz_s = zt_s.T @ zt_s
                bwz_all = zt_s.T @ yt_all

        for pos, j in enumerate(cols):
            yj = yo[:, pos]
            if w_arr is None:
                wo = np.ones(n_ok, dtype=np.float64)
                w_sum = w_sum_u
                xbar_u = xbar_u_s
                ybar_u = ybar_u_all[:, pos]
                xt = xt_s
                a_w = a_w_s
                df_w, df_b = df_w_s, df_b_s
                se2 = float(se2_all[pos])
                sb2 = float(sb2_all[pos])
                b_w_rhs = bw_all[:, pos]
            else:
                wo = w_arr[ok, j].copy()
                wo = wo / float(np.mean(wo))
                sw = np.sqrt(wo)
                w_sum = np.bincount(inv_u, weights=wo, minlength=n_u)
                xbar_u = np.column_stack(
                    [
                        np.bincount(inv_u, weights=wo * xo[:, c], minlength=n_u) / w_sum
                        for c in range(p_eff)
                    ]
                )
                ybar_u = np.bincount(inv_u, weights=wo * yj, minlength=n_u) / w_sum
                xt = xo - xbar_u[inv_u]
                yt = yj - ybar_u[inv_u]
                xtw = xt * sw[:, None]
                ytw = yt * sw
                u_w, s_w, _ = np.linalg.svd(xtw, full_matrices=False)
                tol_w = (
                    max(xtw.shape) * np.finfo(float).eps * np.linalg.norm(xo * sw[:, None], ord=2)
                )
                u_wk = u_w[:, s_w > tol_w]
                df_w = int(np.sum(cnt_u - 1)) - u_wk.shape[1]

                if df_w < 1:
                    xtwx = (xo * wo[:, None]).T @ xo
                    beta_o, a_inv_o = _solve_equilibrated(xtwx, (xo * wo[:, None]).T @ yj)
                    resid_o = yj - xo @ beta_o
                    s2_o = float(np.sum(wo * resid_o * resid_o)) / df_ols
                    b0[j], b1[j] = beta_o[0], beta_o[1]
                    if need_se:
                        se[j] = np.sqrt(max(s2_o * a_inv_o[1, 1], 0.0))
                    dof[j] = df_ols
                    if return_ops:
                        l0_j = wo * (xo @ a_inv_o[:, 0])
                        l1_j = wo * (xo @ a_inv_o[:, 1])
                        g0_j, _ = _solve_equilibrated(
                            (zo * wo[:, None]).T @ zo, (zo * wo[:, None]).T @ yj
                        )
                        r0_j = yj - zo @ g0_j
                        r0_s = np.sqrt(n_u / max(n_u - zo.shape[1], 1))
                        r1_s = np.sqrt(n_u / max(n_u - p_eff, 1))
                        l0_mat[j, ok] = l0_j
                        l1_mat[j, ok] = l1_j
                        a_null[j] = g0_j[0]
                        e0_mat[j, ok] = r0_j * r0_s
                        e1_mat[j, ok] = resid_o * r1_s
                    continue

                a_w = (xt * wo[:, None]).T @ xt
                b_w_rhs = (xt * wo[:, None]).T @ yt
                rw = ytw - u_wk @ (u_wk.T @ ytw)
                se2 = float(rw @ rw) / df_w

                u_b, s_b, _ = np.linalg.svd(xbar_u, full_matrices=False)
                tol_b = max(xbar_u.shape) * np.finfo(float).eps * (s_b[0] if len(s_b) else 1.0)
                u_bk = u_b[:, s_b > tol_b]
                df_b = n_u - u_bk.shape[1]
                if df_b >= 1:
                    rb = ybar_u - u_bk @ (u_bk.T @ ybar_u)
                    tr_term = float(np.sum((1.0 - np.sum(u_bk * u_bk, axis=1)) / w_sum))
                    sb2 = max(0.0, (float(rb @ rb) - se2 * tr_term) / df_b)
                else:
                    beta0, *_ = np.linalg.lstsq(xo * sw[:, None], yj * sw, rcond=None)
                    resid0 = yj - xo @ beta0
                    mse0 = float(np.sum(wo * resid0 * resid0)) / max(df_ols, 1)
                    sb2 = max(0.0, mse0 - se2)

            if sb2 <= 1e-12 * max(se2, 1e-12):
                # Boundary ICC == 0: exact WLS/OLS with Satterthwaite df respecting subjects.
                lam = 0.0
                alpha = w_sum
                a_b = (xbar_u * alpha[:, None]).T @ xbar_u
                a_mat = a_w + a_b
                if w_arr is None:
                    beta = beta_ols_s[:, pos]
                    a_inv = xtx_inv_s
                    scale_v = float(s2_ols_s[pos])
                else:
                    b_rhs = b_w_rhs + (xbar_u * alpha[:, None]).T @ ybar_u
                    beta, a_inv = _solve_equilibrated(a_mat, b_rhs)
                    resid_p = yj - xo @ beta
                    scale_v = float(np.sum(wo * resid_p * resid_p)) / max(df_ols, 1)
            else:
                se2_eff = max(se2, 1e-12 * sb2, 1e-30)
                lam = sb2 / se2_eff
                alpha = w_sum / (1.0 + lam * w_sum)
                a_b = (xbar_u * alpha[:, None]).T @ xbar_u
                a_mat = a_w + a_b
                b_rhs = b_w_rhs + (xbar_u * alpha[:, None]).T @ ybar_u
                beta, a_inv = _solve_equilibrated(a_mat, b_rhs)
                scale_v = se2_eff

            b0[j], b1[j] = beta[0], beta[1]
            if need_se:
                se[j] = np.sqrt(max(scale_v * a_inv[1, 1], 0.0))
                dof[j] = _satterthwaite_df(a_inv, a_w, a_b, df_w, df_b, df_ols)

            if return_ops:
                # Exact GLS operator: L_{r,i} = w_i*(xt_i.c_r + (alpha_u/W_u)*(xbar_u.c_r)).
                ratio_u = (alpha / w_sum)[inv_u]
                c0, c1 = a_inv[:, 0], a_inv[:, 1]
                l0_j = wo * ((xt @ c0) + ratio_u * (xbar_u[inv_u] @ c0))
                l1_j = wo * ((xt @ c1) + ratio_u * (xbar_u[inv_u] @ c1))
                # Null-model GLS fit on Z with the same variance ratio lam.
                if w_arr is None:
                    a_z = a_wz_s + (zbar_u_s * alpha[:, None]).T @ zbar_u_s
                    b_z = bwz_all[:, pos] + (zbar_u_s * alpha[:, None]).T @ ybar_u
                else:
                    zbar_u = xbar_u[:, z_cols_eff]
                    zt = xt[:, z_cols_eff]
                    a_z = (zt * wo[:, None]).T @ zt + (zbar_u * alpha[:, None]).T @ zbar_u
                    b_z = (zt * wo[:, None]).T @ (yj - ybar_u[inv_u]) + (
                        zbar_u * alpha[:, None]
                    ).T @ ybar_u
                g0_j, _ = _solve_equilibrated(a_z, b_z)
                r0_j = yj - zo @ g0_j
                r1_j = yj - xo @ beta
                rank_z = zo.shape[1]
                r0_s = np.sqrt(n_u / max(n_u - rank_z, 1))
                r1_s = np.sqrt(n_u / max(n_u - p_eff, 1))
                l0_mat[j, ok] = l0_j
                l1_mat[j, ok] = l1_j
                a_null[j] = g0_j[0]
                e0_mat[j, ok] = r0_j * r0_s
                e1_mat[j, ok] = r1_j * r1_s

    if return_ops:
        return b1, se, b0, dof, l0_mat, l1_mat, a_null, e0_mat, e1_mat
    return b1, se, b0, dof


def _combine_split(
    ap: np.ndarray,
    bp: np.ndarray,
    am: np.ndarray,
    bm: np.ndarray,
    *,
    continuous: bool = False,
):
    """Combine adjusted fraction & activity coefficients into exact 6-component split.

    Returns ``(components_6xJ, estimable_mask, max_excluded_mass, neg_extrap, q0, q1, m0, m1)``
    where rows of ``components_6xJ`` are
    ``(total, composition, activity, direct_ref, indirect_ref, interaction_shift)``.
    """
    K, J = am.shape
    comp6 = np.full((6, J), np.nan, dtype=np.float64)
    q0_full = np.full((K, J), np.nan, dtype=np.float64)
    q1_full = np.full((K, J), np.nan, dtype=np.float64)
    max_excluded_mass = 0.0
    neg_extrap = False

    if continuous:
        m0 = am
        m1 = am + bm
        est_mask = np.isfinite(am) & np.isfinite(bm) & (np.isfinite(ap) & np.isfinite(bp))[:, None]
        for j in range(J):
            ek = est_mask[:, j]
            if not ek.any():
                max_excluded_mass = 1.0
                continue
            if (~ek).any():
                max_excluded_mass = max(
                    max_excluded_mass, float(np.nansum(np.maximum(ap[~ek], 0.0)))
                )
            p0_e = ap[ek]
            if (p0_e < -1e-9).any():
                neg_extrap = True
            p0_c = np.clip(p0_e, 0.0, None)
            s0 = float(np.sum(p0_c))
            if not (np.isfinite(s0) and s0 > 0.0):
                continue
            q0 = p0_c / s0
            # Exact quotient-rule derivative of renormalised simplex fraction q_k(z).
            bq = (bp[ek] - q0 * float(np.sum(bp[ek]))) / s0
            q0_full[ek, j] = q0
            q1_full[ek, j] = q0 + bq
            e0 = am[ek, j]
            dm = bm[ek, j]
            c_val = float(np.sum(bq * e0))
            a_val = float(np.sum(q0 * dm))
            t_val = c_val + a_val
            comp6[:, j] = (t_val, c_val, a_val, a_val, c_val, 0.0)
        return comp6, est_mask, float(max_excluded_mass), neg_extrap, q0_full, q1_full, m0, m1

    p0, p1 = ap, ap + bp
    m0, m1 = am, am + bm
    est_mask = np.isfinite(m0) & np.isfinite(m1) & (np.isfinite(p0) & np.isfinite(p1))[:, None]
    for j in range(J):
        ek = est_mask[:, j]
        if not ek.any():
            max_excluded_mass = 1.0
            continue
        if (~ek).any():
            m0_mass = float(np.nansum(np.maximum(p0[~ek], 0.0)))
            m1_mass = float(np.nansum(np.maximum(p1[~ek], 0.0)))
            max_excluded_mass = max(max_excluded_mass, m0_mass, m1_mass)
        p0_e = p0[ek]
        p1_e = p1[ek]
        if (p0_e < -1e-9).any() or (p1_e < -1e-9).any():
            neg_extrap = True
        p0_c = np.clip(p0_e, 0.0, None)
        p1_c = np.clip(p1_e, 0.0, None)
        s0 = float(np.sum(p0_c))
        s1 = float(np.sum(p1_c))
        if not (np.isfinite(s0) and np.isfinite(s1) and s0 > 0.0 and s1 > 0.0):
            continue
        q0 = p0_c / s0
        q1 = p1_c / s1
        q0_full[ek, j] = q0
        q1_full[ek, j] = q1
        e0 = m0[ek, j]
        e1 = m1[ek, j]
        dq = q1 - q0
        dm = e1 - e0
        total = float(np.sum(q1 * e1 - q0 * e0))
        comp = float(np.sum(dq * 0.5 * (e1 + e0)))
        act = float(np.sum(dm * 0.5 * (q1 + q0)))
        direct_ref = float(np.sum(q0 * dm))
        indirect_ref = float(np.sum(dq * e0))
        interaction_shift = float(np.sum(dq * dm))
        comp6[:, j] = (total, comp, act, direct_ref, indirect_ref, interaction_shift)
    return comp6, est_mask, float(max_excluded_mass), neg_extrap, q0_full, q1_full, m0, m1


def _bulk_shift(
    n: np.ndarray,
    m_use: np.ndarray,
    est_mask: np.ndarray,
    x: np.ndarray,
    *,
    subjects=None,
    sv_m: np.ndarray | None = None,
    min_cells: int = 2,
) -> np.ndarray:
    """Adjusted donor-level bulk shift/slope over the estimable identity subset.

    Uses the exact same ``min_cells`` support and DerSimonian-Laird precision weighting
    (when ``sv_m`` is supplied) as ``_split`` so ``pairing_cov_shift = bulk_shift - total``
    isolates genuine proportion-activity covariance shifts rather than OLS/WLS mismatch.
    """
    D, _, J = m_use.shape
    y = np.full((D, J), np.nan, dtype=np.float64)
    sv_bulk = np.full((D, J), np.nan, dtype=np.float64) if sv_m is not None else None
    for j in range(J):
        ek = est_mask[:, j]
        if not ek.any():
            continue
        nj = n[:, ek]
        mj = m_use[:, ek, j]
        ok = (nj >= min_cells) & np.isfinite(mj)
        num = np.where(ok, nj * mj, 0.0).sum(axis=1)
        den = np.where(ok, nj, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            y[:, j] = np.where(den > 0.0, num / den, np.nan)
            if sv_bulk is not None and sv_m is not None:
                pj = np.where(
                    den[:, None] > 0.0, np.where(ok, nj, 0.0) / np.maximum(den[:, None], 1.0), 0.0
                )
                svj = np.where(ok & np.isfinite(sv_m[:, ek, j]), sv_m[:, ek, j], 0.0)
                sv_bulk[:, j] = np.where(den > 0.0, np.sum(pj * pj * svj, axis=1), np.nan)
    use_lmm = subjects is not None and len(np.unique(subjects)) < D
    w_bulk = None
    if sv_bulk is not None:
        z_null = x[:, [0, *range(2, x.shape[1])]]
        w_bulk = _dl_weights(z_null, y, sv_bulk, subjects=subjects if use_lmm else None)
    if use_lmm:
        return _lmm_gls(x, y, subjects, w=w_bulk, need_se=False)[0]
    return _ols(x, y, w=w_bulk, need_se=False)[0]


def _split(
    p,
    m,
    x,
    *,
    w_p=None,
    w_m=None,
    subjects=None,
    continuous: bool = False,
    return_info: bool = False,
    return_ops: bool = False,
):
    """Adjusted group/slope estimates and exact 6-component split over estimable identities."""
    D, K, J = m.shape
    use_lmm = subjects is not None and len(np.unique(subjects)) < D
    wm_flat = None if w_m is None else np.asarray(w_m, dtype=np.float64).reshape(D, K * J)
    m_flat = m.reshape(D, K * J)

    if use_lmm:
        res_p = _lmm_gls(x, p, subjects, w=w_p, need_se=False, return_ops=return_ops)
        res_m = _lmm_gls(x, m_flat, subjects, w=wm_flat, need_se=False, return_ops=return_ops)
    else:
        res_p = _ols(x, p, w=w_p, need_se=False, return_ops=return_ops)
        res_m = _ols(x, m_flat, w=wm_flat, need_se=False, return_ops=return_ops)

    bp, ap = res_p[0], res_p[2]
    bm, am = res_m[0].reshape(K, J), res_m[2].reshape(K, J)
    comp6, est_mask, exc_mass, neg_extrap, q0, q1, m0, m1 = _combine_split(
        ap, bp, am, bm, continuous=continuous
    )
    if return_ops:
        ops = {
            "ap": ap,
            "bp": bp,
            "am": am,
            "bm": bm,
            "q0": q0,
            "q1": q1,
            "p_ops": res_p[4:],  # (l0, l1, a_null, e0, e1)
            "m_ops": res_m[4:],
        }
        return comp6, est_mask, exc_mass, neg_extrap, q0, q1, m0, m1, ops
    if return_info:
        return comp6, est_mask, exc_mass, neg_extrap, q0, q1, m0, m1
    return comp6


def _wild_cluster_pvals(
    obs6: np.ndarray,
    est_mask: np.ndarray,
    ops: dict,
    cluster_inv: np.ndarray,
    n_clusters: int,
    *,
    continuous: bool,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, str]:
    """Single-GEMM marginal-null Rademacher/Webb wild-cluster bootstrap p-values.

    - ``total``: joint null (restricted residuals ``e0_p, e0_m``).
    - ``composition``, ``indirect_ref``: marginal null ``H0_p`` (restricted ``e0_p`` paired with
      unrestricted full-model activity draws ``am_f, bm_f`` so strong localized DE does not
      inflate the composition null).
    - ``activity``, ``direct_ref``: marginal null ``H0_m`` (restricted ``e0_m`` paired with
      unrestricted full-model composition draws ``ap_f, bp_f``).
    - ``interaction_shift``: centered unrestricted full-model draws (valid under composite null).
    """
    K, J = est_mask.shape
    if n_boot < 1 or n_clusters < 2:
        return np.full((6, J), np.nan, dtype=np.float64), "none"

    rng = np.random.default_rng(seed)
    if n_clusters >= 12:
        w_boot = rng.choice(np.array([-1.0, 1.0]), size=(n_clusters, n_boot))
        method = "wild_cluster_rademacher"
    else:
        w_boot = rng.choice(_WEBB6, size=(n_clusters, n_boot))
        method = "wild_cluster_webb6"

    # Collapse per-observation (L * e) into (C, U) cluster influence matrices.
    u_one_hot = np.zeros((len(cluster_inv), n_clusters), dtype=np.float64)
    u_one_hot[np.arange(len(cluster_inv)), cluster_inv] = 1.0

    l0_p, l1_p, ap_null, e0_p, e1_p = ops["p_ops"]
    l0_m, l1_m, am_null, e0_m, e1_m = ops["m_ops"]

    # Restricted null-residual GEMM: (C, U) @ (U, B) -> (C, B)
    ap_b = ap_null[:, None] + ((l0_p * e0_p) @ u_one_hot) @ w_boot  # (K, B)
    bp_b = ((l1_p * e0_p) @ u_one_hot) @ w_boot  # (K, B)
    am_b = (am_null[:, None] + ((l0_m * e0_m) @ u_one_hot) @ w_boot).reshape(K, J, n_boot)
    bm_b = (((l1_m * e0_m) @ u_one_hot) @ w_boot).reshape(K, J, n_boot)

    # Unrestricted full-model draws for marginal-null blocks & composite-null interaction_shift.
    ap_f = ops["ap"][:, None] + ((l0_p * e1_p) @ u_one_hot) @ w_boot
    bp_f = ops["bp"][:, None] + ((l1_p * e1_p) @ u_one_hot) @ w_boot
    am_f = (ops["am"].ravel()[:, None] + ((l0_m * e1_m) @ u_one_hot) @ w_boot).reshape(K, J, n_boot)
    bm_f = (ops["bm"].ravel()[:, None] + ((l1_m * e1_m) @ u_one_hot) @ w_boot).reshape(K, J, n_boot)

    exceed = np.zeros((6, J), dtype=np.float64)
    valid = np.zeros((6, J), dtype=np.float64)
    obs_abs = np.abs(obs6)

    for j in range(J):
        ek = est_mask[:, j]
        if not ek.any():
            continue
        p0_e = np.clip(ap_b[ek], 0.0, None)  # (K_e, B)
        s0 = p0_e.sum(axis=0, keepdims=True)
        p0_fe = np.clip(ap_f[ek], 0.0, None)
        s0f = p0_fe.sum(axis=0, keepdims=True)
        ok_0 = np.isfinite(s0[0]) & (s0[0] > 0.0)
        ok_f0 = np.isfinite(s0f[0]) & (s0f[0] > 0.0)
        if not (ok_0.any() or ok_f0.any()):
            continue
        e0 = am_b[ek, j, :]
        dm = bm_b[ek, j, :]
        m0_f = am_f[ek, j, :]
        q0 = np.divide(p0_e, s0, out=np.zeros_like(p0_e), where=s0 > 0.0)
        q0f = np.divide(p0_fe, s0f, out=np.zeros_like(p0_fe), where=s0f > 0.0)

        if continuous:
            bp_e = bp_b[ek]
            bq = np.divide(
                bp_e - q0 * bp_e.sum(axis=0, keepdims=True),
                s0,
                out=np.zeros_like(bp_e),
                where=s0 > 0.0,
            )
            t_b = np.where(ok_0, np.sum(bq * e0 + q0 * dm, axis=0), np.nan)
            c_b = np.where(ok_0, np.sum(bq * m0_f, axis=0), np.nan)
            a_b = np.where(ok_f0, np.sum(q0f * dm, axis=0), np.nan)
            draws = np.vstack([t_b, c_b, a_b, a_b, c_b, np.zeros(n_boot, dtype=np.float64)])
        else:
            p1_e = np.clip(ap_b[ek] + bp_b[ek], 0.0, None)
            s1 = p1_e.sum(axis=0, keepdims=True)
            ok_01 = ok_0 & np.isfinite(s1[0]) & (s1[0] > 0.0)
            p1_fe = np.clip(ap_f[ek] + bp_f[ek], 0.0, None)
            s1f = p1_fe.sum(axis=0, keepdims=True)
            ok_f01 = ok_f0 & np.isfinite(s1f[0]) & (s1f[0] > 0.0)
            if not (ok_01.any() or ok_f01.any()):
                continue
            q1 = np.divide(p1_e, s1, out=np.zeros_like(p1_e), where=s1 > 0.0)
            q1f = np.divide(p1_fe, s1f, out=np.zeros_like(p1_fe), where=s1f > 0.0)
            dq = q1 - q0
            e1 = e0 + dm
            m1_f = m0_f + bm_f[ek, j, :]

            # Joint null for total; marginal H0_p for composition/indirect_ref;
            # marginal H0_m for activity/direct_ref; composite marginal-max for interaction_shift.
            t_b = np.where(ok_01, np.sum(q1 * e1 - q0 * e0, axis=0), np.nan)
            c_b = np.where(ok_01, np.sum(dq * 0.5 * (m1_f + m0_f), axis=0), np.nan)
            ind_b = np.where(ok_01, np.sum(dq * m0_f, axis=0), np.nan)
            a_b = np.where(ok_f01, np.sum(dm * 0.5 * (q1f + q0f), axis=0), np.nan)
            dir_b = np.where(ok_f01, np.sum(q0f * dm, axis=0), np.nan)
            dq_obs = (ops["q1"][ek, j] - ops["q0"][ek, j])[:, None]
            bm_obs = ops["bm"][ek, j][:, None]
            int_h0p = np.where(ok_01, np.sum(dq * (bm_obs + dm), axis=0), np.nan)
            int_h0m = np.where(ok_01, np.sum((dq_obs + dq) * dm, axis=0), np.nan)
            draws = np.vstack([t_b, c_b, a_b, dir_b, ind_b, int_h0p])

        abs_d = np.abs(draws)
        for ci in range(6):
            if not np.isfinite(obs_abs[ci, j]):
                continue
            if ci == 5 and not continuous:
                # Composite-null max p-value over H0_p (Delta q = 0) and H0_m (Delta m = 0).
                ok_p = np.isfinite(int_h0p)
                ok_m = np.isfinite(int_h0m)
                p_list = []
                if ok_p.any():
                    ex_p = float(np.sum(np.abs(int_h0p[ok_p]) >= obs_abs[5, j] - 1e-12))
                    p_list.append((ex_p + 1.0) / (float(np.sum(ok_p)) + 1.0))
                if ok_m.any():
                    ex_m = float(np.sum(np.abs(int_h0m[ok_m]) >= obs_abs[5, j] - 1e-12))
                    p_list.append((ex_m + 1.0) / (float(np.sum(ok_m)) + 1.0))
                if p_list:
                    # Encode exact max p-value into exceed/valid ratio.
                    p_max = max(p_list)
                    valid[5, j] = float(n_boot)
                    exceed[5, j] = max(0.0, p_max * (n_boot + 1.0) - 1.0)
                continue
            ok_c = np.isfinite(abs_d[ci])
            if ok_c.any():
                exceed[ci, j] = float(np.sum(abs_d[ci, ok_c] >= obs_abs[ci, j] - 1e-12))
                valid[ci, j] = float(np.sum(ok_c))

    with np.errstate(invalid="ignore", divide="ignore"):
        pval = np.where(valid > 0.0, (exceed + 1.0) / (valid + 1.0), np.nan)
    return pval, method


def _clr(n):
    x = np.log(n + 0.5)
    return x - x.mean(axis=1, keepdims=True)


def _resolve_exposure(
    d_levels: np.ndarray,
    groups,
    *,
    reference=None,
    contrast_groups=None,
    exposure_type: str = "auto",
):
    """Resolve binary, multi-group subset, or continuous numeric exposure vector."""
    if exposure_type not in ("auto", "binary", "continuous"):
        raise ValueError("exposure_type must be 'auto', 'binary', or 'continuous'")

    if isinstance(groups, pd.Series):
        raw_vals = [groups[d] for d in d_levels]
    elif isinstance(groups, dict):
        raw_vals = [groups[d] for d in d_levels]
    else:
        arr = np.asarray(groups)
        if len(arr) != len(d_levels):
            raise ValueError("groups must align with donor levels")
        raw_vals = list(arr)

    keep_mask = np.ones(len(d_levels), dtype=bool)
    if contrast_groups is not None:
        cg = tuple(str(v) for v in contrast_groups)
        if len(cg) != 2 or cg[0] == cg[1]:
            raise ValueError("contrast_groups must name two distinct group levels")
        str_vals = np.array([str(v) for v in raw_vals])
        keep_mask = np.isin(str_vals, cg)
        if not set(cg).issubset(set(str_vals[keep_mask])):
            raise ValueError(f"contrast_groups {cg} not both present in donors")
        ref, other = cg[0], cg[1]
        g = (str_vals[keep_mask] == other).astype(np.float64)
        return keep_mask, g, False, ref, other

    # Detect continuous numeric exposure when exposure_type='continuous' or numeric with >2 values.
    is_numeric = False
    if exposure_type != "binary":
        try:
            num_arr = np.array([float(v) for v in raw_vals], dtype=np.float64)
            not_bool = not all(isinstance(v, (bool, np.bool_)) for v in raw_vals)
            is_numeric = not_bool and np.isfinite(num_arr).all()
        except (TypeError, ValueError):
            is_numeric = False

    if exposure_type == "continuous" or (is_numeric and len(np.unique(num_arr)) > 2):
        if not is_numeric:
            raise ValueError("continuous exposure requires finite numeric values")
        if np.ptp(num_arr) <= 0.0:
            raise ValueError("continuous exposure must vary across donors")
        g = num_arr - float(np.mean(num_arr))
        return keep_mask, g, True, None, None

    lab = np.array([str(v) for v in raw_vals])
    levels = sorted(set(lab))
    if len(levels) != 2:
        raise ValueError(
            "contrast needs exactly two groups (or pass contrast_groups=(ref, alt) "
            "or a continuous numeric exposure)"
        )
    ref = levels[0] if reference is None else str(reference)
    if ref not in levels:
        raise ValueError("reference is not a group label")
    other = next(lv for lv in levels if lv != ref)
    g = (lab == other).astype(np.float64)
    return keep_mask, g, False, ref, other


def contrast(
    scores,
    donors,
    identities,
    groups,
    *,
    subjects=None,
    covariates=None,
    names=None,
    min_cells=2,
    identity_levels=None,
    reference=None,
    contrast_groups=None,
    exposure_type: str = "auto",
    coarse=None,
    resolution_tolerance=0.10,
    precision_weights: bool = True,
    n_permutations=999,
    seed=0,
):
    """Split a two-group or continuous exposure effect into composition, activity, and interaction.

    Fits leak-free DerSimonian–Laird WLS (independent donors) or exact 1-random-intercept
    Woodbury GLS ``(1|subject)`` with closed-form Satterthwaite degrees of freedom
    (repeated measures), and computes zero-fill-free Shapley + Kitagawa–Oaxaca 3-way
    splits plus exact ``bulk_shift = total + pairing_cov_shift`` closure with
    subject-clustered jackknife SEs and marginal-null Rademacher/Webb wild-cluster
    bootstrap inference.

    Parameters
    ----------
    scores
        2-D array or DataFrame of shape ``(n_cells, n_programmes)`` of cell scores.
    donors
        Sample or donor identifier for each cell.
    identities
        Disjoint cell-identity label for each cell.
    groups
        Donor-level binary group labels or continuous numeric exposure values, passed as
        a donor-indexed ``pandas.Series``, a ``dict`` mapping ``donor -> value``, or a
        1-D sequence aligned to sorted donor levels.
    subjects
        Optional biological subject mapping (donor-indexed Series, dict, or sequence)
        when ``donors`` holds repeated visits per subject.
    covariates
        Optional donor-indexed ``pandas.DataFrame`` (or dict) of nuisance covariates
        adjusted in WLS/GLS.
    names
        Optional unique programme names.
    min_cells
        Minimum cells per ``(donor, identity)`` required for inclusion (default ``2``).
    identity_levels
        Optional explicit ordered identity levels.
    reference
        Optional reference group level (for binary contrasts).
    contrast_groups
        Optional ``(ref, alt)`` tuple selecting two levels when ``groups`` has >2 levels.
    exposure_type
        ``"auto"`` (default), ``"binary"``, or ``"continuous"``.
    coarse
        Optional mapping ``{fine_label: coarse_label}`` triggering an annotation-granularity
        sensitivity row (``resolution == "coarse"``).
    resolution_tolerance
        Threshold on ``|delta composition_share|`` for setting ``resolution_flag=True``
        (default ``0.10``).
    precision_weights
        If ``True`` (default), weight identities using leak-free null-model
        DerSimonian–Laird precision weights.
    n_permutations
        Number of wild-cluster bootstrap draws (default ``999``).
    seed
        Random seed for deterministic bootstrap draws.

    Returns
    -------
    Contrast
        Result container with ``split``, ``composition``, ``shift``, ``adjusted``, and
        ``diagnostics``.
    """
    d_levels, k_levels, n, m, v = aggregate_donor_moments(
        scores, donors, identities, identity_levels=identity_levels
    )
    return contrast_tables(
        d_levels,
        k_levels,
        n,
        m,
        groups,
        m_var=v,
        subjects=subjects,
        covariates=covariates,
        names=names,
        min_cells=min_cells,
        reference=reference,
        contrast_groups=contrast_groups,
        exposure_type=exposure_type,
        coarse=coarse,
        resolution_tolerance=resolution_tolerance,
        precision_weights=precision_weights,
        n_permutations=n_permutations,
        seed=seed,
    )


def contrast_tables(
    d_levels,
    k_levels,
    n,
    m,
    groups,
    *,
    m_var=None,
    subjects=None,
    covariates=None,
    names=None,
    min_cells=2,
    reference=None,
    contrast_groups=None,
    exposure_type: str = "auto",
    coarse=None,
    resolution_tolerance=0.10,
    precision_weights: bool = True,
    n_permutations=999,
    seed=0,
):
    """contrast() from donor x identity cell counts ``n`` and mean scores ``m`` (D, K, J)."""
    d_levels = np.asarray(d_levels).astype(str)
    k_levels = np.asarray(k_levels).astype(str)
    n = np.asarray(n, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    if m_var is not None:
        m_var = np.asarray(m_var, dtype=np.float64)
    J = m.shape[2]
    names = [f"P{j + 1}" for j in range(J)] if names is None else list(names)

    keep_d, g, is_cont, ref, other = _resolve_exposure(
        d_levels,
        groups,
        reference=reference,
        contrast_groups=contrast_groups,
        exposure_type=exposure_type,
    )
    if not keep_d.all():
        d_levels = d_levels[keep_d]
        n = n[keep_d]
        m = m[keep_d]
        if m_var is not None:
            m_var = m_var[keep_d]
        if subjects is not None and not isinstance(subjects, (dict, pd.Series)):
            subjects = np.asarray(subjects)[keep_d]

    D, K = n.shape
    x, design_names = _design(
        g, covariates, d_levels, exposure_name="exposure" if is_cont else "group"
    )
    z_null = x[:, [0, *range(2, x.shape[1])]]
    p = n / n.sum(axis=1, keepdims=True)
    m_raw = m
    m = np.where(n[:, :, None] >= min_cells, m, np.nan)

    subj_arr = None
    paired_subjects = set()
    use_lmm = False
    if subjects is not None:
        smap = subjects.to_dict() if isinstance(subjects, pd.Series) else subjects
        if isinstance(smap, dict):
            subj_arr = np.array([str(smap[d]) for d in d_levels])
        else:
            subj_arr = np.asarray(subjects).astype(str)
            if len(subj_arr) != D:
                raise ValueError("subjects must align with sample levels")
        use_lmm = len(np.unique(subj_arr)) < D
        if use_lmm:
            for su in np.unique(subj_arr):
                if np.ptp(g[subj_arr == su]) > 1e-12:
                    paired_subjects.add(str(su))

    if precision_weights:
        n_tot = np.maximum(n.sum(axis=1, keepdims=True), 1.0)
        sv_p = np.clip(p * (1.0 - p), 1e-6, None) / n_tot
        w_p = _dl_weights(z_null, p, sv_p, subjects=subj_arr if use_lmm else None)
        if m_var is not None:
            n_3 = n[:, :, None]
            valid_v = (n_3 >= max(min_cells, 2)) & np.isfinite(m_var) & (m_var >= 0.0)
            s2_cell = np.where(valid_v, m_var * n_3, 0.0)
            df_cell = np.where(valid_v, n_3 - 1.0, 0.0)
            tot_df = df_cell.sum(axis=0, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                s2_pool = np.where(
                    tot_df > 0.0, (df_cell * s2_cell).sum(axis=0, keepdims=True) / tot_df, 0.0
                )
            nu0 = 4.0
            s2_shrunk = np.where(
                valid_v,
                (df_cell * s2_cell + nu0 * s2_pool) / np.maximum(df_cell + nu0, 1.0),
                np.nan,
            )
            sv_m = np.where(valid_v, s2_shrunk / np.maximum(n_3, 1.0), np.nan)
        else:
            inv_n = np.where(n >= min_cells, 1.0 / np.maximum(n, 1.0), np.nan)
            sv_m = np.broadcast_to(inv_n[:, :, None], m.shape)
        w_m = _dl_weights(
            z_null,
            m.reshape(D, K * J),
            sv_m.reshape(D, K * J),
            subjects=subj_arr if use_lmm else None,
        ).reshape(D, K, J)
        sv_clr = 1.0 / (n + 0.5)
        w_clr = _dl_weights(z_null, _clr(n), sv_clr, subjects=subj_arr if use_lmm else None)
    else:
        w_p = None
        w_m = None
        w_clr = None
        sv_m = None

    comp6, est_mask, excluded_mass, neg_extrap, q0_adj, q1_adj, m0_adj, m1_adj, ops = _split(
        p,
        m,
        x,
        w_p=w_p,
        w_m=w_m,
        subjects=subj_arr,
        continuous=is_cont,
        return_ops=True,
    )
    total, comp, act, direct_ref, indirect_ref, interaction_shift = comp6
    bulk_shift = _bulk_shift(
        n,
        m,
        est_mask,
        x,
        subjects=subj_arr if use_lmm else None,
        sv_m=sv_m if precision_weights else None,
        min_cells=min_cells,
    )
    pairing_cov_shift = bulk_shift - total

    est_all = est_mask.all(axis=1)
    exc_any = ~est_all
    estimable_ids = k_levels[est_all].tolist()
    excluded_ids = k_levels[exc_any].tolist()
    warnings: list[str] = []
    if excluded_ids:
        warnings.append(
            f"Excluded {len(excluded_ids)} non-estimable identity(ies) from contrast split "
            f"({', '.join(excluded_ids)}); max excluded fraction mass = {excluded_mass:.3f}. "
            "Remaining fractions were renormalised (no zero-filling)."
        )
    if excluded_mass > 0.25:
        warnings.append(
            f"High excluded fraction mass ({excluded_mass:.1%} > 25%) in contrast split; "
            "interpret renormalised composition/activity split with caution or reduce collinear "
            "covariates."
        )
    if neg_extrap:
        warnings.append(
            "Covariate-adjusted identity fraction prediction went negative for at least one "
            "identity and was clipped to 0 before simplex renormalisation."
        )

    # Leave-one-subject-out (or leave-one-donor-out) jackknife over all split terms + closure.
    if use_lmm and subj_arr is not None:
        uniq_u, cluster_inv = np.unique(subj_arr, return_inverse=True)
        n_clusters = len(uniq_u)
        if n_clusters >= 2:
            loo_rows = []
            loo_bulk_rows = []
            for su in uniq_u:
                km = subj_arr != su
                c_i, em_i, *_ = _split(
                    p[km],
                    m[km],
                    x[km],
                    w_p=None if w_p is None else w_p[km],
                    w_m=None if w_m is None else w_m[km],
                    subjects=subj_arr[km],
                    continuous=is_cont,
                    return_info=True,
                )
                loo_rows.append(c_i)
                loo_bulk_rows.append(
                    _bulk_shift(
                        n[km],
                        m[km],
                        em_i,
                        x[km],
                        subjects=subj_arr[km],
                        sv_m=None if (not precision_weights or sv_m is None) else sv_m[km],
                        min_cells=min_cells,
                    )
                )
            loo = np.stack(loo_rows, axis=0)  # (U, 6, J)
            loo_bulk = np.stack(loo_bulk_rows, axis=0)  # (U, J)
        else:
            loo = np.full((0, 6, J), np.nan, dtype=np.float64)
            loo_bulk = np.full((0, J), np.nan, dtype=np.float64)
    else:
        cluster_inv = np.arange(D)
        n_clusters = D
        row_idx = np.arange(D)
        loo_rows = []
        loo_bulk_rows = []
        for i in range(D):
            km = row_idx != i
            c_i, em_i, *_ = _split(
                p[km],
                m[km],
                x[km],
                w_p=None if w_p is None else w_p[km],
                w_m=None if w_m is None else w_m[km],
                continuous=is_cont,
                return_info=True,
            )
            loo_rows.append(c_i)
            loo_bulk_rows.append(
                _bulk_shift(
                    n[km],
                    m[km],
                    em_i,
                    x[km],
                    sv_m=None if (not precision_weights or sv_m is None) else sv_m[km],
                    min_cells=min_cells,
                )
            )
        loo = np.stack(loo_rows, axis=0)  # (D, 6, J)
        loo_bulk = np.stack(loo_bulk_rows, axis=0)  # (D, J)

    def _jk(v):
        ok = np.isfinite(v)
        k_cnt = ok.sum(axis=0)
        out = np.full(v.shape[1:], np.nan, dtype=np.float64)
        for idx in np.ndindex(v.shape[1:]):
            if k_cnt[idx] >= 2:
                vals = v[(ok[(slice(None),) + idx],) + idx]
                out[idx] = np.sqrt(k_cnt[idx] - 1.0) * float(vals.std(ddof=0))
        return out

    with np.errstate(invalid="ignore", divide="ignore"):
        se = _jk(loo)  # (6, J)
        bulk_se = _jk(loo_bulk)
        pairing_cov_se = _jk(loo_bulk - loo[:, 0])
        share_loo = loo[:, 1] / loo[:, 0]
        share = comp / total
        share_se = _jk(share_loo)
        interaction_share = interaction_shift / total

    # Vectorized marginal-null wild-cluster GEMM bootstrap p-values for all 6 terms.
    pval, boot_method = _wild_cluster_pvals(
        comp6,
        est_mask,
        ops,
        cluster_inv,
        n_clusters,
        continuous=is_cont,
        n_boot=int(n_permutations),
        seed=int(seed),
    )

    split = pd.DataFrame(
        {
            "programme": names,
            "resolution": "identity",
            "bulk_shift": bulk_shift,
            "bulk_shift_se": bulk_se,
            "pairing_cov_shift": pairing_cov_shift,
            "pairing_cov_shift_se": pairing_cov_se,
            "total": total,
            "total_se": se[0],
            "total_p": pval[0],
            "total_fdr": bh_fdr(pval[0]),
            "composition": comp,
            "composition_se": se[1],
            "composition_p": pval[1],
            "composition_fdr": bh_fdr(pval[1]),
            "activity": act,
            "activity_se": se[2],
            "activity_p": pval[2],
            "activity_fdr": bh_fdr(pval[2]),
            "direct_ref": direct_ref,
            "direct_ref_se": se[3],
            "direct_ref_p": pval[3],
            "direct_ref_fdr": bh_fdr(pval[3]),
            "indirect_ref": indirect_ref,
            "indirect_ref_se": se[4],
            "indirect_ref_p": pval[4],
            "indirect_ref_fdr": bh_fdr(pval[4]),
            "interaction_shift": interaction_shift,
            "interaction_shift_se": se[5],
            "interaction_shift_p": pval[5],
            "interaction_shift_fdr": bh_fdr(pval[5]),
            "interaction_share": interaction_share,
            "composition_share": share,
            "composition_share_se": share_se,
            "share_defined": np.isfinite(total) & np.isfinite(se[0]) & (np.abs(total) > 2 * se[0]),
            "n_estimable_identities": est_mask.sum(axis=0).astype(int),
            "excluded_fraction_mass": float(excluded_mass),
        }
    )

    # CLR abundance shift/slope per identity.
    if use_lmm:
        b, s, _, dof = _lmm_gls(x, _clr(n), subj_arr, w=w_clr)
    else:
        b, s, _, dof = _ols(x, _clr(n), w=w_clr)
    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = b / s
    pv = 2 * sps.t.sf(np.abs(t_stat), dof)
    if is_cont:
        composition = pd.DataFrame(
            {
                "identity": k_levels,
                "mean_fraction": p.mean(axis=0),
                "clr_shift": b,
                "se": s,
                "dof": dof,
                "p": pv,
                "fdr": bh_fdr(pv),
            }
        )
    else:
        composition = pd.DataFrame(
            {
                "identity": k_levels,
                "mean_fraction_" + ref: (p[g == 0]).mean(0),
                "mean_fraction_" + other: (p[g == 1]).mean(0),
                "clr_shift": b,
                "se": s,
                "dof": dof,
                "p": pv,
                "fdr": bh_fdr(pv),
            }
        )

    # Programme shift/slope per identity.
    wm_flat = None if w_m is None else w_m.reshape(D, -1)
    if use_lmm:
        b, s, _, dof = _lmm_gls(x, m.reshape(D, -1), subj_arr, w=wm_flat)
    else:
        b, s, _, dof = _ols(x, m.reshape(D, -1), w=wm_flat)
    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = b / s
    pv = 2 * sps.t.sf(np.abs(t_stat), dof)
    kk, jj = np.meshgrid(np.arange(len(k_levels)), np.arange(J), indexing="ij")
    shift = pd.DataFrame(
        {
            "identity": k_levels[kk.ravel()],
            "programme": np.array(names)[jj.ravel()],
            "shift": b,
            "se": s,
            "dof": dof,
            "p": pv,
            "fdr": bh_fdr(pv),
            "n_donors": np.isfinite(m.reshape(D, -1)).sum(0),
        }
    )

    adj_rows = []
    for ki, ident in enumerate(k_levels):
        for ji, prog in enumerate(names):
            if est_mask[ki, ji]:
                q0i, q1i = float(q0_adj[ki, ji]), float(q1_adj[ki, ji])
                m0i, m1i = float(m0_adj[ki, ji]), float(m1_adj[ki, ji])
                if is_cont:
                    c_contrib = (q1i - q0i) * m0i
                    a_contrib = q0i * (m1i - m0i)
                else:
                    c_contrib = (q1i - q0i) * 0.5 * (m1i + m0i)
                    a_contrib = (m1i - m0i) * 0.5 * (q1i + q0i)
                adj_rows.append(
                    {
                        "programme": prog,
                        "identity": str(ident),
                        "q_ref": q0i,
                        "q_alt": q1i,
                        "m_ref": m0i,
                        "m_alt": m1i,
                        "shapley_composition_contrib": c_contrib,
                        "shapley_activity_contrib": a_contrib,
                    }
                )
    adjusted = pd.DataFrame(adj_rows)

    diagnostics = {
        "exposure_type": "continuous" if is_cont else "binary",
        "groups": (
            {"n_donors": int(D)}
            if is_cont
            else {ref: int((g == 0).sum()), other: int((g == 1).sum())}
        ),
        "reference": ref,
        "design": design_names,
        "model": "lmm_random_intercept" if use_lmm else ("wls" if precision_weights else "ols"),
        "inference": boot_method,
        "n_subjects": int(n_clusters),
        "paired_donors": int(len(paired_subjects)),
        "precision_weights": bool(precision_weights),
        "n_permutations": int(n_permutations),
        "permutation_blocks": 1,
        "min_cells": int(min_cells),
        "estimable_identities": estimable_ids,
        "excluded_identities": excluded_ids,
        "excluded_fraction_mass": excluded_mass,
        "negative_extrapolated_fractions": bool(neg_extrap),
        "warnings": warnings,
    }

    if coarse is not None:
        coarse = coarse.to_dict() if isinstance(coarse, pd.Series) else dict(coarse)
        c_levels = np.array(sorted({str(coarse[k]) for k in k_levels}))
        idx = pd.Index(c_levels).get_indexer([str(coarse[k]) for k in k_levels])
        nc = np.zeros((D, len(c_levels)), dtype=np.float64)
        sc = np.zeros((D, len(c_levels), J), dtype=np.float64)
        for k, c_i in enumerate(idx):
            has_cells = n[:, k, None] > 0
            nc[:, c_i] += n[:, k]
            sc[:, c_i] += np.where(has_cells, n[:, k, None] * m_raw[:, k], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mc = sc / nc[:, :, None]
        mc = np.where(nc[:, :, None] >= min_cells, mc, np.nan)
        pc = nc / nc.sum(axis=1, keepdims=True)
        if precision_weights:
            n_tot_c = np.maximum(nc.sum(axis=1, keepdims=True), 1.0)
            w_pc = _dl_weights(
                z_null,
                pc,
                np.clip(pc * (1.0 - pc), 1e-6, None) / n_tot_c,
                subjects=subj_arr if use_lmm else None,
            )
            inv_nc = np.where(nc >= min_cells, 1.0 / np.maximum(nc, 1.0), np.nan)
            sv_mc = np.broadcast_to(inv_nc[:, :, None], mc.shape)
            w_mc = _dl_weights(
                z_null,
                mc.reshape(D, -1),
                sv_mc.reshape(D, -1),
                subjects=subj_arr if use_lmm else None,
            ).reshape(mc.shape)
        else:
            w_pc = None
            w_mc = None
        comp6_c, est_mask_c, exc_mass_c, *_ = _split(
            pc, mc, x, w_p=w_pc, w_m=w_mc, subjects=subj_arr, continuous=is_cont, return_info=True
        )
        tc, cc, ac, direct_c, indirect_c, interaction_c = comp6_c
        bulk_c = _bulk_shift(
            nc,
            mc,
            est_mask_c,
            x,
            subjects=subj_arr if use_lmm else None,
            sv_m=sv_mc if precision_weights else None,
            min_cells=min_cells,
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            coarse_share = cc / tc
            interaction_share_c = interaction_c / tc
        extra = pd.DataFrame(
            {
                "programme": names,
                "resolution": "coarse",
                "bulk_shift": bulk_c,
                "pairing_cov_shift": bulk_c - tc,
                "total": tc,
                "composition": cc,
                "activity": ac,
                "direct_ref": direct_c,
                "indirect_ref": indirect_c,
                "interaction_shift": interaction_c,
                "interaction_share": interaction_share_c,
                "composition_share": coarse_share,
                "n_estimable_identities": est_mask_c.sum(axis=0).astype(int),
                "excluded_fraction_mass": float(exc_mass_c),
            }
        )
        split["resolution_shift"] = coarse_share - share
        split["resolution_flag"] = (np.abs(coarse_share - share) > resolution_tolerance) & (
            split.share_defined.to_numpy()
        )
        split = pd.concat([split, extra], ignore_index=True)
        diagnostics["coarse_levels"] = list(c_levels)

    return Contrast(
        split=split,
        composition=composition,
        shift=shift,
        diagnostics=diagnostics,
        adjusted=adjusted,
    )
