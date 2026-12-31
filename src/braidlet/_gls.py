"""Vectorized OLS/WLS and 1-random-intercept GLS ``(1|subject)`` primitives."""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def _group_masks(ok_mat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group columns sharing an identical boolean observation mask (<= K groups)."""
    if ok_mat.shape[1] == 0:
        return []
    uniq_masks, inv = np.unique(ok_mat.T, axis=0, return_inverse=True)
    return [(uniq_masks[m], np.flatnonzero(inv == m)) for m in range(len(uniq_masks))]


def _dl_weights(z_null: np.ndarray, y: np.ndarray, samp_var: np.ndarray, *, subjects=None):
    """Leak-free DerSimonian-Laird precision weights from null-model residuals ``Z``.

    Estimates residual variance strictly from nuisance columns ``z_null`` (excluding
    exposure) so weights remain invariant under wild-cluster bootstrap draws.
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
    """Solve symmetric PSD ``A beta = b`` with diagonal equilibration; returns ``(beta, A^-1)``."""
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
    """Vectorized OLS/WLS grouped by shared observation masks."""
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
            l_mat = xtx_inv @ xo.T
            betas = l_mat @ yo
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
            betas = np.einsum("cij,cj->ci", inv_xtwx, xtwy)
            b0[cols] = betas[:, 0]
            b1[cols] = betas[:, 1]
            dof[cols] = df
            if need_se or return_ops:
                resid = yo - xo @ betas.T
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
                        g0 = np.linalg.solve(ztwz, ztwy[:, :, None])[:, :, 0]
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


def _lmm_gls(x, y, subjects, w=None, *, need_se: bool = True, return_ops: bool = False):
    """Unified 1-random-intercept GLS ``(1|subject)`` via Woodbury + Satterthwaite df."""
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
                ratio_u = (alpha / w_sum)[inv_u]
                c0, c1 = a_inv[:, 0], a_inv[:, 1]
                l0_j = wo * ((xt @ c0) + ratio_u * (xbar_u[inv_u] @ c0))
                l1_j = wo * ((xt @ c1) + ratio_u * (xbar_u[inv_u] @ c1))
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


def _resolve_exposure(
    d_levels: np.ndarray,
    groups,
    *,
    reference=None,
    contrast_groups=None,
    exposure_type: str = "auto",
):
    """Resolve binary, multi-group subset, or continuous numeric exposure vector (NaN-safe)."""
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

    valid_mask = np.array([not pd.isna(v) for v in raw_vals], dtype=bool)
    if int(valid_mask.sum()) < 2:
        raise ValueError("Fewer than 2 non-missing exposure observations")

    valid_vals = [v for v, ok in zip(raw_vals, valid_mask, strict=True) if ok]
    if contrast_groups is not None:
        cg = tuple(str(v) for v in contrast_groups)
        if len(cg) != 2 or cg[0] == cg[1]:
            raise ValueError("contrast_groups must name two distinct group levels")
        str_all = np.array(["" if pd.isna(v) else str(v) for v in raw_vals])
        keep_mask = valid_mask & np.isin(str_all, cg)
        if not set(cg).issubset(set(str_all[keep_mask])):
            raise ValueError(f"contrast_groups {cg} not both present in donors")
        ref, other = cg[0], cg[1]
        g = (str_all[keep_mask] == other).astype(np.float64)
        return keep_mask, g, False, ref, other

    is_numeric = False
    if exposure_type != "binary":
        try:
            num_arr = np.array([float(v) for v in valid_vals], dtype=np.float64)
            not_bool = not all(isinstance(v, (bool, np.bool_)) for v in valid_vals)
            is_numeric = not_bool and np.isfinite(num_arr).all()
        except (TypeError, ValueError):
            is_numeric = False

    if exposure_type == "continuous" or (is_numeric and len(np.unique(num_arr)) > 2):
        if not is_numeric:
            raise ValueError("continuous exposure requires finite numeric values")
        if np.ptp(num_arr) <= 0.0:
            raise ValueError("continuous exposure must vary across donors")
        g = num_arr - float(np.mean(num_arr))
        return valid_mask, g, True, None, None

    lab = np.array([str(v) for v in valid_vals])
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
    return valid_mask, g, False, ref, other
