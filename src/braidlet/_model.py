"""Unified Tree-Structured Bilinear Hierarchical Mixed Model (braidlet v1.0).

Implements the mathematically unified, strictly identifiable engine from the v1.0 panel
and blind-spots audit specs (B1-B11, Spec 1-3):
  - ``fit_tln_tree``: Node-wise Tree-Logistic-Normal (orthonormal ILR Laplace-EM with
    standardized continuous ridge, O(m d^3) block-Woodbury grouped E-step for (1|donor)
    and (1|batch) Law-of-Total-Variance BLUP residualization, Louis observed-information
    H_obs, permutation-invariant eigenspace cubature + exact Jacobian, and K=1 guard).
  - ``tree_bp_solve`` / ``tree_bp_solve_grouped`` / ``fit_activity_tree``: Exact O(L)
    scalar and O(M m^3) matrix tree belief propagation + rank-1/rank-m Woodbury
    Global/Branch/Leaf EM with Chung barrier, co-observation guard, active-lineage
    N_eff >= 2.2 global-axis gate, longitudinal (1|donor) log(U) BIC, and REML (1|batch)
    Law-of-Total-Variance BLUP residualization.
  - ``decompose_full_posterior`` / ``fit_stratum_variance_batch``: Self-consistent full
    L x L posterior variance closure V_obs = C + A + I + Delta conserved across every
    antichain tier, exact 4-term multi-tier transfers, cached TLN + LOO folds across R
    features, and batch_mode="adjust"|"unadjusted".
  - ``fit_tree_contrast``: Zero-leakage univariate Z-fitted GLS on adaptive tree
    frontier F with P::other residual pooling (100% tissue mass, root forbidden,
    unique biological donor support, aligned df guard), Louis EM score wild-cluster
    bootstrap (Rademacher / Webb-6), and bottom-up cascading binary/continuous
    telescoping with direct_gls_parent_shift and parent_pairing_gap.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize as spo
from scipy import stats as sps

from ._audit import (
    AnnotationAuditResult,
    annotate_telescoping_qc,
    annotation_audit,
)
from ._core import bh_fdr
from ._gls import (
    _WEBB6,
    _design,
    _dl_weights,
    _lmm_gls,
    _ols,
    _prune_design_cols,
    _resolve_exposure,
)
from ._stream import ROOT_NAME, CellTypeTree, SufficientStats, compute_level1_variance

__all__ = [
    "ActivityTreeFit",
    "AnnotationAuditResult",
    "TLNNodeFit",
    "TLNTreeFit",
    "TreeBPResult",
    "TreeContrastResult",
    "aggregate_tier_posteriors",
    "annotate_telescoping_qc",
    "annotation_audit",
    "decompose_full_posterior",
    "fit_activity_tree",
    "fit_stratum_variance",
    "fit_stratum_variance_batch",
    "fit_tln_node",
    "fit_tln_tree",
    "fit_tree_contrast",
    "raw_bulk_variance_diagnostic",
    "tln_gcomp_proportions",
    "tln_subtree_moments",
    "tree_bp_full_cov",
    "tree_bp_grouped_full_cov",
    "tree_bp_solve",
    "tree_bp_solve_grouped",
]

TLN_RIDGE_B = 1.0 / 25.0  # weak N(0, 5^2) prior on standardized non-intercept ILR fixed effects
TLN_SHRINK_KAPPA = 2.0  # rotationally invariant isotropic shrinkage pseudo-df
TLN_SIGMA_FLOOR = 1e-4
CHUNG_ETA = 0.5  # boundary-avoiding Inv-Gamma barrier strength preventing tau_c^2 -> 0
DELTA_ATTEN_FLOOR = 0.20
GLOBAL_MIN_NEFF_TOP = 2.2
GLOBAL_MIN_TOP_SHARE = 0.05
MIN_COOBS_DONORS = 3


# Softmax & permutation-invariant eigenspace cubature --------------------------
def _softmax(eta: np.ndarray) -> np.ndarray:
    shifted = eta - eta.max(axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / ex.sum(axis=-1, keepdims=True)


def _node_softmax_moments(
    theta_hat: np.ndarray,
    v_theta: np.ndarray,
    q_basis: np.ndarray,
    *,
    kappa: float = 2.0,
    return_jacobian: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact order-3 permutation-invariant simplex moments ``(w_hat, V_w[, J_w])``.

    Evaluates ``softmax(Q @ theta)`` at ``2d + 1`` strictly positive-weight sigma points
    along eigenvectors of ``V_theta`` (sign-symmetric, zero RNG, invariant to leaf order).
    When ``return_jacobian=True``, also returns the exact analytical Jacobian
    ``dw_hat / d(theta_hat)`` of shape ``(S, b, d)`` whose columns sum identically to 0.
    """
    s_n, d = theta_hat.shape
    w0 = kappa / (d + kappa)
    wj = 1.0 / (2.0 * (d + kappa))
    radius = np.sqrt(d + kappa)

    eigvals, eigvecs = np.linalg.eigh(0.5 * (v_theta + np.swapaxes(v_theta, -1, -2)))
    eigvals = np.maximum(eigvals, 0.0)
    scaled_vecs = eigvecs * (radius * np.sqrt(eigvals))[:, None, :]  # (S, d, d)

    pts = np.empty((s_n, 2 * d + 1, d), dtype=np.float64)
    pts[:, 0, :] = theta_hat
    for j in range(d):
        pts[:, 1 + 2 * j, :] = theta_hat + scaled_vecs[:, :, j]
        pts[:, 2 + 2 * j, :] = theta_hat - scaled_vecs[:, :, j]

    eta = np.einsum("smd,bd->smb", pts, q_basis)  # (S, 2d + 1, b)
    probs = _softmax(eta)
    wts = np.full(2 * d + 1, wj, dtype=np.float64)
    wts[0] = w0

    w_hat = np.einsum("m,smb->sb", wts, probs)
    diff = probs - w_hat[:, None, :]
    v_w = np.einsum("m,smb,smc->sbc", wts, diff, diff)
    if not return_jacobian:
        return w_hat, v_w
    p_q = np.einsum("smb,bd->smd", probs, q_basis)
    jac_w = np.einsum("sb,bd->sbd", w_hat, q_basis) - np.einsum("m,smb,smd->sbd", wts, probs, p_q)
    return w_hat, v_w, jac_w


def _column_scales(x: np.ndarray) -> np.ndarray:
    """Return scale factors standardizing continuous non-intercept design columns (B6)."""
    p_dim = x.shape[1]
    sc = np.ones(p_dim, dtype=np.float64)
    for j in range(1, p_dim):
        col = x[:, j]
        uniq = np.unique(col[np.isfinite(col)])
        is_binary = len(uniq) <= 2 and np.all((uniq == 0.0) | (uniq == 1.0))
        if not is_binary:
            sd = float(np.std(col))
            if sd > 1e-12:
                sc[j] = sd
    return sc


def _centered_batch_dummies(batch_codes: np.ndarray) -> np.ndarray:
    """Build centered full-rank indicator columns for small-B fixed batch adjustment."""
    uniq = np.unique(batch_codes)
    if len(uniq) < 2:
        return np.zeros((len(batch_codes), 0), dtype=np.float64)
    cols = [(batch_codes == b).astype(np.float64) for b in uniq[1:]]
    mat = np.column_stack(cols)
    return mat - mat.mean(axis=0, keepdims=True)


def _optimize_rho_1d(
    m_list: list[int], w_list: list[float], b_list: list[float], df_comp: int
) -> float:
    """Scale-invariant profiled 1D EM M-step for exchangeable ICC rho in [0, 0.92].

    Profiling out the overall variance scale factor ``alpha(rho)`` makes the objective
    strictly invariant to shrinkage/floor inflation of ``Sigma`` or ``tau_sq`` (so equal
    within- and between-group mean squares always achieve a unique global minimum at
    ``rho = 0`` instead of jumping to spurious positive ``rho``).
    """
    if not m_list or df_comp <= 0:
        return 0.0
    m_arr = np.asarray(m_list, dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    b_arr = np.asarray(b_list, dtype=np.float64)
    tot_ss = float(np.sum(w_arr + b_arr))
    if tot_ss <= 1e-12:
        return 0.0
    d_tot = float(df_comp) * float(np.sum(m_arr))

    def _neg_q_profile(rho: float) -> float:
        omr = max(1.0 - rho, 1e-6)
        omb = np.maximum(omr + m_arr * rho, 1e-6)
        logdet = float(np.sum(df_comp * (m_arr - 1.0) * np.log(omr) + df_comp * np.log(omb)))
        quad = float(np.sum(w_arr / omr + b_arr / omb))
        return logdet + d_tot * float(np.log(max(quad / d_tot, 1e-300)))

    q0 = _neg_q_profile(0.0)
    res = spo.minimize_scalar(_neg_q_profile, bounds=(0.0, 0.92), method="bounded")
    rho_hat = float(res.x) if res.success else 0.0
    return 0.0 if q0 <= _neg_q_profile(rho_hat) + 1e-10 else float(np.clip(rho_hat, 0.0, 0.92))


# Part A: Node-wise Tree-Logistic-Normal (TLN) ---------------------------------
@dataclass
class TLNNodeFit:
    """Laplace-EM fit at one internal tree node ``P`` with ``b >= 2`` children."""

    node: int
    children: np.ndarray
    q_basis: np.ndarray  # (b, d)
    beta: np.ndarray  # (p, d) in native X units
    beta_clr: np.ndarray  # (p, b) = beta @ Q^T
    beta_se_clr: np.ndarray  # (p, b) Louis H_obs^-1 sandwich SE
    sigma: np.ndarray  # (d, d)
    rho_donor: float  # scalar ICC in [0, 0.92] when longitudinal, else 0.0
    theta_hat: np.ndarray  # (S, d)
    v_theta: np.ndarray  # (S, d, d)
    w_hat: np.ndarray  # (S, b)
    v_w: np.ndarray  # (S, b, b)
    converged: bool
    n_iter: int
    rho_batch: float = 0.0
    col_scale: np.ndarray = field(default_factory=lambda: np.ones(1, dtype=np.float64))
    h_obs: np.ndarray | None = None
    donor_scores: np.ndarray | None = None
    _block_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None


@dataclass
class TLNTreeFit:
    """Full tree composition posterior: node fits plus exact leaf ``(pi_hat, V_pi)``."""

    tree: CellTypeTree
    node_fits: dict[int, TLNNodeFit]
    pi_hat: np.ndarray  # (S, L)
    v_pi: np.ndarray  # (S, L, L)
    design_cols: tuple[str, ...]


def fit_tln_node(
    counts_ch: np.ndarray,
    q_basis: np.ndarray,
    design_x: np.ndarray | None = None,
    donor_codes: np.ndarray | None = None,
    *,
    batch_codes: np.ndarray | None = None,
    batch_mode: str = "none",
    node_id: int = 0,
    children: np.ndarray | None = None,
    ridge_b: float = TLN_RIDGE_B,
    shrink_kappa: float = TLN_SHRINK_KAPPA,
    max_iter: int = 30,
    tol: float = 1e-6,
    max_newton: int = 12,
    newton_tol: float = 1e-8,
    warm_start: TLNNodeFit | None = None,
    warm_keep: np.ndarray | None = None,
    compute_se: bool = True,
) -> TLNNodeFit:
    """Fit node-wise Multinomial-Logistic-Normal on orthonormal ILR coordinates.

    Handles:
      - Standardized continuous-predictor ridge (back-transformed to native units).
      - Exact O(m d^3) block-Woodbury grouped Laplace-EM for longitudinal ``(1|donor)``
        or REML ``(1|batch)`` Law-of-Total-Variance BLUP residualization (``n_batches>=5``).
      - Centered fixed-effect batch removal when ``2 <= n_batches <= 4`` and ``adjust`` mode.
      - Louis observed-information ``H_obs`` and donor-level scores for SEs & wild-cluster boot.
    """
    n_ch = np.asarray(counts_ch, dtype=np.float64)
    s_n, b = n_ch.shape
    d = q_basis.shape[1]
    if children is None:
        children = np.arange(b, dtype=np.int64)
    if design_x is None:
        x_base = np.ones((s_n, 1), dtype=np.float64)
    else:
        x_base = np.asarray(design_x, dtype=np.float64)

    n_tot = n_ch.sum(axis=1)
    active = n_tot > 0
    n_act = int(active.sum())

    # Determine grouping & batch-adjustment strategy.
    is_long = False
    donor_groups: list[np.ndarray] = []
    if donor_codes is not None:
        dc = np.asarray(donor_codes, dtype=np.int64)
        uniq_u = np.unique(dc)
        donor_groups = [np.flatnonzero(dc == u) for u in uniq_u]
        is_long = len(uniq_u) < s_n

    batch_re_mode = False
    batch_fixed_cols = 0
    batch_groups: list[np.ndarray] = []
    x_raw = x_base
    if batch_mode == "adjust" and batch_codes is not None:
        bc = np.asarray(batch_codes, dtype=np.int64)
        uniq_b = np.unique(bc)
        n_b = len(uniq_b)
        if n_b >= 5 and not is_long:
            batch_re_mode = True
            batch_groups = [np.flatnonzero(bc == bv) for bv in uniq_b]
        elif n_b >= 2 and s_n > x_base.shape[1] + n_b:
            dum = _centered_batch_dummies(bc)
            batch_fixed_cols = dum.shape[1]
            x_raw = np.hstack([x_base, dum])

    p_dim = x_raw.shape[1]
    col_scale = _column_scales(x_raw)
    x_s = x_raw / col_scale[None, :]

    use_grouped = is_long or batch_re_mode
    groups = donor_groups if is_long else (batch_groups if batch_re_mode else [])

    if n_act == 0:
        beta = np.zeros((p_dim, d), dtype=np.float64)
        sigma = np.eye(d, dtype=np.float64) * 0.25
        theta_hat = np.zeros((s_n, d), dtype=np.float64)
        v_theta = np.broadcast_to(sigma, (s_n, d, d)).copy()
        w_hat, v_w = _node_softmax_moments(theta_hat, v_theta, q_basis)
        return TLNNodeFit(
            node=node_id,
            children=children,
            q_basis=q_basis,
            beta=beta,
            beta_clr=beta @ q_basis.T,
            beta_se_clr=np.full((p_dim, b), np.nan),
            sigma=sigma,
            rho_donor=0.0,
            rho_batch=0.0,
            theta_hat=theta_hat,
            v_theta=v_theta,
            w_hat=w_hat,
            v_w=v_w,
            converged=True,
            n_iter=0,
            col_scale=col_scale,
            h_obs=np.eye(p_dim * d, dtype=np.float64),
            donor_scores=np.zeros(
                (len(donor_groups) if donor_codes is not None else s_n, p_dim * d),
                dtype=np.float64,
            ),
        )

    # Initialise from smoothed empirical ILR coordinates or warm_start.
    if warm_start is not None and warm_start.beta.shape == (p_dim, d):
        beta_s = warm_start.beta * col_scale[:, None]
        sigma = warm_start.sigma.copy()
        rho = (
            float(warm_start.rho_donor if is_long else warm_start.rho_batch) if use_grouped else 0.0
        )
        if warm_keep is not None and warm_start.theta_hat.shape[0] == len(warm_keep):
            theta = warm_start.theta_hat[warm_keep].copy()
        elif warm_start.theta_hat.shape == (s_n, d):
            theta = warm_start.theta_hat.copy()
        else:
            theta = x_s @ beta_s
    else:
        p_init = (n_ch + 0.5) / (n_tot[:, None] + 0.5 * b)
        theta = np.log(p_init) @ q_basis
        xtx = x_s[active].T @ x_s[active]
        pen = np.eye(p_dim, dtype=np.float64) * ridge_b
        pen[0, 0] = 0.0
        beta_s = np.linalg.solve(xtx + pen, x_s[active].T @ theta[active])
        resid0 = theta[active] - x_s[active] @ beta_s
        emp = (resid0.T @ resid0) / max(n_act, 1)
        tr_avg = max(float(np.trace(emp)) / d, 0.05)
        sigma = 0.5 * emp + 0.5 * tr_avg * np.eye(d, dtype=np.float64)
        rho = 0.15 if is_long else (0.05 if batch_re_mode else 0.0)

    eye_d = np.eye(d, dtype=np.float64)
    pen_diag = np.ones(p_dim, dtype=np.float64) * ridge_b
    pen_diag[0] = 0.0
    xtx_full = x_s.T @ x_s

    v_theta = np.broadcast_to(sigma, (s_n, d, d)).copy()
    block_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
    converged = False
    n_iter = 0

    for it in range(1, max_iter + 1):
        n_iter = it
        mu = x_s @ beta_s
        sigma_sym = 0.5 * (sigma + sigma.T)
        sig_eig, sig_u = np.linalg.eigh(sigma_sym)
        sig_eig = np.maximum(sig_eig, TLN_SIGMA_FLOOR)
        sigma_inv = (sig_u * (1.0 / sig_eig)[None, :]) @ sig_u.T

        if not use_grouped or rho <= 1e-6:
            theta, v_theta = _laplace_estep_indep(
                n_ch,
                n_tot,
                active,
                mu,
                sigma_sym,
                sigma_inv,
                q_basis,
                theta,
                max_newton=max_newton,
                newton_tol=newton_tol,
            )
            e_res = theta - mu
            emp_cov = (e_res[active].T @ e_res[active] + v_theta[active].sum(axis=0)) / n_act
            block_cache = None
            x_k_x = xtx_full
            x_k_th = x_s.T @ theta
        else:
            theta, v_theta, emp_cov, rho_new, x_k_x, x_k_th, block_cache = _laplace_estep_grouped(
                n_ch,
                n_tot,
                groups,
                x_s,
                mu,
                sigma_sym,
                sigma_inv,
                rho,
                q_basis,
                theta,
                max_newton=max_newton,
                newton_tol=newton_tol,
            )
            rho = rho_new

        # Exact rotationally invariant GLS M-step for B_P in eigenbasis of Sigma_P.
        x_k_tu = x_k_th @ sig_u
        beta_u = np.empty((p_dim, d), dtype=np.float64)
        for j in range(d):
            lhs = x_k_x + np.diag(pen_diag * sig_eig[j])
            beta_u[:, j] = np.linalg.solve(lhs, x_k_tu[:, j])
        beta_new = beta_u @ sig_u.T

        # Rotationally invariant isotropic shrinkage M-step for Sigma_P.
        emp_cov = 0.5 * (emp_cov + emp_cov.T)
        tr_bar = max(float(np.trace(emp_cov)) / d, TLN_SIGMA_FLOOR)
        if batch_re_mode and tr_bar <= 5.0 * TLN_SIGMA_FLOOR:
            rho = 0.0
        sigma_new = (n_act * emp_cov + shrink_kappa * tr_bar * eye_d) / (
            n_act + shrink_kappa
        ) + TLN_SIGMA_FLOOR * eye_d

        db = float(np.max(np.abs(beta_new - beta_s)))
        ds = float(np.max(np.abs(sigma_new - sigma)))
        beta_s = beta_new
        sigma = sigma_new
        if db < tol and ds < tol:
            converged = True
            break

    # Final E-step at converged (beta_s, sigma, rho) to ensure exact H_obs & BLUP moments.
    mu = x_s @ beta_s
    sigma_sym = 0.5 * (sigma + sigma.T)
    sig_eig, sig_u = np.linalg.eigh(sigma_sym)
    sig_eig = np.maximum(sig_eig, TLN_SIGMA_FLOOR)
    sigma_inv = (sig_u * (1.0 / sig_eig)[None, :]) @ sig_u.T
    if not use_grouped or rho <= 1e-6:
        theta, v_theta = _laplace_estep_indep(
            n_ch,
            n_tot,
            active,
            mu,
            sigma_sym,
            sigma_inv,
            q_basis,
            theta,
            max_newton=max_newton,
            newton_tol=newton_tol,
        )
        block_cache = None
    else:
        theta, v_theta, _, _, _, _, block_cache = _laplace_estep_grouped(
            n_ch,
            n_tot,
            groups,
            x_s,
            mu,
            sigma_sym,
            sigma_inv,
            rho,
            q_basis,
            theta,
            max_newton=max_newton,
            newton_tol=newton_tol,
        )

    # Back-transform beta to native units.
    beta = beta_s / col_scale[:, None]
    beta_clr = beta @ q_basis.T

    # Louis observed information H_obs + donor-level scores (in scaled X coordinates).
    h_obs = None
    donor_scores = None
    beta_se_clr = np.full((p_dim, b), np.nan, dtype=np.float64)
    if compute_se:
        h_obs, donor_scores = _tln_louis_info_and_scores(
            x_s=x_s,
            theta=theta,
            v_theta=v_theta,
            beta_s=beta_s,
            sigma_inv=sigma_inv,
            pen_diag=pen_diag,
            rho=rho if is_long else 0.0,
            donor_groups=donor_groups if donor_codes is not None else None,
            block_cache=block_cache if is_long else None,
        )
        beta_se_clr = _tln_beta_se_clr_louis(
            h_obs=h_obs,
            donor_scores=donor_scores,
            col_scale=col_scale,
            q_basis=q_basis,
            s_n=s_n,
        )

    # Apply batch adjustment (B8) before computing simplex (w_hat, v_w) if requested.
    theta_out = theta
    v_theta_out = v_theta
    if batch_re_mode and rho > 1e-6 and block_cache is not None:
        theta_out = theta.copy()
        v_theta_out = v_theta.copy()
        for grp, d_blocks, w_mat, s_d in block_cache:
            m = len(grp)
            alpha_g = rho / (1.0 - rho + m * rho)
            gamma_g = rho * (1.0 - rho) / (1.0 - rho + m * rho)
            e_sum = (theta[grp] - mu[grp]).sum(axis=0)
            # Exact Law-of-Total-Variance covariance using block-Woodbury identities:
            # V_rr = D_r - D_r W D_r; sum_j V_rj = D_r - D_r W S_D; sum_{j,k} V_jk = S_D - S_D W S_D
            ws_d = w_mat @ s_d
            v_sum_all = s_d - s_d @ ws_d
            for r_i, s_idx in enumerate(grp):
                d_r = d_blocks[r_i]
                v_rr = d_r - d_r @ w_mat @ d_r
                v_row = d_r - d_r @ ws_d
                v_adj = (
                    v_rr
                    - alpha_g * (v_row + v_row.T)
                    + (alpha_g * alpha_g) * v_sum_all
                    + gamma_g * sigma_sym
                )
                theta_out[s_idx] = theta[s_idx] - alpha_g * e_sum
                v_theta_out[s_idx] = 0.5 * (v_adj + v_adj.T)
    elif batch_fixed_cols > 0:
        b_shift = x_s[:, -batch_fixed_cols:] @ beta_s[-batch_fixed_cols:, :]
        theta_out = theta - b_shift

    w_hat, v_w = _node_softmax_moments(theta_out, v_theta_out, q_basis)

    return TLNNodeFit(
        node=node_id,
        children=children,
        q_basis=q_basis,
        beta=beta,
        beta_clr=beta_clr,
        beta_se_clr=beta_se_clr,
        sigma=sigma_sym,
        rho_donor=float(rho) if is_long else 0.0,
        rho_batch=float(rho) if batch_re_mode else 0.0,
        theta_hat=theta_out,
        v_theta=v_theta_out,
        w_hat=w_hat,
        v_w=v_w,
        converged=converged,
        n_iter=n_iter,
        col_scale=col_scale,
        h_obs=h_obs,
        donor_scores=donor_scores,
        _block_cache=block_cache if is_long else None,
    )


def _laplace_estep_indep(
    n_ch: np.ndarray,
    n_tot: np.ndarray,
    active: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    sigma_inv: np.ndarray,
    q_basis: np.ndarray,
    theta_init: np.ndarray,
    *,
    max_newton: int = 12,
    newton_tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized damped Newton Laplace E-step for independent samples."""
    s_n, d = mu.shape
    theta = theta_init.copy()
    theta[~active] = mu[~active]
    v_theta = np.broadcast_to(sigma, (s_n, d, d)).copy()

    act_idx = np.flatnonzero(active)
    if len(act_idx) == 0:
        return theta, v_theta

    th = theta[act_idx].copy()
    n_a = n_ch[act_idx]
    nt_a = n_tot[act_idx]
    mu_a = mu[act_idx]

    def _log_post(t_cur: np.ndarray) -> np.ndarray:
        eta = t_cur @ q_basis.T
        mx = eta.max(axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.exp(eta - mx).sum(axis=1))
        diff = t_cur - mu_a
        quad = np.einsum("sd,de,se->s", diff, sigma_inv, diff)
        return np.einsum("sb,sb->s", n_a, eta) - nt_a * lse - 0.5 * quad

    lp_cur = _log_post(th)
    for _ in range(max_newton):
        eta = th @ q_basis.T
        w = _softmax(eta)
        grad = (n_a - nt_a[:, None] * w) @ q_basis - (th - mu_a) @ sigma_inv
        qw = np.einsum("sb,bd->sbd", w, q_basis)
        w_q = np.einsum("sb,bd->sd", w, q_basis)
        hess = (
            nt_a[:, None, None]
            * (np.einsum("bd,sbe->sde", q_basis, qw) - np.einsum("sd,se->sde", w_q, w_q))
            + sigma_inv[None, :, :]
        )
        step = np.linalg.solve(hess, grad[:, :, None])[:, :, 0]
        if float(np.max(np.abs(step))) < newton_tol:
            break
        scale = np.minimum(1.0, 2.0 / np.maximum(np.max(np.abs(step), axis=1), 1e-12))
        for _bt in range(8):
            cand = th + scale[:, None] * step
            lp_cand = _log_post(cand)
            improved = lp_cand >= lp_cur - 1e-12
            if improved.all():
                th = cand
                lp_cur = lp_cand
                break
            scale = np.where(improved, scale, 0.5 * scale)
        else:
            cand = th + scale[:, None] * step
            lp_cand = _log_post(cand)
            take = lp_cand > lp_cur
            th[take] = cand[take]
            lp_cur[take] = lp_cand[take]

    w = _softmax(th @ q_basis.T)
    qw = np.einsum("sb,bd->sbd", w, q_basis)
    w_q = np.einsum("sb,bd->sd", w, q_basis)
    hess = (
        nt_a[:, None, None]
        * (np.einsum("bd,sbe->sde", q_basis, qw) - np.einsum("sd,se->sde", w_q, w_q))
        + sigma_inv[None, :, :]
    )
    eye_b = np.broadcast_to(np.eye(d, dtype=np.float64), hess.shape)
    v_act = np.linalg.solve(hess, eye_b)
    v_act = 0.5 * (v_act + np.swapaxes(v_act, -1, -2))

    theta[act_idx] = th
    v_theta[act_idx] = v_act
    return theta, v_theta


def _laplace_estep_grouped(
    n_ch: np.ndarray,
    n_tot: np.ndarray,
    groups: list[np.ndarray],
    x_s: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    sigma_inv: np.ndarray,
    rho: float,
    q_basis: np.ndarray,
    theta_init: np.ndarray,
    *,
    max_newton: int = 10,
    newton_tol: float = 1e-7,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """Exact ``O(m d^3)`` block-Woodbury grouped Laplace E-step for ``(1|donor)`` or ``(1|batch)``.

    Exploits ``H_g = blkdiag(H_lik,r + a Sigma^-1) + c (1 1^T) kron Sigma^-1`` via exact
    rank-d Woodbury so arbitrarily large batches solve in ``O(m d^3)`` with backtracking,
    exact GLS M-step sufficient statistics, and exact 1D EM ``rho`` maximization.
    """
    s_n, d = mu.shape
    p_dim = x_s.shape[1]
    rho = float(np.clip(rho, 0.0, 0.92))
    theta = theta_init.copy()
    v_theta = np.zeros((s_n, d, d), dtype=np.float64)
    emp_total = np.zeros((d, d), dtype=np.float64)
    x_k_x = np.zeros((p_dim, p_dim), dtype=np.float64)
    x_k_th = np.zeros((p_dim, d), dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)

    m_list: list[int] = []
    w_list: list[float] = []
    b_list: list[float] = []
    block_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    a_inv = 1.0 / max(1.0 - rho, 1e-5)

    for grp in groups:
        m = len(grp)
        c_inv = -rho / (max(1.0 - rho, 1e-5) * (1.0 - rho + m * rho))
        n_g = n_ch[grp]
        nt_g = n_tot[grp]
        mu_g = mu[grp]
        th_g = theta[grp].copy()

        def _log_post_g(
            t_cur: np.ndarray,
            _ng: np.ndarray = n_g,
            _ntg: np.ndarray = nt_g,
            _mug: np.ndarray = mu_g,
            _cinv: float = c_inv,
        ) -> float:
            eta = t_cur @ q_basis.T
            mx = eta.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(eta - mx).sum(axis=1))
            ll = float(np.sum(_ng * eta) - np.sum(_ntg * lse))
            e_cur = t_cur - _mug
            e_sum = e_cur.sum(axis=0)
            q_diag = a_inv * float(np.einsum("rd,de,re->", e_cur, sigma_inv, e_cur))
            q_off = _cinv * float(e_sum @ sigma_inv @ e_sum)
            return ll - 0.5 * (q_diag + q_off)

        lp_cur = _log_post_g(th_g)
        for _ in range(max_newton):
            w = _softmax(th_g @ q_basis.T)
            e_cur = th_g - mu_g
            e_sum = e_cur.sum(axis=0)
            grad = (n_g - nt_g[:, None] * w) @ q_basis - (
                a_inv * e_cur + c_inv * e_sum[None, :]
            ) @ sigma_inv
            qw = np.einsum("rb,bd->rbd", w, q_basis)
            w_q = np.einsum("rb,bd->rd", w, q_basis)
            a_blocks = (
                nt_g[:, None, None]
                * (np.einsum("bd,rbe->rde", q_basis, qw) - np.einsum("rd,re->rde", w_q, w_q))
                + (a_inv * sigma_inv)[None, :, :]
            )
            d_blocks = np.linalg.solve(a_blocks, np.broadcast_to(eye_d, a_blocks.shape))
            z = np.einsum("rde,re->rd", d_blocks, grad)
            s_d = d_blocks.sum(axis=0)
            w_mat = c_inv * np.linalg.solve(sigma + c_inv * s_d, eye_d)
            corr = w_mat @ z.sum(axis=0)
            step = z - np.einsum("rde,e->rd", d_blocks, corr)
            max_st = float(np.max(np.abs(step)))
            if max_st < newton_tol:
                break
            sc = min(1.0, 2.0 / max(max_st, 1e-12))
            for _bt in range(8):
                cand = th_g + sc * step
                lp_cand = _log_post_g(cand)
                if lp_cand >= lp_cur - 1e-10:
                    th_g = cand
                    lp_cur = lp_cand
                    break
                sc *= 0.5
            else:
                cand = th_g + sc * step
                lp_cand = _log_post_g(cand)
                if lp_cand > lp_cur:
                    th_g = cand
                    lp_cur = lp_cand

        # Final exact block-Woodbury decomposition (D_blocks, W_mat, S_D).
        w = _softmax(th_g @ q_basis.T)
        qw = np.einsum("rb,bd->rbd", w, q_basis)
        w_q = np.einsum("rb,bd->rd", w, q_basis)
        a_blocks = (
            nt_g[:, None, None]
            * (np.einsum("bd,rbe->rde", q_basis, qw) - np.einsum("rd,re->rde", w_q, w_q))
            + (a_inv * sigma_inv)[None, :, :]
        )
        d_blocks = np.linalg.solve(a_blocks, np.broadcast_to(eye_d, a_blocks.shape))
        d_blocks = 0.5 * (d_blocks + np.swapaxes(d_blocks, -1, -2))
        s_d = d_blocks.sum(axis=0)
        w_mat = c_inv * np.linalg.solve(sigma + c_inv * s_d, eye_d)
        w_mat = 0.5 * (w_mat + w_mat.T)
        block_cache.append((grp, d_blocks, w_mat, s_d))

        theta[grp] = th_g
        e_g = th_g - mu_g
        e_sum = e_g.sum(axis=0)

        # Diagonal blocks V_rr = D_r - D_r W D_r and grand sum V_all = S_D - S_D W S_D.
        v_diag = d_blocks - np.einsum("rij,jk,rkl->ril", d_blocks, w_mat, d_blocks)
        v_diag = 0.5 * (v_diag + np.swapaxes(v_diag, -1, -2))
        v_theta[grp] = v_diag
        v_all = s_d - s_d @ w_mat @ s_d

        # Exact EM sufficient statistic for Sigma: tr_visits(K_g E[E_g E_g^T]).
        sum_ee_diag = e_g.T @ e_g + v_diag.sum(axis=0)
        sum_ee_all = np.outer(e_sum, e_sum) + v_all
        emp_total += a_inv * sum_ee_diag + c_inv * sum_ee_all

        # Exact GLS sufficient statistics X_g^T K_g X_g and X_g^T K_g theta_g.
        xg = x_s[grp]
        xg_sum = xg.sum(axis=0)
        kx_g = a_inv * xg + c_inv * xg_sum[None, :]
        x_k_x += xg.T @ kx_g
        x_k_th += kx_g.T @ th_g

        # Exact within/between standardized sums of squares for 1D EM rho M-step.
        if m >= 2:
            tr_diag = float(np.einsum("ij,ij->", sigma_inv, sum_ee_diag))
            tr_all = float(np.einsum("ij,ij->", sigma_inv, sum_ee_all))
            b_g = tr_all / m
            w_g = max(tr_diag - b_g, 0.0)
            m_list.append(m)
            w_list.append(w_g)
            b_list.append(b_g)

    emp_cov = emp_total / max(s_n, 1)
    rho_new = _optimize_rho_1d(m_list, w_list, b_list, df_comp=d)
    return theta, v_theta, emp_cov, rho_new, x_k_x, x_k_th, block_cache


def _tln_louis_info_and_scores(
    *,
    x_s: np.ndarray,
    theta: np.ndarray,
    v_theta: np.ndarray,
    beta_s: np.ndarray,
    sigma_inv: np.ndarray,
    pen_diag: np.ndarray,
    rho: float,
    donor_groups: list[np.ndarray] | None,
    block_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Louis observed information ``H_obs`` and donor-clustered EM scores (B6)."""
    s_n, p_dim = x_s.shape
    d = theta.shape[1]
    pd_n = p_dim * d

    if block_cache is not None and rho > 1e-6:
        a_inv = 1.0 / max(1.0 - rho, 1e-5)
        u_n = len(block_cache)
        donor_scores = np.zeros((u_n, pd_n), dtype=np.float64)
        h_obs = np.zeros((pd_n, pd_n), dtype=np.float64)
        for u_i, (grp, d_blocks, w_mat, _s_d) in enumerate(block_cache):
            m = len(grp)
            c_inv = -rho / (max(1.0 - rho, 1e-5) * (1.0 - rho + m * rho))
            xg = x_s[grp]
            kx = a_inv * xg + c_inv * xg.sum(axis=0, keepdims=True)
            r_g = (theta[grp] - xg @ beta_s) @ sigma_inv
            donor_scores[u_i] = (kx.T @ r_g).reshape(pd_n)
            # Exact block-Woodbury missing information:
            # m_cov[a, b] = sum_r kx[r,a] kx[r,b] D_r - (sum_r kx[r,a] D_r) W (sum_r kx[r,b] D_r)
            p_a = np.einsum("ra,rij->aij", kx, d_blocks)  # (p, d, d)
            m_cov = np.einsum("ra,rb,rij->abij", kx, kx, d_blocks) - np.einsum(
                "aik,kl,blj->abij", p_a, w_mat, p_a
            )
            i_miss = np.einsum("ik,abkl,lj->aibj", sigma_inv, m_cov, sigma_inv)
            i_comp = np.einsum("ab,ij->aibj", xg.T @ kx, sigma_inv)
            h_obs += (i_comp - i_miss).reshape(pd_n, pd_n)
        h_obs += np.diag(np.repeat(pen_diag, d))
        h_obs = 0.5 * (h_obs + h_obs.T)
        return h_obs, donor_scores

    # Cross-sectional / independent-visit Louis observed information.
    info_s = sigma_inv[None, :, :] - np.einsum("ik,skl,lj->sij", sigma_inv, v_theta, sigma_inv)
    info_s = 0.5 * (info_s + np.swapaxes(info_s, -1, -2))
    h_obs = np.einsum("sa,sb,sij->aibj", x_s, x_s, info_s).reshape(pd_n, pd_n)
    h_obs += np.diag(np.repeat(pen_diag, d))
    h_obs = 0.5 * (h_obs + h_obs.T)

    r_s = (theta - x_s @ beta_s) @ sigma_inv  # (S, d)
    score_s = (x_s[:, :, None] * r_s[:, None, :]).reshape(s_n, pd_n)
    if donor_groups is None:
        return h_obs, score_s
    donor_scores = np.vstack([score_s[grp].sum(axis=0) for grp in donor_groups])
    return h_obs, donor_scores


def _tln_beta_se_clr_louis(
    *,
    h_obs: np.ndarray,
    donor_scores: np.ndarray,
    col_scale: np.ndarray,
    q_basis: np.ndarray,
    s_n: int,
) -> np.ndarray:
    """Cluster-robust Louis observed-information sandwich SE of CLR effects ``B_P @ Q_P^T``."""
    p_dim = len(col_scale)
    b, d = q_basis.shape
    try:
        h_inv = np.linalg.inv(h_obs)
    except np.linalg.LinAlgError:
        h_inv = np.linalg.pinv(h_obs)

    u_n = donor_scores.shape[0]
    scale = (u_n / max(u_n - p_dim, 1)) if u_n == s_n else (u_n / max(u_n - 1, 1))
    meat = donor_scores.T @ donor_scores
    cov_vec = scale * (h_inv @ meat @ h_inv)
    cov_vec = 0.5 * (cov_vec + cov_vec.T)

    se = np.zeros((p_dim, b), dtype=np.float64)
    for k in range(p_dim):
        sl = slice(k * d, (k + 1) * d)
        cov_bk = cov_vec[sl, sl] / (col_scale[k] * col_scale[k])
        var_clr = np.einsum("bd,de,be->b", q_basis, cov_bk, q_basis)
        se[k] = np.sqrt(np.maximum(var_clr, 0.0))
    return se


def fit_tln_tree(
    tree: CellTypeTree,
    node_counts: np.ndarray,
    *,
    design_x: np.ndarray | None = None,
    design_cols: Sequence[str] = ("intercept",),
    donor_codes: np.ndarray | None = None,
    batch_codes: np.ndarray | None = None,
    batch_mode: str = "none",
    warm_starts: dict[int, TLNNodeFit] | None = None,
    warm_keep: np.ndarray | None = None,
    max_iter: int = 30,
    tol: float = 1e-6,
    max_newton: int = 12,
    newton_tol: float = 1e-8,
    compute_se: bool = True,
) -> TLNTreeFit:
    """Fit node-wise TLN across every internal node and compute exact leaf ``(pi_hat, V_pi)``."""
    s_n = node_counts.shape[0]
    node_fits: dict[int, TLNNodeFit] = {}
    for v_int in tree.internal_nodes:
        v = int(v_int)
        ch = tree.children[v]
        ws = None if warm_starts is None else warm_starts.get(v)
        node_fits[v] = fit_tln_node(
            node_counts[:, ch],
            tree.helmert[v],
            design_x=design_x,
            donor_codes=donor_codes,
            batch_codes=batch_codes,
            batch_mode=batch_mode,
            node_id=v,
            children=ch,
            max_iter=max_iter,
            tol=tol,
            max_newton=max_newton,
            newton_tol=newton_tol,
            warm_start=ws,
            warm_keep=warm_keep,
            compute_se=compute_se,
        )

    pi_hat, v_pi = tln_subtree_moments(tree, node_fits, root_node=tree.root, n_samples=s_n)
    return TLNTreeFit(
        tree=tree,
        node_fits=node_fits,
        pi_hat=pi_hat,
        v_pi=v_pi,
        design_cols=tuple(design_cols),
    )


def tln_subtree_moments(
    tree: CellTypeTree,
    node_fits: dict[int, TLNNodeFit],
    *,
    root_node: int,
    n_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact conditional leaf ``(w_hat, V_w)`` under ``root_node`` via bottom-up block recursion.

    Guards ``K = 1`` (empty ``node_fits``) cleanly by returning ones and zeros.
    """
    r_nd = int(root_node)
    leaves = tree.leaf_indices[r_nd]
    n_lf = len(leaves)
    if not node_fits:
        if n_samples is None:
            raise ValueError("n_samples is required when node_fits is empty (K = 1)")
        s_n = int(n_samples)
        return np.ones((s_n, max(n_lf, 1)), dtype=np.float64), np.zeros(
            (s_n, max(n_lf, 1), max(n_lf, 1)), dtype=np.float64
        )
    s_n = next(iter(node_fits.values())).w_hat.shape[0]
    if n_lf == 1:
        return np.ones((s_n, 1), dtype=np.float64), np.zeros((s_n, 1, 1), dtype=np.float64)

    sub_nodes: list[int] = []
    stack = [r_nd]
    while stack:
        nd = stack.pop()
        sub_nodes.append(nd)
        for ch in tree.children[nd]:
            stack.append(int(ch))
    sub_nodes.reverse()

    pi_sub: dict[int, np.ndarray] = {}
    m2_sub: dict[int, np.ndarray] = {}
    lf_sub: dict[int, np.ndarray] = {}

    for nd in sub_nodes:
        ch_arr = tree.children[nd]
        if len(ch_arr) == 0:
            pi_sub[nd] = np.ones((s_n, 1), dtype=np.float64)
            m2_sub[nd] = np.ones((s_n, 1, 1), dtype=np.float64)
            lf_sub[nd] = np.array([nd], dtype=np.int64)
        elif nd not in node_fits:
            c0 = int(ch_arr[0])
            pi_sub[nd] = pi_sub[c0]
            m2_sub[nd] = m2_sub[c0]
            lf_sub[nd] = lf_sub[c0]
        else:
            nf = node_fits[nd]
            w_hat = nf.w_hat
            e_ww = np.einsum("sa,sb->sab", w_hat, w_hat) + nf.v_w
            b_n = len(ch_arr)
            ch_list = [int(c) for c in ch_arr]
            sizes = [pi_sub[c].shape[1] for c in ch_list]
            tot_k = sum(sizes)
            offsets = np.cumsum([0] + sizes[:-1])

            pi_v = np.empty((s_n, tot_k), dtype=np.float64)
            m2_v = np.empty((s_n, tot_k, tot_k), dtype=np.float64)
            for a_i, ca in enumerate(ch_list):
                oa, ka = int(offsets[a_i]), sizes[a_i]
                pi_v[:, oa : oa + ka] = w_hat[:, a_i : a_i + 1] * pi_sub[ca]
                m2_v[:, oa : oa + ka, oa : oa + ka] = e_ww[:, a_i, a_i][:, None, None] * m2_sub[ca]
                for b_i in range(a_i + 1, b_n):
                    cb = ch_list[b_i]
                    ob, kb = int(offsets[b_i]), sizes[b_i]
                    blk = e_ww[:, a_i, b_i][:, None, None] * (
                        pi_sub[ca][:, :, None] * pi_sub[cb][:, None, :]
                    )
                    m2_v[:, oa : oa + ka, ob : ob + kb] = blk
                    m2_v[:, ob : ob + kb, oa : oa + ka] = np.swapaxes(blk, 1, 2)
            pi_sub[nd] = pi_v
            m2_sub[nd] = m2_v
            lf_sub[nd] = np.concatenate([lf_sub[c] for c in ch_list])

    order = np.argsort(lf_sub[r_nd])
    pi_hat = pi_sub[r_nd][:, order]
    sec_mom = m2_sub[r_nd][:, order, :][:, :, order]
    v_pi = sec_mom - np.einsum("si,sj->sij", pi_hat, pi_hat)
    v_pi = 0.5 * (v_pi + np.swapaxes(v_pi, -1, -2))
    return pi_hat, v_pi


def tln_gcomp_proportions(
    tln_fit: TLNTreeFit,
    x_counterfactual: np.ndarray,
) -> np.ndarray:
    """Exact g-computed simplex proportions ``E[pi(x_cf)]`` across all leaves (zero clipping)."""
    tree = tln_fit.tree
    n_cf = x_counterfactual.shape[0]
    w_cf_by_node: dict[int, np.ndarray] = {}
    for v, nf in tln_fit.node_fits.items():
        mu_cf = x_counterfactual @ nf.beta
        v_cf = np.broadcast_to(nf.sigma, (n_cf, nf.sigma.shape[0], nf.sigma.shape[1])).copy()
        w_cf, _ = _node_softmax_moments(mu_cf, v_cf, nf.q_basis)
        w_cf_by_node[v] = w_cf

    pi_cf = np.ones((n_cf, tree.n_leaves), dtype=np.float64)
    for lf in range(tree.n_leaves):
        for par, slot in tree.path_edges(lf):
            if par in w_cf_by_node:
                pi_cf[:, lf] *= w_cf_by_node[par][:, slot]
    return pi_cf


def _tln_marginal_gcomp_and_jac(
    tree: CellTypeTree,
    node_betas: dict[int, np.ndarray],
    node_sigmas: dict[int, np.ndarray],
    node_q: dict[int, np.ndarray],
    x_cf: np.ndarray,
    w_s: np.ndarray,
    frontier_leaf_masks: np.ndarray,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Marginal g-computed leaf means ``q_leaf`` and exact Jacobians ``dq_F / d(vec B_P)`` (B6).

    Averages counterfactual simplex proportions over observed covariates ``x_cf`` with donor
    weights ``w_s`` and computes exact analytical Jacobians whose rows sum identically to 0.
    """
    s_n, p_dim = x_cf.shape
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    n_f = frontier_leaf_masks.shape[0]

    if not node_betas:
        return np.ones(l_n, dtype=np.float64) / max(l_n, 1), {}

    w_by_node: dict[int, np.ndarray] = {}
    jac_by_node: dict[int, np.ndarray] = {}
    for v, beta_v in node_betas.items():
        mu_cf = x_cf @ beta_v
        sig_v = node_sigmas[v]
        v_cf = np.broadcast_to(sig_v, (s_n, sig_v.shape[0], sig_v.shape[1])).copy()
        w_v, _, jac_v = _node_softmax_moments(mu_cf, v_cf, node_q[v], return_jacobian=True)
        w_by_node[v] = w_v
        jac_by_node[v] = jac_v

    # Bottom-up conditional leaf probabilities pi(lf | node) for every node (zero 0/0 division).
    cond_lf: dict[int, np.ndarray] = {}
    for lf in range(l_n):
        vec = np.zeros((s_n, l_n), dtype=np.float64)
        vec[:, lf] = 1.0
        cond_lf[lf] = vec
    for nd in range(l_n, m_n):
        ch = tree.children[nd]
        if len(ch) == 0:
            cond_lf[nd] = np.zeros((s_n, l_n), dtype=np.float64)
        elif nd not in w_by_node:
            cond_lf[nd] = cond_lf[int(ch[0])]
        else:
            acc = np.zeros((s_n, l_n), dtype=np.float64)
            w_v = w_by_node[nd]
            for slot, c_i in enumerate(ch):
                acc += w_v[:, slot : slot + 1] * cond_lf[int(c_i)]
            cond_lf[nd] = acc

    pi_s = cond_lf[tree.root]  # (S, L)
    q_leaf = w_s @ pi_s  # (L,)

    # Top-down node probabilities pi_node[s, nd] = prob of entering node nd.
    pi_node = np.ones((s_n, m_n), dtype=np.float64)
    for nd in range(m_n - 1, l_n - 1, -1):
        ch = tree.children[nd]
        if nd not in w_by_node:
            for c_i in ch:
                pi_node[:, int(c_i)] = pi_node[:, nd]
        else:
            w_v = w_by_node[nd]
            for slot, c_i in enumerate(ch):
                pi_node[:, int(c_i)] = pi_node[:, nd] * w_v[:, slot]

    # Exact frontier Jacobian G_v of shape (n_f, p_dim * d_v) for every internal node v.
    jac_frontier: dict[int, np.ndarray] = {}
    for v, jac_v in jac_by_node.items():
        d_v = jac_v.shape[2]
        ch = tree.children[v]
        # d(q_f)/d(mu_{v,s}) = pi_node[s,v] * sum_a (sum_{lf in f} cond_lf[ch_a]) * jac_v[s,a,:]
        dq_dmu = np.zeros((s_n, n_f, d_v), dtype=np.float64)
        for slot, c_i in enumerate(ch):
            # Project cond_lf[c_i] (S, L) onto frontier units (n_f, L) -> (S, n_f)
            c_on_f = cond_lf[int(c_i)] @ frontier_leaf_masks.T
            dq_dmu += c_on_f[:, :, None] * jac_v[:, slot, :][:, None, :]
        dq_dmu *= pi_node[:, v][:, None, None]
        # Chain rule: sum_s w_s * x_cf[s, k] * dq_dmu[s, f, j] -> (n_f, p_dim, d_v)
        g_v = np.einsum("s,sk,sfj->fkj", w_s, x_cf, dq_dmu).reshape(n_f, p_dim * d_v)
        jac_frontier[v] = g_v

    return q_leaf, jac_frontier


# Part B: Exact O(L) Scalar & O(M m^3) Matrix Tree-BP + Woodbury Activity ------
@dataclass
class TreeBPResult:
    """Exact ``O(L)`` tree belief propagation posterior for independent samples ``S``."""

    mu_hat: np.ndarray  # (S, L)
    s_mean: np.ndarray  # (S, M) cumulative ancestor mean at every node
    s_var: np.ndarray  # (S, M) cumulative ancestor variance at every node
    eta_hat: np.ndarray  # (S, M) branch increment mean (internal nodes)
    eta_var: np.ndarray  # (S, M) branch increment variance
    delta_hat: np.ndarray  # (S, L) leaf increment mean
    delta_var: np.ndarray  # (S, L) leaf increment variance
    f_node: np.ndarray  # (S, M) per-node shrinkage factor
    logdet: np.ndarray  # (S,) exact log |I_L + P_s Sigma_tree|
    logdet_v: np.ndarray  # (S,) exact log |V_s + Sigma_tree| (cancellation-free)
    p_resid: np.ndarray  # (S, L) exact P_s (r_s - mu_hat_s) = (V_s + Sigma_tree)^{-1} r_s
    diff_res: np.ndarray  # (S, L) exact r_s - mu_hat_s = F_lf * (r_s - m_par)


@dataclass
class TreeBPGroupedResult:
    """Exact ``O(M m^3)`` matrix Tree-BP posterior for one correlated group of size ``m``."""

    mu_hat: np.ndarray  # (m, L)
    s_mean: np.ndarray  # (M, m)
    s_var: np.ndarray  # (M, m, m)
    eta_hat: np.ndarray  # (M, m)
    eta_var: np.ndarray  # (M, m, m)
    delta_hat: np.ndarray  # (L, m)
    delta_var: np.ndarray  # (L, m, m)
    f_node: np.ndarray  # (M, m, m)
    logdet: float
    logdet_v: float
    p_resid: np.ndarray  # (m, L) exact P_g (r_g - mu_hat_g)
    diff_res: np.ndarray  # (m, L) exact r_g - mu_hat_g


def tree_bp_solve(
    tree: CellTypeTree,
    r_obs: np.ndarray,
    prec_obs: np.ndarray,
    omega_sq: np.ndarray,
    tau_sq: np.ndarray,
) -> TreeBPResult:
    """Exact ``O(S * M)`` variance-form Gaussian Belief Propagation on a tree.

    Parameterizes leaves in noise-variance form ``v = 1 / prec_obs`` (``v = inf`` where
    ``prec_obs == 0``) so exact-zero leaves with ``prec_obs = 1e12..1e16`` never suffer
    catastrophic cancellation in ``P (r - mu_hat)``, ``r - mu_hat``, or ``log |V + Sigma|``.
    """
    s_n, l_n = r_obs.shape
    m_n = tree.n_nodes
    obs = prec_obs > 0.0
    v_obs = np.where(obs, 1.0 / np.where(obs, prec_obs, 1.0), 0.0)
    r_safe = np.where(obs, r_obs, 0.0)

    alpha = np.zeros((s_n, m_n), dtype=np.float64)
    h_msg = np.zeros((s_n, m_n), dtype=np.float64)
    a_in = np.zeros((s_n, m_n), dtype=np.float64)
    h_in = np.zeros((s_n, m_n), dtype=np.float64)
    f_node = np.ones((s_n, m_n), dtype=np.float64)
    logdet = np.zeros(s_n, dtype=np.float64)
    logdet_v = np.zeros(s_n, dtype=np.float64)

    tau_row = tau_sq[None, :]
    v_plus_tau = np.where(obs, v_obs + tau_row, 1.0)
    alpha_lf = np.where(obs, 1.0 / v_plus_tau, 0.0)
    f_lf = np.where(obs, v_obs * alpha_lf, 1.0)
    one_minus_f_lf = np.where(obs, tau_row * alpha_lf, 0.0)
    f_node[:, :l_n] = f_lf
    alpha[:, :l_n] = alpha_lf
    h_msg[:, :l_n] = alpha_lf * r_safe
    log_v_plus_tau = np.where(obs, np.log(v_plus_tau), 0.0)
    logdet_v += log_v_plus_tau.sum(axis=1)
    logdet += np.where(obs, log_v_plus_tau - np.log(np.where(obs, v_obs, 1.0)), 0.0).sum(axis=1)

    for a in range(l_n, m_n):
        ch = tree.children[a]
        if len(ch) == 0:
            continue
        a_sum = alpha[:, ch].sum(axis=1)
        h_sum = h_msg[:, ch].sum(axis=1)
        a_in[:, a] = a_sum
        h_in[:, a] = h_sum
        if a < m_n - 1:
            om = float(omega_sq[a])
            denom_a = 1.0 + om * a_sum
            f_a = 1.0 / denom_a
            f_node[:, a] = f_a
            alpha[:, a] = a_sum * f_a
            h_msg[:, a] = h_sum * f_a
            ld_a = np.log(denom_a)
            logdet += ld_a
            logdet_v += ld_a

    s_mean = np.zeros((s_n, m_n), dtype=np.float64)
    s_var = np.zeros((s_n, m_n), dtype=np.float64)
    eta_hat = np.zeros((s_n, m_n), dtype=np.float64)
    eta_var = np.zeros((s_n, m_n), dtype=np.float64)

    for a in range(m_n - 2, l_n - 1, -1):
        par = int(tree.parent[a])
        om = float(omega_sq[a])
        f_a = f_node[:, a]
        one_minus_f_a = (om * a_in[:, a]) * f_a
        m_p = s_mean[:, par]
        v_p = s_var[:, par]
        s_mean[:, a] = f_a * m_p + om * f_a * h_in[:, a]
        s_var[:, a] = om * f_a + (f_a * f_a) * v_p
        eta_hat[:, a] = s_mean[:, a] - m_p
        eta_var[:, a] = om * f_a + (one_minus_f_a**2) * v_p

    par_lf = tree.parent[:l_n]
    m_par = s_mean[:, par_lf]
    v_par = s_var[:, par_lf]
    mu_hat = f_lf * m_par + one_minus_f_lf * r_safe
    s_mean[:, :l_n] = mu_hat
    s_var[:, :l_n] = tau_row * f_lf + (f_lf * f_lf) * v_par
    delta_hat = mu_hat - m_par
    delta_var = tau_row * f_lf + (one_minus_f_lf**2) * v_par
    p_resid = alpha_lf * (r_safe - m_par)
    diff_res = f_lf * (r_obs - m_par)

    return TreeBPResult(
        mu_hat=mu_hat,
        s_mean=s_mean,
        s_var=s_var,
        eta_hat=eta_hat,
        eta_var=eta_var,
        delta_hat=delta_hat,
        delta_var=delta_var,
        f_node=f_node,
        logdet=logdet,
        logdet_v=logdet_v,
        p_resid=p_resid,
        diff_res=diff_res,
    )


def tree_bp_full_cov(tree: CellTypeTree, bp: TreeBPResult) -> np.ndarray:
    """Materialise the exact full ``(S, L, L)`` posterior covariance from a ``TreeBPResult``."""
    s_n, l_n = bp.mu_hat.shape
    m_n = tree.n_nodes

    f_cum = np.ones((s_n, m_n), dtype=np.float64)
    for v in range(m_n - 2, -1, -1):
        f_cum[:, v] = bp.f_node[:, v] * f_cum[:, int(tree.parent[v])]

    lca = tree.lca_matrix[:l_n, :l_n]
    f_l = f_cum[:, :l_n]
    f_lca = np.maximum(f_cum[:, lca], 1e-300)
    ratio_i = f_l[:, :, None] / f_lca
    ratio_j = f_l[:, None, :] / f_lca
    v_full = np.where(lca[None, :, :] == tree.root, 0.0, ratio_i * ratio_j * bp.s_var[:, lca])
    diag_idx = np.arange(l_n)
    v_full[:, diag_idx, diag_idx] = bp.s_var[:, :l_n]
    return v_full


@dataclass(frozen=True)
class _TreeLevelPlan:
    """Precomputed bottom-up and top-down level schedule for batched Tree-BP."""

    up_levels: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    down_levels: tuple[tuple[np.ndarray, np.ndarray], ...]
    leaf_pars: np.ndarray


@dataclass(frozen=True)
class _GroupBucket:
    """Groups sharing size ``m`` with precomputed observation masks for batched Tree-BP."""

    m: int
    groups: tuple[np.ndarray, ...]
    idx_mat: np.ndarray  # (G, m) sample indices
    obs_g: np.ndarray  # (G, m, L) boolean observation mask
    mask_specs: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    n_obs_g: np.ndarray  # (G,) observed leaf-visit counts per group


def _tree_level_plan(tree: CellTypeTree) -> _TreeLevelPlan:
    """Precompute height-grouped upward and depth-grouped downward internal-node schedules."""
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    root = m_n - 1

    # Bottom-up heights (leaves = 0; internal node = 1 + max child height).
    height = np.zeros(m_n, dtype=np.int64)
    for a in range(l_n, root):
        ch = tree.children[a]
        if len(ch) > 0:
            height[a] = 1 + int(height[ch].max())

    up_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    max_h = int(height[l_n:root].max()) if root > l_n else 0
    for h in range(1, max_h + 1):
        nodes_h = np.array(
            [a for a in range(l_n, root) if height[a] == h and len(tree.children[a]) > 0],
            dtype=np.int64,
        )
        if len(nodes_h) == 0:
            continue
        ch_list: list[int] = []
        par_pos: list[int] = []
        for local_i, a in enumerate(nodes_h.tolist()):
            for c in tree.children[a].tolist():
                ch_list.append(int(c))
                par_pos.append(local_i)
        ch_ids = np.asarray(ch_list, dtype=np.int64)
        inc = np.zeros((len(nodes_h), len(ch_ids)), dtype=np.float64)
        inc[par_pos, np.arange(len(ch_ids))] = 1.0
        up_levels.append((nodes_h, ch_ids, inc))

    # Top-down depths from root (root = 0; children of root = 1; ...).
    depth = np.zeros(m_n, dtype=np.int64)
    for a in range(root - 1, l_n - 1, -1):
        depth[a] = 1 + depth[int(tree.parent[a])]

    down_levels: list[tuple[np.ndarray, np.ndarray]] = []
    max_d = int(depth[l_n:root].max()) if root > l_n else 0
    for d in range(1, max_d + 1):
        nodes_d = np.array([a for a in range(l_n, root) if depth[a] == d], dtype=np.int64)
        if len(nodes_d) == 0:
            continue
        pars_d = tree.parent[nodes_d].astype(np.int64)
        down_levels.append((nodes_d, pars_d))

    return _TreeLevelPlan(
        up_levels=tuple(up_levels),
        down_levels=tuple(down_levels),
        leaf_pars=tree.parent[:l_n].astype(np.int64),
    )


def _build_group_buckets(
    groups: Sequence[np.ndarray],
    prec_obs: np.ndarray,
) -> list[_GroupBucket]:
    """Partition groups by identical group size ``m`` and precompute leaf observation masks."""
    by_m: dict[int, list[np.ndarray]] = {}
    for grp in groups:
        g_arr = np.asarray(grp, dtype=np.int64)
        by_m.setdefault(len(g_arr), []).append(g_arr)

    buckets: list[_GroupBucket] = []
    l_n = prec_obs.shape[1]
    for m in sorted(by_m.keys()):
        grp_list = by_m[m]
        idx_mat = np.stack(grp_list, axis=0)  # (G, m)
        p_g = prec_obs[idx_mat]  # (G, m, L)
        obs_g = p_g > 0.0
        n_obs_g = obs_g.sum(axis=(1, 2)).astype(np.float64)

        p_gl = np.transpose(p_g, (0, 2, 1)).reshape(-1, m)  # (G*L, m)
        obs_gl = np.transpose(obs_g, (0, 2, 1)).reshape(-1, m)  # (G*L, m)

        mask_specs: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        any_obs = obs_gl.any(axis=1)
        all_obs = obs_gl.all(axis=1)

        if all_obs.any():
            sub_flat = np.flatnonzero(all_obs)
            obs_idx = np.arange(m, dtype=np.int64)
            v_o = 1.0 / p_gl[sub_flat]
            mask_specs.append(
                (
                    sub_flat,
                    sub_flat // l_n,
                    sub_flat % l_n,
                    obs_idx,
                    v_o,
                    np.sum(np.log(v_o), axis=1),
                )
            )

        partial_flat = np.flatnonzero(any_obs & (~all_obs))
        if len(partial_flat) > 0:
            part_obs = obs_gl[partial_flat]
            if m <= 62:
                bit_weights = np.uint64(1) << np.arange(m, dtype=np.uint64)
                codes = (part_obs.astype(np.uint64) * bit_weights[None, :]).sum(axis=1)
                uniq_codes, inv = np.unique(codes, return_inverse=True)
                for u_i in range(len(uniq_codes)):
                    loc = np.flatnonzero(inv == u_i)
                    sub_flat = partial_flat[loc]
                    obs_idx = np.flatnonzero(part_obs[loc[0]]).astype(np.int64)
                    v_o = 1.0 / p_gl[sub_flat][:, obs_idx]
                    mask_specs.append(
                        (
                            sub_flat,
                            sub_flat // l_n,
                            sub_flat % l_n,
                            obs_idx,
                            v_o,
                            np.sum(np.log(v_o), axis=1),
                        )
                    )
            else:
                key_map: dict[bytes, list[int]] = {}
                for pos_i, row in enumerate(part_obs):
                    key_map.setdefault(row.tobytes(), []).append(pos_i)
                for loc_list in key_map.values():
                    loc = np.asarray(loc_list, dtype=np.int64)
                    sub_flat = partial_flat[loc]
                    obs_idx = np.flatnonzero(part_obs[loc[0]]).astype(np.int64)
                    v_o = 1.0 / p_gl[sub_flat][:, obs_idx]
                    mask_specs.append(
                        (
                            sub_flat,
                            sub_flat // l_n,
                            sub_flat % l_n,
                            obs_idx,
                            v_o,
                            np.sum(np.log(v_o), axis=1),
                        )
                    )

        buckets.append(
            _GroupBucket(
                m=m,
                groups=tuple(grp_list),
                idx_mat=idx_mat,
                obs_g=obs_g,
                mask_specs=tuple(mask_specs),
                n_obs_g=n_obs_g,
            )
        )
    return buckets


def _tree_bp_grouped_batch(
    tree: CellTypeTree,
    plan: _TreeLevelPlan,
    bucket: _GroupBucket,
    r_rhs: np.ndarray,
    omega_sq: np.ndarray,
    tau_sq: np.ndarray,
    rho: float,
    *,
    need_cov: bool = True,
    need_diff_res: bool = False,
) -> dict[str, np.ndarray]:
    """Batched variance-form matrix Tree-BP across ``G`` equal-sized groups and ``K`` RHS.

    Factorizes the tree once per ``(bucket, omega_sq, tau_sq, rho)`` and solves all ``K``
    right-hand sides simultaneously (e.g., ``r_g`` plus ``m`` Woodbury basis columns
    ``U_k = e_k gamma^T``), skipping covariance smoother passes when ``need_cov=False``.
    """
    g_n, m, l_n, k_rhs = r_rhs.shape
    m_n = tree.n_nodes
    eye_m = np.eye(m, dtype=np.float64)
    r_corr = (1.0 - rho) * eye_m + rho * np.ones((m, m), dtype=np.float64)

    r_safe = np.where(bucket.obs_g[..., None], r_rhs, 0.0)
    r_safe_gl = np.transpose(r_safe, (0, 2, 1, 3))  # (G, L, m, K)

    # Upward leaf pass in variance form M_O = diag(v_O) + T_{OO}.
    alpha_flat = np.zeros((g_n * l_n, m, m), dtype=np.float64)
    imf_flat = np.zeros((g_n * l_n, m, m), dtype=np.float64)
    if need_cov:
        t_all = tau_sq[:, None, None] * r_corr[None, :, :]  # (L, m, m)
        fq_flat = np.broadcast_to(t_all[None, :, :, :], (g_n, l_n, m, m)).reshape(-1, m, m).copy()
    else:
        fq_flat = None
    logdet = np.zeros(g_n, dtype=np.float64)
    logdet_v = np.zeros(g_n, dtype=np.float64)

    for sub_flat, g_sub, l_sub, obs_idx, v_o, sum_log_v_o in bucket.mask_specs:
        k_o = len(obs_idx)
        tau_sub = tau_sq[l_sub]
        if k_o == m:
            t_oo = tau_sub[:, None, None] * r_corr[None, :, :]
            m_o = t_oo.copy()
            diag_k = np.arange(m)
            m_o[:, diag_k, diag_k] += v_o
            sign, ld_v = np.linalg.slogdet(m_o)
            pos_s = sign > 0
            if pos_s.any():
                np.add.at(logdet_v, g_sub[pos_s], ld_v[pos_s])
                np.add.at(logdet, g_sub[pos_s], ld_v[pos_s] - sum_log_v_o[pos_s])
            m_o_inv = np.linalg.solve(m_o, np.broadcast_to(eye_m, m_o.shape))
            m_o_inv = 0.5 * (m_o_inv + np.swapaxes(m_o_inv, -1, -2))
            alpha_flat[sub_flat] = m_o_inv
            t_alpha = t_oo @ m_o_inv
            imf_flat[sub_flat] = t_alpha
            if fq_flat is not None:
                fq_sub = t_oo - t_alpha @ t_oo
                fq_flat[sub_flat] = 0.5 * (fq_sub + np.swapaxes(fq_sub, -1, -2))
        else:
            r_oo = r_corr[np.ix_(obs_idx, obs_idx)]
            t_oo = tau_sub[:, None, None] * r_oo[None, :, :]
            m_o = t_oo.copy()
            diag_k = np.arange(k_o)
            m_o[:, diag_k, diag_k] += v_o
            sign, ld_v = np.linalg.slogdet(m_o)
            pos_s = sign > 0
            if pos_s.any():
                np.add.at(logdet_v, g_sub[pos_s], ld_v[pos_s])
                np.add.at(logdet, g_sub[pos_s], ld_v[pos_s] - sum_log_v_o[pos_s])
            eye_ko = np.eye(k_o, dtype=np.float64)
            m_o_inv = np.linalg.solve(m_o, np.broadcast_to(eye_ko, m_o.shape))
            m_o_inv = 0.5 * (m_o_inv + np.swapaxes(m_o_inv, -1, -2))

            a_sub = np.zeros((len(sub_flat), m, m), dtype=np.float64)
            a_sub[:, obs_idx[:, None], obs_idx[None, :]] = m_o_inv
            alpha_flat[sub_flat] = a_sub

            t_col = tau_sub[:, None, None] * r_corr[:, obs_idx][None, :, :]  # (N_sub, m, k_o)
            t_alpha = t_col @ m_o_inv
            imf_sub = np.zeros((len(sub_flat), m, m), dtype=np.float64)
            imf_sub[:, :, obs_idx] = t_alpha
            imf_flat[sub_flat] = imf_sub

            if fq_flat is not None:
                t_full = tau_sub[:, None, None] * r_corr[None, :, :]
                fq_sub = t_full - t_alpha @ np.swapaxes(t_col, -1, -2)
                fq_flat[sub_flat] = 0.5 * (fq_sub + np.swapaxes(fq_sub, -1, -2))

    alpha = np.zeros((g_n, m_n, m, m), dtype=np.float64)
    h_msg = np.zeros((g_n, m_n, m, k_rhs), dtype=np.float64)
    h_in = np.zeros((g_n, m_n, m, k_rhs), dtype=np.float64)
    f_node = np.broadcast_to(eye_m, (g_n, m_n, m, m)).copy()

    alpha_lf = alpha_flat.reshape(g_n, l_n, m, m)
    imf_lf = imf_flat.reshape(g_n, l_n, m, m)
    alpha[:, :l_n] = alpha_lf
    h_msg[:, :l_n] = alpha_lf @ r_safe_gl
    if need_cov or need_diff_res:
        f_node[:, :l_n] = eye_m[None, None, :, :] - imf_lf

    # Upward internal pass: batched by tree height level.
    mm = m * m
    mk = m * k_rhs
    for nodes_h, ch_ids, inc in plan.up_levels:
        n_h = len(nodes_h)
        a_ch = alpha[:, ch_ids].reshape(g_n, len(ch_ids), mm)
        a_sum = (inc @ a_ch).reshape(g_n, n_h, m, m)
        h_ch = h_msg[:, ch_ids].reshape(g_n, len(ch_ids), mk)
        h_sum = (inc @ h_ch).reshape(g_n, n_h, m, k_rhs)
        h_in[:, nodes_h] = h_sum

        om_h = omega_sq[nodes_h]
        pos_m = om_h > 0.0
        if pos_m.any():
            p_nodes = nodes_h[pos_m]
            q_pos = om_h[pos_m, None, None] * r_corr[None, :, :]  # (n_pos, m, m)
            a_pos = a_sum[:, pos_m]
            h_pos = h_sum[:, pos_m]
            mat = eye_m[None, None, :, :] + q_pos[None, :, :, :] @ a_pos
            sign, ld = np.linalg.slogdet(mat)
            ld_ok = np.where(sign > 0, ld, 0.0).sum(axis=1)
            logdet += ld_ok
            logdet_v += ld_ok
            f_pos = np.linalg.solve(mat, np.broadcast_to(eye_m, mat.shape))
            f_node[:, p_nodes] = f_pos
            a_out = a_pos @ f_pos
            alpha[:, p_nodes] = 0.5 * (a_out + np.swapaxes(a_out, -1, -2))
            h_msg[:, p_nodes] = np.swapaxes(f_pos, -1, -2) @ h_pos
        if (~pos_m).any():
            z_nodes = nodes_h[~pos_m]
            alpha[:, z_nodes] = a_sum[:, ~pos_m]
            h_msg[:, z_nodes] = h_sum[:, ~pos_m]

    # Downward RTS smoother pass: batched by depth from root.
    s_mean = np.zeros((g_n, m_n, m, k_rhs), dtype=np.float64)
    if need_cov:
        s_var = np.zeros((g_n, m_n, m, m), dtype=np.float64)
        eta_hat = np.zeros((g_n, m_n, m, k_rhs), dtype=np.float64)
        eta_var = np.zeros((g_n, m_n, m, m), dtype=np.float64)
    else:
        s_var = eta_hat = eta_var = None

    for nodes_d, pars_d in plan.down_levels:
        f_d = f_node[:, nodes_d]
        m_p = s_mean[:, pars_d]
        om_d = omega_sq[nodes_d]
        fq_d = f_d @ (om_d[:, None, None] * r_corr[None, :, :])[None, :, :, :]
        m_d = f_d @ m_p + fq_d @ h_in[:, nodes_d]
        s_mean[:, nodes_d] = m_d
        if need_cov:
            assert s_var is not None and eta_hat is not None and eta_var is not None
            v_p = s_var[:, pars_d]
            v_d = fq_d + f_d @ v_p @ np.swapaxes(f_d, -1, -2)
            s_var[:, nodes_d] = 0.5 * (v_d + np.swapaxes(v_d, -1, -2))
            eta_hat[:, nodes_d] = m_d - m_p
            imf_d = eye_m[None, None, :, :] - f_d
            ve_d = fq_d + imf_d @ v_p @ np.swapaxes(imf_d, -1, -2)
            eta_var[:, nodes_d] = 0.5 * (ve_d + np.swapaxes(ve_d, -1, -2))

    m_p_lf = s_mean[:, plan.leaf_pars]  # (G, L, m, K)
    resid_lf = r_safe_gl - m_p_lf
    p_resid_gl = alpha_lf @ resid_lf
    p_resid = np.transpose(p_resid_gl, (0, 2, 1, 3))  # (G, m, L, K)

    out: dict[str, np.ndarray] = {
        "logdet": logdet,
        "logdet_v": logdet_v,
        "p_resid": p_resid,
    }
    if need_cov:
        assert (
            s_var is not None
            and eta_hat is not None
            and eta_var is not None
            and fq_flat is not None
        )
        fq_lf = fq_flat.reshape(g_n, l_n, m, m)
        s_mean_lf = m_p_lf + imf_lf @ resid_lf
        s_mean[:, :l_n] = s_mean_lf
        v_p_lf = s_var[:, plan.leaf_pars]
        f_lf = f_node[:, :l_n]
        v_lf = fq_lf + f_lf @ v_p_lf @ np.swapaxes(f_lf, -1, -2)
        s_var[:, :l_n] = 0.5 * (v_lf + np.swapaxes(v_lf, -1, -2))
        delta_hat = s_mean_lf - m_p_lf
        vd_lf = fq_lf + imf_lf @ v_p_lf @ np.swapaxes(imf_lf, -1, -2)
        delta_var = 0.5 * (vd_lf + np.swapaxes(vd_lf, -1, -2))
        out["s_mean"] = s_mean
        out["s_var"] = s_var
        out["eta_hat"] = eta_hat
        out["eta_var"] = eta_var
        out["delta_hat"] = delta_hat
        out["delta_var"] = delta_var
        out["f_node"] = f_node
    if need_diff_res:
        r_raw_gl = np.transpose(r_rhs, (0, 2, 1, 3))
        diff_res_gl = f_node[:, :l_n] @ (r_raw_gl - m_p_lf)
        out["diff_res"] = np.transpose(diff_res_gl, (0, 2, 1, 3))  # (G, m, L, K)
    return out


def tree_bp_solve_grouped(
    tree: CellTypeTree,
    r_obs_g: np.ndarray,
    prec_obs_g: np.ndarray,
    omega_sq: np.ndarray,
    tau_sq: np.ndarray,
    rho: float,
) -> TreeBPGroupedResult:
    """Exact ``O(M m^3)`` matrix Tree-BP for one exchangeable group of size ``m`` (B7/B8).

    Solves ``mu_g | r_g`` under ``Cov(vec(mu_g)) = R_m(rho) kron Sigma_tree`` with
    ``R_m(rho) = (1 - rho) I_m + rho 1 1^T`` and arbitrary missing leaves ``prec_obs_g == 0``.
    """
    m, l_n = r_obs_g.shape
    plan = _tree_level_plan(tree)
    bucket = _build_group_buckets([np.arange(m, dtype=np.int64)], prec_obs_g)[0]
    res = _tree_bp_grouped_batch(
        tree,
        plan,
        bucket,
        r_obs_g[None, :, :, None],
        omega_sq,
        tau_sq,
        rho,
        need_cov=True,
        need_diff_res=True,
    )
    s_mean = res["s_mean"][0, :, :, 0]
    return TreeBPGroupedResult(
        mu_hat=s_mean[:l_n].T.copy(),
        s_mean=s_mean,
        s_var=res["s_var"][0],
        eta_hat=res["eta_hat"][0, :, :, 0],
        eta_var=res["eta_var"][0],
        delta_hat=res["delta_hat"][0, :, :, 0],
        delta_var=res["delta_var"][0],
        f_node=res["f_node"][0],
        logdet=float(res["logdet"][0]),
        logdet_v=float(res["logdet_v"][0]),
        p_resid=res["p_resid"][0, :, :, 0],
        diff_res=res["diff_res"][0, :, :, 0],
    )


def tree_bp_grouped_full_cov(tree: CellTypeTree, bp: TreeBPGroupedResult) -> np.ndarray:
    """Materialise the exact full ``(m, m, L, L)`` block covariance from ``TreeBPGroupedResult``.

    Uses exact ordered downward matrix transition products ``G_{v <- a}`` (never assumes
    commutativity of ``F_v`` matrices when ``m >= 2``).
    """
    m, l_n = bp.mu_hat.shape
    eye_m = np.eye(m, dtype=np.float64)

    # Compute exact transition G[v, anc] = F_v @ ... @ F_child(anc) for every leaf v and ancestor.
    g_lf_anc: dict[tuple[int, int], np.ndarray] = {}
    for lf in range(l_n):
        cur_g = eye_m.copy()
        g_lf_anc[(lf, lf)] = cur_g
        cur = lf
        while int(tree.parent[cur]) >= 0 and int(tree.parent[cur]) != tree.root:
            cur_g = cur_g @ bp.f_node[cur]
            cur = int(tree.parent[cur])
            g_lf_anc[(lf, cur)] = cur_g

    v_full = np.zeros((m, m, l_n, l_n), dtype=np.float64)
    for i in range(l_n):
        v_full[:, :, i, i] = bp.s_var[i]
        for j in range(i + 1, l_n):
            a = int(tree.lca_matrix[i, j])
            if a == tree.root:
                continue
            blk = g_lf_anc[(i, a)] @ bp.s_var[a] @ g_lf_anc[(j, a)].T
            v_full[:, :, i, j] = blk
            v_full[:, :, j, i] = blk.T
    return v_full


@dataclass
class ActivityTreeFit:
    """Converged Global + Branch + Leaf activity posterior for one feature."""

    mu0: np.ndarray  # (L,) stratum leaf means
    gamma: np.ndarray  # (L,) global pan-lineage loadings (zeros if gated out)
    omega_sq: np.ndarray  # (M,) internal branch variances (0 for root & singletons)
    tau_sq: np.ndarray  # (L,) leaf-specific variances (> 0 via Chung barrier)
    xi_hat: np.ndarray  # (S,) posterior mean shared donor state
    xi_var: np.ndarray  # (S,) posterior variance of shared donor state
    mu_hat: np.ndarray  # (S, L) exact posterior leaf means
    v_mu: np.ndarray  # (S, L, L) exact full L x L posterior covariance
    global_axis_selected: bool
    bic_tree_only: float
    bic_with_global: float
    loglik: float
    n_iter: int
    rho_donor: float = 0.0
    rho_batch: float = 0.0
    n_eff_top: float = np.nan


def _valid_branch_mask(tree: CellTypeTree, obs_mask: np.ndarray) -> np.ndarray:
    """Identify non-root internal nodes with >= 2 children co-observed in >= 3 samples (B7)."""
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    valid = np.zeros(m_n, dtype=bool)
    for a in range(l_n, m_n - 1):
        ch = tree.children[a]
        if len(ch) < 2:
            continue
        ch_obs = np.column_stack([obs_mask[:, tree.leaf_indices[int(c)]].any(axis=1) for c in ch])
        n_coobs = int(np.sum(ch_obs.sum(axis=1) >= 2))
        if n_coobs >= MIN_COOBS_DONORS:
            valid[a] = True
    return valid


def _top_lineage_global_metrics(tree: CellTypeTree, gamma: np.ndarray) -> tuple[float, int]:
    """Return ``(N_eff^top, n_active_top)`` measuring global axis spread across top lineages."""
    top_nodes = tree.effective_top_lineages
    if len(top_nodes) == 0:
        return 0.0, 0
    energies = np.array(
        [float(np.sum(gamma[tree.leaf_indices[int(t)]] ** 2)) for t in top_nodes],
        dtype=np.float64,
    )
    tot = float(energies.sum())
    if tot <= 1e-15:
        return 0.0, 0
    shares = energies / tot
    n_eff = float(1.0 / max(float(np.sum(shares * shares)), 1e-15))
    n_act = int(np.sum(shares >= GLOBAL_MIN_TOP_SHARE))
    return n_eff, n_act


def _sigma_total_dense(
    tree: CellTypeTree, omega_sq: np.ndarray, tau_sq: np.ndarray, gamma: np.ndarray
) -> np.ndarray:
    """Assemble ``(L, L)`` prior total covariance ``Sigma_tree + gamma gamma^T``."""
    l_n = tree.n_leaves
    sig = np.diag(tau_sq) + np.outer(gamma, gamma)
    for i in range(l_n):
        anc_i = set(tree.ancestors[i].tolist())
        for j in range(i, l_n):
            val = sum(float(omega_sq[a]) for a in anc_i.intersection(tree.ancestors[j].tolist()))
            if val != 0.0:
                sig[i, j] += val
                if i != j:
                    sig[j, i] += val
    return sig


def _subtract_small_batch_fixed(
    y_obs: np.ndarray, prec_obs: np.ndarray, batch_codes: np.ndarray
) -> np.ndarray:
    """Precision-weighted centered fixed batch residualization for 2..4 batches (B8)."""
    s_n, l_n = y_obs.shape
    dum = _centered_batch_dummies(batch_codes)
    if dum.shape[1] == 0:
        return y_obs
    x_b = np.hstack([np.ones((s_n, 1), dtype=np.float64), dum])
    p_b = x_b.shape[1]
    pen = np.eye(p_b, dtype=np.float64) * 1e-3
    pen[0, 0] = 0.0
    y_adj = y_obs.copy()
    for c in range(l_n):
        p_c = prec_obs[:, c]
        ok = p_c > 0.0
        if int(ok.sum()) <= p_b + 1:
            continue
        p_norm = p_c[ok] / max(float(np.mean(p_c[ok])), 1e-300)
        xw = x_b[ok] * p_norm[:, None]
        lhs = xw.T @ x_b[ok] + pen
        rhs = xw.T @ y_obs[ok, c]
        try:
            coef = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(lhs, rhs, rcond=None)
        y_adj[ok, c] = y_obs[ok, c] - dum[ok] @ coef[1:]
    return y_adj


def _leaf_chung_barrier(
    y_safe: np.ndarray,
    prec_obs: np.ndarray,
    tau_sq: np.ndarray,
) -> np.ndarray:
    """Scale-aware per-leaf Chung barrier ``tau0_sq`` avoiding inactive-leaf inflation."""
    l_n = y_safe.shape[1]
    obs_mask = prec_obs > 0.0
    const_leaf = np.zeros(l_n, dtype=bool)
    for c in range(l_n):
        oc = obs_mask[:, c]
        if int(oc.sum()) >= 2:
            v_emp = float(np.var(y_safe[oc, c], ddof=1))
            v_noise = float(np.mean(1.0 / prec_obs[oc, c]))
            if v_emp <= 1e-12 and v_noise <= 1e-10:
                const_leaf[c] = True
    active_tau = tau_sq[~const_leaf]
    base_tau0 = (
        float(np.maximum(0.1 * np.median(active_tau), 1e-4)) if len(active_tau) > 0 else 1e-4
    )
    return np.where(const_leaf, 1e-8, base_tau0).astype(np.float64)


def _init_activity_params(
    tree: CellTypeTree,
    y_obs: np.ndarray,
    prec_obs: np.ndarray,
    pi_bar: np.ndarray,
    valid_branch: np.ndarray,
    *,
    use_global: bool,
    warm_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s_n, l_n = y_obs.shape
    m_n = tree.n_nodes
    obs_mask = prec_obs > 0.0
    y_safe = np.where(obs_mask, y_obs, 0.0)

    if warm_params is not None:
        mu0, gamma, omega_sq, tau_sq = (arr.copy() for arr in warm_params)
        if not use_global:
            gamma[:] = 0.0
        omega_sq = np.where(valid_branch, omega_sq, 0.0)
        return mu0, gamma, omega_sq, tau_sq

    p_sum = prec_obs.sum(axis=0)
    global_mean = float((prec_obs * y_safe).sum() / max(float(prec_obs.sum()), 1e-12))
    mu0 = np.where(
        p_sum > 0.0, (prec_obs * y_safe).sum(axis=0) / np.maximum(p_sum, 1e-12), global_mean
    )
    resid0 = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
    tau_sq = np.empty(l_n, dtype=np.float64)
    for c in range(l_n):
        oc = obs_mask[:, c]
        if oc.sum() >= 2:
            v_emp = float(np.var(resid0[oc, c], ddof=1))
            v_noise = float(np.mean(1.0 / prec_obs[oc, c]))
            if v_emp <= 1e-12 and v_noise <= 1e-10:
                tau_sq[c] = 1e-8
            else:
                tau_sq[c] = max(v_emp - v_noise, 0.05 * max(v_emp, 1e-4), 1e-4)
        else:
            tau_sq[c] = 0.05
    omega_sq = np.zeros(m_n, dtype=np.float64)
    for a in range(l_n, m_n - 1):
        if valid_branch[a]:
            lf_a = tree.leaf_indices[a]
            omega_sq[a] = 0.25 * float(np.median(tau_sq[lf_a]))
    if use_global:
        r_fill = np.where(obs_mask, resid0, 0.0)
        cov0 = (r_fill.T @ r_fill) / max(s_n, 1)
        ev, evec = np.linalg.eigh(0.5 * (cov0 + cov0.T))
        lead = evec[:, -1]
        if float(pi_bar @ lead) < 0.0:
            lead = -lead
        scale_g = np.sqrt(max(float(ev[-1]) * 0.5, 1e-3))
        gamma = lead * scale_g
    else:
        gamma = np.zeros(l_n, dtype=np.float64)
    return mu0, gamma, omega_sq, tau_sq


def _fit_activity_em(
    tree: CellTypeTree,
    y_obs: np.ndarray,
    prec_obs: np.ndarray,
    pi_bar: np.ndarray,
    *,
    use_global: bool,
    chung_eta: float = CHUNG_ETA,
    max_iter: int = 80,
    tol: float = 1e-6,
    warm_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> ActivityTreeFit:
    """Exact ``O(S * M)`` EM for independent-sample Global + Branch + Leaf activity."""
    s_n, l_n = y_obs.shape
    m_n = tree.n_nodes
    obs_mask = prec_obs > 0.0
    y_safe = np.where(obs_mask, y_obs, 0.0)
    valid_branch = _valid_branch_mask(tree, obs_mask)

    mu0, gamma, omega_sq, tau_sq = _init_activity_params(
        tree, y_obs, prec_obs, pi_bar, valid_branch, use_global=use_global, warm_params=warm_params
    )

    tau0_sq = _leaf_chung_barrier(y_safe, prec_obs, tau_sq)
    n_obs_s = obs_mask.sum(axis=1).astype(np.float64)

    prev_ll = -np.inf
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        r_obs = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
        bp_r = tree_bp_solve(tree, r_obs, prec_obs, omega_sq, tau_sq)

        if use_global:
            gam_mat = np.broadcast_to(gamma[None, :], (s_n, l_n))
            bp_g = tree_bp_solve(tree, gam_mat, prec_obs, omega_sq, tau_sq)
            diff_g = bp_g.diff_res
            g_a_g = np.maximum(np.einsum("sl,sl->s", gam_mat, bp_g.p_resid), 0.0)
            xi_var = 1.0 / (1.0 + g_a_g)
            g_a_r = np.einsum("sl,sl->s", gam_mat, bp_r.p_resid)
            xi_hat = xi_var * g_a_r

            eta_hat = bp_r.eta_hat - bp_g.eta_hat * xi_hat[:, None]
            eta_var = bp_r.eta_var + xi_var[:, None] * (bp_g.eta_hat**2)
            delta_hat = bp_r.delta_hat - bp_g.delta_hat * xi_hat[:, None]
            delta_var = bp_r.delta_var + xi_var[:, None] * (bp_g.delta_hat**2)
            quad_r = np.einsum("sl,sl->s", r_obs, bp_r.p_resid)
            quad_s = np.maximum(quad_r - xi_hat * g_a_r, 0.0)
            ll = float(
                -0.5
                * np.sum(n_obs_s * np.log(2.0 * np.pi) + bp_r.logdet_v - np.log(xi_var) + quad_s)
            )
        else:
            xi_hat = np.zeros(s_n, dtype=np.float64)
            xi_var = np.ones(s_n, dtype=np.float64)
            eta_hat = bp_r.eta_hat
            eta_var = bp_r.eta_var
            delta_hat = bp_r.delta_hat
            delta_var = bp_r.delta_var
            quad_s = np.maximum(np.einsum("sl,sl->s", r_obs, bp_r.p_resid), 0.0)
            ll = float(-0.5 * np.sum(n_obs_s * np.log(2.0 * np.pi) + bp_r.logdet_v + quad_s))

        pen_ll = ll - chung_eta * float(np.sum(np.log(tau_sq) + tau0_sq / tau_sq))
        if it > 2 and abs(pen_ll - prev_ll) < tol * (1.0 + abs(prev_ll)):
            break
        prev_ll = pen_ll

        for a in range(l_n, m_n - 1):
            if valid_branch[a]:
                omega_sq[a] = max(float(np.mean(eta_hat[:, a] ** 2 + eta_var[:, a])), 0.0)
            else:
                omega_sq[a] = 0.0

        if use_global:
            a00 = float(s_n)
            a01 = float(np.sum(xi_hat))
            a11 = float(np.sum(xi_hat * xi_hat + xi_var))
            det = max(a00 * a11 - a01 * a01, 1e-12)
            b0 = np.sum(delta_hat, axis=0)
            b1 = np.sum(delta_hat * xi_hat[:, None] - bp_g.delta_hat * xi_var[:, None], axis=0)
            d_mu = (a11 * b0 - a01 * b1) / det
            d_gam = (a00 * b1 - a01 * b0) / det
            e_delta_sq = (
                (delta_hat - d_mu[None, :] - d_gam[None, :] * xi_hat[:, None]) ** 2
                + delta_var
                + (d_gam[None, :] ** 2) * xi_var[:, None]
                + 2.0 * d_gam[None, :] * bp_g.delta_hat * xi_var[:, None]
            )
            mu0_new = mu0 + d_mu
            gam_new = gamma + d_gam
            xi_bar = a01 / a00
            xi_scale_sq = max(float(np.mean((xi_hat - xi_bar) ** 2 + xi_var)), 1e-12)
            mu0 = mu0_new + gam_new * xi_bar
            gamma = gam_new * np.sqrt(xi_scale_sq)
            if float(pi_bar @ gamma) < 0.0:
                gamma = -gamma
        else:
            d_mu = delta_hat.mean(axis=0)
            mu0 = mu0 + d_mu
            delta_c = delta_hat - d_mu[None, :]
            e_delta_sq = delta_c * delta_c + delta_var

        tau_sq = (np.sum(e_delta_sq, axis=0) + 2.0 * chung_eta * tau0_sq) / (s_n + 2.0 * chung_eta)
        tau_sq = np.maximum(tau_sq, 1e-8)

    # Final E-step at converged parameters.
    r_obs = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
    bp_r = tree_bp_solve(tree, r_obs, prec_obs, omega_sq, tau_sq)
    v_tree = tree_bp_full_cov(tree, bp_r)
    if use_global:
        gam_mat = np.broadcast_to(gamma[None, :], (s_n, l_n))
        bp_g = tree_bp_solve(tree, gam_mat, prec_obs, omega_sq, tau_sq)
        diff_g = bp_g.diff_res
        g_a_g = np.maximum(np.einsum("sl,sl->s", gam_mat, bp_g.p_resid), 0.0)
        xi_var = 1.0 / (1.0 + g_a_g)
        g_a_r = np.einsum("sl,sl->s", gam_mat, bp_r.p_resid)
        xi_hat = xi_var * g_a_r
        mu_res_hat = bp_r.mu_hat + diff_g * xi_hat[:, None]
        v_mu = v_tree + xi_var[:, None, None] * np.einsum("si,sj->sij", diff_g, diff_g)
        quad_s = np.maximum(np.einsum("sl,sl->s", r_obs, bp_r.p_resid) - xi_hat * g_a_r, 0.0)
        ll = float(
            -0.5 * np.sum(n_obs_s * np.log(2.0 * np.pi) + bp_r.logdet_v - np.log(xi_var) + quad_s)
        )
    else:
        xi_hat = np.zeros(s_n, dtype=np.float64)
        xi_var = np.ones(s_n, dtype=np.float64)
        mu_res_hat = bp_r.mu_hat
        v_mu = v_tree
        quad_s = np.maximum(np.einsum("sl,sl->s", r_obs, bp_r.p_resid), 0.0)
        ll = float(-0.5 * np.sum(n_obs_s * np.log(2.0 * np.pi) + bp_r.logdet_v + quad_s))

    mu_hat = mu0[None, :] + mu_res_hat
    v_mu = 0.5 * (v_mu + np.swapaxes(v_mu, -1, -2))
    k_tree = l_n + int(valid_branch.sum()) + l_n
    bic_val = -2.0 * ll + (k_tree + (l_n if use_global else 0)) * np.log(max(s_n, 2))
    n_eff_top, _ = _top_lineage_global_metrics(tree, gamma)
    return ActivityTreeFit(
        mu0=mu0,
        gamma=gamma,
        omega_sq=omega_sq,
        tau_sq=tau_sq,
        xi_hat=xi_hat,
        xi_var=xi_var,
        mu_hat=mu_hat,
        v_mu=v_mu,
        global_axis_selected=use_global,
        bic_tree_only=bic_val if not use_global else np.nan,
        bic_with_global=bic_val if use_global else np.nan,
        loglik=ll,
        n_iter=n_iter,
        n_eff_top=n_eff_top,
    )


def _fit_activity_em_grouped(
    tree: CellTypeTree,
    y_obs: np.ndarray,
    prec_obs: np.ndarray,
    pi_bar: np.ndarray,
    groups: list[np.ndarray],
    *,
    use_global: bool,
    group_kind: str = "donor",
    chung_eta: float = CHUNG_ETA,
    max_iter: int = 60,
    tol: float = 1e-5,
    warm_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    warm_rho: float | None = None,
) -> ActivityTreeFit:
    """Exact matrix Tree-BP + rank-m Woodbury EM for ``(1|donor)`` or ``(1|batch)`` (B7/B8).

    When ``group_kind == 'batch'``, subtracts the posterior batch BLUP from ``mu_hat`` while
    adding the exact Law-of-Total-Variance conditional covariance ``gamma_g * Sigma_tot`` so
    small batches (``m_g = 1..4``) suffer zero deflation and tier ``V_obs`` invariance holds.
    """
    s_n, l_n = y_obs.shape
    m_n = tree.n_nodes
    g_n = len(groups)
    obs_mask = prec_obs > 0.0
    y_safe = np.where(obs_mask, y_obs, 0.0)
    valid_branch = _valid_branch_mask(tree, obs_mask)

    mu0, gamma, omega_sq, tau_sq = _init_activity_params(
        tree, y_obs, prec_obs, pi_bar, valid_branch, use_global=use_global, warm_params=warm_params
    )
    rho = 0.25 if warm_rho is None else float(np.clip(warm_rho, 0.0, 0.92))
    tau0_sq = _leaf_chung_barrier(y_safe, prec_obs, tau_sq)
    plan = _tree_level_plan(tree)
    buckets = _build_group_buckets(groups, prec_obs)
    multi_buckets = [b for b in buckets if b.m >= 2]
    valid_branch_idx = np.flatnonzero(valid_branch[l_n : m_n - 1]) + l_n

    def _pack_rhs(r_b: np.ndarray, gam_cur: np.ndarray, m: int) -> np.ndarray:
        """Stack ``r_g`` and ``m`` Woodbury basis columns ``U_k = e_k gamma^T``."""
        g_b = r_b.shape[0]
        if not use_global:
            return r_b[:, :, :, None]
        rhs = np.zeros((g_b, m, l_n, 1 + m), dtype=np.float64)
        rhs[:, :, :, 0] = r_b
        idx_k = np.arange(m)
        rhs[:, idx_k, :, 1 + idx_k] = gam_cur[None, :]
        return rhs

    def _ecme_optimize_rho(
        r_cur: np.ndarray,
        gam_cur: np.ndarray,
        om_cur: np.ndarray,
        tau_cur: np.ndarray,
    ) -> float:
        """Exact ECME observed marginal log-likelihood update for rho in [0, 0.92].

        Maximizes the exact observed Gaussian marginal log-likelihood directly over
        groups with ``m >= 2``, eliminating EM missing-information drag when branches
        or leaves sit near zero variance while guaranteeing monotone ``pen_ll``.
        """
        if not multi_buckets:
            return 0.0

        packed = [(b, _pack_rhs(r_cur[b.idx_mat], gam_cur, b.m)) for b in multi_buckets]

        def _neg_marg_ll(r_val: float) -> float:
            tot = 0.0
            for b, rhs_b in packed:
                m = b.m
                bp = _tree_bp_grouped_batch(
                    tree, plan, b, rhs_b, om_cur, tau_cur, r_val, need_cov=False
                )
                p_res_r = bp["p_resid"][:, :, :, 0]
                r_b = rhs_b[:, :, :, 0]
                if use_global:
                    eye_m = np.eye(m, dtype=np.float64)
                    r_corr = (1.0 - r_val) * eye_m + r_val * np.ones((m, m), dtype=np.float64)
                    p_res_u = np.transpose(bp["p_resid"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, m, L)
                    c_mat = np.einsum("c,gjkc->gkj", gam_cur, p_res_u)
                    c_mat = 0.5 * (c_mat + np.swapaxes(c_mat, -1, -2))
                    mat_xi = eye_m[None, :, :] + c_mat @ r_corr[None, :, :]
                    sign_x, ld_x = np.linalg.slogdet(mat_xi)
                    if np.any(sign_x <= 0):
                        return 1e30
                    v_xi = r_corr[None, :, :] @ np.linalg.solve(
                        mat_xi, np.broadcast_to(eye_m, mat_xi.shape)
                    )
                    rhs_xi = np.einsum("c,gkc->gk", gam_cur, p_res_r)
                    xi_g = np.einsum("gij,gj->gi", v_xi, rhs_xi)
                    quad = np.maximum(
                        np.sum(r_b * p_res_r, axis=(1, 2)) - np.sum(xi_g * rhs_xi, axis=1),
                        0.0,
                    )
                    tot += 0.5 * float(np.sum(bp["logdet_v"] + ld_x + quad))
                else:
                    quad = np.maximum(np.sum(r_b * p_res_r, axis=(1, 2)), 0.0)
                    tot += 0.5 * float(np.sum(bp["logdet_v"] + quad))
            return tot

        q0 = _neg_marg_ll(0.0)
        res = spo.minimize_scalar(
            _neg_marg_ll,
            bounds=(0.0, 0.92),
            method="bounded",
            options={"xatol": 2e-3, "maxiter": 20},
        )
        r_opt = float(res.x) if np.isfinite(res.fun) else 0.0
        return (
            0.0
            if (not np.isfinite(res.fun) or q0 <= float(res.fun) + 1e-8)
            else float(np.clip(r_opt, 0.0, 0.92))
        )

    ecme_iters = {1, 4, 12, 28}
    rho_updated_since_last = False
    prev_ll = -np.inf
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        r_obs = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
        omr = max(1.0 - rho, 1e-5)

        ll = 0.0
        eta_ss = np.zeros(m_n, dtype=np.float64)
        a00 = 0.0
        a01 = 0.0
        a11 = 0.0
        b0 = np.zeros(l_n, dtype=np.float64)
        b1 = np.zeros(l_n, dtype=np.float64)
        # Store per-bucket posteriors needed for M-step.
        delta_posts: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
        ] = []

        for b in buckets:
            m = b.m
            g_b = len(b.groups)
            r_b = r_obs[b.idx_mat]  # (G, m, L)
            eye_m = np.eye(m, dtype=np.float64)
            r_corr = (1.0 - rho) * eye_m + rho * np.ones((m, m), dtype=np.float64)
            c_inv = -rho / (omr * (omr + m * rho))
            k_g = (1.0 / omr) * eye_m + c_inv * np.ones((m, m), dtype=np.float64)

            rhs_b = _pack_rhs(r_b, gamma, m)
            bp = _tree_bp_grouped_batch(
                tree, plan, b, rhs_b, omega_sq, tau_sq, rho, need_cov=True, need_diff_res=False
            )
            p_res_r = bp["p_resid"][:, :, :, 0]
            eta_hat_r = bp["eta_hat"][:, :, :, 0]
            del_hat_r = bp["delta_hat"][:, :, :, 0]

            if use_global:
                p_res_u = np.transpose(bp["p_resid"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, m, L)
                eta_u = np.transpose(bp["eta_hat"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, M, m)
                del_u = np.transpose(bp["delta_hat"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, L, m)

                c_mat = np.einsum("c,gjkc->gkj", gamma, p_res_u)
                c_mat = 0.5 * (c_mat + np.swapaxes(c_mat, -1, -2))
                mat_xi = eye_m[None, :, :] + c_mat @ r_corr[None, :, :]
                sign_x, ld_x = np.linalg.slogdet(mat_xi)
                ld_xi = np.where(sign_x > 0, ld_x, 0.0)
                v_xi = r_corr[None, :, :] @ np.linalg.solve(
                    mat_xi, np.broadcast_to(eye_m, mat_xi.shape)
                )
                v_xi = 0.5 * (v_xi + np.swapaxes(v_xi, -1, -2))
                rhs_xi = np.einsum("c,gkc->gk", gamma, p_res_r)
                xi_g = np.einsum("gij,gj->gi", v_xi, rhs_xi)

                eta_hat_g = eta_hat_r - np.einsum("gk,gkar->gar", xi_g, eta_u)
                eta_var_g = bp["eta_var"] + np.einsum("gkar,gkj,gjas->gars", eta_u, v_xi, eta_u)
                del_hat_g = del_hat_r - np.einsum("gk,gkcr->gcr", xi_g, del_u)
                del_var_g = bp["delta_var"] + np.einsum("gkcr,gkj,gjcs->gcrs", del_u, v_xi, del_u)
                quad_g = np.maximum(
                    np.sum(r_b * p_res_r, axis=(1, 2)) - np.sum(xi_g * rhs_xi, axis=1),
                    0.0,
                )
                ll += -0.5 * float(
                    np.sum(b.n_obs_g * np.log(2.0 * np.pi) + bp["logdet_v"] + ld_xi + quad_g)
                )
            else:
                xi_g = np.zeros((g_b, m), dtype=np.float64)
                v_xi = np.broadcast_to(r_corr, (g_b, m, m))
                eta_hat_g = eta_hat_r
                eta_var_g = bp["eta_var"]
                del_hat_g = del_hat_r
                del_var_g = bp["delta_var"]
                del_u = None
                quad_g = np.maximum(np.sum(r_b * p_res_r, axis=(1, 2)), 0.0)
                ll += -0.5 * float(
                    np.sum(b.n_obs_g * np.log(2.0 * np.pi) + bp["logdet_v"] + quad_g)
                )

            # Accumulate M-step sufficient statistics across all groups in bucket.
            if len(valid_branch_idx) > 0:
                eh_v = eta_hat_g[:, valid_branch_idx]  # (G, n_v, m)
                ev_v = eta_var_g[:, valid_branch_idx]  # (G, n_v, m, m)
                s_ea = np.einsum("gar,gas->gars", eh_v, eh_v) + ev_v
                eta_ss[valid_branch_idx] += np.einsum("rs,gars->a", k_g, s_ea)

            ones_k = k_g.sum(axis=0)  # (m,) = 1^T K_g
            a00 += float(g_b) * float(ones_k.sum())
            if use_global:
                a01 += float(np.sum(xi_g @ ones_k))
                s_xi = np.einsum("gr,gs->grs", xi_g, xi_g) + v_xi
                a11 += float(np.einsum("rs,grs->", k_g, s_xi))
                b0 += np.einsum("gcr,r->c", del_hat_g, ones_k)
                assert del_u is not None
                b1 += np.einsum("gr,rs,gcs->c", xi_g, k_g, del_hat_g) - np.einsum(
                    "rs,gjcs,gjr->c", k_g, del_u, v_xi
                )
            else:
                b0 += np.einsum("gcr,r->c", del_hat_g, ones_k)
            delta_posts.append((k_g, xi_g, v_xi, del_hat_g, del_var_g, del_u))

        pen_ll = ll - chung_eta * float(np.sum(np.log(tau_sq) + tau0_sq / tau_sq))
        if it > 2 and abs(pen_ll - prev_ll) < tol * (1.0 + abs(prev_ll)):
            if not rho_updated_since_last and multi_buckets:
                rho_cand = _ecme_optimize_rho(r_obs, gamma, omega_sq, tau_sq)
                rho_updated_since_last = True
                if abs(rho_cand - rho) >= 2e-3:
                    rho = rho_cand
                    prev_ll = pen_ll
                    continue
            break
        prev_ll = pen_ll

        # M-step: branch variances omega_a^2.
        for a in range(l_n, m_n - 1):
            omega_sq[a] = max(eta_ss[a] / s_n, 0.0) if valid_branch[a] else 0.0

        # M-step: (mu0, gamma) + tau_sq with Chung barrier.
        if use_global:
            det = max(a00 * a11 - a01 * a01, 1e-12)
            d_mu = (a11 * b0 - a01 * b1) / det
            d_gam = (a00 * b1 - a01 * b0) / det
            e_del_tot = np.zeros(l_n, dtype=np.float64)
            for k_g, xi_g, v_xi, del_hat_g, del_var_g, del_u in delta_posts:
                assert del_u is not None
                s_xi = np.einsum("gr,gs->grs", xi_g, xi_g) + v_xi
                tr_k_xi = float(np.einsum("rs,grs->", k_g, s_xi))
                res_all = del_hat_g - d_mu[None, :, None] - d_gam[None, :, None] * xi_g[:, None, :]
                q_mean = np.einsum("gcr,rs,gcs->c", res_all, k_g, res_all)
                q_var = np.einsum("rs,gcrs->c", k_g, del_var_g)
                q_cross = np.einsum("rs,gjcs,gjr->c", k_g, del_u, v_xi)
                e_del_tot += q_mean + q_var + (d_gam**2) * tr_k_xi + 2.0 * d_gam * q_cross
            mu0_new = mu0 + d_mu
            gam_new = gamma + d_gam
            xi_bar = a01 / max(a00, 1e-12)
            xi_scale_sq = max((a11 - 2.0 * xi_bar * a01 + (xi_bar**2) * a00) / s_n, 1e-12)
            mu0 = mu0_new + gam_new * xi_bar
            gamma = gam_new * np.sqrt(xi_scale_sq)
            if float(pi_bar @ gamma) < 0.0:
                gamma = -gamma
        else:
            d_mu = b0 / max(a00, 1e-12)
            mu0 = mu0 + d_mu
            e_del_tot = np.zeros(l_n, dtype=np.float64)
            for k_g, _xi_g, _v_xi, del_hat_g, del_var_g, _du in delta_posts:
                res_all = del_hat_g - d_mu[None, :, None]
                e_del_tot += np.einsum("gcr,rs,gcs->c", res_all, k_g, res_all) + np.einsum(
                    "rs,gcrs->c", k_g, del_var_g
                )

        tau_sq = (e_del_tot + 2.0 * chung_eta * tau0_sq) / (s_n + 2.0 * chung_eta)
        tau_sq = np.maximum(tau_sq, 1e-8)

        # ECME step: exact observed marginal log-likelihood update for rho in [0, 0.92].
        if multi_buckets and it in ecme_iters:
            r_post = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
            rho = _ecme_optimize_rho(r_post, gamma, omega_sq, tau_sq)
            rho_updated_since_last = True
        else:
            rho_updated_since_last = False

    # Final E-step at converged (mu0, gamma, omega_sq, tau_sq, rho) + full L x L covariances.
    r_obs = np.where(obs_mask, y_safe - mu0[None, :], 0.0)
    mu_hat = np.zeros((s_n, l_n), dtype=np.float64)
    v_mu = np.zeros((s_n, l_n, l_n), dtype=np.float64)
    xi_hat = np.zeros(s_n, dtype=np.float64)
    xi_var = np.ones(s_n, dtype=np.float64)
    ll = 0.0
    sig_tot = _sigma_total_dense(tree, omega_sq, tau_sq, gamma) if group_kind == "batch" else None

    for b in buckets:
        m = b.m
        r_b = r_obs[b.idx_mat]
        eye_m = np.eye(m, dtype=np.float64)
        r_corr = (1.0 - rho) * eye_m + rho * np.ones((m, m), dtype=np.float64)
        rhs_b = _pack_rhs(r_b, gamma, m)
        bp = _tree_bp_grouped_batch(
            tree, plan, b, rhs_b, omega_sq, tau_sq, rho, need_cov=True, need_diff_res=use_global
        )
        p_res_r = bp["p_resid"][:, :, :, 0]
        mu_hat_r = np.transpose(bp["s_mean"][:, :l_n, :, 0], (0, 2, 1))  # (G, m, L)

        if use_global:
            d_u_all = np.transpose(bp["diff_res"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, m, L)
            p_res_u = np.transpose(bp["p_resid"][:, :, :, 1:], (0, 3, 1, 2))  # (G, m, m, L)
            c_mat = np.einsum("c,gjkc->gkj", gamma, p_res_u)
            c_mat = 0.5 * (c_mat + np.swapaxes(c_mat, -1, -2))
            mat_xi = eye_m[None, :, :] + c_mat @ r_corr[None, :, :]
            sign_x, ld_x = np.linalg.slogdet(mat_xi)
            ld_xi = np.where(sign_x > 0, ld_x, 0.0)
            v_xi_all = r_corr[None, :, :] @ np.linalg.solve(
                mat_xi, np.broadcast_to(eye_m, mat_xi.shape)
            )
            v_xi_all = 0.5 * (v_xi_all + np.swapaxes(v_xi_all, -1, -2))
            rhs_xi = np.einsum("c,gkc->gk", gamma, p_res_r)
            xi_all = np.einsum("gij,gj->gi", v_xi_all, rhs_xi)
            quad_all = np.maximum(
                np.sum(r_b * p_res_r, axis=(1, 2)) - np.sum(xi_all * rhs_xi, axis=1),
                0.0,
            )
            ll += -0.5 * float(
                np.sum(b.n_obs_g * np.log(2.0 * np.pi) + bp["logdet_v"] + ld_xi + quad_all)
            )
        else:
            d_u_all = v_xi_all = xi_all = None
            quad_all = np.maximum(np.sum(r_b * p_res_r, axis=(1, 2)), 0.0)
            ll += -0.5 * float(np.sum(b.n_obs_g * np.log(2.0 * np.pi) + bp["logdet_v"] + quad_all))

        for gi, grp in enumerate(b.groups):
            bp_single = TreeBPGroupedResult(
                mu_hat=mu_hat_r[gi],
                s_mean=bp["s_mean"][gi, :, :, 0],
                s_var=bp["s_var"][gi],
                eta_hat=bp["eta_hat"][gi, :, :, 0],
                eta_var=bp["eta_var"][gi],
                delta_hat=bp["delta_hat"][gi, :, :, 0],
                delta_var=bp["delta_var"][gi],
                f_node=bp["f_node"][gi],
                logdet=float(bp["logdet"][gi]),
                logdet_v=float(bp["logdet_v"][gi]),
                p_resid=p_res_r[gi],
                diff_res=bp["diff_res"][gi, :, :, 0] if use_global else np.empty((0, 0)),
            )
            v_block = tree_bp_grouped_full_cov(tree, bp_single)  # (m, m, L, L)
            if use_global:
                assert d_u_all is not None and v_xi_all is not None and xi_all is not None
                d_u = d_u_all[gi]
                v_xi = v_xi_all[gi]
                xi_g = xi_all[gi]
                mu_res_g = mu_hat_r[gi] + np.einsum("k,krc->rc", xi_g, d_u)
                v_block = v_block + np.einsum("krc,kj,jsd->rscd", d_u, v_xi, d_u)
                xi_hat[grp] = xi_g
                xi_var[grp] = np.maximum(np.diag(v_xi), 0.0)
            else:
                mu_res_g = mu_hat_r[gi]

            if group_kind == "batch" and rho > 1e-6 and sig_tot is not None:
                # Exact Law-of-Total-Variance BLUP subtraction (zero small-batch deflation!).
                alpha_g = rho / (1.0 - rho + m * rho)
                gamma_g = rho * (1.0 - rho) / (1.0 - rho + m * rho)
                res_sum = mu_res_g.sum(axis=0)  # (L,)
                v_row_sum = v_block.sum(axis=1)  # (m, L, L)
                v_all_sum = v_block.sum(axis=(0, 1))  # (L, L)
                for r_i, s_idx in enumerate(grp):
                    mu_hat[s_idx] = mu0 + mu_res_g[r_i] - alpha_g * res_sum
                    v_adj = (
                        v_block[r_i, r_i]
                        - alpha_g * (v_row_sum[r_i] + v_row_sum[r_i].T)
                        + (alpha_g * alpha_g) * v_all_sum
                        + gamma_g * sig_tot
                    )
                    v_mu[s_idx] = 0.5 * (v_adj + v_adj.T)
            else:
                for r_i, s_idx in enumerate(grp):
                    mu_hat[s_idx] = mu0 + mu_res_g[r_i]
                    v_s = v_block[r_i, r_i]
                    v_mu[s_idx] = 0.5 * (v_s + v_s.T)

    # Longitudinal BIC penalizes by log(U) (biological donors, B7); batch BIC uses log(S).
    n_bic = g_n if group_kind == "donor" else s_n
    k_tree = l_n + int(valid_branch.sum()) + l_n + 1  # +1 for rho
    bic_val = -2.0 * ll + (k_tree + (l_n if use_global else 0)) * np.log(max(n_bic, 2))
    n_eff_top, _ = _top_lineage_global_metrics(tree, gamma)
    return ActivityTreeFit(
        mu0=mu0,
        gamma=gamma,
        omega_sq=omega_sq,
        tau_sq=tau_sq,
        xi_hat=xi_hat,
        xi_var=xi_var,
        mu_hat=mu_hat,
        v_mu=v_mu,
        global_axis_selected=use_global,
        bic_tree_only=bic_val if not use_global else np.nan,
        bic_with_global=bic_val if use_global else np.nan,
        loglik=ll,
        n_iter=n_iter,
        rho_donor=float(rho) if group_kind == "donor" else 0.0,
        rho_batch=float(rho) if group_kind == "batch" else 0.0,
        n_eff_top=n_eff_top,
    )


def fit_activity_tree(
    tree: CellTypeTree,
    y_obs: np.ndarray,
    v_level1: np.ndarray,
    pi_bar: np.ndarray,
    *,
    allow_global: bool = True,
    donor_codes: np.ndarray | None = None,
    batch_codes: np.ndarray | None = None,
    batch_mode: str = "none",
    max_iter: int = 80,
) -> ActivityTreeFit:
    """Fit identifiable Global + Branch + Leaf activity model with BIC + active-lineage gate.

    Supports longitudinal ``(1|donor)`` matrix Tree-BP (when ``U < S``) and REML/fixed
    ``batch_mode='adjust'`` residualization (B7/B8).
    """
    s_n = y_obs.shape[0]
    prec_obs = np.where(
        np.isfinite(v_level1) & (v_level1 > 0.0) & np.isfinite(y_obs),
        1.0 / np.maximum(v_level1, 1e-300),
        0.0,
    )

    is_long = False
    donor_groups: list[np.ndarray] = []
    if donor_codes is not None:
        dc = np.asarray(donor_codes, dtype=np.int64)
        uniq_u = np.unique(dc)
        if len(uniq_u) < s_n:
            is_long = True
            donor_groups = [np.flatnonzero(dc == u) for u in uniq_u]

    y_work = y_obs
    batch_re_mode = False
    batch_groups: list[np.ndarray] = []
    if batch_mode == "adjust" and batch_codes is not None:
        bc = np.asarray(batch_codes, dtype=np.int64)
        uniq_b = np.unique(bc)
        if len(uniq_b) >= 5 and not is_long:
            batch_re_mode = True
            batch_groups = [np.flatnonzero(bc == bv) for bv in uniq_b]
        elif len(uniq_b) >= 2:
            y_work = _subtract_small_batch_fixed(y_obs, prec_obs, bc)

    def _fit_one(use_g: bool) -> ActivityTreeFit:
        if is_long:
            return _fit_activity_em_grouped(
                tree,
                y_work,
                prec_obs,
                pi_bar,
                donor_groups,
                use_global=use_g,
                group_kind="donor",
                max_iter=min(max_iter, 60),
            )
        if batch_re_mode:
            return _fit_activity_em_grouped(
                tree,
                y_work,
                prec_obs,
                pi_bar,
                batch_groups,
                use_global=use_g,
                group_kind="batch",
                max_iter=min(max_iter, 60),
            )
        return _fit_activity_em(tree, y_work, prec_obs, pi_bar, use_global=use_g, max_iter=max_iter)

    fit_tree = _fit_one(False)

    n_top = tree.n_top_lineages
    n_eff_subj = len(donor_groups) if is_long else s_n
    can_identify_global = allow_global and (n_top >= 3) and (n_eff_subj >= max(6, n_top + 2))
    if not can_identify_global:
        return fit_tree

    fit_glob = _fit_one(True)
    n_eff_top, n_act_top = _top_lineage_global_metrics(tree, fit_glob.gamma)
    fit_glob.n_eff_top = n_eff_top
    if (
        fit_glob.bic_with_global < fit_tree.bic_tree_only
        and n_eff_top >= GLOBAL_MIN_NEFF_TOP
        and n_act_top >= 3
    ):
        fit_glob.bic_tree_only = fit_tree.bic_tree_only
        return fit_glob
    fit_tree.bic_with_global = fit_glob.bic_with_global
    fit_tree.n_eff_top = n_eff_top
    return fit_tree


# Part C: Full L x L Posterior Variance Closure & Multi-Tier Telescoping -------
def decompose_full_posterior(
    pi_hat: np.ndarray,
    v_pi: np.ndarray,
    mu_hat: np.ndarray,
    v_mu: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact Bayesian posterior expectation of ``V_obs = C + A + I + Delta`` for ``(S,L,L)``."""
    s_n, _l_n = pi_hat.shape
    w = np.full(s_n, 1.0 / s_n, dtype=np.float64) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    cent = w - w * w

    p_bar = w @ pi_hat
    pc = pi_hat - p_bar[None, :]
    s_p = (pc * w[:, None]).T @ pc

    m = mu_hat - mu_hat[0, 0]
    m_bar = w @ m
    mc = m - m_bar[None, :]
    s_m = (mc * w[:, None]).T @ mc

    y_hat = np.einsum("sl,sl->s", pi_hat, m)
    yc = y_hat - float(w @ y_hat)
    c_coord = pc @ m_bar
    a_coord = mc @ p_bar

    obs_raw = float(w @ (yc * yc))
    comp_raw = float(w @ (c_coord * c_coord))
    act_raw = float(w @ (a_coord * a_coord))
    int_raw = float(np.sum(s_p * s_m))

    k_mu = np.einsum("s,sij->ij", cent, v_mu)
    v_mbar = np.einsum("s,sij->ij", w * w, v_mu)
    k_pi = np.einsum("s,sij->ij", cent, v_pi)
    v_pbar = np.einsum("s,sij->ij", w * w, v_pi)

    obs_b = float(
        cent
        @ (
            np.einsum("si,sij,sj->s", pi_hat, v_mu, pi_hat)
            + np.einsum("si,sij,sj->s", m, v_pi, m)
            + np.einsum("sij,sij->s", v_pi, v_mu)
        )
    )
    comp_b = float(np.sum(s_p * v_mbar) + float(m_bar @ k_pi @ m_bar) + np.sum(k_pi * v_mbar))
    act_b = float(float(p_bar @ k_mu @ p_bar) + np.sum(s_m * v_pbar) + np.sum(v_pbar * k_mu))
    int_b = float(np.sum(s_p * k_mu) + np.sum(s_m * k_pi) + np.sum(k_pi * k_mu))

    observed = obs_raw + obs_b
    composition = comp_raw + comp_b
    activity = act_raw + act_b
    interaction = int_raw + int_b
    independent = composition + activity + interaction
    delta = observed - independent

    gamma_c = (
        float(np.clip(comp_raw / max(composition, 1e-15), 0.0, 1.0)) if composition > 0 else 0.0
    )
    gamma_a = float(np.clip(act_raw / max(activity, 1e-15), 0.0, 1.0)) if activity > 0 else 0.0
    atten = gamma_c * gamma_a
    delta_deatt = delta / max(atten, DELTA_ATTEN_FLOOR)

    return {
        "observed": observed,
        "independent": independent,
        "composition": composition,
        "activity": activity,
        "interaction": interaction,
        "delta": delta,
        "delta_deatt": delta_deatt,
        "eb_delta_attenuation": atten,
        "observed_eb_raw_plugin": obs_raw,
        "composition_share": composition / observed if observed > 0 else np.nan,
        "activity_share": activity / observed if observed > 0 else np.nan,
        "interaction_share": interaction / observed if observed > 0 else np.nan,
        "delta_share": delta / observed if observed > 0 else np.nan,
    }


def aggregate_tier_posteriors(
    tree: CellTypeTree,
    tln_fit: TLNTreeFit,
    mu_hat_leaf: np.ndarray,
    v_mu_leaf: np.ndarray,
    tier_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bottom-up aggregation of leaf posteriors onto an exact antichain ``tier_nodes`` (B2)."""
    s_n = mu_hat_leaf.shape[0]
    t_n = len(tier_nodes)
    l_n = tree.n_leaves

    m_mat = np.zeros((t_n, l_n), dtype=np.float64)
    for idx, node in enumerate(tier_nodes):
        m_mat[idx, tree.leaf_indices[int(node)]] = 1.0
    col_sum = m_mat.sum(axis=0)
    if not np.all(col_sum == 1.0):
        raise ValueError(
            f"tier_nodes must form an exact antichain partitioning all {l_n} leaves once "
            f"(min_cover={col_sum.min():.0f}, max_cover={col_sum.max():.0f})"
        )

    pi_t = np.einsum("tl,sl->st", m_mat, tln_fit.pi_hat)
    v_pi_t = np.einsum("ti,sij,uj->stu", m_mat, tln_fit.v_pi, m_mat)

    mu_t = np.zeros((s_n, t_n), dtype=np.float64)
    w_cond_mat = np.zeros((s_n, t_n, l_n), dtype=np.float64)
    extra_diag_v = np.zeros((s_n, t_n), dtype=np.float64)

    for idx, node in enumerate(tier_nodes):
        nd = int(node)
        lf_idx = tree.leaf_indices[nd]
        w_sub, v_w_sub = tln_subtree_moments(tree, tln_fit.node_fits, root_node=nd, n_samples=s_n)
        w_cond_mat[:, idx, lf_idx] = w_sub
        m_sub = mu_hat_leaf[:, lf_idx]
        v_m_sub = v_mu_leaf[:, lf_idx, :][:, :, lf_idx]
        mu_t[:, idx] = np.einsum("sk,sk->s", w_sub, m_sub)
        extra_diag_v[:, idx] = np.einsum("si,sij,sj->s", m_sub, v_w_sub, m_sub) + np.einsum(
            "sij,sij->s", v_w_sub, v_m_sub
        )

    v_mu_t = np.einsum("sti,sij,suj->stu", w_cond_mat, v_mu_leaf, w_cond_mat)
    for idx in range(t_n):
        v_mu_t[:, idx, idx] += extra_diag_v[:, idx]
    v_mu_t = 0.5 * (v_mu_t + np.swapaxes(v_mu_t, -1, -2))
    return pi_t, v_pi_t, mu_t, v_mu_t


def raw_bulk_variance_diagnostic(
    root_counts: np.ndarray,
    root_sums: np.ndarray,
    root_sse: np.ndarray,
    weights: np.ndarray | None = None,
) -> float:
    """Exact bias-corrected nonparametric bulk variance ``V_obs_raw`` from root sufficient stats."""
    valid = root_counts >= 2
    if int(valid.sum()) < 2:
        return float("nan")
    n_v = root_counts[valid].astype(np.float64)
    z_bar = root_sums[valid] / n_v
    v_y = root_sse[valid] / (n_v * (n_v - 1.0))
    w = (
        np.full(len(z_bar), 1.0 / len(z_bar), dtype=np.float64)
        if weights is None
        else np.asarray(weights, float)[valid]
    )
    w = w / w.sum()
    zc = z_bar - float(w @ z_bar)
    cent = w - w * w
    return float(w @ (zc * zc) - cent @ v_y)


# Variance inference: cached TLN + LOO / delete-d jackknife + paired perms -----
def _subject_weights(donor_ids: np.ndarray) -> np.ndarray:
    """Equal weight per biological donor (split equally across repeated visits)."""
    _, inv, cnts = np.unique(donor_ids, return_inverse=True, return_counts=True)
    w = 1.0 / cnts[inv].astype(np.float64)
    return w / w.sum()


def _resolve_batch_codes(stats: SufficientStats, batch_col: str | None) -> np.ndarray | None:
    if batch_col is None or batch_col not in stats.sample_obs.columns:
        return None
    col = stats.sample_obs[batch_col]
    if col.isna().any():
        return None
    uniq, codes = np.unique(col.astype(str).to_numpy(), return_inverse=True)
    return codes if len(uniq) >= 2 else None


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


def _run_delta_permutation_test(
    pi_t: np.ndarray,
    v_pi_t: np.ndarray,
    mu_t: np.ndarray,
    v_mu_t: np.ndarray,
    w_s: np.ndarray,
    obs_delta: float,
    *,
    stats: SufficientStats,
    batch_col: str | None,
    n_permutations: int,
    seed: int,
) -> tuple[float, float, float]:
    """Paired-EB permutation test returning ``(null_mean, delta_vs_perm, p)`` (NaN if 0 blocks)."""
    u_n = stats.n_donors
    if n_permutations <= 0 or u_n < 4:
        return np.nan, np.nan, np.nan
    batches = (
        stats.sample_obs[batch_col].astype(str).to_numpy()
        if (
            batch_col is not None
            and batch_col in stats.sample_obs.columns
            and not stats.sample_obs[batch_col].isna().any()
        )
        else None
    )
    subjects = stats.donor_ids if stats.is_longitudinal else None
    mode, blocks = _build_perm_blocks(stats.n_samples, batches=batches, subjects=subjects)
    # Guard B7: zero exchangeable blocks of size >= 2 -> NaN (never fake p = 1.0).
    if mode != "unrestricted" and not any(len(b) >= 2 for b in blocks):
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    row_idx = np.arange(stats.n_samples)
    null_deltas = np.empty(n_permutations, dtype=np.float64)
    for bi in range(n_permutations):
        perm = _draw_permutation(row_idx, mode, blocks, rng)
        null_deltas[bi] = decompose_full_posterior(
            pi_t[perm], v_pi_t[perm], mu_t, v_mu_t, weights=w_s
        )["delta"]
    null_mean = float(np.mean(null_deltas))
    p_val = float(
        (np.sum(np.abs(null_deltas - null_mean) >= abs(obs_delta - null_mean) - 1e-12) + 1)
        / (n_permutations + 1)
    )
    return null_mean, float(obs_delta - null_mean), p_val


_VAR_WORKER_CTX: dict | None = None


def _init_variance_worker(ctx: dict) -> None:
    """Store shared read-only stratum context once per spawned variance worker."""
    global _VAR_WORKER_CTX
    _VAR_WORKER_CTX = ctx


def _fit_variance_feature_from_ctx(
    ctx: dict, r_idx: int
) -> tuple[int, ActivityTreeFit, list[dict]]:
    """Fit ActivityTreeFit, tiers, permutation p, and jackknife SEs for one feature."""
    stats: SufficientStats = ctx["stats"]
    tree = stats.tree
    l_n = tree.n_leaves
    node_counts = ctx["node_counts"]
    node_sums = ctx["node_sums"]
    node_sse = ctx["node_sse"]
    node_inv = ctx["node_inv"]
    v_l1_all = ctx["v_l1_all"]
    obs_means_all = ctx["obs_means_all"]
    w_s = ctx["w_s"]
    donor_codes = ctx["donor_codes"]
    batch_codes = ctx["batch_codes"]
    eff_batch_mode = ctx["eff_batch_mode"]
    batch_col = ctx["batch_col"]
    tln_fit: TLNTreeFit = ctx["tln_fit"]
    tln_unadj: TLNTreeFit | None = ctx["tln_unadj"]
    pi_bar = ctx["pi_bar"]
    tiers_to_eval = ctx["tiers_to_eval"]
    jk_folds_cache = ctx["jk_folds_cache"]
    jk_keys = ctx["jk_keys"]
    jk_mode = ctx["jk_mode"]
    jk_scale = ctx["jk_scale"]
    u_n = ctx["u_n"]
    n_permutations = ctx["n_permutations"]
    seed = ctx["seed"]

    fname = str(stats.feature_names[r_idx])
    act_fit = fit_activity_tree(
        tree,
        obs_means_all[:, :l_n, r_idx],
        v_l1_all[:, :l_n, r_idx],
        pi_bar,
        donor_codes=donor_codes if stats.is_longitudinal else None,
        batch_codes=batch_codes,
        batch_mode=eff_batch_mode,
    )

    v_obs_unadj = np.nan
    if eff_batch_mode == "adjust" and tln_unadj is not None:
        act_unadj = fit_activity_tree(
            tree,
            obs_means_all[:, :l_n, r_idx],
            v_l1_all[:, :l_n, r_idx],
            w_s @ tln_unadj.pi_hat,
            donor_codes=donor_codes if stats.is_longitudinal else None,
            batch_mode="unadjusted",
        )
        v_obs_unadj = decompose_full_posterior(
            tln_unadj.pi_hat, tln_unadj.v_pi, act_unadj.mu_hat, act_unadj.v_mu, weights=w_s
        )["observed"]

    v_raw = raw_bulk_variance_diagnostic(
        node_counts[:, tree.root],
        node_sums[:, tree.root, r_idx],
        node_sse[:, tree.root, r_idx],
        weights=w_s,
    )

    # Evaluate each tier's point estimate + paired permutation p.
    tier_ests: dict[str, dict] = {}
    for t_nm in tiers_to_eval:
        if t_nm == tree.tier_names[-1]:
            pt, vpt, mt, vmt = tln_fit.pi_hat, tln_fit.v_pi, act_fit.mu_hat, act_fit.v_mu
        else:
            pt, vpt, mt, vmt = aggregate_tier_posteriors(
                tree, tln_fit, act_fit.mu_hat, act_fit.v_mu, tree.tier_nodes[t_nm]
            )
        est = decompose_full_posterior(pt, vpt, mt, vmt, weights=w_s)
        est["feature"] = fname
        est["tier"] = t_nm
        est["batch_mode"] = eff_batch_mode
        est["v_obs_unadjusted"] = v_obs_unadj if np.isfinite(v_obs_unadj) else est["observed"]
        est["v_obs_raw_diag"] = v_raw
        est["v_obs_eb_to_raw"] = (
            est["observed"] / v_raw if (np.isfinite(v_raw) and v_raw > 0) else np.nan
        )
        est["global_axis_selected"] = bool(act_fit.global_axis_selected)
        est["rho_donor"] = float(act_fit.rho_donor)
        est["rho_batch"] = float(act_fit.rho_batch)

        n_mean, d_vp, p_val = _run_delta_permutation_test(
            pt,
            vpt,
            mt,
            vmt,
            w_s,
            float(est["delta"]),
            stats=stats,
            batch_col=batch_col,
            n_permutations=n_permutations,
            seed=seed + r_idx,
        )
        est["delta_perm_null_mean"] = n_mean
        est["delta_vs_perm"] = d_vp
        est["delta_perm_p"] = p_val
        tier_ests[t_nm] = est

    # Jackknife SEs across all requested tiers using cached sub_tln folds!
    if jk_folds_cache:
        n_f = len(jk_folds_cache)
        fold_vals = {
            t_nm: {k: np.empty(n_f, dtype=np.float64) for k in jk_keys} for t_nm in tiers_to_eval
        }
        warm_act = (act_fit.mu0, act_fit.gamma, act_fit.omega_sq, act_fit.tau_sq)
        for fi, (keep, sub_dc, sub_w, sub_bc, sub_tln) in enumerate(jk_folds_cache):
            sub_counts = node_counts[keep]
            sub_sums = node_sums[keep]
            sub_sse = node_sse[keep]
            sub_inv = None if node_inv is None else node_inv[keep]
            sub_vl1, _, _ = compute_level1_variance(
                sub_counts,
                sub_sse[:, :, r_idx : r_idx + 1],
                sub_inv,
                normalized=stats.normalized,
                tree=tree,
                sums=sub_sums[:, :, r_idx : r_idx + 1],
            )
            sub_means = np.full((int(keep.sum()), l_n), np.nan, dtype=np.float64)
            pos_s = sub_counts[:, :l_n] > 0
            np.divide(
                sub_sums[:, :l_n, r_idx],
                sub_counts[:, :l_n],
                out=sub_means,
                where=pos_s,
            )
            sub_prec = np.where(
                np.isfinite(sub_vl1[:, :l_n, 0])
                & (sub_vl1[:, :l_n, 0] > 0.0)
                & np.isfinite(sub_means),
                1.0 / np.maximum(sub_vl1[:, :l_n, 0], 1e-300),
                0.0,
            )
            sub_long = len(np.unique(sub_dc)) < int(keep.sum())
            sub_y_work = sub_means
            if eff_batch_mode == "adjust" and sub_bc is not None and not sub_long:
                n_b_sub = len(np.unique(sub_bc))
                if n_b_sub >= 5:
                    sub_b_grps = [np.flatnonzero(sub_bc == bv) for bv in np.unique(sub_bc)]
                    sub_act = _fit_activity_em_grouped(
                        tree,
                        sub_y_work,
                        sub_prec,
                        sub_w @ sub_tln.pi_hat,
                        sub_b_grps,
                        use_global=act_fit.global_axis_selected,
                        group_kind="batch",
                        max_iter=3,
                        tol=1e-3,
                        warm_params=warm_act,
                        warm_rho=act_fit.rho_batch,
                    )
                else:
                    sub_y_work = _subtract_small_batch_fixed(sub_means, sub_prec, sub_bc)
                    sub_act = _fit_activity_em(
                        tree,
                        sub_y_work,
                        sub_prec,
                        sub_w @ sub_tln.pi_hat,
                        use_global=act_fit.global_axis_selected,
                        max_iter=4,
                        tol=1e-3,
                        warm_params=warm_act,
                    )
            elif sub_long:
                if eff_batch_mode == "adjust" and sub_bc is not None:
                    sub_y_work = _subtract_small_batch_fixed(sub_means, sub_prec, sub_bc)
                sub_d_grps = [np.flatnonzero(sub_dc == u) for u in np.unique(sub_dc)]
                sub_act = _fit_activity_em_grouped(
                    tree,
                    sub_y_work,
                    sub_prec,
                    sub_w @ sub_tln.pi_hat,
                    sub_d_grps,
                    use_global=act_fit.global_axis_selected,
                    group_kind="donor",
                    max_iter=3,
                    tol=1e-3,
                    warm_params=warm_act,
                    warm_rho=act_fit.rho_donor,
                )
            else:
                sub_act = _fit_activity_em(
                    tree,
                    sub_y_work,
                    sub_prec,
                    sub_w @ sub_tln.pi_hat,
                    use_global=act_fit.global_axis_selected,
                    max_iter=4,
                    tol=1e-3,
                    warm_params=warm_act,
                )

            for t_nm in tiers_to_eval:
                if t_nm == tree.tier_names[-1]:
                    sp_t, svp_t, sm_t, svm_t = (
                        sub_tln.pi_hat,
                        sub_tln.v_pi,
                        sub_act.mu_hat,
                        sub_act.v_mu,
                    )
                else:
                    sp_t, svp_t, sm_t, svm_t = aggregate_tier_posteriors(
                        tree, sub_tln, sub_act.mu_hat, sub_act.v_mu, tree.tier_nodes[t_nm]
                    )
                sub_est = decompose_full_posterior(sp_t, svp_t, sm_t, svm_t, weights=sub_w)
                for k in jk_keys:
                    fold_vals[t_nm][k][fi] = sub_est[k]

        t_crit = float(sps.t.ppf(0.975, df=max(u_n - 1, 1)))
        for t_nm in tiers_to_eval:
            est = tier_ests[t_nm]
            for k in jk_keys:
                arr = fold_vals[t_nm][k]
                fin = np.isfinite(arr)
                if fin.sum() >= 3:
                    arr_f = arr[fin]
                    se_k = float(np.sqrt(jk_scale * np.sum((arr_f - arr_f.mean()) ** 2)))
                    est[f"{k}_se"] = se_k
                    est[f"{k}_low"] = est[k] - t_crit * se_k
                    est[f"{k}_high"] = est[k] + t_crit * se_k
                else:
                    est[f"{k}_se"] = est[f"{k}_low"] = est[f"{k}_high"] = np.nan
            est["jackknife_mode"] = jk_mode
    else:
        for t_nm in tiers_to_eval:
            est = tier_ests[t_nm]
            for k in jk_keys:
                est[f"{k}_se"] = est[f"{k}_low"] = est[f"{k}_high"] = np.nan
            est["jackknife_mode"] = jk_mode

    # Exact 4-term multi-tier transfers relative to coarsest evaluated tier (B8).
    base_est = tier_ests[tiers_to_eval[0]]
    feat_rows: list[dict] = []
    for t_nm in tiers_to_eval:
        est = tier_ests[t_nm]
        est["delta_comp_from_coarse"] = float(est["composition"] - base_est["composition"])
        est["delta_act_from_coarse"] = float(est["activity"] - base_est["activity"])
        est["delta_int_from_coarse"] = float(est["interaction"] - base_est["interaction"])
        est["delta_delta_from_coarse"] = float(est["delta"] - base_est["delta"])
        feat_rows.append(est)
    return r_idx, act_fit, feat_rows


def _variance_worker_entry(r_idx: int) -> tuple[int, ActivityTreeFit, list[dict]]:
    assert _VAR_WORKER_CTX is not None
    return _fit_variance_feature_from_ctx(_VAR_WORKER_CTX, r_idx)


def fit_stratum_variance_batch(
    stats: SufficientStats,
    feature_indices: Sequence[int] | None = None,
    *,
    tier: str | None = "all",
    batch_col: str | None = None,
    batch_mode: str = "adjust",
    n_permutations: int = 199,
    max_exact_loo: int = 100,
    n_delete_d_folds: int = 50,
    seed: int = 0,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, TLNTreeFit, dict[int, ActivityTreeFit]]:
    """Decompose variance across multiple features & tiers, caching TLN + LOO folds ONCE (B8).

    When ``tier='all'``, evaluates every tier in ``tree.tier_names`` and appends exact 4-term
    multi-tier transfer columns ``delta_{comp,act,int,delta}_from_coarse`` satisfying
    ``dC + dA + dI + dDelta == 0``. Pass ``n_jobs > 1`` (or ``-1`` for all CPUs) to fit
    features concurrently across spawned worker processes while preserving exact row order.
    """
    if batch_mode not in ("adjust", "unadjusted"):
        raise ValueError(f"batch_mode must be 'adjust' or 'unadjusted', got {batch_mode!r}")
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError(f"n_jobs must be >= 1 or -1, got {n_jobs!r}")
    eff_jobs = (os.cpu_count() or 1) if n_jobs == -1 else int(n_jobs)

    tree = stats.tree
    r_indices = (
        list(range(stats.n_features))
        if feature_indices is None
        else [int(i) for i in feature_indices]
    )
    if tier is None:
        tiers_to_eval = [tree.tier_names[-1]]
    elif tier == "all":
        tiers_to_eval = list(tree.tier_names)
    else:
        if tier not in tree.tier_nodes:
            raise KeyError(f"tier {tier!r} not in tree tiers {tree.tier_names}")
        tiers_to_eval = [tier]

    node_counts, node_sums, node_sse, node_inv = stats.roll_up()
    v_l1_all, _, _ = compute_level1_variance(
        node_counts, node_sse, node_inv, normalized=stats.normalized, tree=tree, sums=node_sums
    )
    obs_means_all = stats.node_means(node_counts, node_sums)

    w_s = _subject_weights(stats.donor_ids)
    _, donor_codes = np.unique(stats.donor_ids, return_inverse=True)
    batch_codes = _resolve_batch_codes(stats, batch_col)
    eff_batch_mode = batch_mode if batch_codes is not None else "unadjusted"

    # 1. Fit TLN ONCE across all features!
    tln_fit = fit_tln_tree(
        tree,
        node_counts,
        donor_codes=donor_codes if stats.is_longitudinal else None,
        batch_codes=batch_codes,
        batch_mode=eff_batch_mode,
        compute_se=False,
    )
    tln_unadj = (
        fit_tln_tree(
            tree,
            node_counts,
            donor_codes=donor_codes if stats.is_longitudinal else None,
            batch_mode="none",
            compute_se=False,
        )
        if eff_batch_mode == "adjust"
        else None
    )
    pi_bar = w_s @ tln_fit.pi_hat

    # 2. Precompute jackknife folds and cached sub_tln ONCE across all features!
    uniq_u = np.unique(stats.donor_ids)
    u_n = len(uniq_u)
    jk_keys = (
        "observed",
        "composition",
        "activity",
        "interaction",
        "delta",
        "delta_deatt",
        "composition_share",
        "activity_share",
        "interaction_share",
        "delta_share",
    )
    jk_folds_cache: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, TLNTreeFit]
    ] = []
    jk_mode = "insufficient_donors"
    jk_scale = 0.0
    if u_n >= 4 and (max_exact_loo > 0 or n_delete_d_folds > 0):
        if u_n <= max_exact_loo:
            folds = [[u] for u in uniq_u]
            n_f = u_n
            jk_mode = "exact_loo"
        elif n_delete_d_folds > 0:
            rng_jk = np.random.default_rng(seed + 17)
            perm_u = rng_jk.permutation(uniq_u)
            n_f = min(n_delete_d_folds, u_n)
            folds = [arr.tolist() for arr in np.array_split(perm_u, n_f)]
            jk_mode = f"delete_d_{n_f}"
        else:
            folds = []
            n_f = 0
        jk_scale = (n_f - 1.0) / n_f if n_f > 0 else 0.0

        for drop_u in folds:
            keep = ~np.isin(stats.donor_ids, drop_u)
            sub_counts = node_counts[keep]
            sub_donors = stats.donor_ids[keep]
            _, sub_dc = np.unique(sub_donors, return_inverse=True)
            sub_w = _subject_weights(sub_donors)
            sub_bc = None
            if batch_codes is not None:
                ub_s, sub_bc_raw = np.unique(batch_codes[keep], return_inverse=True)
                if len(ub_s) >= 2:
                    sub_bc = sub_bc_raw
            sub_tln = fit_tln_tree(
                tree,
                sub_counts,
                donor_codes=sub_dc if len(np.unique(sub_donors)) < int(keep.sum()) else None,
                batch_codes=sub_bc,
                batch_mode=eff_batch_mode if sub_bc is not None else "unadjusted",
                warm_starts=tln_fit.node_fits,
                warm_keep=keep,
                max_iter=2,
                tol=1e-3,
                max_newton=4,
                newton_tol=1e-5,
                compute_se=False,
            )
            jk_folds_cache.append((keep, sub_dc, sub_w, sub_bc, sub_tln))

    # 3. Fit ActivityTreeFit & decompose every requested feature across every requested tier.
    feat_ctx = {
        "stats": stats,
        "node_counts": node_counts,
        "node_sums": node_sums,
        "node_sse": node_sse,
        "node_inv": node_inv,
        "v_l1_all": v_l1_all,
        "obs_means_all": obs_means_all,
        "w_s": w_s,
        "donor_codes": donor_codes,
        "batch_codes": batch_codes,
        "eff_batch_mode": eff_batch_mode,
        "batch_col": batch_col,
        "tln_fit": tln_fit,
        "tln_unadj": tln_unadj,
        "pi_bar": pi_bar,
        "tiers_to_eval": tiers_to_eval,
        "jk_folds_cache": jk_folds_cache,
        "jk_keys": jk_keys,
        "jk_mode": jk_mode,
        "jk_scale": jk_scale,
        "u_n": u_n,
        "n_permutations": n_permutations,
        "seed": seed,
    }

    if eff_jobs > 1 and len(r_indices) > 1:
        max_w = min(eff_jobs, len(r_indices))
        try:
            with ProcessPoolExecutor(
                max_workers=max_w,
                mp_context=mp.get_context("spawn"),
                initializer=_init_variance_worker,
                initargs=(feat_ctx,),
            ) as pool:
                per_feat = list(pool.map(_variance_worker_entry, r_indices))
        except (OSError, PermissionError):
            per_feat = [_fit_variance_feature_from_ctx(feat_ctx, r_idx) for r_idx in r_indices]
    else:
        per_feat = [_fit_variance_feature_from_ctx(feat_ctx, r_idx) for r_idx in r_indices]

    act_fits: dict[int, ActivityTreeFit] = {}
    all_rows: list[dict] = []
    for r_idx, act_fit, feat_rows in per_feat:
        act_fits[r_idx] = act_fit
        all_rows.extend(feat_rows)

    return pd.DataFrame(all_rows), tln_fit, act_fits


def fit_stratum_variance(
    stats: SufficientStats,
    feature_idx: int,
    *,
    tier: str | None = None,
    batch_col: str | None = None,
    batch_mode: str = "adjust",
    n_permutations: int = 199,
    max_exact_loo: int = 100,
    n_delete_d_folds: int = 50,
    seed: int = 0,
) -> tuple[dict, TLNTreeFit, ActivityTreeFit]:
    """Single-feature wrapper around ``fit_stratum_variance_batch``."""
    df_out, tln_fit, act_fits = fit_stratum_variance_batch(
        stats,
        [int(feature_idx)],
        tier=tier,
        batch_col=batch_col,
        batch_mode=batch_mode,
        n_permutations=n_permutations,
        max_exact_loo=max_exact_loo,
        n_delete_d_folds=n_delete_d_folds,
        seed=seed,
    )
    return df_out.iloc[0].to_dict(), tln_fit, act_fits[int(feature_idx)]


# Part D: Adaptive Frontier + P::other + Louis Bootstrap + Cascading Telescoping
@dataclass
class _FrontierUnit:
    """One atomic unit on the adaptive contrast frontier (tree node OR P::other composite)."""

    name: str
    parent_node: int
    tree_node: int | None  # None iff composite P::other
    is_leaf: bool
    is_composite: bool
    constituent_nodes: tuple[int, ...]
    leaf_indices: np.ndarray
    counts: np.ndarray  # (S,)
    sums: np.ndarray  # (S, R)
    sse: np.ndarray  # (S, R)
    sum_inv_lib: np.ndarray | None  # (S,)


@dataclass
class TreeContrastResult:
    """Unified donor contrast, cell-type effects, and branch telescoping outputs."""

    donor_split: pd.DataFrame
    celltypes: pd.DataFrame
    telescoping: pd.DataFrame
    frontier_nodes: np.ndarray
    rolled_up_map: dict[str, str]
    diagnostics: dict = field(default_factory=dict)


def _exposure_identifiable(x_sub: np.ndarray) -> bool:
    """Exact alignment with ``_prune_design_cols`` (``n_ok > p_eff + 1``, B3)."""
    return _prune_design_cols(x_sub) is not None


def _unit_is_estimable(
    n_vec: np.ndarray,
    donor_ids: np.ndarray,
    exposure_vals: np.ndarray,
    exposure_type: str,
    design_x: np.ndarray,
    min_donors_per_arm: int,
) -> bool:
    """Check unique biological donor support and design identifiability for one node/composite."""
    pos = n_vec >= 1
    if exposure_type == "binary":
        n0 = len(np.unique(donor_ids[pos & (exposure_vals == 0)]))
        n1 = len(np.unique(donor_ids[pos & (exposure_vals == 1)]))
        if n0 < min_donors_per_arm or n1 < min_donors_per_arm:
            return False
    else:
        n_u = len(np.unique(donor_ids[pos]))
        if n_u < max(2 * min_donors_per_arm, 6):
            return False
        if float(np.std(exposure_vals[pos])) < 1e-12:
            return False
    return _exposure_identifiable(design_x[pos])


def _pool_children_parallel_axis(
    child_nodes: Sequence[int],
    node_counts: np.ndarray,
    node_sums: np.ndarray,
    node_sse: np.ndarray,
    node_inv: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact Chan parallel-axis sufficient-statistic pooling across unsupported siblings."""
    s_n, _, r_n = node_sums.shape
    c_tot = np.zeros(s_n, dtype=np.int64)
    t_tot = np.zeros((s_n, r_n), dtype=np.float64)
    q_tot = np.zeros((s_n, r_n), dtype=np.float64)
    inv_tot = np.zeros(s_n, dtype=np.float64) if node_inv is not None else None

    for u in child_nodes:
        c_u = node_counts[:, u]
        t_u = node_sums[:, u, :]
        q_u = node_sse[:, u, :]
        both = (c_tot > 0) & (c_u > 0)
        only_u = (c_tot == 0) & (c_u > 0)
        if both.any():
            na = c_tot[both].astype(np.float64)[:, None]
            nb = c_u[both].astype(np.float64)[:, None]
            ma = t_tot[both] / na
            mb = t_u[both] / nb
            diff = mb - ma
            q_tot[both] = q_tot[both] + q_u[both] + (na * nb / (na + nb)) * (diff * diff)
            t_tot[both] = t_tot[both] + t_u[both]
            c_tot[both] = c_tot[both] + c_u[both]
        if only_u.any():
            c_tot[only_u] = c_u[only_u]
            t_tot[only_u] = t_u[only_u]
            q_tot[only_u] = q_u[only_u]
        if inv_tot is not None and node_inv is not None:
            inv_tot += node_inv[:, u]

    return c_tot, t_tot, q_tot, inv_tot


def _select_adaptive_frontier(
    tree: CellTypeTree,
    node_counts: np.ndarray,
    node_sums: np.ndarray,
    node_sse: np.ndarray,
    node_inv: np.ndarray | None,
    donor_ids: np.ndarray,
    exposure_vals: np.ndarray,
    exposure_type: str,
    design_x: np.ndarray,
    *,
    min_donors_per_arm: int = 3,
) -> tuple[
    list[_FrontierUnit],
    dict[str, str],
    np.ndarray,
    dict[int, list[int | str]],
    dict[str, _FrontierUnit],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """Select the finest arm-supported frontier ``F`` with ``P::other`` pooling and root guard.

    Implements B3 + Spec 1:
      - Never pushes ``tree.root`` into ``F``.
      - Counts unique biological ``donor_ids`` per arm and uses ``_prune_design_cols``.
      - Pools ``|U_P| >= 2`` unsupported children into ``P::other`` iff ``|E_P| >= 2`` AND
        ``P::other`` itself passes estimability; NEVER merges ``P::other`` into a named sibling.
    """
    m_n = tree.n_nodes
    l_n = tree.n_leaves
    estimable = np.zeros(m_n, dtype=bool)
    for v in range(m_n - 1):
        estimable[v] = _unit_is_estimable(
            node_counts[:, v], donor_ids, exposure_vals, exposure_type, design_x, min_donors_per_arm
        )

    frontier_units: list[_FrontierUnit] = []
    rolled_up: dict[str, str] = {}
    effective_children: dict[int, list[int | str]] = {}
    composite_units: dict[str, _FrontierUnit] = {}
    composite_members: dict[str, list[str]] = {}
    rollup_triggers: dict[str, list[str]] = {}
    existing_names = set(str(x) for x in tree.node_names)

    def _make_node_unit(nd: int) -> _FrontierUnit:
        return _FrontierUnit(
            name=str(tree.node_names[nd]),
            parent_node=int(tree.parent[nd]),
            tree_node=nd,
            is_leaf=nd < l_n,
            is_composite=False,
            constituent_nodes=(nd,),
            leaf_indices=tree.leaf_indices[nd],
            counts=node_counts[:, nd],
            sums=node_sums[:, nd, :],
            sse=node_sse[:, nd, :],
            sum_inv_lib=None if node_inv is None else node_inv[:, nd],
        )

    def _unique_other_name(par_name: str) -> str:
        cand = f"{par_name}::other"
        k = 2
        while cand in existing_names or cand in composite_units:
            cand = f"{par_name}::other_{k}"
            k += 1
        existing_names.add(cand)
        return cand

    def _descend(node: int) -> None:
        ch = tree.children[node]
        if len(ch) == 0:
            if bool(estimable[node]):
                frontier_units.append(_make_node_unit(node))
            else:
                rolled_up[str(tree.node_names[node])] = "__unestimable__"
            return

        e_ch = [int(c) for c in ch if bool(estimable[int(c)])]
        u_ch = [int(c) for c in ch if not bool(estimable[int(c)])]

        # Case 1: every child estimable -> descend into all children.
        if len(u_ch) == 0:
            effective_children[node] = [int(c) for c in ch]
            for c in ch:
                _descend(int(c))
            return

        # Case 2 (Root guard B3): NEVER place tree.root in frontier!
        if node == tree.root:
            effective_children[node] = list(e_ch)
            rollup_triggers[ROOT_NAME] = [str(tree.node_names[u]) for u in u_ch]
            for c in e_ch:
                _descend(c)
            for u in u_ch:
                for lf in tree.leaf_indices[u]:
                    rolled_up[str(tree.node_names[int(lf)])] = "__unestimable__"
            return

        # Case 3 (Spec 1): P::other residual pooling when |E_P| >= 2 and |U_P| >= 2.
        if len(e_ch) >= 2 and len(u_ch) >= 2:
            c_oth, t_oth, q_oth, inv_oth = _pool_children_parallel_axis(
                u_ch, node_counts, node_sums, node_sse, node_inv
            )
            if _unit_is_estimable(
                c_oth, donor_ids, exposure_vals, exposure_type, design_x, min_donors_per_arm
            ):
                other_nm = _unique_other_name(str(tree.node_names[node]))
                lf_oth = np.sort(np.concatenate([tree.leaf_indices[u] for u in u_ch]))
                comp_u = _FrontierUnit(
                    name=other_nm,
                    parent_node=node,
                    tree_node=None,
                    is_leaf=False,
                    is_composite=True,
                    constituent_nodes=tuple(u_ch),
                    leaf_indices=lf_oth,
                    counts=c_oth,
                    sums=t_oth,
                    sse=q_oth,
                    sum_inv_lib=inv_oth,
                )
                composite_units[other_nm] = comp_u
                composite_members[other_nm] = [str(tree.node_names[u]) for u in u_ch]
                effective_children[node] = [*e_ch, other_nm]
                for c in e_ch:
                    _descend(c)
                frontier_units.append(comp_u)
                for lf in lf_oth:
                    rolled_up[str(tree.node_names[int(lf)])] = other_nm
                return

        # Case 4 (Zero-contamination fallback): roll up entire parent P if estimable.
        if bool(estimable[node]):
            frontier_units.append(_make_node_unit(node))
            rollup_triggers[str(tree.node_names[node])] = [str(tree.node_names[u]) for u in u_ch]
            for lf in tree.leaf_indices[node]:
                if int(lf) != node:
                    rolled_up[str(tree.node_names[int(lf)])] = str(tree.node_names[node])
            return

        # Parent itself unestimable: keep any estimable children cleanly.
        effective_children[node] = list(e_ch)
        rollup_triggers[str(tree.node_names[node])] = [str(tree.node_names[u]) for u in u_ch]
        for c in e_ch:
            _descend(c)
        for u in u_ch:
            for lf in tree.leaf_indices[u]:
                rolled_up[str(tree.node_names[int(lf)])] = "__unestimable__"

    _descend(tree.root)
    return (
        frontier_units,
        rolled_up,
        estimable,
        effective_children,
        composite_units,
        composite_members,
        rollup_triggers,
    )


def _tln_node_influence_matrix(
    *,
    h_obs: np.ndarray,
    donor_scores: np.ndarray,
    col_scale: np.ndarray,
    s_n: int,
    d: int,
) -> np.ndarray:
    """Return donor influence map ``L_P`` of shape ``(p * d, U)`` in native beta units."""
    p_dim = len(col_scale)
    try:
        h_inv = np.linalg.inv(h_obs)
    except np.linalg.LinAlgError:
        h_inv = np.linalg.pinv(h_obs)
    u_n = donor_scores.shape[0]
    scale = (u_n / max(u_n - p_dim, 1)) if u_n == s_n else (u_n / max(u_n - 1, 1))
    l_scaled = np.sqrt(scale) * (h_inv @ donor_scores.T)  # (p*d, U)
    inv_sc = np.repeat(1.0 / col_scale, d)[:, None]
    return l_scaled * inv_sc


def _build_louis_frontier_influences(
    *,
    tree: CellTypeTree,
    tln_fit: TLNTreeFit,
    tln_null: TLNTreeFit,
    x_des: np.ndarray,
    donor_codes: np.ndarray,
    w_s: np.ndarray,
    frontier_leaf_masks: np.ndarray,
    exp_mode: str,
    e_vec: np.ndarray,
    ridge_b: float = TLN_RIDGE_B,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute marginal g-comp and Louis donor influence matrices ``(U_dp0, U_q0, U_dq)``."""
    s_n, p_dim = x_des.shape
    l_n = tree.n_leaves
    n_f = frontier_leaf_masks.shape[0]
    uniq_u = np.unique(donor_codes)
    u_n = len(uniq_u)
    donor_groups = [np.flatnonzero(donor_codes == u) for u in uniq_u]

    if not tln_fit.node_fits:
        q0_lf = np.ones(l_n, dtype=np.float64) / max(l_n, 1)
        zeros_u = np.zeros((n_f, u_n), dtype=np.float64)
        return q0_lf, q0_lf.copy(), np.zeros(l_n, dtype=np.float64), zeros_u, zeros_u, zeros_u

    col_scale_full = _column_scales(x_des)
    x_s_full = x_des / col_scale_full[None, :]
    pen_diag = np.ones(p_dim, dtype=np.float64) * ridge_b
    pen_diag[0] = 0.0

    # Assemble full-model and null-expanded node parameters + Louis influence matrices.
    betas_1: dict[int, np.ndarray] = {}
    sigmas_1: dict[int, np.ndarray] = {}
    q_map: dict[int, np.ndarray] = {}
    l1_map: dict[int, np.ndarray] = {}

    betas_0: dict[int, np.ndarray] = {}
    sigmas_0: dict[int, np.ndarray] = {}
    l0_map: dict[int, np.ndarray] = {}

    for v, nf1 in tln_fit.node_fits.items():
        d = nf1.q_basis.shape[1]
        betas_1[v] = nf1.beta
        sigmas_1[v] = nf1.sigma
        q_map[v] = nf1.q_basis
        assert nf1.h_obs is not None and nf1.donor_scores is not None
        l1_map[v] = _tln_node_influence_matrix(
            h_obs=nf1.h_obs,
            donor_scores=nf1.donor_scores,
            col_scale=nf1.col_scale,
            s_n=s_n,
            d=d,
        )

        # Evaluate full-design Louis H_obs & score at Z-only null fit (beta_exposure = 0).
        nf0 = tln_null.node_fits[v]
        beta0_full = np.zeros((p_dim, d), dtype=np.float64)
        beta0_full[0] = nf0.beta[0]
        if p_dim > 2:
            beta0_full[2:] = nf0.beta[1:]
        betas_0[v] = beta0_full
        sigmas_0[v] = nf0.sigma
        if nf1.n_iter == 0 and np.all(nf1.donor_scores == 0.0) and np.all(nf0.theta_hat == 0.0):
            l0_map[v] = np.zeros((p_dim * d, u_n), dtype=np.float64)
            continue
        beta0_s = beta0_full * col_scale_full[:, None]
        sig_eig0, sig_u0 = np.linalg.eigh(0.5 * (nf0.sigma + nf0.sigma.T))
        sig_eig0 = np.maximum(sig_eig0, TLN_SIGMA_FLOOR)
        sig_inv0 = (sig_u0 * (1.0 / sig_eig0)[None, :]) @ sig_u0.T
        h_obs0, scores0 = _tln_louis_info_and_scores(
            x_s=x_s_full,
            theta=nf0.theta_hat,
            v_theta=nf0.v_theta,
            beta_s=beta0_s,
            sigma_inv=sig_inv0,
            pen_diag=pen_diag,
            rho=nf0.rho_donor,
            donor_groups=donor_groups,
            block_cache=nf0._block_cache,
        )
        l0_map[v] = _tln_node_influence_matrix(
            h_obs=h_obs0,
            donor_scores=scores0,
            col_scale=col_scale_full,
            s_n=s_n,
            d=d,
        )

    def _renorm_q_and_u(q_f_raw: np.ndarray, u_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact quotient-rule renormalization ``(I - q_tilde 1^T) / S`` when ``S != 1``."""
        s_tot = float(q_f_raw.sum())
        if s_tot <= 0.0 or abs(s_tot - 1.0) <= 1e-12:
            return q_f_raw.copy(), u_raw
        q_t = q_f_raw / s_tot
        u_t = (u_raw - q_t[:, None] * u_raw.sum(axis=0, keepdims=True)) / s_tot
        return q_t, u_t

    if exp_mode == "binary":
        x0 = x_des.copy()
        x0[:, 1] = 0.0
        x1 = x_des.copy()
        x1[:, 1] = 1.0
        q0_leaf, g0_1 = _tln_marginal_gcomp_and_jac(
            tree, betas_1, sigmas_1, q_map, x0, w_s, frontier_leaf_masks
        )
        q1_leaf, g1_1 = _tln_marginal_gcomp_and_jac(
            tree, betas_1, sigmas_1, q_map, x1, w_s, frontier_leaf_masks
        )
        dq_leaf = q1_leaf - q0_leaf

        q0_0_leaf, g0_0 = _tln_marginal_gcomp_and_jac(
            tree, betas_0, sigmas_0, q_map, x0, w_s, frontier_leaf_masks
        )
        q1_0_leaf, g1_0 = _tln_marginal_gcomp_and_jac(
            tree, betas_0, sigmas_0, q_map, x1, w_s, frontier_leaf_masks
        )
        u_q0_1_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_q1_1_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_q0_0_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_q1_0_raw = np.zeros((n_f, u_n), dtype=np.float64)
        for v in tln_fit.node_fits:
            u_q0_1_raw += g0_1[v] @ l1_map[v]
            u_q1_1_raw += g1_1[v] @ l1_map[v]
            u_q0_0_raw += g0_0[v] @ l0_map[v]
            u_q1_0_raw += g1_0[v] @ l0_map[v]

        q0_f_raw = frontier_leaf_masks @ q0_leaf
        q1_f_raw = frontier_leaf_masks @ q1_leaf
        excl_mass = max(0.0, 1.0 - float(q0_f_raw.sum()))
        q0_f, u_q0_1 = _renorm_q_and_u(q0_f_raw, u_q0_1_raw)
        q1_f, u_q1_1 = _renorm_q_and_u(q1_f_raw, u_q1_1_raw)
        dq_f = q1_f - q0_f
        u_dq_1 = u_q1_1 - u_q0_1
        _, u_q0_0 = _renorm_q_and_u(frontier_leaf_masks @ q0_0_leaf, u_q0_0_raw)
        _, u_q1_0 = _renorm_q_and_u(frontier_leaf_masks @ q1_0_leaf, u_q1_0_raw)
        u_dp0 = u_q1_0 - u_q0_0
    else:
        # Scale-invariant finite-difference step eps ~ std(E) -> exact z -> 100z invariance!
        e_sd = max(float(np.std(e_vec)), 1e-12)
        eps = 1e-4 * e_sd
        x0 = x_des.copy()
        x0[:, 1] = 0.0
        xm = x_des.copy()
        xm[:, 1] = -eps
        xp = x_des.copy()
        xp[:, 1] = +eps

        q0_leaf, g0_1 = _tln_marginal_gcomp_and_jac(
            tree, betas_1, sigmas_1, q_map, x0, w_s, frontier_leaf_masks
        )
        qm_leaf, gm_1 = _tln_marginal_gcomp_and_jac(
            tree, betas_1, sigmas_1, q_map, xm, w_s, frontier_leaf_masks
        )
        qp_leaf, gp_1 = _tln_marginal_gcomp_and_jac(
            tree, betas_1, sigmas_1, q_map, xp, w_s, frontier_leaf_masks
        )
        dq_leaf = (qp_leaf - qm_leaf) / (2.0 * eps)
        q1_leaf = q0_leaf + dq_leaf

        qm_0_leaf, gm_0 = _tln_marginal_gcomp_and_jac(
            tree, betas_0, sigmas_0, q_map, xm, w_s, frontier_leaf_masks
        )
        qp_0_leaf, gp_0 = _tln_marginal_gcomp_and_jac(
            tree, betas_0, sigmas_0, q_map, xp, w_s, frontier_leaf_masks
        )
        u_q0_1_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_qm_1_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_qp_1_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_qm_0_raw = np.zeros((n_f, u_n), dtype=np.float64)
        u_qp_0_raw = np.zeros((n_f, u_n), dtype=np.float64)
        for v in tln_fit.node_fits:
            u_q0_1_raw += g0_1[v] @ l1_map[v]
            u_qm_1_raw += gm_1[v] @ l1_map[v]
            u_qp_1_raw += gp_1[v] @ l1_map[v]
            u_qm_0_raw += gm_0[v] @ l0_map[v]
            u_qp_0_raw += gp_0[v] @ l0_map[v]

        q0_f_raw = frontier_leaf_masks @ q0_leaf
        excl_mass = max(0.0, 1.0 - float(q0_f_raw.sum()))
        q0_f, u_q0_1 = _renorm_q_and_u(q0_f_raw, u_q0_1_raw)
        qm_f, u_qm_1 = _renorm_q_and_u(frontier_leaf_masks @ qm_leaf, u_qm_1_raw)
        qp_f, u_qp_1 = _renorm_q_and_u(frontier_leaf_masks @ qp_leaf, u_qp_1_raw)
        dq_f = (qp_f - qm_f) / (2.0 * eps)
        q1_f = q0_f + dq_f
        u_dq_1 = (u_qp_1 - u_qm_1) / (2.0 * eps)
        _, u_qm_0 = _renorm_q_and_u(frontier_leaf_masks @ qm_0_leaf, u_qm_0_raw)
        _, u_qp_0 = _renorm_q_and_u(frontier_leaf_masks @ qp_0_leaf, u_qp_0_raw)
        u_dp0 = (u_qp_0 - u_qm_0) / (2.0 * eps)

    return q0_leaf, q1_leaf, dq_leaf, q0_f, q1_f, dq_f, excl_mass, u_dp0, u_q0_1, u_dq_1


def fit_tree_contrast(
    stats: SufficientStats,
    exposure: str | pd.Series,
    *,
    reference: str | None = None,
    contrast_groups: tuple[str, str] | None = None,
    covariates: Sequence[str] | pd.DataFrame | None = None,
    exposure_type: str = "auto",
    min_donors_per_arm: int = 3,
    n_permutations: int = 499,
    seed: int = 0,
) -> TreeContrastResult:
    """Unified zero-leakage contrast on adaptive frontier ``F`` + ``P::other`` + telescoping."""
    if isinstance(exposure, str):
        exp_series = stats.sample_obs[exposure]
    else:
        exp_series = exposure.reindex(stats.sample_ids)

    keep_mask, e_vec, is_cont, ref_lbl, alt_lbl = _resolve_exposure(
        stats.sample_ids,
        exp_series,
        reference=reference,
        contrast_groups=contrast_groups,
        exposure_type=exposure_type,
    )
    # Also drop samples with missing covariates cleanly (B10).
    if covariates is not None:
        cov_raw = (
            covariates.reindex(stats.sample_ids)
            if isinstance(covariates, pd.DataFrame)
            else stats.sample_obs[list(covariates)]
        )
        keep_mask = keep_mask & (~cov_raw.isna().any(axis=1).to_numpy())
        # Re-align e_vec on surviving rows.
        if not keep_mask.all():
            stats = stats.subset_samples(keep_mask)
            exp_series = (
                stats.sample_obs[exposure]
                if isinstance(exposure, str)
                else exposure.reindex(stats.sample_ids)
            )
            km2, e_vec, is_cont, ref_lbl, alt_lbl = _resolve_exposure(
                stats.sample_ids,
                exp_series,
                reference=reference,
                contrast_groups=contrast_groups,
                exposure_type=exposure_type,
            )
            if not km2.all():
                stats = stats.subset_samples(km2)
    elif not keep_mask.all():
        stats = stats.subset_samples(keep_mask)

    tree = stats.tree
    node_counts, node_sums, node_sse, node_inv = stats.roll_up()
    v_l1_all, _, _ = compute_level1_variance(
        node_counts, node_sse, node_inv, normalized=stats.normalized, tree=tree, sums=node_sums
    )
    obs_means_all = stats.node_means(node_counts, node_sums)

    s_n = stats.n_samples
    r_n = stats.n_features
    m_n = tree.n_nodes
    l_n = tree.n_leaves

    cov_df = None
    if covariates is not None:
        if isinstance(covariates, pd.DataFrame):
            cov_df = covariates.reindex(stats.sample_ids)
        else:
            cov_df = stats.sample_obs[list(covariates)].copy()

    x_des, _des_names = _design(e_vec, cov_df, stats.sample_ids)
    exp_mode = "continuous" if is_cont else "binary"
    z_nuis = np.delete(x_des, 1, axis=1)
    _, donor_codes = np.unique(stats.donor_ids, return_inverse=True)
    w_s = _subject_weights(stats.donor_ids)
    is_long = stats.is_longitudinal
    n_subjects = stats.n_donors
    p_dim = x_des.shape[1]

    # 1. Adaptive tree frontier F with P::other residual pooling & root guard (B3, Spec 1).
    (
        frontier_units,
        rolled_up,
        node_est,
        effective_children,
        composite_units,
        composite_members,
        rollup_triggers,
    ) = _select_adaptive_frontier(
        tree,
        node_counts,
        node_sums,
        node_sse,
        node_inv,
        stats.donor_ids,
        e_vec,
        exp_mode,
        x_des,
        min_donors_per_arm=min_donors_per_arm,
    )
    n_f = len(frontier_units)
    frontier_leaf_masks = np.zeros((n_f, l_n), dtype=np.float64)
    for fi, unit in enumerate(frontier_units):
        frontier_leaf_masks[fi, unit.leaf_indices] = 1.0

    # 2. Fit full & Z-only null TLN composition models + Louis observed-info influences (B6).
    design_cols = ["intercept", "exposure"] + [f"cov_{i}" for i in range(p_dim - 2)]
    tln_fit = fit_tln_tree(
        tree,
        node_counts,
        design_x=x_des,
        design_cols=design_cols,
        donor_codes=donor_codes if is_long else None,
        compute_se=True,
    )
    tln_null = fit_tln_tree(
        tree,
        node_counts,
        design_x=z_nuis,
        design_cols=[design_cols[0], *design_cols[2:]],
        donor_codes=donor_codes if is_long else None,
        compute_se=False,
    )

    (
        q0_leaf,
        q1_leaf,
        dq_leaf,
        q0_f,
        q1_f,
        dq_f,
        excl_mass,
        u_dp0,
        u_q0_1,
        u_dq_1,
    ) = _build_louis_frontier_influences(
        tree=tree,
        tln_fit=tln_fit,
        tln_null=tln_null,
        x_des=x_des,
        donor_codes=donor_codes,
        w_s=w_s,
        frontier_leaf_masks=frontier_leaf_masks,
        exp_mode=exp_mode,
        e_vec=e_vec,
    )

    q0_node = np.array([q0_leaf[tree.leaf_indices[v]].sum() for v in range(m_n)], dtype=np.float64)
    q1_node = np.array([q1_leaf[tree.leaf_indices[v]].sum() for v in range(m_n)], dtype=np.float64)
    dq_node = np.array([dq_leaf[tree.leaf_indices[v]].sum() for v in range(m_n)], dtype=np.float64)

    # 3. Strictly univariate Z-fitted GLS for activity at EVERY estimable tree node + composites.
    m0_node = np.full((m_n, r_n), np.nan, dtype=np.float64)
    dm_node = np.full((m_n, r_n), np.nan, dtype=np.float64)
    dm_se_node = np.full((m_n, r_n), np.nan, dtype=np.float64)
    dm_p_node = np.full((m_n, r_n), np.nan, dtype=np.float64)
    node_m_fits: dict[int, dict[str, np.ndarray]] = {}

    for v in range(m_n - 1):
        if not bool(node_est[v]):
            continue
        obs_v = node_counts[:, v] >= 1
        mf = _fit_univariate_z_gls(
            x_des,
            z_nuis,
            obs_means_all[:, v, :],
            v_l1_all[:, v, :],
            obs_v,
            stats.donor_ids if is_long else None,
        )
        m0_node[v] = mf["a"]
        dm_node[v] = mf["b"]
        dm_se_node[v] = mf["se"]
        dm_p_node[v] = mf["p"]
        node_m_fits[v] = mf

    # Fit univariate Z-GLS for each composite P::other unit via exact Level-1 variance!
    comp_m_fits: dict[str, dict[str, np.ndarray]] = {}
    for c_nm, comp_u in composite_units.items():
        v_oth, _, _ = compute_level1_variance(
            comp_u.counts[:, None],
            comp_u.sse[:, None, :],
            None if comp_u.sum_inv_lib is None else comp_u.sum_inv_lib[:, None],
            normalized=stats.normalized,
            sums=comp_u.sums[:, None, :],
        )
        # Inherit parent variance if composite happens to have tot_df == 0.
        if float(np.maximum(comp_u.counts - 1, 0).sum()) <= 0.0:
            par_v = comp_u.parent_node
            v_par_cell = v_l1_all[:, par_v, :] * np.maximum(node_counts[:, par_v : par_v + 1], 1)
            med_cell = np.nanmedian(np.where(np.isfinite(v_par_cell), v_par_cell, np.nan), axis=0)
            pos_o = comp_u.counts >= 1
            v_oth[pos_o, 0, :] = med_cell[None, :] / comp_u.counts[pos_o, None]

        y_oth = np.full((s_n, r_n), np.nan, dtype=np.float64)
        pos_o = comp_u.counts >= 1
        np.divide(comp_u.sums, comp_u.counts[:, None], out=y_oth, where=pos_o[:, None])
        comp_m_fits[c_nm] = _fit_univariate_z_gls(
            x_des, z_nuis, y_oth, v_oth[:, 0, :], pos_o, stats.donor_ids if is_long else None
        )

    # Assemble frontier activity arrays (q0_f, q1_f, dq_f, u_* already quotient-rule renormalized).
    m0_f = np.zeros((n_f, r_n), dtype=np.float64)
    dm_f = np.zeros((n_f, r_n), dtype=np.float64)
    m_ops: list[dict[str, np.ndarray]] = []
    for fi, unit in enumerate(frontier_units):
        mf = comp_m_fits[unit.name] if unit.is_composite else node_m_fits[int(unit.tree_node)]
        m0_f[fi] = mf["a"]
        dm_f[fi] = mf["b"]
        m_ops.append(mf)

    # 4. Exact Kitagawa-Oaxaca 3-way, Shapley 2-way, and bulk_shift closure on frontier F.
    if n_f == 0:
        direct_ref = np.full(r_n, np.nan)
        indirect_ref = np.full(r_n, np.nan)
        interaction_shift = np.full(r_n, np.nan)
        total = np.full(r_n, np.nan)
        activity = np.full(r_n, np.nan)
        composition = np.full(r_n, np.nan)
    elif exp_mode == "binary":
        direct_ref = np.einsum("f,fr->r", q0_f, dm_f)
        indirect_ref = np.einsum("f,fr->r", dq_f, m0_f)
        interaction_shift = np.einsum("f,fr->r", dq_f, dm_f)
        total = direct_ref + indirect_ref + interaction_shift
        activity = direct_ref + 0.5 * interaction_shift
        composition = indirect_ref + 0.5 * interaction_shift
    else:
        direct_ref = np.einsum("f,fr->r", q0_f, dm_f)
        indirect_ref = np.einsum("f,fr->r", dq_f, m0_f)
        interaction_shift = np.zeros(r_n, dtype=np.float64)
        total = direct_ref + indirect_ref
        activity = direct_ref.copy()
        composition = indirect_ref.copy()

    root_n = node_counts[:, tree.root].astype(np.float64)
    y_bulk = np.where(
        root_n[:, None] > 0,
        node_sums[:, tree.root, :] / np.maximum(root_n[:, None], 1.0),
        np.nan,
    )
    bulk_fit = _fit_univariate_z_gls(
        x_des,
        z_nuis,
        y_bulk,
        v_l1_all[:, tree.root, :],
        root_n >= 1,
        stats.donor_ids if is_long else None,
    )
    bulk_shift = bulk_fit["b"]
    pairing_cov_shift = bulk_shift - total

    # 5. Single-GEMM marginal-null Louis EM score wild-cluster bootstrap (B6).
    p_tot, p_comp, p_act, p_dir, p_ind, p_int = _wild_cluster_frontier_pvals(
        frontier_len=n_f,
        r_n=r_n,
        exp_mode=exp_mode,
        donor_ids=stats.donor_ids,
        q0_f=q0_f,
        dq_f=dq_f,
        m0_f=m0_f,
        dm_f=dm_f,
        obs_stats=(total, composition, activity, direct_ref, indirect_ref, interaction_shift),
        m_ops=m_ops,
        u_dp0=u_dp0,
        u_q0_1=u_q0_1,
        u_dq_1=u_dq_1,
        n_boot=n_permutations,
        seed=seed,
    )

    split_rows = []
    for r_i, fname in enumerate(stats.feature_names):
        split_rows.append(
            {
                "feature": str(fname),
                "exposure_type": exp_mode,
                "bulk_shift": float(bulk_shift[r_i]),
                "pairing_cov_shift": float(pairing_cov_shift[r_i]),
                "total": float(total[r_i]),
                "total_p": float(p_tot[r_i]),
                "composition": float(composition[r_i]),
                "composition_p": float(p_comp[r_i]),
                "activity": float(activity[r_i]),
                "activity_p": float(p_act[r_i]),
                "direct_ref": float(direct_ref[r_i]),
                "direct_ref_p": float(p_dir[r_i]),
                "indirect_ref": float(indirect_ref[r_i]),
                "indirect_ref_p": float(p_ind[r_i]),
                "interaction_shift": float(interaction_shift[r_i]),
                "interaction_shift_p": float(p_int[r_i]),
                "n_frontier_nodes": int(n_f),
                "excluded_fraction_mass": float(excl_mass),
            }
        )
    donor_split = pd.DataFrame(split_rows)
    for col in (
        "total",
        "composition",
        "activity",
        "direct_ref",
        "indirect_ref",
        "interaction_shift",
    ):
        donor_split[f"{col}_fdr"] = bh_fdr(donor_split[f"{col}_p"].to_numpy())

    # 6. Assemble celltypes table (tree nodes + explicit P::other composite units).
    frontier_node_slot: dict[int, int] = {}
    frontier_comp_slot: dict[str, int] = {}
    for fi, unit in enumerate(frontier_units):
        if unit.is_composite:
            frontier_comp_slot[unit.name] = fi
        elif unit.tree_node is not None:
            frontier_node_slot[int(unit.tree_node)] = fi

    clr_shift_node = np.full(m_n, np.nan, dtype=np.float64)
    clr_se_node = np.full(m_n, np.nan, dtype=np.float64)
    clr_p_node = np.full(m_n, np.nan, dtype=np.float64)
    clr_df = max(n_subjects - p_dim, 1)
    for _par_v, nf in tln_fit.node_fits.items():
        for slot, ch_v in enumerate(nf.children):
            c_idx = int(ch_v)
            b_clr = float(nf.beta_clr[1, slot])
            se_clr = float(nf.beta_se_clr[1, slot])
            clr_shift_node[c_idx] = b_clr
            clr_se_node[c_idx] = se_clr
            if np.isfinite(se_clr) and se_clr > 0:
                clr_p_node[c_idx] = float(2.0 * sps.t.sf(abs(b_clr / se_clr), df=clr_df))

    ct_rows = []
    for v in range(m_n - 1):
        is_leaf = v < l_n
        fi = frontier_node_slot.get(v)
        in_f = fi is not None
        for r_i, fname in enumerate(stats.feature_names):
            d_k = float(q0_f[fi] * dm_f[fi, r_i]) if in_f and fi is not None else np.nan
            i_k = float(dq_f[fi] * m0_f[fi, r_i]) if in_f and fi is not None else np.nan
            int_k = (
                float(dq_f[fi] * dm_f[fi, r_i])
                if (in_f and fi is not None and exp_mode == "binary")
                else (0.0 if in_f else np.nan)
            )
            ct_rows.append(
                {
                    "node": str(tree.node_names[v]),
                    "parent": str(tree.node_names[int(tree.parent[v])]),
                    "is_leaf": is_leaf,
                    "is_composite": False,
                    "constituent_nodes": "",
                    "in_frontier": in_f,
                    "rolled_up_to": rolled_up.get(str(tree.node_names[v]), ""),
                    "feature": str(fname),
                    "q_ref": float(q0_node[v]),
                    "q_alt": float(q1_node[v]),
                    "prop_shift": float(dq_node[v]),
                    "clr_shift": float(clr_shift_node[v]),
                    "clr_se": float(clr_se_node[v]),
                    "clr_p": float(clr_p_node[v]),
                    "activity_estimable": bool(node_est[v]),
                    "activity_ref": float(m0_node[v, r_i]),
                    "activity_shift": float(dm_node[v, r_i]),
                    "activity_se": float(dm_se_node[v, r_i]),
                    "activity_p": float(dm_p_node[v, r_i]),
                    "direct_ref_contrib": d_k,
                    "indirect_ref_contrib": i_k,
                    "interaction_contrib": int_k,
                }
            )

    for c_nm, comp_u in composite_units.items():
        fi = frontier_comp_slot[c_nm]
        mf = comp_m_fits[c_nm]
        members_str = ",".join(composite_members[c_nm])
        for r_i, fname in enumerate(stats.feature_names):
            d_k = float(q0_f[fi] * dm_f[fi, r_i])
            i_k = float(dq_f[fi] * m0_f[fi, r_i])
            int_k = float(dq_f[fi] * dm_f[fi, r_i]) if exp_mode == "binary" else 0.0
            ct_rows.append(
                {
                    "node": c_nm,
                    "parent": str(tree.node_names[comp_u.parent_node]),
                    "is_leaf": False,  # Excluded from leaf BH-FDR denominators (Spec 1)
                    "is_composite": True,
                    "constituent_nodes": members_str,
                    "in_frontier": True,
                    "rolled_up_to": "",
                    "feature": str(fname),
                    "q_ref": float(q0_f[fi]),
                    "q_alt": float(q1_f[fi]),
                    "prop_shift": float(dq_f[fi]),
                    "clr_shift": np.nan,
                    "clr_se": np.nan,
                    "clr_p": np.nan,
                    "activity_estimable": True,
                    "activity_ref": float(mf["a"][r_i]),
                    "activity_shift": float(mf["b"][r_i]),
                    "activity_se": float(mf["se"][r_i]),
                    "activity_p": float(mf["p"][r_i]),
                    "direct_ref_contrib": d_k,
                    "indirect_ref_contrib": i_k,
                    "interaction_contrib": int_k,
                }
            )

    celltypes_df = pd.DataFrame(ct_rows)
    for _feat, grp_idx in celltypes_df.groupby("feature").groups.items():
        leaf_mask = celltypes_df.loc[grp_idx, "is_leaf"].to_numpy(bool)
        lf_idx = grp_idx[leaf_mask]
        celltypes_df.loc[lf_idx, "clr_fdr"] = bh_fdr(celltypes_df.loc[lf_idx, "clr_p"].to_numpy())
        celltypes_df.loc[lf_idx, "activity_fdr"] = bh_fdr(
            celltypes_df.loc[lf_idx, "activity_p"].to_numpy()
        )

    # 7. Exact bottom-up cascading branch telescoping from frontier F (B5)!
    # Keyed by node int OR composite name str -> (q0, q1, dq, m0_r, dm_r).
    cascaded: dict[int | str, tuple[float, float, float, np.ndarray, np.ndarray]] = {}
    for fi, unit in enumerate(frontier_units):
        key: int | str = unit.name if unit.is_composite else int(unit.tree_node)
        q0_u = float(q0_leaf[unit.leaf_indices].sum())
        q1_u = float(q1_leaf[unit.leaf_indices].sum())
        dq_u = float(dq_leaf[unit.leaf_indices].sum())
        cascaded[key] = (q0_u, q1_u, dq_u, m0_f[fi].copy(), dm_f[fi].copy())

    tele_rows = []
    # Walk internal non-root nodes strictly bottom-up (guaranteed by CellTypeTree._build()).
    for p_node in range(l_n, m_n - 1):
        if p_node in cascaded:
            # Rolled-up frontier node: children not decomposed, already populated in cascaded.
            continue
        c_eff = effective_children.get(p_node)
        if not c_eff:
            continue
        if not all(c_key in cascaded for c_key in c_eff):
            continue

        # Carry forward unary pass-through branches (e.g. DC -> cDC2) so grandparents telescope!
        if len(c_eff) == 1:
            cascaded[p_node] = cascaded[c_eff[0]]
            continue

        q0_c = np.array([cascaded[ck][0] for ck in c_eff], dtype=np.float64)
        q1_c = np.array([cascaded[ck][1] for ck in c_eff], dtype=np.float64)
        dq_c = np.array([cascaded[ck][2] for ck in c_eff], dtype=np.float64)
        m0_c_mat = np.vstack([cascaded[ck][3] for ck in c_eff])  # (b_eff, R)
        dm_c_mat = np.vstack([cascaded[ck][4] for ck in c_eff])  # (b_eff, R)

        q0_p = float(q0_c.sum())
        q1_p = float(q1_c.sum())
        dq_p = float(dq_c.sum())
        if q0_p <= 1e-12 or (exp_mode == "binary" and q1_p <= 1e-12):
            continue

        if exp_mode == "binary":
            w0_c = q0_c / q0_p
            w1_c = q1_c / q1_p
            dw_c = w1_c - w0_c
            w_bar = 0.5 * (w0_c + w1_c)
            m0_p_vec = w0_c @ m0_c_mat
            m1_c_mat = m0_c_mat + dm_c_mat
            m1_p_vec = w1_c @ m1_c_mat
            dm_p_vec = m1_p_vec - m0_p_vec
            within_vec = w_bar @ dm_c_mat
            turn_vec = dw_c @ (0.5 * (m0_c_mat + m1_c_mat))
        else:
            # Exact continuous quotient/product rule (B5): w'_{c|P} = (q'_c - w_{0,c} q'_P)/q_{0,P}
            w0_c = q0_c / q0_p
            dw_c = (dq_c - w0_c * dq_p) / q0_p
            m0_p_vec = w0_c @ m0_c_mat
            within_vec = w0_c @ dm_c_mat
            turn_vec = dw_c @ m0_c_mat
            dm_p_vec = within_vec + turn_vec

        cascaded[p_node] = (q0_p, q1_p, dq_p, m0_p_vec, dm_p_vec)
        has_other = any(isinstance(ck, str) for ck in c_eff)

        for r_i, fname in enumerate(stats.feature_names):
            d_mu_p = float(dm_p_vec[r_i])
            within_act = float(within_vec[r_i])
            sub_turnover = float(turn_vec[r_i])
            tot_abs = abs(within_act) + abs(sub_turnover)
            turn_share = abs(sub_turnover) / tot_abs if tot_abs > 1e-12 else np.nan
            direct_gls = float(dm_node[p_node, r_i]) if bool(node_est[p_node]) else np.nan
            pair_gap = direct_gls - d_mu_p if np.isfinite(direct_gls) else np.nan
            tele_rows.append(
                {
                    "parent": str(tree.node_names[p_node]),
                    "feature": str(fname),
                    "n_children": int(len(c_eff)),
                    "has_residual_other": bool(has_other),
                    "parent_activity_shift": d_mu_p,
                    "direct_gls_parent_shift": direct_gls,
                    "parent_pairing_gap": pair_gap,
                    "child_intrinsic_shift": within_act,
                    "sublineage_turnover_shift": sub_turnover,
                    "closure_residual": d_mu_p - (within_act + sub_turnover),
                    "turnover_abs_share": turn_share,
                }
            )
    telescoping_df = pd.DataFrame(tele_rows)

    frontier_node_ids = np.array(
        [int(u.tree_node) if u.tree_node is not None else -1 for u in frontier_units],
        dtype=np.int64,
    )

    return TreeContrastResult(
        donor_split=donor_split,
        celltypes=celltypes_df,
        telescoping=telescoping_df,
        frontier_nodes=frontier_node_ids,
        rolled_up_map=rolled_up,
        diagnostics={
            "exposure_type": exp_mode,
            "reference": ref_lbl,
            "alternative": alt_lbl,
            "n_samples": int(s_n),
            "n_donors": int(n_subjects),
            "model": "lmm_random_intercept" if is_long else "wls",
            "inference": (
                "louis_wild_cluster_rademacher" if n_subjects >= 12 else "louis_wild_cluster_webb6"
            ),
            "excluded_fraction_mass": float(excl_mass),
            "coarsened_branches": rolled_up,
            "composite_nodes": composite_members,
            "rollup_triggers": rollup_triggers,
            "frontier_names": [u.name for u in frontier_units],
        },
    )


def _fit_univariate_z_gls(
    x_des: np.ndarray,
    z_nuis: np.ndarray,
    y_mat: np.ndarray,
    v_mat: np.ndarray,
    obs_mask: np.ndarray,
    donor_ids: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Strictly univariate Z-fitted WLS / 1-RE Woodbury GLS per identity (zero DE leakage)."""
    y_use = np.where(obs_mask[:, None], y_mat, np.nan)
    v_use = np.where(obs_mask[:, None] & np.isfinite(v_mat) & (v_mat > 0.0), v_mat, np.nan)
    w_dl = _dl_weights(z_nuis, y_use, v_use, subjects=donor_ids)
    if donor_ids is None:
        b1, se, b0, dof, l0, l1, a_null, e0, e1 = _ols(
            x_des, y_use, w=w_dl, need_se=True, return_ops=True
        )
    else:
        b1, se, b0, dof, l0, l1, a_null, e0, e1 = _lmm_gls(
            x_des, y_use, donor_ids, w=w_dl, need_se=True, return_ops=True
        )
    with np.errstate(invalid="ignore", divide="ignore"):
        t_stat = np.abs(b1 / se)
        p_val = np.where(
            np.isfinite(t_stat) & np.isfinite(dof) & (dof > 0.0),
            2.0 * sps.t.sf(t_stat, np.maximum(dof, 1.0)),
            np.nan,
        )
    return {
        "a": b0,
        "b": b1,
        "se": se,
        "p": p_val,
        "dof": dof,
        "l0": l0,
        "l1": l1,
        "a_null": a_null,
        "e0": e0,
        "e1": e1,
    }


def _wild_cluster_frontier_pvals(
    *,
    frontier_len: int,
    r_n: int,
    exp_mode: str,
    donor_ids: np.ndarray,
    q0_f: np.ndarray,
    dq_f: np.ndarray,
    m0_f: np.ndarray,
    dm_f: np.ndarray,
    obs_stats: tuple[np.ndarray, ...],
    m_ops: list[dict[str, np.ndarray]],
    u_dp0: np.ndarray,
    u_q0_1: np.ndarray,
    u_dq_1: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[np.ndarray, ...]:
    """Single-GEMM marginal-null Louis EM score wild-cluster bootstrap (B6)."""
    if n_boot <= 0 or frontier_len == 0:
        nan_r = np.full(r_n, np.nan, dtype=np.float64)
        return nan_r, nan_r, nan_r, nan_r, nan_r, nan_r

    obs_tot, obs_comp, obs_act, obs_dir, obs_ind, obs_int = obs_stats
    _, u_inv = np.unique(donor_ids, return_inverse=True)
    u_n = int(u_inv.max()) + 1
    rng = np.random.default_rng(seed)
    if u_n >= 12:
        xi_u = rng.choice(np.array([-1.0, 1.0]), size=(u_n, n_boot))
    else:
        xi_u = rng.choice(_WEBB6, size=(u_n, n_boot))
    xi_s = xi_u[u_inv]  # (S, B)

    # Single-GEMM projections sharing exact donor multipliers xi_u across both domains.
    dm_star = np.zeros((frontier_len, r_n, n_boot), dtype=np.float64)
    m0_full = np.zeros((frontier_len, r_n, n_boot), dtype=np.float64)
    dm_full = np.zeros((frontier_len, r_n, n_boot), dtype=np.float64)

    for fi in range(frontier_len):
        mf = m_ops[fi]
        dm_star[fi] = (mf["l1"] * mf["e0"]) @ xi_s
        m0_full[fi] = m0_f[fi, :, None] + (mf["l0"] * mf["e1"]) @ xi_s
        dm_full[fi] = dm_f[fi, :, None] + (mf["l1"] * mf["e1"]) @ xi_s

    # Exact Louis observed-info EM score perturbations (dp_star sums to 0 identically!).
    dp_star = u_dp0 @ xi_u  # (F, B)
    q0_full = q0_f[:, None] + u_q0_1 @ xi_u
    dq_full = dq_f[:, None] + u_dq_1 @ xi_u

    # Gently project q0_full onto simplex only if extreme tail draw dips below 0.
    q0_pos = np.clip(q0_full, 0.0, None)
    s0f = np.maximum(q0_pos.sum(axis=0, keepdims=True), 1e-12)
    q0_full = q0_pos / s0f

    ind_h0p = np.einsum("fb,frb->rb", dp_star, m0_full)
    comp_h0p = (
        np.einsum("fb,frb->rb", dp_star, m0_full + 0.5 * dm_full)
        if exp_mode == "binary"
        else ind_h0p
    )

    dir_h0m = np.einsum("fb,frb->rb", q0_full, dm_star)
    act_h0m = (
        np.einsum("fb,frb->rb", q0_full + 0.5 * dq_full, dm_star)
        if exp_mode == "binary"
        else dir_h0m
    )

    if exp_mode == "binary":
        tot_h0 = (
            np.einsum("f,frb->rb", q0_f, dm_star)
            + np.einsum("fb,fr->rb", dp_star, m0_f)
            + np.einsum("fb,frb->rb", dp_star, dm_star)
        )
        int_h0p = np.einsum("fb,frb->rb", dp_star, dm_f[:, :, None] + dm_star)
        int_h0m = np.einsum("fb,frb->rb", dq_f[:, None] + dp_star, dm_star)
    else:
        tot_h0 = np.einsum("f,frb->rb", q0_f, dm_star) + np.einsum("fb,fr->rb", dp_star, m0_f)
        int_h0p = np.zeros((r_n, n_boot), dtype=np.float64)
        int_h0m = np.zeros((r_n, n_boot), dtype=np.float64)

    def _pval(null_rb: np.ndarray, obs_r: np.ndarray) -> np.ndarray:
        return (np.sum(np.abs(null_rb) >= np.abs(obs_r)[:, None] - 1e-12, axis=1) + 1.0) / (
            n_boot + 1.0
        )

    p_tot = _pval(tot_h0, obs_tot)
    p_comp = _pval(comp_h0p, obs_comp)
    p_ind = _pval(ind_h0p, obs_ind)
    p_act = _pval(act_h0m, obs_act)
    p_dir = _pval(dir_h0m, obs_dir)
    if exp_mode == "binary":
        p_int = np.maximum(_pval(int_h0p, obs_int), _pval(int_h0m, obs_int))
    else:
        p_int = np.ones(r_n, dtype=np.float64)
    return p_tot, p_comp, p_act, p_dir, p_ind, p_int
