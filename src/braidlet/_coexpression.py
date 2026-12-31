"""Bilinear co-expression & GRN decomposition: Cov_obs(Y_g, Y_h) = C + A + I + Delta.

Extends braidlet's exact finite-sample variance identity by polarization to pairwise
gene-gene, TF-target, or regulon-regulon co-expression:

    Cov_obs(Y_g, Y_h) = C_gh + A_gh + I_gh + Delta_gh
    A_gh              = A_intra_gh + A_inter_gh
    r_obs(g, h)       = r_C + r_A + r_I + r_Delta

where:
- ``C_gh``       is compositional Simpson's-paradox co-expression induced by cell-type
                 abundance variation across donors.
- ``A_intra_gh`` is within-same-lineage intrinsic donor co-variation,
                 additively attributed across individual identities ``top_intra_identity``.
- ``A_inter_gh`` is cross-lineage donor co-variation,
                 additively attributed across identity pairs ``top_inter_pair``.
- ``I_gh``       is independent composition-activity interaction covariance.
- ``Delta_gh``   is abundance-coexpression pairing (amplification / buffering).

Inference provides full-matrix donor/subject-clustered jackknife SEs, Student-t
p-values, and Benjamini-Hochberg FDR across all pairs and across differential
co-expression contrasts, plus optional batch-blocked/subject-clustered permutations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as student_t

from ._core import (
    bh_fdr,
    check_finite_matrix,
    check_raw_counts,
    eb_shrink_stratum_moments,
    resolve_matrix,
)
from .stats import fraction_covariance
from .uncertainty import _build_perm_blocks, _draw_permutation

_PAIR_COL_CANDIDATES = (
    ("source", "target"),
    ("ligand", "receptor"),
    ("tf", "target"),
    ("feature_a", "feature_b"),
    ("gene_a", "gene_b"),
    ("from", "to"),
)


@dataclass
class Coexpression:
    """Result container returned by :func:`braidlet.coexpression`.

    Attributes
    ----------
    pairs
        Long-format table of feature pairs per stratum with additive correlation
        components (``r_obs = r_C + r_A + r_I + r_Delta``), intra-/inter-lineage splits
        (``r_A_intra``, ``r_A_inter``), dominant attribution labels
        (``top_intra_identity``, ``top_inter_pair``), jackknife SEs, and BH FDR values.
    matrices
        Per-stratum dictionary mapping component names (``r_obs``, ``r_C``, ``r_A``,
        ``r_A_intra``, ``r_A_inter``, ``r_Delta``) to symmetric feature-by-feature
        DataFrames.
    features
        Ordered list of decomposed feature names.
    diagnostics
        Settings, depth-adjustment status, batch-pooling details, and warnings.
    differential
        Optional between-stratum differential co-variation table splitting
        ``diff_r_obs = diff_r_C + diff_r_A + diff_r_I + diff_r_Delta`` with Welch or
        paired subject-clustered jackknife SEs, ``p``-values, and BH FDR.
    """

    pairs: pd.DataFrame
    matrices: dict[str, dict[str, pd.DataFrame]]
    features: list[str]
    diagnostics: dict = field(default_factory=dict)
    differential: pd.DataFrame | None = None

    def summary(self) -> pd.DataFrame:
        """Per-stratum summary of strong edges and compositional vs intrinsic share."""
        if self.pairs.empty:
            return pd.DataFrame(
                columns=[
                    "stratum",
                    "n_donors",
                    "n_pairs",
                    "n_strong",
                    "n_compositional",
                    "n_intrinsic",
                    "n_coupled_mixed",
                    "compositional_frac",
                    "intrinsic_frac",
                ]
            )
        rows = []
        for strat, grp in self.pairs.groupby("stratum", sort=False):
            strong = grp[grp["regime"] != "weak"]
            n_s = len(strong)
            n_c = int((strong["regime"] == "compositional").sum())
            n_r = int((strong["regime"] == "intrinsic").sum())
            n_m = int((strong["regime"] == "coupled_mixed").sum())
            rows.append(
                {
                    "stratum": strat,
                    "n_donors": int(grp["n_donors"].iloc[0]),
                    "n_pairs": len(grp),
                    "n_strong": n_s,
                    "n_compositional": n_c,
                    "n_intrinsic": n_r,
                    "n_coupled_mixed": n_m,
                    "compositional_frac": n_c / n_s if n_s > 0 else np.nan,
                    "intrinsic_frac": n_r / n_s if n_s > 0 else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def write(self, directory) -> Path:
        """Write pair tables, differential co-expression, matrices, and diagnostics."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.pairs.to_csv(out / "coexpression_pairs.csv", index=False)
        self.summary().to_csv(out / "coexpression_summary.csv", index=False)
        if self.differential is not None and len(self.differential) > 0:
            self.differential.to_csv(out / "coexpression_differential.csv", index=False)
        mat_dir = out / "matrices"
        mat_dir.mkdir(exist_ok=True)
        for strat, m_dict in self.matrices.items():
            safe_s = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(strat))
            for key in ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta"):
                if key in m_dict:
                    m_dict[key].to_csv(mat_dir / f"{safe_s}_{key}.csv")
        (out / "coexpression_diagnostics.json").write_text(
            json.dumps(self.diagnostics, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return out

    def plot(self, out_path=None, **kwargs):
        """Render the bilinear co-expression figure via ``braidlet.pl.plot_coexpression``."""
        from .pl import plot_coexpression

        return plot_coexpression(self, out_path=out_path, **kwargs)


def _cov_to_corr(mats: dict[str, np.ndarray], *, min_snr: float = 0.05) -> dict[str, np.ndarray]:
    """Scale covariance components to correlations with SNR floor and PSD-safe ``|r_obs| <= 1``.

    Every component divides by the same symmetric denominator so
    ``r_obs == r_C + r_A + r_I + r_Delta`` and ``r_A == r_A_intra + r_A_inter`` hold identically.
    """
    v_diag = np.diag(mats["obs"])
    v_raw = np.diag(mats["obs_raw"])
    v_floor = np.maximum(1e-12, float(min_snr) * np.maximum(v_raw, 0.0))
    v_safe = np.where(v_diag >= v_floor, np.sqrt(np.maximum(v_diag, 1e-12)), np.nan)
    denom = np.outer(v_safe, v_safe)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_obs_raw = mats["obs"] / denom
        # Bound noise-subtracted non-PSD off-diagonals while preserving exact additivity.
        psd_scale = np.where(
            np.isfinite(r_obs_raw) & (np.abs(r_obs_raw) > 1.0), np.abs(r_obs_raw), 1.0
        )
        denom_eff = denom * psd_scale
        return {
            **mats,
            "_denom_eff": denom_eff,
            "r_obs": mats["obs"] / denom_eff,
            "r_C": mats["C"] / denom_eff,
            "r_A": mats["A"] / denom_eff,
            "r_A_intra": mats["A_intra"] / denom_eff,
            "r_A_inter": mats["A_inter"] / denom_eff,
            "r_I": mats["I"] / denom_eff,
            "r_Delta": mats["Delta"] / denom_eff,
        }


def decompose_coexpression(
    p: np.ndarray,
    m: np.ndarray,
    noise_cov: np.ndarray | None = None,
    fraction_cov: np.ndarray | None = None,
    *,
    weights: np.ndarray | None = None,
    posterior: bool = False,
) -> dict[str, np.ndarray]:
    """Exact finite-sample bilinear covariance decomposition for all G x G pairs.

    Matches ``0.25 * (decompose(u, posterior=posterior) - decompose(v, posterior=posterior))``
    of ``braidlet.stats.decompose`` term-for-term to machine precision.
    """
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    m = np.asarray(m, dtype=np.float64)
    if p.ndim != 2 or m.ndim != 3 or p.shape != m.shape[:2]:
        raise ValueError("p must be (donors, identities) and m must be (donors, identities, genes)")
    d_n, k_n, g_n = m.shape
    if d_n < 2:
        raise ValueError("Need at least two donors for co-expression decomposition")

    if weights is None:
        w = np.full(d_n, 1.0 / d_n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (d_n,) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("weights must be nonnegative with positive sum")
        w = w / w.sum()
    centring = w - w**2

    ms = m - m[0, 0][None, None, :]
    p_bar = w @ p
    m_bar = np.einsum("d,dkg->kg", w, ms)
    pc = p - p_bar[None, :]
    mc = ms - m_bar[None, :, :]
    cov_p = (pc * w[:, None]).T @ pc

    y_bulk = np.einsum("dk,dkg->dg", p, ms)
    yc = y_bulk - (w @ y_bulk)[None, :]
    c_proj = pc @ m_bar
    a_proj = np.einsum("k,dkg->dg", p_bar, mc)

    obs_raw = (yc * w[:, None]).T @ yc
    c_raw = (c_proj * w[:, None]).T @ c_proj
    a_raw = (a_proj * w[:, None]).T @ a_proj
    i_raw = np.einsum("d,dkg,kl,dlh->gh", w, mc, cov_p, mc, optimize=True)
    a_intra_raw = np.einsum("d,k,dkg,dkh->gh", w, p_bar**2, mc, mc)

    if noise_cov is None and fraction_cov is None:
        obs_mat, c_mat, a_mat, i_mat = obs_raw, c_raw, a_raw, i_raw
        a_intra = a_intra_raw
    else:
        sgn = 1.0 if posterior else -1.0
        t = (
            np.zeros((d_n, k_n, g_n, g_n), dtype=np.float64)
            if noise_cov is None
            else np.asarray(noise_cov, dtype=np.float64)
        )
        if t.shape != (d_n, k_n, g_n, g_n):
            raise ValueError("noise_cov must have shape (donors, identities, genes, genes)")
        kt = np.einsum("d,dkgh->kgh", centring, t)
        mean_noise = np.einsum("d,dkgh->kgh", w**2, t)

        obs_b = np.einsum("d,dk,dkgh->gh", centring, p**2, t)
        comp_b = np.einsum("k,kgh->gh", cov_p.diagonal(), mean_noise)
        act_b_intra = np.einsum("d,k,dkgh->gh", centring, p_bar**2, t)
        act_b = act_b_intra
        int_b = np.einsum("k,kgh->gh", cov_p.diagonal(), kt)
        a_intra_b = act_b_intra

        if fraction_cov is not None:
            s = np.asarray(fraction_cov, dtype=np.float64)
            if s.shape != (d_n, k_n, k_n):
                raise ValueError("fraction_cov must have shape (donors, identities, identities)")
            ks = np.einsum("d,dkl->kl", centring, s)
            pbar_cov = np.einsum("d,dkl->kl", w**2, s)
            sd = np.einsum("dkk->dk", s)
            obs_b = obs_b + (
                np.einsum("d,dkg,dkl,dlh->gh", centring, ms, s, ms, optimize=True)
                + sgn * np.einsum("d,dk,dkgh->gh", centring, sd, t)
            )
            comp_b = comp_b + (
                np.einsum("kg,kl,lh->gh", m_bar, ks, m_bar)
                + sgn * np.einsum("k,kgh->gh", ks.diagonal(), mean_noise)
            )
            act_b_pbar = np.einsum(
                "d,dkg,dlh,kl->gh", w, mc, mc, pbar_cov, optimize=True
            ) + sgn * np.einsum("k,kgh->gh", pbar_cov.diagonal(), kt)
            act_b = act_b + act_b_pbar
            a_intra_pbar = np.einsum(
                "d,k,dkg,dkh->gh", w, pbar_cov.diagonal(), mc, mc
            ) + sgn * np.einsum("k,kgh->gh", pbar_cov.diagonal(), kt)
            a_intra_b = a_intra_b + a_intra_pbar
            int_b = int_b + (
                np.einsum("d,dkg,kl,dlh->gh", w, mc, ks, mc, optimize=True)
                + sgn * np.einsum("k,kgh->gh", ks.diagonal(), kt)
            )

        obs_mat = obs_raw + sgn * obs_b
        c_mat = c_raw + sgn * comp_b
        a_mat = a_raw + sgn * act_b
        i_mat = i_raw + sgn * int_b
        a_intra = a_intra_raw + sgn * a_intra_b

    a_inter = a_mat - a_intra
    indep_mat = c_mat + a_mat + i_mat
    delta_mat = obs_mat - indep_mat

    return _cov_to_corr(
        {
            "obs": obs_mat,
            "obs_raw": obs_raw,
            "C": c_mat,
            "A": a_mat,
            "A_intra": a_intra,
            "A_inter": a_inter,
            "I": i_mat,
            "Delta": delta_mat,
        }
    )


def _pair_identity_covs(
    p: np.ndarray,
    m: np.ndarray,
    noise_cov: np.ndarray | None,
    fraction_cov: np.ndarray | None,
    k_levels: np.ndarray,
    gs: np.ndarray,
    hs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    posterior: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact additive per-identity A_intra_k and cross-identity A_inter_(k,l) covariances."""
    n_p = len(gs)
    if n_p == 0:
        return {}, {}
    d_n, k_n, _ = m.shape
    w = (
        np.full(d_n, 1.0 / d_n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64) / float(np.sum(weights))
    )
    centring = w - w**2
    sgn = 1.0 if posterior else -1.0

    ms = m - m[0, 0][None, None, :]
    p_bar = w @ p
    m_bar = np.einsum("d,dkg->kg", w, ms)
    mc = ms - m_bar[None, :, :]
    pbar_cov = (
        np.einsum("d,dkl->kl", w**2, fraction_cov)
        if fraction_cov is not None
        else np.zeros((k_n, k_n), dtype=np.float64)
    )

    mc_g = mc[:, :, gs]
    mc_h = mc[:, :, hs]
    cov_kk = np.einsum("d,dkp,dkp->kp", w, mc_g, mc_h)
    w_k_eff = p_bar**2 + sgn * pbar_cov.diagonal()
    if noise_cov is not None:
        kt_p = np.einsum("d,dkp->kp", centring, noise_cov[:, :, gs, hs])
        a_intra_k = w_k_eff[:, None] * (cov_kk + sgn * kt_p)
    else:
        a_intra_k = w_k_eff[:, None] * cov_kk

    intra_by_k = {str(k_levels[ki]): a_intra_k[ki] for ki in range(k_n)}
    inter_by_pair: dict[str, np.ndarray] = {}
    for k in range(k_n):
        mk_g = mc_g[:, k, :]
        mk_h = mc_h[:, k, :]
        for l_i in range(k + 1, k_n):
            w_kl = float(p_bar[k] * p_bar[l_i] + sgn * pbar_cov[k, l_i])
            cov_kl = np.einsum("d,dp,dp->p", w, mk_g, mc_h[:, l_i, :]) + np.einsum(
                "d,dp,dp->p", w, mc_g[:, l_i, :], mk_h
            )
            ka, kb = sorted((str(k_levels[k]), str(k_levels[l_i])))
            inter_by_pair[f"{ka} <-> {kb}"] = w_kl * cov_kl
    return intra_by_k, inter_by_pair


def _select_top_attribution(
    intra_by_k: dict[str, np.ndarray],
    inter_by_pair: dict[str, np.ndarray],
    n_p: int,
    obs_diag: np.ndarray,
    gs: np.ndarray,
    hs: np.ndarray,
    *,
    denom_eff: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Pick dominant identity and identity pair from exact covariance dictionaries."""
    if n_p == 0:
        return [], np.empty(0), [], np.empty(0)
    if denom_eff is not None:
        denom = denom_eff[gs, hs]
    else:
        v_safe = np.where(obs_diag > 1e-12, np.sqrt(np.maximum(obs_diag, 1e-12)), np.nan)
        denom = v_safe[gs] * v_safe[hs]

    if intra_by_k:
        k_names = list(intra_by_k.keys())
        mat_in = np.vstack([intra_by_k[nm] for nm in k_names])
        best_k = np.argmax(np.abs(mat_in), axis=0)
        top_intra_id = [k_names[ki] for ki in best_k]
        best_intra_cov = mat_in[best_k, np.arange(n_p)]
        with np.errstate(invalid="ignore", divide="ignore"):
            top_intra_r = best_intra_cov / denom
    else:
        top_intra_id = [""] * n_p
        top_intra_r = np.full(n_p, np.nan, dtype=np.float64)

    if inter_by_pair:
        p_names = list(inter_by_pair.keys())
        mat_ir = np.vstack([inter_by_pair[nm] for nm in p_names])
        best_p = np.argmax(np.abs(mat_ir), axis=0)
        top_inter_lbl = [p_names[pi] for pi in best_p]
        best_inter_cov = mat_ir[best_p, np.arange(n_p)]
        with np.errstate(invalid="ignore", divide="ignore"):
            top_inter_r = best_inter_cov / denom
    else:
        top_inter_lbl = [""] * n_p
        top_inter_r = np.full(n_p, np.nan, dtype=np.float64)
    return top_intra_id, top_intra_r, top_inter_lbl, top_inter_r


def _pair_identity_attribution(
    p: np.ndarray,
    m: np.ndarray,
    noise_cov: np.ndarray | None,
    fraction_cov: np.ndarray | None,
    k_levels: np.ndarray,
    gs: np.ndarray,
    hs: np.ndarray,
    obs_diag: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    posterior: bool = False,
    denom_eff: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Exact additive per-identity A_intra_k and cross-identity A_inter_(k,l) attribution.

    Guarantees ``sum_k A_intra_k == A_intra`` and ``sum_{k<l} A_inter_(k,l) == A_inter``
    to machine precision, computed directly on ``(gs, hs)`` without allocating (K, K, G, G).
    """
    intra_by_k, inter_by_pair = _pair_identity_covs(
        p,
        m,
        noise_cov,
        fraction_cov,
        k_levels,
        gs,
        hs,
        weights=weights,
        posterior=posterior,
    )
    return _select_top_attribution(
        intra_by_k, inter_by_pair, len(gs), obs_diag, gs, hs, denom_eff=denom_eff
    )


def _jackknife_coexpression(
    p: np.ndarray,
    m: np.ndarray,
    noise_cov: np.ndarray,
    fraction_cov: np.ndarray,
    gs: np.ndarray,
    hs: np.ndarray,
    ref_res: dict[str, np.ndarray],
    *,
    weights: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
    posterior: bool = False,
    store_loo: bool = False,
    mom: dict | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, np.ndarray]:
    """Leave-one-donor/subject-out jackknife SEs over all requested pairs in bounded RAM.

    Refits within-stratum EB shrinkage and donor-level quadratic log-depth residualization
    inside every leave-one-subject-out fold when ``mom`` supplies raw moments. Uses shifted
    online variance accumulators (reference = full-sample estimate) so no ``(U, G, G)``
    tensor is ever allocated.
    """
    n_p = len(gs)
    keys = ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta")
    d_n = len(p)
    if subjects is None:
        uniq_u = np.arange(d_n).astype(str)
        subj_arr = uniq_u
    else:
        subj_arr = np.asarray(subjects).astype(str)
        uniq_u = np.unique(subj_arr)
    u_n = len(uniq_u)
    if u_n < 3 or n_p == 0:
        empty_se = {k: np.full(n_p, np.nan, dtype=np.float64) for k in keys}
        return empty_se, None, uniq_u

    refs = {k: ref_res[k][gs, hs].astype(np.float64) for k in keys}
    s1 = {k: np.zeros(n_p, dtype=np.float64) for k in keys}
    s2 = {k: np.zeros(n_p, dtype=np.float64) for k in keys}
    cnt = {k: np.zeros(n_p, dtype=np.int64) for k in keys}
    loo_keys = ("r_obs", "r_C", "r_A", "r_Delta")
    loo_store = (
        {k: np.full((u_n, n_p), np.nan, dtype=np.float64) for k in loo_keys} if store_loo else None
    )
    need_refit = mom is not None and (bool(mom.get("eb_shrink")) or bool(mom.get("adjust_depth")))

    for idx_u, su in enumerate(uniq_u):
        keep = subj_arr != su
        if int(keep.sum()) < 2:
            continue
        w_k = None if weights is None else weights[keep]
        if need_refit:
            lt_k = None if mom["raw_don_lt"] is None else mom["raw_don_lt"][keep]
            p_k, m_k, nc_k, fc_k, _ = _finalize_stratum_moments(
                mom["counts"][keep],
                mom["raw_means"][keep],
                mom["raw_noise_cov"][keep],
                mom["raw_vars_diag"][keep],
                lt_k,
                min_cells=int(mom["min_cells"]),
                eb_shrink=bool(mom["eb_shrink"]),
                adjust_depth=bool(mom["adjust_depth"]),
            )
            est = decompose_coexpression(p_k, m_k, nc_k, fc_k, weights=w_k, posterior=posterior)
        else:
            est = decompose_coexpression(
                p[keep],
                m[keep],
                noise_cov[keep],
                fraction_cov[keep],
                weights=w_k,
                posterior=posterior,
            )
        for k in keys:
            val = est[k][gs, hs]
            ok = np.isfinite(val) & np.isfinite(refs[k])
            diff = np.where(ok, val - refs[k], 0.0)
            s1[k] += diff
            s2[k] += diff * diff
            cnt[k] += ok.astype(np.int64)
            if loo_store is not None and k in loo_store:
                loo_store[k][idx_u] = val

    se_out: dict[str, np.ndarray] = {}
    for k in keys:
        c = cnt[k]
        out = np.full(n_p, np.nan, dtype=np.float64)
        good = c >= 2
        if good.any():
            mean_d = s1[k][good] / c[good]
            var_d = np.maximum(s2[k][good] / c[good] - mean_d * mean_d, 0.0)
            out[good] = np.sqrt((c[good] - 1.0) * var_d)
        se_out[k] = out
    return se_out, loo_store, uniq_u


def _jackknife_pooled_batches(
    batch_moms: list[tuple[dict, np.ndarray | None, np.ndarray | None]],
    batch_ests: list[dict[str, np.ndarray]],
    batch_weights: list[float],
    gs: np.ndarray,
    hs: np.ndarray,
    ref_res: dict[str, np.ndarray],
    *,
    posterior: bool = False,
    store_loo: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, np.ndarray]:
    """Exact leave-one-subject-out jackknife SEs directly on the covariance-pooled estimator."""
    n_p = len(gs)
    keys = ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_Delta")
    loo_keys = ("r_obs", "r_C", "r_A", "r_Delta")
    cov_keys = ("obs", "obs_raw", "C", "A", "A_intra", "A_inter", "I", "Delta")
    u_tot = float(sum(batch_weights))

    # Build canonical subject ordering across pooled batches for paired LOO support.
    subj_list: list[str] = []
    batch_subj_arrs: list[np.ndarray] = []
    for b_idx, (mom_b, _, subj_b) in enumerate(batch_moms):
        if subj_b is None:
            arr = np.array([f"{b_idx}:{d}" for d in mom_b["donors"]], dtype=str)
        else:
            arr = np.asarray(subj_b).astype(str)
        batch_subj_arrs.append(arr)
        for su in np.unique(arr):
            if su not in subj_list:
                subj_list.append(str(su))
    uniq_all = np.array(subj_list, dtype=str)

    if u_tot < 3.0 or n_p == 0:
        return {k: np.full(n_p, np.nan, dtype=np.float64) for k in keys}, None, uniq_all

    cov_sum = {
        ck: sum(batch_weights[i] * batch_ests[i][ck] for i in range(len(batch_ests)))
        for ck in cov_keys
    }
    refs = {k: ref_res[k][gs, hs].astype(np.float64) for k in keys}
    s1 = {k: np.zeros(n_p, dtype=np.float64) for k in keys}
    s2 = {k: np.zeros(n_p, dtype=np.float64) for k in keys}
    cnt = {k: np.zeros(n_p, dtype=np.int64) for k in keys}
    loo_store = (
        {k: np.full((len(uniq_all), n_p), np.nan, dtype=np.float64) for k in loo_keys}
        if store_loo
        else None
    )
    su_to_idx = {su: i for i, su in enumerate(uniq_all)}

    for (mom_b, w_b, _), subj_arr, est_b, u_b in zip(
        batch_moms, batch_subj_arrs, batch_ests, batch_weights, strict=True
    ):
        uniq_u = np.unique(subj_arr)
        need_refit = bool(mom_b.get("eb_shrink")) or bool(mom_b.get("adjust_depth"))
        if len(uniq_u) == 2:
            # Leaving one subject out of a 2-subject batch removes that batch from the pool
            # (1 exchangeable batch-level LOO unit instead of silently skipping the batch).
            denom = u_tot - u_b
            if denom < 2.0:
                continue
            loo_cov = {ck: (cov_sum[ck] - u_b * est_b[ck]) / denom for ck in cov_keys}
            loo_res = _cov_to_corr(loo_cov)
            for k in keys:
                val = loo_res[k][gs, hs]
                ok = np.isfinite(val) & np.isfinite(refs[k])
                diff = np.where(ok, val - refs[k], 0.0)
                s1[k] += diff
                s2[k] += diff * diff
                cnt[k] += ok.astype(np.int64)
                if loo_store is not None and k in loo_store:
                    for su in uniq_u:
                        loo_store[k][su_to_idx[str(su)]] = val
            continue
        for su in uniq_u:
            keep = subj_arr != su
            if int(keep.sum()) < 2:
                continue
            w_k = None if w_b is None else w_b[keep]
            if need_refit:
                lt_k = None if mom_b["raw_don_lt"] is None else mom_b["raw_don_lt"][keep]
                p_k, m_k, nc_k, fc_k, _ = _finalize_stratum_moments(
                    mom_b["counts"][keep],
                    mom_b["raw_means"][keep],
                    mom_b["raw_noise_cov"][keep],
                    mom_b["raw_vars_diag"][keep],
                    lt_k,
                    min_cells=int(mom_b["min_cells"]),
                    eb_shrink=bool(mom_b["eb_shrink"]),
                    adjust_depth=bool(mom_b["adjust_depth"]),
                )
                est_loo_b = decompose_coexpression(
                    p_k, m_k, nc_k, fc_k, weights=w_k, posterior=posterior
                )
            else:
                est_loo_b = decompose_coexpression(
                    mom_b["props"][keep],
                    mom_b["means"][keep],
                    mom_b["noise_cov"][keep],
                    mom_b["fraction_cov"][keep],
                    weights=w_k,
                    posterior=posterior,
                )
            loo_cov = {
                ck: (cov_sum[ck] - u_b * est_b[ck] + (u_b - 1.0) * est_loo_b[ck])
                / max(u_tot - 1.0, 1.0)
                for ck in cov_keys
            }
            loo_res = _cov_to_corr(loo_cov)
            for k in keys:
                val = loo_res[k][gs, hs]
                ok = np.isfinite(val) & np.isfinite(refs[k])
                diff = np.where(ok, val - refs[k], 0.0)
                s1[k] += diff
                s2[k] += diff * diff
                cnt[k] += ok.astype(np.int64)
                if loo_store is not None and k in loo_store:
                    loo_store[k][su_to_idx[str(su)]] = val

    se_out: dict[str, np.ndarray] = {}
    for k in keys:
        c = cnt[k]
        out = np.full(n_p, np.nan, dtype=np.float64)
        good = c >= 2
        if good.any():
            mean_d = s1[k][good] / c[good]
            var_d = np.maximum(s2[k][good] / c[good] - mean_d * mean_d, 0.0)
            out[good] = np.sqrt((c[good] - 1.0) * var_d)
        se_out[k] = out
    return se_out, loo_store, uniq_all


def _parse_pairs_input(pairs) -> list[tuple[str, str]]:
    """Normalise tuple list or decoupler/LIANA DataFrame into ``[(a, b), ...]``."""
    if isinstance(pairs, pd.DataFrame):
        lower_map = {str(c).lower(): c for c in pairs.columns}
        col_a, col_b = None, None
        for ca, cb in _PAIR_COL_CANDIDATES:
            if ca in lower_map and cb in lower_map:
                col_a, col_b = lower_map[ca], lower_map[cb]
                break
        if col_a is None or col_b is None:
            raise ValueError(
                "pairs DataFrame must contain a recognised edge pair of columns such as "
                "(source, target), (ligand, receptor), (tf, target), or (feature_a, feature_b)"
            )
        seen: set[tuple[str, str]] = set()
        out = []
        for a, b in zip(pairs[col_a].astype(str), pairs[col_b].astype(str), strict=True):
            if a != b and (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b))
        return out
    seen_t: set[tuple[str, str]] = set()
    out_t = []
    for fa, fb in pairs:
        sa, sb = str(fa), str(fb)
        if sa != sb and (sa, sb) not in seen_t:
            seen_t.add((sa, sb))
            out_t.append((sa, sb))
    return out_t


def _extract_feature_matrix(
    adata,
    features,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    normalized: bool = False,
    gene_symbol_col: str | None = None,
    scores_obsm: str | None = None,
    max_features: int | None = 250,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Extract cell-by-feature float64 matrix and optional per-cell log library totals."""
    if scores_obsm is not None:
        if scores_obsm not in adata.obsm:
            raise ValueError(f"scores_obsm key {scores_obsm!r} not found in adata.obsm")
        mat = adata.obsm[scores_obsm]
        if isinstance(mat, pd.DataFrame):
            names = list(mat.columns.astype(str))
            arr = mat.to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(mat, dtype=np.float64)
            names = [f"F{i + 1}" for i in range(arr.shape[1])]
        if features is not None:
            req = [str(f) for f in features]
            idx = pd.Index(names).get_indexer(req)
            if (idx < 0).any():
                missing = [req[i] for i in np.flatnonzero(idx < 0)]
                raise ValueError(f"Features missing from obsm[{scores_obsm!r}]: {missing}")
            arr = arr[:, idx]
            names = req
        if max_features is not None and len(names) > int(max_features):
            raise ValueError(
                f"coexpression received {len(names)} features (> max_features={max_features}); "
                "pass a smaller gene panel, explicit pairs, or max_features=None to override."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Feature scores in scores_obsm must be finite")
        return arr, names, None

    if features is None:
        raise ValueError("Supply features, pairs, or scores_obsm")

    x, gene_names = resolve_matrix(
        adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
    )
    if normalized:
        check_finite_matrix(x)
    else:
        check_raw_counts(x)

    gene_to_col: dict[str, int] = {}
    for idx_g, gname in enumerate(gene_names):
        if gname not in gene_to_col:
            gene_to_col[gname] = idx_g

    is_sets = isinstance(features, dict)
    if is_sets:
        set_names = [str(k) for k in features]
        if len(set_names) < 2:
            raise ValueError("coexpression requires at least 2 features or gene sets")
        unique_genes: list[str] = []
        set_col_map: list[list[int]] = []
        g_to_local: dict[str, int] = {}
        for s_name, glist in features.items():
            matched = []
            for g in glist:
                gs = str(g)
                if gs in gene_to_col:
                    if gs not in g_to_local:
                        g_to_local[gs] = len(unique_genes)
                        unique_genes.append(gs)
                    matched.append(g_to_local[gs])
            if not matched:
                raise ValueError(f"Gene set {s_name!r} matched 0 genes in adata")
            set_col_map.append(matched)
        target_genes = unique_genes
    else:
        target_genes = list(dict.fromkeys(str(g) for g in features))
        if len(target_genes) < 2:
            raise ValueError("coexpression requires at least 2 distinct features")
        set_names = target_genes
        set_col_map = []

    missing = [g for g in target_genes if g not in gene_to_col]
    if missing:
        raise ValueError(f"Genes not found in adata: {missing[:10]}")
    if max_features is not None and len(set_names) > int(max_features):
        raise ValueError(
            f"coexpression received {len(set_names)} features (> max_features={max_features}); "
            "pass a smaller gene panel, explicit pairs, or max_features=None to override."
        )
    cols = np.array([gene_to_col[g] for g in target_genes], dtype=np.int64)

    n_cells = int(x.shape[0])
    scale = None
    log_totals = None
    if not normalized:
        totals = np.empty(n_cells, dtype=np.float64)
        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            blk = x[start:end]
            if sparse.issparse(blk):
                totals[start:end] = np.asarray(blk.sum(axis=1)).ravel()
            else:
                totals[start:end] = np.asarray(blk, dtype=np.float64).sum(axis=1)
        pos = totals > 0
        if not pos.any():
            raise ValueError("Count matrix has zero total counts")
        med = float(np.median(totals[pos]))
        scale = np.where(pos, med / np.maximum(totals, 1e-12), 0.0)
        log_totals = np.log(np.maximum(totals, 1.0))

    n_out = len(set_names)
    out = np.empty((n_cells, n_out), dtype=np.float64)
    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = x[start:end]
        if sparse.issparse(blk):
            sub = blk[:, cols].toarray().astype(np.float64, copy=False)
        else:
            sub = np.asarray(blk, dtype=np.float64)[:, cols]
        log_sub = sub if normalized else np.log1p(sub * scale[start:end, None])
        if is_sets:
            for si, local_idx in enumerate(set_col_map):
                out[start:end, si] = log_sub[:, local_idx].mean(axis=1)
        else:
            out[start:end] = log_sub
    return out, set_names, log_totals


def _finalize_stratum_moments(
    counts_k: np.ndarray,
    raw_means: np.ndarray,
    raw_noise_cov: np.ndarray,
    raw_vars_diag: np.ndarray,
    raw_don_lt: np.ndarray | None,
    *,
    min_cells: int,
    eb_shrink: bool,
    adjust_depth: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict | None]:
    """Apply donor-level quadratic log-depth residualization and optional EB shrinkage.

    Operates directly on sufficient donor x identity moments so leave-one-subject-out
    jackknife folds refit both depth regression and EB hyperparameters in O(D K G^2)
    without rescanning cells.
    """
    n_dk, n_k, _ = raw_means.shape
    means_cur = raw_means.copy()
    if adjust_depth and raw_don_lt is not None:
        for ki in range(n_k):
            ok = (counts_k[:, ki] > 0) & np.isfinite(raw_don_lt[:, ki])
            n_don = int(ok.sum())
            if n_don < 4:
                continue
            w_n = counts_k[ok, ki].astype(np.float64)
            w_sum = float(w_n.sum())
            if w_sum <= 0.0:
                continue
            z = raw_don_lt[ok, ki]
            zc = z - float(np.sum(w_n * z) / w_sum)
            if float(np.sum(w_n * zc * zc)) <= 1e-12:
                continue
            if n_don >= 6:
                z2 = zc * zc
                z2 = z2 - float(np.sum(w_n * z2) / w_sum)
                design = np.column_stack([zc, z2])
            else:
                design = zc[:, None]
            sw = np.sqrt(w_n)
            y_k = means_cur[ok, ki]
            beta, *_ = np.linalg.lstsq(design * sw[:, None], y_k * sw[:, None], rcond=None)
            means_cur[ok, ki] = y_k - design @ beta

    if eb_shrink:
        props, means_out, vars_eb, fc, shrink_info, gamma = eb_shrink_stratum_moments(
            counts_k, means_cur, raw_vars_diag, min_cells=min_cells, return_gamma=True
        )
        # Under posterior=True (sgn=+1), diagonal entries add exact posterior variance vars_eb,
        # while off-diagonal entries subtract gamma_g * gamma_h * raw_noise_cov to remove
        # within-cell sampling covariance already retained inside univariate BLUP means.
        valid2 = (counts_k >= 2)[:, :, None, None]
        noise_cov_out = np.where(
            valid2,
            -(gamma[:, :, :, None] * gamma[:, :, None, :]) * raw_noise_cov,
            0.0,
        )
        idx_g = np.arange(noise_cov_out.shape[-1])
        noise_cov_out[:, :, idx_g, idx_g] = np.maximum(vars_eb, 0.0)
        return props, means_out, noise_cov_out, fc, shrink_info

    props = counts_k / counts_k.sum(axis=1, keepdims=True)
    fc = fraction_covariance(counts_k)
    return props, means_cur, raw_noise_cov, fc, None


def _stratum_moments_cov(
    x_mat: np.ndarray,
    samples: np.ndarray,
    identities: np.ndarray,
    *,
    min_cells: int,
    eb_shrink: bool,
    log_totals: np.ndarray | None = None,
    adjust_depth: bool = False,
) -> dict:
    """Compute donor x identity counts, means (D, K, G), and noise cov (D, K, G, G)."""
    d_levels, d_idx = np.unique(samples, return_inverse=True)
    k_levels, k_idx = np.unique(identities, return_inverse=True)
    n_d, n_k, n_g = len(d_levels), len(k_levels), x_mat.shape[1]

    flat = d_idx * n_k + k_idx
    counts = np.bincount(flat, minlength=n_d * n_k).reshape(n_d, n_k)
    keep_d = (
        counts.sum(axis=1) >= max(min_cells, 2) if eb_shrink else counts.min(axis=1) >= min_cells
    )
    d_kept = d_levels[keep_d]
    counts_k = counts[keep_d]
    n_dk = len(d_kept)
    if n_dk == 0:
        return {"donors": d_kept, "identities": k_levels, "counts": counts_k}

    d_map = pd.Index(d_kept).get_indexer(samples)
    ok_c = d_map >= 0
    d_ok = d_map[ok_c]
    k_ok = k_idx[ok_c]
    x_ok = x_mat[ok_c]
    lt_ok = None if log_totals is None else log_totals[ok_c]

    raw_means = np.full((n_dk, n_k, n_g), np.nan, dtype=np.float64)
    raw_noise_cov = np.zeros((n_dk, n_k, n_g, n_g), dtype=np.float64)
    raw_vars_diag = np.full((n_dk, n_k, n_g), np.nan, dtype=np.float64)
    raw_don_lt = np.full((n_dk, n_k), np.nan, dtype=np.float64) if lt_ok is not None else None

    for di in range(n_dk):
        sel_d = d_ok == di
        kd = k_ok[sel_d]
        xd = x_ok[sel_d]
        ltd = None if lt_ok is None else lt_ok[sel_d]
        for ki in range(n_k):
            sel_k = kd == ki
            xdk = xd[sel_k]
            nk = len(xdk)
            if nk == 0:
                continue
            mu = xdk.mean(axis=0)
            raw_means[di, ki] = mu
            if raw_don_lt is not None and ltd is not None:
                raw_don_lt[di, ki] = float(np.mean(ltd[sel_k]))
            if nk >= 2:
                xc = xdk - mu[None, :]
                cov_dk = (xc.T @ xc) / (nk * (nk - 1))
                raw_noise_cov[di, ki] = cov_dk
                raw_vars_diag[di, ki] = np.diag(cov_dk)

    props, means, noise_cov, fc, shrink_info = _finalize_stratum_moments(
        counts_k,
        raw_means,
        raw_noise_cov,
        raw_vars_diag,
        raw_don_lt,
        min_cells=min_cells,
        eb_shrink=eb_shrink,
        adjust_depth=bool(adjust_depth and raw_don_lt is not None),
    )

    return {
        "donors": d_kept,
        "identities": k_levels,
        "counts": counts_k,
        "props": props,
        "means": means,
        "noise_cov": noise_cov,
        "fraction_cov": fc,
        "shrink_info": shrink_info,
        "raw_means": raw_means,
        "raw_noise_cov": raw_noise_cov,
        "raw_vars_diag": raw_vars_diag,
        "raw_don_lt": raw_don_lt,
        "min_cells": int(min_cells),
        "eb_shrink": bool(eb_shrink),
        "adjust_depth": bool(adjust_depth and raw_don_lt is not None),
    }


def _bilinear_perm_p(
    mom: dict,
    pair_indices: list[tuple[int, int]],
    *,
    weights: np.ndarray | None = None,
    batches: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
    posterior: bool = False,
    n_permutations: int = 199,
    seed: int = 0,
) -> np.ndarray:
    """Batch-blocked & subject-clustered exact permutation p-values for bilinear Delta_gh."""
    if not pair_indices or n_permutations < 1:
        return np.full(len(pair_indices), np.nan, dtype=np.float64)
    p = mom["props"]
    m = mom["means"]
    t = mom["noise_cov"]
    fc = mom["fraction_cov"]
    d_n = len(p)
    if d_n < 3:
        return np.full(len(pair_indices), np.nan, dtype=np.float64)

    mode, blocks = _build_perm_blocks(d_n, batches=batches, subjects=subjects)
    if sum(1 for blk in blocks if len(blk) > 1) == 0:
        return np.full(len(pair_indices), np.nan, dtype=np.float64)

    w = np.full(d_n, 1.0 / d_n, dtype=np.float64) if weights is None else weights / weights.sum()
    nonuniform = bool(np.ptp(w) > 1e-12)
    base = decompose_coexpression(p, m, t, fc, weights=w, posterior=posterior)
    gs = np.array([gi for gi, _ in pair_indices])
    hs = np.array([hi for _, hi in pair_indices])
    obs_delta = base["Delta"][gs, hs]
    indep = (base["C"] + base["A"] + base["I"])[gs, hs]

    rng = np.random.default_rng(seed)
    row_idx = np.arange(d_n)
    perm_deltas = np.empty((n_permutations, len(pair_indices)), dtype=np.float64)

    if nonuniform:
        for it in range(n_permutations):
            perm = _draw_permutation(row_idx, mode, blocks, rng)
            est = decompose_coexpression(p[perm], m, t, fc[perm], weights=w, posterior=posterior)
            perm_deltas[it] = est["Delta"][gs, hs]
    else:
        sgn = 1.0 if posterior else -1.0
        ms = m - m[0, 0][None, None, :]
        c_wt = (d_n - 1.0) / d_n
        f_pair = np.einsum("ik,rkg->irg", p, ms)
        s_diag = np.einsum("dkk->dk", fc)
        p2_cross = p**2 + sgn * s_diag
        t_pairs = t[:, :, gs, hs]
        ms_g = ms[:, :, gs]
        ms_h = ms[:, :, hs]
        for it in range(n_permutations):
            perm = _draw_permutation(row_idx, mode, blocks, rng)
            yp = f_pair[perm, row_idx]
            dyp = yp - yp.mean(axis=0, keepdims=True)
            obs_r = np.mean(dyp[:, gs] * dyp[:, hs], axis=0)
            nt = np.einsum("dk,dkp->p", p2_cross[perm], t_pairs) / d_n
            ns = np.einsum("dkp,dkl,dlp->p", ms_g, fc[perm], ms_h, optimize=True) / d_n
            perm_deltas[it] = (obs_r + sgn * c_wt * (nt + ns)) - indep

    perm_mean = perm_deltas.mean(axis=0)
    obs_dev = np.abs(obs_delta - perm_mean)
    perm_dev = np.abs(perm_deltas - perm_mean[None, :])
    exceed = (perm_dev >= obs_dev[None, :] - 1e-12).sum(axis=0)
    return (exceed + 1.0) / (n_permutations + 1.0)


def _classify_edge(r_obs: float, r_c: float, r_a: float, r_d: float, cutoff: float) -> str:
    if not np.isfinite(r_obs) or abs(r_obs) < cutoff:
        return "weak"
    if abs(r_c) >= max(abs(r_a), abs(r_d)) and abs(r_c) >= 0.5 * abs(r_obs):
        return "compositional"
    if abs(r_a) >= max(abs(r_c), abs(r_d)) and abs(r_a) >= 0.5 * abs(r_obs):
        return "intrinsic"
    return "coupled_mixed"


def _student_p(est: np.ndarray, se: np.ndarray, dof: float | np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        t_val = np.abs(est) / se
        ok = np.isfinite(t_val) & (se > 0.0) & (np.asarray(dof) >= 1.0)
        out = np.full_like(est, np.nan, dtype=np.float64)
        if np.ndim(dof) == 0:
            out[ok] = 2.0 * student_t.sf(t_val[ok], float(dof))
        else:
            out[ok] = 2.0 * student_t.sf(t_val[ok], np.asarray(dof, dtype=np.float64)[ok])
    return out


def coexpression(
    adata,
    features=None,
    donor_key: str = "",
    identity_key: str = "",
    *,
    sample_key: str | None = None,
    stratum_key: str | None = None,
    batch_key: str | None = None,
    batch_mode: str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    normalized: bool = False,
    adjust_depth: bool = True,
    gene_symbol_col: str | None = None,
    scores_obsm: str | None = None,
    pairs: list[tuple[str, str]] | pd.DataFrame | None = None,
    contrast_groups: tuple[str, str] | None = None,
    min_cells: int = 2,
    min_donors: int = 5,
    eb_shrink: bool = False,
    max_features: int | None = 250,
    n_permutations: int = 199,
    max_perm_pairs: int = 250,
    strong_r: float = 0.45,
    diff_r: float = 0.35,
    seed: int = 0,
) -> Coexpression:
    """Decompose donor-level pairwise co-variation into C, A_intra, A_inter, I, and Delta.

    Polarises the exact finite-sample variance identity to gene pairs, gene sets,
    ``scores_obsm`` features, or edge-list DataFrames (e.g., CollecTRI or LIANA),
    separating compositional Simpson's paradox (``r_C``) from within-lineage donor
    co-variation (``r_A_intra``), cross-lineage donor co-variation (``r_A_inter``),
    independent interaction (``r_I``), and abundance–activity coupling (``r_Delta``).

    Parameters
    ----------
    adata
        Single-cell ``AnnData`` object (in-memory or ``backed="r"``).
    features
        Sequence of gene names, dict of ``{regulon: [genes]}``, path to a ``.gmt`` file,
        or ``None`` when ``pairs`` or ``scores_obsm`` supplies features directly.
    donor_key
        Column in ``adata.obs`` giving biological donor IDs (required).
    identity_key
        Column in ``adata.obs`` giving disjoint cell-type annotations (required).
    sample_key
        Optional capture/visit sample ID column for repeated-measures cohorts.
    stratum_key
        Optional donor-level group column; two levels trigger differential co-variation
        in ``Coexpression.differential``.
    batch_key
        Optional donor-level batch column.
    batch_mode
        How ``batch_key`` is used: defaults to ``"pool"`` whenever ``batch_key`` is
        supplied (pooling covariance matrices, identity attributions, and exact
        covariance-pooled jackknife SEs across valid batches), or ``"block"`` to keep
        unadjusted point estimates and block only ``delta_perm_p``.
    layer
        Optional ``adata.layers`` key.
    use_raw
        If ``True``, read expression from ``adata.raw``.
    normalized
        If ``True``, treat input as pre-normalised log expression (disables raw-count
        depth residualization).
    adjust_depth
        If ``True`` (default on raw counts), residualise donor-identity means against
        linear and quadratic log-library size and refit inside every jackknife fold.
    gene_symbol_col
        Optional ``adata.var`` column containing gene symbols.
    scores_obsm
        Optional ``adata.obsm`` key holding pre-computed cell-level feature scores.
    pairs
        Optional list of ``(gene_a, gene_b)`` tuples or edge-list DataFrame
        (auto-detects ``source/target``, ``ligand/receptor``, ``tf/target``, etc.).
    contrast_groups
        Optional ``(ref, alt)`` stratum pair for differential co-variation.
    min_cells
        Minimum cells per ``(donor, identity)`` (default ``2``).
    min_donors
        Minimum donors per stratum or pooled batch (default ``5``).
    eb_shrink
        If ``True``, apply within-stratum Empirical-Bayes shrinkage and refit EB
        hyperparameters inside every leave-one-subject-out jackknife fold.
    max_features
        Memory guard capping total decomposed features (default ``250``; pass ``None``
        to disable).
    n_permutations
        Number of permutations for optional ``r_Delta`` permutation tests (default ``199``).
    max_perm_pairs
        Maximum number of top pairs evaluated with permutation tests (default ``250``).
    strong_r
        Absolute ``r_obs`` threshold for regime classification (default ``0.45``).
    diff_r
        Absolute ``diff_r_obs`` threshold for differential regime labels (default ``0.35``).
    seed
        Random seed for deterministic permutations.

    Returns
    -------
    Coexpression
        Result container with ``pairs``, ``matrices``, ``differential``, ``diagnostics``,
        ``.summary()``, ``.write()``, and ``.plot()``.

    Examples
    --------
    >>> import braidlet as bl
    >>> adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
    >>> co = bl.coexpression(
    ...     adata,
    ...     list(adata.var_names[:12]),
    ...     donor_key="donor",
    ...     identity_key="identity",
    ...     stratum_key="stratum",
    ...     batch_key="batch",
    ...     batch_mode="pool",
    ... )
    >>> co.summary()
    """
    if not donor_key or not identity_key:
        raise ValueError("donor_key and identity_key are required")
    for req_label, col in (
        ("donor_key", donor_key),
        ("identity_key", identity_key),
        ("sample_key", sample_key),
        ("stratum_key", stratum_key),
        ("batch_key", batch_key),
    ):
        if col is None:
            continue
        if col not in adata.obs:
            raise ValueError(f"{req_label} {col!r} not found in adata.obs")
        if adata.obs[col].isna().any():
            raise ValueError(f"{req_label} {col!r} contains missing values")
    if batch_mode is None:
        batch_mode = "pool" if batch_key is not None else "block"
    if batch_mode not in ("block", "pool"):
        raise ValueError("batch_mode must be 'block' or 'pool'")

    parsed_pairs = None if pairs is None else _parse_pairs_input(pairs)
    inferred_pairs_info = None
    if features is None and parsed_pairs is not None and scores_obsm is None:
        _, avail_names = resolve_matrix(
            adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
        )
        avail = set(avail_names.tolist())
        n_total_edges = len(parsed_pairs)
        parsed_pairs = [(a, b) for a, b in parsed_pairs if a in avail and b in avail]
        if not parsed_pairs:
            raise ValueError("No edges in pairs matched genes present in adata")
        features = list(dict.fromkeys([g for edge in parsed_pairs for g in edge]))
        inferred_pairs_info = {"input_edges": n_total_edges, "matched_edges": len(parsed_pairs)}

    obs_sample_key = sample_key if sample_key is not None else donor_key
    obs_subject_key = donor_key if sample_key is not None else None
    samples_all = adata.obs[obs_sample_key].astype(str).to_numpy()
    idents_all = adata.obs[identity_key].astype(str).to_numpy()
    strata_all = (
        np.full(len(samples_all), "all", dtype=object)
        if stratum_key is None
        else adata.obs[stratum_key].astype(str).to_numpy()
    )
    batches_all = None if batch_key is None else adata.obs[batch_key].astype(str).to_numpy()
    subjects_all = (
        None if obs_subject_key is None else adata.obs[obs_subject_key].astype(str).to_numpy()
    )

    # Enforce sample-level constancy for stratum, batch, and subject identifiers.
    def _assert_sample_constant(vals: np.ndarray, col_label: str) -> None:
        nunq = pd.Series(vals, index=samples_all).groupby(level=0).nunique()
        bad = nunq[nunq > 1]
        if len(bad) > 0:
            raise ValueError(
                f"{col_label} must be constant within every {obs_sample_key!r}; "
                f"found {len(bad)} sample(s) with multiple values (e.g. {bad.index[0]!r})."
            )

    if stratum_key is not None:
        _assert_sample_constant(strata_all, f"stratum_key {stratum_key!r}")
    if batches_all is not None:
        _assert_sample_constant(batches_all, f"batch_key {batch_key!r}")
    if subjects_all is not None:
        _assert_sample_constant(subjects_all, f"donor_key {donor_key!r}")

    x_feat, feat_names, log_totals = _extract_feature_matrix(
        adata,
        features,
        layer=layer,
        use_raw=use_raw,
        normalized=normalized,
        gene_symbol_col=gene_symbol_col,
        scores_obsm=scores_obsm,
        max_features=max_features,
    )
    depth_adjusted = bool(adjust_depth and log_totals is not None)
    n_g = len(feat_names)
    name_to_i = {nm: i for i, nm in enumerate(feat_names)}
    if parsed_pairs is not None:
        pair_indices: list[tuple[int, int]] = []
        for sa, sb in parsed_pairs:
            if sa not in name_to_i or sb not in name_to_i:
                if inferred_pairs_info is not None:
                    continue
                raise ValueError(f"Pair ({sa!r}, {sb!r}) not in extracted features")
            if sa != sb:
                pair_indices.append((name_to_i[sa], name_to_i[sb]))
    else:
        pair_indices = [(i, j) for i in range(n_g) for j in range(i + 1, n_g)]

    gs = np.array([gi for gi, _ in pair_indices], dtype=np.int64)
    hs = np.array([hi for _, hi in pair_indices], dtype=np.int64)

    sample_batch = (
        None
        if batches_all is None
        else pd.Series(batches_all, index=samples_all).groupby(level=0).first()
    )
    sample_subj = (
        None
        if subjects_all is None
        else pd.Series(subjects_all, index=samples_all).groupby(level=0).first()
    )

    strata_order = [str(s) for s in pd.unique(strata_all)]
    # Check if subjects overlap across strata (determines whether paired LOO vectors are needed).
    need_diff_loo = False
    if len(strata_order) >= 2 and sample_subj is not None:
        strat_subjs = [
            set(sample_subj.reindex(np.unique(samples_all[strata_all == s])).dropna().astype(str))
            for s in strata_order
        ]
        for i in range(len(strat_subjs)):
            for j_s in range(i + 1, len(strat_subjs)):
                if strat_subjs[i] & strat_subjs[j_s]:
                    need_diff_loo = True

    pair_rows: list[dict] = []
    matrices: dict[str, dict[str, pd.DataFrame]] = {}
    stratum_diag: dict[str, dict] = {}
    stratum_jk_meta: dict[str, dict] = {}
    warnings_out: list[str] = []
    if batch_key is not None and batch_mode == "block":
        warnings_out.append(
            "batch_mode='block' blocks only delta_perm_p across batches; r_obs, r_C, r_A, "
            "and r_Delta are unadjusted for batch confounding. Pass batch_mode='pool' for "
            "within-batch covariance pooling."
        )

    def _subject_weights(d_kept_arr):
        if sample_subj is None or len(d_kept_arr) == 0:
            return None, len(d_kept_arr), None
        subj_s = sample_subj.reindex(d_kept_arr).to_numpy().astype(str)
        uniq_u, inv_u, cnt_u = np.unique(subj_s, return_inverse=True, return_counts=True)
        n_indep = len(uniq_u)
        w_s = (
            1.0 / (len(uniq_u) * cnt_u[inv_u])
            if (len(uniq_u) < len(d_kept_arr) and np.ptp(cnt_u) > 0)
            else None
        )
        return subj_s, n_indep, w_s

    for strat in strata_order:
        mask = strata_all == strat
        use_batch_pool = batch_key is not None and batch_mode == "pool"

        if use_batch_pool:
            b_vals = batches_all[mask]
            batch_ests = []
            batch_weights = []
            batch_moms = []
            n_samples_tot = 0
            n_indep_tot = 0
            for bv in pd.unique(b_vals):
                b_mask = mask & (batches_all == bv)
                lt_b = None if log_totals is None else log_totals[b_mask]
                mom_b = _stratum_moments_cov(
                    x_feat[b_mask],
                    samples_all[b_mask],
                    idents_all[b_mask],
                    min_cells=min_cells,
                    eb_shrink=eb_shrink,
                    log_totals=lt_b,
                    adjust_depth=depth_adjusted,
                )
                d_b = mom_b["donors"]
                subj_b, n_u_b, w_b = _subject_weights(d_b)
                if n_u_b < min_donors:
                    continue
                res_b = decompose_coexpression(
                    mom_b["props"],
                    mom_b["means"],
                    mom_b["noise_cov"],
                    mom_b["fraction_cov"],
                    weights=w_b,
                    posterior=eb_shrink,
                )
                batch_ests.append(res_b)
                batch_weights.append(float(n_u_b))
                batch_moms.append((mom_b, w_b, subj_b))
                n_samples_tot += len(d_b)
                n_indep_tot += n_u_b
            if not batch_ests:
                warnings_out.append(
                    f"Stratum {strat!r} skipped under batch_mode='pool' "
                    f"(no batch had >= min_donors={min_donors} retained donors)."
                )
                continue
            wb = np.asarray(batch_weights, dtype=np.float64)
            wb = wb / wb.sum()
            pooled_cov = {
                ck: sum(wb[i] * batch_ests[i][ck] for i in range(len(batch_ests)))
                for ck in ("obs", "obs_raw", "C", "A", "A_intra", "A_inter", "I", "Delta")
            }
            res = _cov_to_corr(pooled_cov)
            jk_se, loo_store, uniq_u = _jackknife_pooled_batches(
                batch_moms,
                batch_ests,
                batch_weights,
                gs,
                hs,
                res,
                posterior=eb_shrink,
                store_loo=need_diff_loo,
            )
            # Exact finite-sample pooled r_Delta null expectation: -sum_b w_b * I_b / (U_b - 1).
            i_null_cov = -sum(
                wb[i] * batch_ests[i]["I"] / max(batch_weights[i] - 1.0, 1.0)
                for i in range(len(batch_ests))
            )
            with np.errstate(invalid="ignore", divide="ignore"):
                r_d_null_pool = i_null_cov[gs, hs] / res["_denom_eff"][gs, hs]
            n_batches_total = len(pd.unique(b_vals))
            if len(batch_ests) < n_batches_total:
                warnings_out.append(
                    f"Stratum {strat!r} skipped {n_batches_total - len(batch_ests)}/"
                    f"{n_batches_total} batch(es) with < min_donors={min_donors} donors under "
                    "batch_mode='pool'."
                )
            # Pool exact additive per-identity and cross-identity covariances across ALL batches.
            pooled_intra: dict[str, np.ndarray] = {}
            pooled_inter: dict[str, np.ndarray] = {}
            for i_b, (mom_b, w_b, _) in enumerate(batch_moms):
                in_b, ir_b = _pair_identity_covs(
                    mom_b["props"],
                    mom_b["means"],
                    mom_b["noise_cov"],
                    mom_b["fraction_cov"],
                    mom_b["identities"],
                    gs,
                    hs,
                    weights=w_b,
                    posterior=eb_shrink,
                )
                wt_i = float(wb[i_b])
                for k_nm, vec in in_b.items():
                    pooled_intra[k_nm] = (
                        pooled_intra[k_nm] + wt_i * vec if k_nm in pooled_intra else wt_i * vec
                    )
                for p_nm, vec in ir_b.items():
                    pooled_inter[p_nm] = (
                        pooled_inter[p_nm] + wt_i * vec if p_nm in pooled_inter else wt_i * vec
                    )
            top_intra_id, top_intra_r, top_inter_lbl, top_inter_r = _select_top_attribution(
                pooled_intra,
                pooled_inter,
                len(gs),
                np.diag(res["obs"]),
                gs,
                hs,
                denom_eff=res["_denom_eff"],
            )
            perm_p_map: dict[tuple[int, int], float] = {}
            n_don_s = n_samples_tot
            n_indep = n_indep_tot
            n_batches_used = len(batch_ests)
            shrink_info = {"batches_pooled": n_batches_used}
        else:
            r_d_null_pool = None
            lt_s = None if log_totals is None else log_totals[mask]
            mom = _stratum_moments_cov(
                x_feat[mask],
                samples_all[mask],
                idents_all[mask],
                min_cells=min_cells,
                eb_shrink=eb_shrink,
                log_totals=lt_s,
                adjust_depth=depth_adjusted,
            )
            d_kept = mom["donors"]
            subj_s, n_indep, w_s = _subject_weights(d_kept)
            if n_indep < min_donors:
                warnings_out.append(
                    f"Stratum {strat!r} skipped ({n_indep} < min_donors={min_donors})."
                )
                continue

            res = decompose_coexpression(
                mom["props"],
                mom["means"],
                mom["noise_cov"],
                mom["fraction_cov"],
                weights=w_s,
                posterior=eb_shrink,
            )
            jk_se, loo_store, uniq_u = _jackknife_coexpression(
                mom["props"],
                mom["means"],
                mom["noise_cov"],
                mom["fraction_cov"],
                gs,
                hs,
                res,
                weights=w_s,
                subjects=subj_s,
                posterior=eb_shrink,
                store_loo=need_diff_loo,
                mom=mom,
            )
            top_intra_id, top_intra_r, top_inter_lbl, top_inter_r = _pair_identity_attribution(
                mom["props"],
                mom["means"],
                mom["noise_cov"],
                mom["fraction_cov"],
                mom["identities"],
                gs,
                hs,
                np.diag(res["obs"]),
                weights=w_s,
                posterior=eb_shrink,
                denom_eff=res["_denom_eff"],
            )
            b_s = None if sample_batch is None else sample_batch.reindex(d_kept).to_numpy()
            perm_p_map = {}
            if n_permutations > 0 and len(pair_indices) > 0:
                if len(pair_indices) <= max_perm_pairs:
                    test_idx = pair_indices
                else:
                    abs_d = np.array([abs(res["r_Delta"][i, j]) for i, j in pair_indices])
                    top_pos = np.argsort(np.nan_to_num(abs_d, nan=-1.0))[::-1][:max_perm_pairs]
                    test_idx = [pair_indices[p_i] for p_i in top_pos]
                pvals = _bilinear_perm_p(
                    mom,
                    test_idx,
                    weights=w_s,
                    batches=b_s,
                    subjects=subj_s,
                    posterior=eb_shrink,
                    n_permutations=n_permutations,
                    seed=seed,
                )
                perm_p_map = {
                    pair_ij: float(pv) for pair_ij, pv in zip(test_idx, pvals, strict=True)
                }
            n_don_s = len(d_kept)
            n_batches_used = 1
            shrink_info = mom["shrink_info"]

        matrices[strat] = {
            key: pd.DataFrame(res[key], index=feat_names, columns=feat_names)
            for key in ("r_obs", "r_C", "r_A", "r_A_intra", "r_A_inter", "r_I", "r_Delta")
        }

        dof_s = max(n_indep - n_batches_used, 1)
        r_obs_v = res["r_obs"][gs, hs]
        r_a_v = res["r_A"][gs, hs]
        r_d_v = res["r_Delta"][gs, hs]
        r_i_v = res["r_I"][gs, hs]
        # Center r_Delta test on finite-U (or pooled per-batch) independent-pairing expectation.
        if r_d_null_pool is not None:
            r_d_null = np.where(np.isfinite(r_d_null_pool), r_d_null_pool, 0.0)
        else:
            r_d_null = np.where(np.isfinite(r_i_v), -r_i_v / max(n_indep - 1, 1), 0.0)
        r_obs_p = _student_p(r_obs_v, jk_se["r_obs"], dof_s)
        r_a_p = _student_p(r_a_v, jk_se["r_A"], dof_s)
        r_d_p = _student_p(r_d_v - r_d_null, jk_se["r_Delta"], dof_s)
        r_obs_fdr = bh_fdr(r_obs_p)
        r_a_fdr = bh_fdr(r_a_p)
        r_d_fdr = bh_fdr(r_d_p)

        stratum_jk_meta[strat] = {
            "n_indep": int(n_indep),
            "uniq_u": uniq_u,
            "loo": loo_store,
            "se": jk_se,
        }

        for pi, (gi, hi) in enumerate(pair_indices):
            r_o = float(r_obs_v[pi])
            r_c = float(res["r_C"][gi, hi])
            r_a = float(r_a_v[pi])
            r_d = float(r_d_v[pi])
            pair_rows.append(
                {
                    "stratum": strat,
                    "feature_a": feat_names[gi],
                    "feature_b": feat_names[hi],
                    "n_donors": int(n_don_s),
                    "n_subjects": int(n_indep),
                    "cov_obs": float(res["obs"][gi, hi]),
                    "cov_obs_raw": float(res["obs_raw"][gi, hi]),
                    "cov_C": float(res["C"][gi, hi]),
                    "cov_A": float(res["A"][gi, hi]),
                    "cov_A_intra": float(res["A_intra"][gi, hi]),
                    "cov_A_inter": float(res["A_inter"][gi, hi]),
                    "cov_I": float(res["I"][gi, hi]),
                    "cov_Delta": float(res["Delta"][gi, hi]),
                    "r_obs": r_o,
                    "r_obs_se": float(jk_se["r_obs"][pi]),
                    "r_obs_p": float(r_obs_p[pi]),
                    "r_obs_fdr": float(r_obs_fdr[pi]),
                    "r_C": r_c,
                    "r_C_se": float(jk_se["r_C"][pi]),
                    "r_A": r_a,
                    "r_A_se": float(jk_se["r_A"][pi]),
                    "r_A_p": float(r_a_p[pi]),
                    "r_A_fdr": float(r_a_fdr[pi]),
                    "r_A_intra": float(res["r_A_intra"][gi, hi]),
                    "r_A_intra_se": float(jk_se["r_A_intra"][pi]),
                    "r_A_inter": float(res["r_A_inter"][gi, hi]),
                    "r_A_inter_se": float(jk_se["r_A_inter"][pi]),
                    "r_I": float(res["r_I"][gi, hi]),
                    "r_Delta": r_d,
                    "r_Delta_se": float(jk_se["r_Delta"][pi]),
                    "r_Delta_p": float(r_d_p[pi]),
                    "r_Delta_fdr": float(r_d_fdr[pi]),
                    "delta_perm_p": perm_p_map.get((gi, hi), np.nan),
                    "top_intra_identity": top_intra_id[pi],
                    "top_intra_r": float(top_intra_r[pi]),
                    "top_inter_pair": top_inter_lbl[pi],
                    "top_inter_r": float(top_inter_r[pi]),
                    "regime": _classify_edge(r_o, r_c, r_a, r_d, strong_r),
                }
            )
        stratum_diag[strat] = {
            "n_samples": int(n_don_s),
            "n_independent_donors": int(n_indep),
            "batch_mode": batch_mode if batch_key is not None else None,
            "eb_shrink": shrink_info,
        }

    pairs_df = pd.DataFrame(pair_rows)

    # Differential co-expression across two strata with exact Welch / paired jackknife SE, p, FDR.
    diff_df = None
    avail_strata = list(matrices.keys())
    pair_ref_alt: tuple[str, str] | None = None
    if contrast_groups is not None:
        ref_s, alt_s = str(contrast_groups[0]), str(contrast_groups[1])
        if ref_s in matrices and alt_s in matrices:
            pair_ref_alt = (ref_s, alt_s)
        else:
            warnings_out.append(
                f"contrast_groups ({ref_s!r}, {alt_s!r}) not both estimable in {avail_strata}."
            )
    elif len(avail_strata) == 2:
        pair_ref_alt = (avail_strata[0], avail_strata[1])

    if pair_ref_alt is not None and not pairs_df.empty:
        ref_s, alt_s = pair_ref_alt
        p_ref = pairs_df[pairs_df["stratum"] == ref_s].reset_index(drop=True)
        p_alt = pairs_df[pairs_df["stratum"] == alt_s].reset_index(drop=True)
        m_ref = stratum_jk_meta[ref_s]
        m_alt = stratum_jk_meta[alt_s]
        u_ref, u_alt = m_ref["n_indep"], m_alt["n_indep"]
        shared_u = (
            set(m_ref["uniq_u"]) & set(m_alt["uniq_u"])
            if (m_ref["loo"] is not None and m_alt["loo"] is not None)
            else set()
        )

        diff_cols = ("r_obs", "r_C", "r_A", "r_Delta")
        diff_se: dict[str, np.ndarray] = {}
        diff_p: dict[str, np.ndarray] = {}
        diff_fdr: dict[str, np.ndarray] = {}
        for ck in diff_cols:
            dv = p_alt[ck].to_numpy(dtype=np.float64) - p_ref[ck].to_numpy(dtype=np.float64)
            if shared_u:
                # Exact paired / partially-paired subject-clustered jackknife variance.
                u_union = sorted(set(m_ref["uniq_u"]) | set(m_alt["uniq_u"]))
                idx_r = {su: i for i, su in enumerate(m_ref["uniq_u"])}
                idx_a = {su: i for i, su in enumerate(m_alt["uniq_u"])}
                loo_r = m_ref["loo"][ck]
                loo_a = m_alt["loo"][ck]
                kr = np.isfinite(loo_r).sum(axis=0)
                ka = np.isfinite(loo_a).sum(axis=0)
                mr = np.where(kr > 0, np.nansum(loo_r, axis=0) / np.maximum(kr, 1), np.nan)
                ma = np.where(ka > 0, np.nansum(loo_a, axis=0) / np.maximum(ka, 1), np.nan)
                fac_r = np.where(
                    kr >= 2, np.sqrt(np.maximum(kr - 1.0, 0.0) / np.maximum(kr, 1.0)), np.nan
                )
                fac_a = np.where(
                    ka >= 2, np.sqrt(np.maximum(ka - 1.0, 0.0) / np.maximum(ka, 1.0)), np.nan
                )
                var_sum = np.zeros(len(dv), dtype=np.float64)
                for su in u_union:
                    sr = (
                        np.nan_to_num(fac_r * (loo_r[idx_r[su]] - mr), nan=0.0)
                        if su in idx_r
                        else 0.0
                    )
                    sa = (
                        np.nan_to_num(fac_a * (loo_a[idx_a[su]] - ma), nan=0.0)
                        if su in idx_a
                        else 0.0
                    )
                    var_sum += (sa - sr) ** 2
                se_v = np.where((kr >= 2) & (ka >= 2), np.sqrt(np.maximum(var_sum, 0.0)), np.nan)
                dof_v = float(max(len(u_union) - 1, 1))
            else:
                se_r = p_ref[f"{ck}_se"].to_numpy(dtype=np.float64)
                se_a = p_alt[f"{ck}_se"].to_numpy(dtype=np.float64)
                vr, va = se_r**2, se_a**2
                se_v = np.sqrt(vr + va)
                with np.errstate(invalid="ignore", divide="ignore"):
                    denom_df = (vr**2) / max(u_ref - 1, 1) + (va**2) / max(u_alt - 1, 1)
                    dof_v = np.where(denom_df > 0.0, (vr + va) ** 2 / denom_df, 1.0)
            pv = _student_p(dv, se_v, dof_v)
            diff_se[ck] = se_v
            diff_p[ck] = pv
            diff_fdr[ck] = bh_fdr(pv)

        d_obs = p_alt["r_obs"].to_numpy(float) - p_ref["r_obs"].to_numpy(float)
        d_c = p_alt["r_C"].to_numpy(float) - p_ref["r_C"].to_numpy(float)
        d_a = p_alt["r_A"].to_numpy(float) - p_ref["r_A"].to_numpy(float)
        d_ai = p_alt["r_A_intra"].to_numpy(float) - p_ref["r_A_intra"].to_numpy(float)
        d_ax = p_alt["r_A_inter"].to_numpy(float) - p_ref["r_A_inter"].to_numpy(float)
        d_i = p_alt["r_I"].to_numpy(float) - p_ref["r_I"].to_numpy(float)
        d_d = p_alt["r_Delta"].to_numpy(float) - p_ref["r_Delta"].to_numpy(float)
        diff_df = pd.DataFrame(
            {
                "feature_a": p_ref["feature_a"].to_numpy(),
                "feature_b": p_ref["feature_b"].to_numpy(),
                "reference": ref_s,
                "target": alt_s,
                "r_obs_ref": p_ref["r_obs"].to_numpy(float),
                "r_obs_target": p_alt["r_obs"].to_numpy(float),
                "diff_r_obs": d_obs,
                "diff_r_obs_se": diff_se["r_obs"],
                "diff_r_obs_p": diff_p["r_obs"],
                "diff_r_obs_fdr": diff_fdr["r_obs"],
                "diff_r_C": d_c,
                "diff_r_C_se": diff_se["r_C"],
                "diff_r_C_p": diff_p["r_C"],
                "diff_r_C_fdr": diff_fdr["r_C"],
                "diff_r_A": d_a,
                "diff_r_A_se": diff_se["r_A"],
                "diff_r_A_p": diff_p["r_A"],
                "diff_r_A_fdr": diff_fdr["r_A"],
                "diff_r_A_intra": d_ai,
                "diff_r_A_inter": d_ax,
                "diff_r_I": d_i,
                "diff_r_Delta": d_d,
                "diff_r_Delta_se": diff_se["r_Delta"],
                "diff_r_Delta_p": diff_p["r_Delta"],
                "diff_r_Delta_fdr": diff_fdr["r_Delta"],
                "diff_driver": [
                    _classify_edge(o, c, a, d, diff_r)
                    for o, c, a, d in zip(d_obs, d_c, d_a, d_d, strict=True)
                ],
            }
        )

    diagnostics = {
        "n_features": int(n_g),
        "n_pairs_per_stratum": int(len(pair_indices)),
        "support_mode": "eb_shrunk" if eb_shrink else "complete_case",
        "batch_mode": batch_mode if batch_key is not None else None,
        "normalized": bool(normalized),
        "adjust_depth": bool(depth_adjusted),
        "max_features": None if max_features is None else int(max_features),
        "use_raw": bool(use_raw),
        "inferred_pairs": inferred_pairs_info,
        "min_cells": int(min_cells),
        "min_donors": int(min_donors),
        "n_permutations": int(n_permutations),
        "strong_r_cutoff": float(strong_r),
        "diff_r_cutoff": float(diff_r),
        "strata": stratum_diag,
        "differential_pair": list(pair_ref_alt) if pair_ref_alt is not None else None,
        "warnings": warnings_out,
    }
    return Coexpression(
        pairs=pairs_df,
        matrices=matrices,
        features=feat_names,
        diagnostics=diagnostics,
        differential=diff_df,
    )
