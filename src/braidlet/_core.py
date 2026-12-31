"""Shared internal numerical primitives for donor moments, FDR, and input checks."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import sparse


def bh_fdr(p) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaN positions."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full_like(p, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    n_ok = int(ok.sum())
    if n_ok > 0:
        q = p[ok]
        order = np.argsort(q)
        ranked = q[order] * n_ok / (np.arange(n_ok, dtype=np.float64) + 1.0)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        res = np.empty_like(q)
        res[order] = np.minimum(ranked, 1.0)
        out[ok] = res
    return out


def aggregate_donor_moments(
    scores,
    donors,
    identities,
    *,
    identity_levels=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean-shifted two-pass donor x identity counts, means, and sampling variance of means.

    Shifts columns by their global mean before squaring so large additive offsets
    never lose floating-point precision. Returns ``(d_levels, k_levels, counts,
    means, variances)`` with shapes ``(D,)``, ``(K,)``, ``(D, K)``, ``(D, K, J)``,
    and ``(D, K, J)`` where ``variances`` is ``s^2 / n`` (``NaN`` where ``n < 2``).
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    d_str = np.asarray(donors).astype(str)
    k_str = np.asarray(identities).astype(str)
    d_levels, d_code = np.unique(d_str, return_inverse=True)
    if identity_levels is None:
        k_levels, k_code = np.unique(k_str, return_inverse=True)
    else:
        k_levels = np.asarray(identity_levels).astype(str)
        k_code = pd.Index(k_levels).get_indexer(k_str)
        if (k_code < 0).any():
            raise ValueError("Identities outside identity_levels")

    nd, nk, nj = len(d_levels), len(k_levels), arr.shape[1]
    size = nd * nk
    flat = d_code * nk + k_code
    counts = np.bincount(flat, minlength=size).astype(np.int64)

    # Shift once by global column mean before computing per-cell centered residuals.
    shift = arr.mean(axis=0)
    shifted = arr - shift[None, :]
    means_s = np.full((size, nj), np.nan, dtype=np.float64)
    variances = np.full((size, nj), np.nan, dtype=np.float64)
    pos = counts > 0
    gt1 = counts > 1
    denom_v = counts * (counts - 1)
    for j in range(nj):
        xj = shifted[:, j]
        sums = np.bincount(flat, weights=xj, minlength=size)
        np.divide(sums, counts, out=means_s[:, j], where=pos)
        resid = xj - means_s[flat, j]
        ss = np.bincount(flat, weights=resid * resid, minlength=size)
        np.divide(ss, denom_v, out=variances[:, j], where=gt1)

    means = means_s + shift[None, :]
    return (
        d_levels,
        k_levels,
        counts.reshape(nd, nk),
        means.reshape(nd, nk, nj),
        variances.reshape(nd, nk, nj),
    )


def check_raw_counts(x, *, sample_n: int = 4096) -> None:
    """Fail fast if input matrix contains negative values or log-normalised floats."""
    n = min(int(x.shape[0]), sample_n)
    if n == 0:
        raise ValueError("Count matrix has zero cells")
    blk = x[:n]
    vals = blk.data if sparse.issparse(blk) else np.asarray(blk).ravel()
    if vals.size == 0:
        raise ValueError("Count matrix sample has no nonzero counts")
    if not np.isfinite(vals).all():
        raise ValueError("Count matrix contains NaN or infinite values")
    if float(vals.min()) < 0.0:
        raise ValueError(
            "Count matrix contains negative values; raw nonnegative UMI counts required"
        )
    if np.issubdtype(vals.dtype, np.floating):
        nz = vals[vals > 0]
        if nz.size > 0:
            frac_non_int = float(np.mean(np.abs(nz - np.round(nz)) > 1e-4))
            if frac_non_int > 0.05 and float(nz.max()) < 30.0:
                raise ValueError(
                    "Input matrix looks log-normalised (non-integer floats < 30). "
                    "Pass raw UMI counts via adata.X or layer='counts', or set normalized=True "
                    "for gene_sets/coexpression scoring on pre-normalised data."
                )


def check_finite_matrix(x, *, sample_n: int = 4096) -> None:
    """Validate that a pre-normalised expression matrix has finite values."""
    n = min(int(x.shape[0]), sample_n)
    if n == 0:
        raise ValueError("Expression matrix has zero cells")
    blk = x[:n]
    vals = blk.data if sparse.issparse(blk) else np.asarray(blk).ravel()
    if not np.isfinite(vals).all():
        raise ValueError("Expression matrix contains NaN or infinite values")


class BackedRowView:
    """Zero-copy row-filtered view over a backed HDF5/AnnData matrix in O(chunk) RAM."""

    def __init__(self, matrix, keep_mask: np.ndarray) -> None:
        self._matrix = matrix
        self._idx = np.flatnonzero(np.asarray(keep_mask, dtype=bool))
        self.shape = (len(self._idx), int(matrix.shape[1]))

    def __getitem__(self, key):
        if isinstance(key, slice):
            sub_idx = self._idx[key]
            if len(sub_idx) == 0:
                return sparse.csr_matrix((0, self.shape[1]), dtype=np.float64)
            lo = int(sub_idx[0])
            hi = int(sub_idx[-1]) + 1
            blk = sparse.csr_matrix(self._matrix[lo:hi])
            return blk[sub_idx - lo]
        if isinstance(key, tuple) and len(key) == 2:
            row_k, col_k = key
            blk = (
                self[row_k]
                if isinstance(row_k, slice)
                else sparse.csr_matrix(self._matrix[self._idx[row_k]])
            )
            return blk[:, col_k]
        sub_idx = self._idx[key]
        if len(sub_idx) == 0:
            return sparse.csr_matrix((0, self.shape[1]), dtype=np.float64)
        lo = int(sub_idx.min())
        hi = int(sub_idx.max()) + 1
        blk = sparse.csr_matrix(self._matrix[lo:hi])
        return blk[sub_idx - lo]


def classify_regime(row, tech_flag: bool = False, repro: float = np.nan) -> str:
    """Canonical regime label shared by ``Analysis.summary()`` and ``bridge_interpretation()``."""
    if tech_flag or (np.isfinite(repro) and repro < 0.8):
        return "technical_or_unstable"
    d_lo = row.get("delta_share_low", np.nan)
    d_hi = row.get("delta_share_high", np.nan)
    d_sh = row.get("delta_share", np.nan)
    if np.isfinite(d_lo) and d_lo > 0.0 and np.isfinite(d_sh) and d_sh >= 0.15:
        return "amplified_coupling"
    if np.isfinite(d_hi) and d_hi < 0.0 and np.isfinite(d_sh) and d_sh <= -0.15:
        return "buffered_coupling"
    if np.isfinite(row.get("activity_share", np.nan)) and row["activity_share"] >= 0.55:
        return "activity_driven"
    if np.isfinite(row.get("composition_share", np.nan)) and row["composition_share"] >= 0.55:
        return "composition_driven"
    return "mixed"


def _column_sums(x, cols: np.ndarray, *, chunk_size: int = 20_000) -> np.ndarray:
    """Sum selected columns in O(chunk) RAM for sparse, dense, or backed matrices."""
    if sparse.issparse(x):
        return np.asarray(x[:, cols].sum(axis=0)).ravel().astype(np.float64)
    if isinstance(x, np.ndarray):
        return np.asarray(x[:, cols], dtype=np.float64).sum(axis=0)
    n_cells = int(x.shape[0])
    out = np.zeros(len(cols), dtype=np.float64)
    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = sparse.csr_matrix(x[start:end])[:, cols]
        out += np.asarray(blk.sum(axis=0)).ravel()
    return out


def _disambiguate_gene_names(x, genes: np.ndarray, var_names: np.ndarray) -> np.ndarray:
    """Keep highest-total copy of duplicate symbols; suffix lower-total copies uniquely."""
    genes = np.asarray(genes, dtype=object).astype(str)
    if len(genes) == len(set(genes.tolist())):
        return genes
    counts = pd.Series(genes).value_counts()
    dup_syms = set(counts[counts > 1].index.tolist())
    dup_idx = np.flatnonzero([g in dup_syms for g in genes])
    col_tot = _column_sums(x, dup_idx)
    tot_map = {int(c): float(t) for c, t in zip(dup_idx, col_tot, strict=True)}

    out = genes.astype(object)
    used = set(genes.tolist())
    v_str = np.asarray(var_names).astype(str)
    for sym in sorted(dup_syms):
        idxs = [int(i) for i in dup_idx if genes[i] == sym]
        # Highest total expression keeps canonical symbol; tie-break by earliest column index.
        idxs.sort(key=lambda i: (-tot_map[i], i))
        for rank_i, col_i in enumerate(idxs[1:], start=1):
            suffix = v_str[col_i] if v_str[col_i] != sym else f"dup{rank_i}"
            cand = f"{sym}__{suffix}"
            while cand in used:
                rank_i += 1
                cand = f"{sym}__{suffix}_{rank_i}"
            out[col_i] = cand
            used.add(cand)
    return out.astype(str)


def resolve_matrix(
    adata,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbol_col: str | None = None,
) -> tuple[object, np.ndarray]:
    """Return ``(matrix, unique_gene_names)`` from ``adata.raw``, ``layer``, or ``adata.X``."""
    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True requested, but adata.raw is None")
        x = adata.raw.X
        var_df = adata.raw.var
        var_names = adata.raw.var_names
    else:
        x = adata.X if layer is None else adata.layers[layer]
        var_df = adata.var
        var_names = adata.var_names
    raw_genes = (
        var_df[gene_symbol_col].astype(str).to_numpy()
        if gene_symbol_col is not None
        else var_names.astype(str).to_numpy()
    )
    genes = _disambiguate_gene_names(x, raw_genes, var_names)
    return x, genes


def eb_dirichlet_props(counts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Within-stratum Dirichlet-Multinomial posterior proportions, covariance, and alpha0."""
    d_n, k_n = counts_s.shape
    c_f = counts_s.astype(np.float64)
    n_tot = c_f.sum(axis=1)
    p_raw = c_f / np.maximum(n_tot[:, None], 1.0)
    p_bar = np.clip(c_f.sum(axis=0) / max(float(n_tot.sum()), 1.0), 1e-6, 1.0)
    p_bar /= p_bar.sum()
    obs_var = p_raw.var(axis=0, ddof=1) if d_n > 1 else np.zeros(k_n, dtype=np.float64)
    mult_var = p_bar * (1.0 - p_bar) * float(np.mean(1.0 / np.maximum(n_tot, 1.0)))
    excess = np.maximum(obs_var - mult_var, 1e-6)
    alpha_0 = float(
        np.clip(
            float(np.sum(p_bar * (1.0 - p_bar))) / max(float(np.sum(excess)), 1e-8) - 1.0,
            1.0,
            50.0,
        )
    )
    alpha_vec = np.maximum(alpha_0 * p_bar, 0.25)
    alpha_sum = float(alpha_vec.sum())
    p_eb = (c_f + alpha_vec[None, :]) / (n_tot[:, None] + alpha_sum)
    fc_eb = (np.einsum("dk,kl->dkl", p_eb, np.eye(k_n)) - np.einsum("dk,dl->dkl", p_eb, p_eb)) / (
        n_tot + alpha_sum + 1.0
    )[:, None, None]
    return p_eb, fc_eb, alpha_0


def eb_blup_means(
    counts_s: np.ndarray,
    means_s: np.ndarray,
    s2_cell: np.ndarray,
    *,
    return_gamma: bool = False,
):
    """Vectorized Gaussian-Gaussian EB BLUP posterior means, variances, and observation mask."""
    c3 = counts_s.astype(np.float64)[:, :, None]
    obs = (counts_s[:, :, None] >= 1) & np.isfinite(means_s)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mu_global = np.nanmean(np.where(obs, means_s, np.nan), axis=(0, 1))
        mu_global = np.where(np.isfinite(mu_global), mu_global, 0.0)
        v_within = np.where(obs, s2_cell[None, :, :] / np.maximum(c3, 1.0), np.nan)
        n_obs = obs.sum(axis=0)
        m_var = np.nanvar(np.where(obs, means_s, np.nan), axis=0, ddof=1)
        v_mean = np.nanmean(v_within, axis=0)

    tau2_fb = np.maximum(1e-2 * s2_cell, 1e-12)
    tau2_est = np.maximum(m_var - v_mean, 1e-4 * s2_cell)
    tau2 = np.where((n_obs >= 3) & np.isfinite(tau2_est), tau2_est, tau2_fb)

    v_fin = np.where(obs, v_within, 0.0)
    denom = tau2[None, :, :] + v_fin
    w_k = np.where(obs, 1.0 / np.maximum(denom, 1e-30), 0.0)
    w_sum = w_k.sum(axis=0)
    mu_k = np.where(
        w_sum > 0.0,
        (w_k * np.where(obs, means_s, 0.0)).sum(axis=0) / np.where(w_sum > 0.0, w_sum, 1.0),
        mu_global[None, :],
    )
    gamma = np.where(obs, tau2[None, :, :] / np.maximum(denom, 1e-30), 0.0)
    m_eb = mu_k[None, :, :] + gamma * (np.where(obs, means_s, mu_k[None, :, :]) - mu_k[None, :, :])
    v_eb = (1.0 - gamma) * tau2[None, :, :]
    if return_gamma:
        return m_eb, v_eb, obs, gamma
    return m_eb, v_eb, obs


def eb_shrink_stratum_moments(
    counts_s: np.ndarray,
    means_s: np.ndarray,
    vars_s: np.ndarray,
    *,
    min_cells: int = 2,
    return_gamma: bool = False,
):
    """Within-stratum EB Dirichlet-Multinomial proportions + vectorized BLUP means & variances."""
    p_eb, fc_eb, alpha_0 = eb_dirichlet_props(counts_s)
    c3 = counts_s.astype(np.float64)[:, :, None]
    gt1 = (counts_s[:, :, None] >= 2) & np.isfinite(vars_s) & (vars_s >= 0.0)
    cell_var = np.where(gt1, vars_s * c3, np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        s2_global = np.nanmedian(cell_var, axis=(0, 1))
        s2_global = np.where(np.isfinite(s2_global) & (s2_global > 0.0), s2_global, 1.0)
        s2_cell = np.nanmedian(cell_var, axis=0)
        s2_cell = np.where(np.isfinite(s2_cell) & (s2_cell > 0.0), s2_cell, s2_global[None, :])

    m_eb, v_eb, obs, gamma = eb_blup_means(counts_s, means_s, s2_cell, return_gamma=True)
    # Proportion reliability gamma_p = N_d / (N_d + sum(alpha)); activity reliability via p_bar.
    n_tot = counts_s.astype(np.float64).sum(axis=1)
    p_bar = np.clip(counts_s.sum(axis=0) / max(float(n_tot.sum()), 1.0), 1e-6, 1.0)
    p_bar /= p_bar.sum()
    alpha_sum = float(np.maximum(alpha_0 * p_bar, 0.25).sum())
    gamma_p = float(np.mean(n_tot / np.maximum(n_tot + alpha_sum, 1.0)))
    p_eb_bar = p_eb.mean(axis=0)
    gamma_m_per_prog = np.einsum("k,kj->j", p_eb_bar, gamma.mean(axis=0))
    info = {
        "dirichlet_alpha0": alpha_0,
        "imputed_cell_frac": float((counts_s < min_cells).mean()),
        "n_absent_identities": int((~obs.any(axis=0)).any(axis=1).sum()),
        "eb_mean_gamma_p": gamma_p,
        "eb_mean_gamma_m": [float(v) for v in gamma_m_per_prog],
        "eb_delta_attenuation_est": [float(gamma_p * v) for v in gamma_m_per_prog],
    }
    if return_gamma:
        return p_eb, m_eb, v_eb, fc_eb, info, gamma
    return p_eb, m_eb, v_eb, fc_eb, info
