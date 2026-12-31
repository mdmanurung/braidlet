"""Standard pseudobulk DE, differential abundance, and braidlet interpretation bridge."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, special
from scipy import stats as sps

from ._contrast import _design, _lmm_gls, _ols
from ._core import bh_fdr as _bh
from ._core import classify_regime, resolve_matrix


def _prep_baseline(
    adata,
    donor_key,
    identity_key,
    group_key,
    stratum_key,
    covariates,
    covariate_keys,
    sample_key,
    contrast_groups,
    reference,
    _identities,
    _cell_keep,
):
    grp_col = group_key or stratum_key
    if grp_col is None:
        raise ValueError("Specify group_key (or stratum_key)")
    cov_cols = covariate_keys if covariate_keys is not None else covariates
    ref_use = (
        contrast_groups[0] if (contrast_groups is not None and reference is None) else reference
    )
    obs_sample = sample_key if sample_key is not None else donor_key
    for col in (obs_sample, donor_key, grp_col):
        s_col = adata.obs[col].iloc[_cell_keep] if _cell_keep is not None else adata.obs[col]
        if s_col.isna().any():
            raise ValueError(f"Column {col!r} contains missing values")

    samples = adata.obs[obs_sample].astype(str).to_numpy()
    subjects = adata.obs[donor_key].astype(str).to_numpy()
    groups = adata.obs[grp_col].astype(str).to_numpy()
    base = np.ones(len(samples), bool) if _cell_keep is None else np.asarray(_cell_keep, bool)
    if contrast_groups is not None:
        cg = tuple(str(g) for g in contrast_groups)
        if len(cg) != 2 or cg[0] == cg[1]:
            raise ValueError("contrast_groups must be two distinct group labels")
        mask = base & np.isin(groups, cg)
        if not mask.any():
            raise ValueError(f"No cells matched contrast_groups={cg}")
    else:
        mask = base

    samp_s, subj_s, grp_s = samples[mask], subjects[mask], groups[mask]
    d_levels = np.unique(samp_s)
    d_code = pd.Index(d_levels).get_indexer(samp_s)
    g_by_d = np.empty(len(d_levels), object)
    g_by_d[d_code] = grp_s
    if (g_by_d[d_code] != grp_s).any():
        raise ValueError(f"Sample spans multiple levels of {grp_col!r}")
    subj_by_d = np.empty(len(d_levels), object)
    subj_by_d[d_code] = subj_s
    if (subj_by_d[d_code] != subj_s).any():
        raise ValueError(f"Sample {obs_sample!r} spans multiple donors ({donor_key!r})")

    cov_df = None
    if cov_cols:
        sub_obs = adata.obs.iloc[np.flatnonzero(mask)][list(cov_cols)].copy()
        for c in cov_cols:
            if sub_obs[c].isna().any():
                raise ValueError(f"Covariate {c!r} contains missing values")
            if isinstance(sub_obs[c].dtype, pd.CategoricalDtype):
                sub_obs[c] = sub_obs[c].astype(str)
        sub_obs["_sample"] = samp_s
        per = sub_obs.groupby("_sample", observed=True)[list(cov_cols)].nunique(dropna=False)
        if (per > 1).any().any():
            bad = next(c for c in cov_cols if (per[c] > 1).any())
            raise ValueError(f"Covariate {bad!r} varies within a sample")
        cov_df = (
            sub_obs.drop_duplicates("_sample")
            .set_index("_sample")
            .reindex(d_levels)[list(cov_cols)]
        )

    levels = sorted(set(g_by_d.tolist()))
    if len(levels) != 2:
        raise ValueError(f"Expected exactly 2 group levels, found {levels}")
    ref = levels[0] if ref_use is None else str(ref_use)
    if ref not in levels:
        raise ValueError(f"reference {ref!r} not in group levels {levels}")
    alt = levels[1] if levels[0] == ref else levels[0]
    g_vec = (g_by_d == alt).astype(float)

    if _identities is not None:
        idents = np.asarray(_identities, str)[mask[_cell_keep] if _cell_keep is not None else mask]
    else:
        raw_id = adata.obs[identity_key]
        if raw_id.iloc[np.flatnonzero(mask)].isna().any():
            raise ValueError(f"identity_key {identity_key!r} contains missing values")
        idents = raw_id.astype(str).to_numpy()[mask]
    k_levels = np.unique(idents)
    k_code = pd.Index(k_levels).get_indexer(idents)
    use_lmm = len(np.unique(subj_by_d)) < len(d_levels)
    return d_levels, d_code, k_levels, k_code, g_vec, ref, alt, cov_df, mask, subj_by_d, use_lmm


def _ebayes_squeeze(s2: np.ndarray, df: float) -> tuple[np.ndarray, float]:
    """Smyth (2004) empirical-Bayes variance moderation (exact trigamma moment fit)."""
    ok = np.isfinite(s2) & (s2 > 1e-12)
    if ok.sum() < 10 or df <= 1:
        return s2, 0.0
    e = np.log(s2[ok]) - special.digamma(df / 2.0) + np.log(df / 2.0)
    emean = float(np.mean(e))
    evar = float(np.var(e, ddof=1)) - float(special.polygamma(1, df / 2.0))
    if not np.isfinite(evar) or evar <= 1e-8:
        d0 = 50.0
    else:
        x = max(0.5 / evar, 0.25)
        for _ in range(15):
            tg, tgp = float(special.polygamma(1, x)), float(special.polygamma(2, x))
            if abs(tgp) < 1e-15:
                break
            step = (tg - evar) / tgp
            x = max(x - step, 1e-3)
            if abs(step) < 1e-8:
                break
        d0 = float(np.clip(2.0 * x, 0.0, 50.0))
    s0_sq = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    if not np.isfinite(s0_sq) or s0_sq <= 0.0:
        return s2, 0.0
    return (d0 * s0_sq + df * s2) / (d0 + df), d0


def pseudobulk_de(
    adata,
    donor_key: str,
    identity_key: str,
    group_key: str | None = None,
    *,
    sample_key: str | None = None,
    stratum_key: str | None = None,
    covariates=None,
    covariate_keys=None,
    gene_symbol_col: str | None = None,
    contrast_groups: tuple[str, str] | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    reference: str | None = None,
    min_cells: int = 2,
    min_donors: int = 5,
    min_counts: int = 10,
    min_donors_expressed: int = 3,
    moderate: bool = True,
    _identities: np.ndarray | None = None,
    _cell_keep: np.ndarray | None = None,
) -> pd.DataFrame:
    """Covariate-adjusted pseudobulk log2-CPM DE per cell identity (OLS or paired (1|donor) GLS).

    Aggregates raw integer UMI counts per ``(donor, identity)`` (streaming in chunks when
    ``adata`` is ``backed="r"``) and fits either empirical-Bayes moderated OLS or a
    paired random-intercept ``(1|donor)`` GLS model per identity.

    Parameters
    ----------
    adata
        Single-cell ``AnnData`` with raw UMI counts.
    donor_key
        Biological donor ID column in ``adata.obs``.
    identity_key
        Disjoint cell-identity column in ``adata.obs``.
    group_key
        Two-level condition column in ``adata.obs`` (alias for ``stratum_key``).
    sample_key
        Optional capture/visit ID column for repeated-measures cohorts.
    stratum_key
        Optional alias for ``group_key``.
    covariates
        Optional donor-level covariate DataFrame.
    covariate_keys
        Optional sample-constant covariate columns in ``adata.obs``.
    gene_symbol_col
        Optional ``adata.var`` column containing gene symbols.
    contrast_groups
        Optional ``(ref, alt)`` tuple when the group column has >2 levels.
    layer
        Optional count layer in ``adata.layers``.
    use_raw
        If ``True``, read counts from ``adata.raw``.
    reference
        Optional reference level name.
    min_cells
        Minimum cells per ``(donor, identity)`` (default ``2``).
    min_donors
        Minimum donors per identity required to fit DE (default ``5``).
    min_counts
        Minimum pseudobulk counts for gene expression filtering (default ``10``).
    min_donors_expressed
        Minimum donors meeting ``min_counts`` for a gene to be tested (default ``3``).
    moderate
        If ``True`` (default), apply empirical-Bayes variance moderation (limma-style).

    Returns
    -------
    pandas.DataFrame
        Per-identity DE table with ``identity``, ``gene``, ``log2fc``, ``se``, ``t``,
        ``p``, ``fdr``, ``mean_logcpm``, and ``n_donors``.
    """
    d_levels, d_code, k_levels, k_code, g_vec, ref, alt, cov_df, mask, subj_by_d, use_lmm = (
        _prep_baseline(
            adata,
            donor_key,
            identity_key,
            group_key,
            stratum_key,
            covariates,
            covariate_keys,
            sample_key,
            contrast_groups,
            reference,
            _identities,
            _cell_keep,
        )
    )
    x_mat, gene_names = resolve_matrix(
        adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
    )
    is_backed = not sparse.issparse(x_mat) and not isinstance(x_mat, np.ndarray)
    n_d, n_k = len(d_levels), len(k_levels)
    n_genes = int(x_mat.shape[1])
    dk = d_code * n_k + k_code
    cell_counts = np.bincount(dk, minlength=n_d * n_k).reshape(n_d, n_k)
    if is_backed:
        # Stream backed HDF5 in bounded chunks without materialising the full matrix.
        n_obs = int(x_mat.shape[0])
        keep_pos = np.full(n_obs, -1, dtype=np.int64)
        keep_pos[np.flatnonzero(mask)] = np.arange(len(dk), dtype=np.int64)
        pb_counts = sparse.csr_matrix((n_d * n_k, n_genes), dtype=np.float64)
        chunk_sz = 20_000
        for start in range(0, n_obs, chunk_sz):
            end = min(start + chunk_sz, n_obs)
            pos_blk = keep_pos[start:end]
            local_keep = np.flatnonzero(pos_blk >= 0)
            if len(local_keep) == 0:
                continue
            blk = sparse.csr_matrix(x_mat[start:end])[local_keep]
            dk_blk = dk[pos_blk[local_keep]]
            oh = sparse.csr_matrix(
                (np.ones(len(dk_blk), dtype=np.float64), (dk_blk, np.arange(len(dk_blk)))),
                shape=(n_d * n_k, len(dk_blk)),
            )
            pb_counts = pb_counts + (oh @ blk)
    else:
        x_csr = sparse.csr_matrix(x_mat[mask] if not mask.all() else x_mat)
        n_cells = x_csr.shape[0]
        pb_counts = (
            sparse.csr_matrix(
                (np.ones(n_cells), (dk, np.arange(n_cells))), shape=(n_d * n_k, n_cells)
            )
            @ x_csr
        )
    design_x, _ = _design(g_vec, cov_df, d_levels)
    cols = [
        "identity",
        "gene",
        "reference",
        "comparison",
        "log2fc",
        "se",
        "t",
        "p",
        "fdr",
        "mean_logcpm",
        "n_donors",
    ]
    rows = []
    for ki, k_name in enumerate(k_levels):
        valid_d = np.flatnonzero(cell_counts[:, ki] >= min_cells)
        if len(valid_d) < min_donors:
            continue
        sub_c = pb_counts[valid_d * n_k + ki].toarray()
        lib = sub_c.sum(axis=1, keepdims=True)
        ok_lib = lib.ravel() > 0
        if ok_lib.sum() < min_donors:
            continue
        valid_d, sub_c, lib = valid_d[ok_lib], sub_c[ok_lib], lib[ok_lib]
        xk = design_x[valid_d]
        df_resid = len(valid_d) - xk.shape[1]
        if df_resid <= 1 or np.unique(xk[:, 1]).size < 2 or np.linalg.matrix_rank(xk) < xk.shape[1]:
            continue
        keep_g = (sub_c >= min_counts).sum(axis=0) >= min(min_donors_expressed, len(valid_d))
        if not keep_g.any():
            continue
        y = np.log2(sub_c[:, keep_g] / lib * 1e6 + 1.0)
        if use_lmm:
            log2fc, se, _, df_tot = _lmm_gls(xk, y, subj_by_d[valid_d])
        else:
            xtx_inv = np.linalg.inv(xk.T @ xk)
            beta = xtx_inv @ (xk.T @ y)
            s2 = np.sum((y - xk @ beta) ** 2, axis=0) / df_resid
            s2_use, d0 = _ebayes_squeeze(s2, float(df_resid)) if moderate else (s2, 0.0)
            df_tot = float(df_resid) + d0
            se = np.sqrt(np.clip(s2_use * xtx_inv[1, 1], 1e-30, None))
            log2fc = beta[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            t_stat = log2fc / se
            p_val = 2.0 * sps.t.sf(np.abs(t_stat), df_tot)
        rows.append(
            pd.DataFrame(
                {
                    "identity": k_name,
                    "gene": gene_names[keep_g],
                    "reference": ref,
                    "comparison": alt,
                    "log2fc": log2fc,
                    "se": se,
                    "t": t_stat,
                    "p": p_val,
                    "fdr": _bh(p_val),
                    "mean_logcpm": y.mean(axis=0),
                    "n_donors": int(len(valid_d)),
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return (
        pd.concat(rows, ignore_index=True)
        .sort_values(["identity", "fdr", "p"])
        .reset_index(drop=True)
    )


def differential_abundance(
    adata,
    donor_key: str,
    identity_key: str,
    group_key: str | None = None,
    *,
    sample_key: str | None = None,
    stratum_key: str | None = None,
    covariates=None,
    covariate_keys=None,
    contrast_groups: tuple[str, str] | None = None,
    reference: str | None = None,
    pseudocount: float = 0.5,
    _identities: np.ndarray | None = None,
    _cell_keep: np.ndarray | None = None,
) -> pd.DataFrame:
    """Donor-level differential abundance via covariate-adjusted CLR OLS/LMM and Wilcoxon.

    Computes centred log-ratio (CLR) transformed cell-type proportions per donor and
    fits covariate-adjusted OLS (independent donors) or ``(1|donor)`` GLS (repeated
    measures), alongside nonparametric Mann–Whitney or paired Wilcoxon tests.

    Parameters
    ----------
    adata
        Single-cell ``AnnData`` object.
    donor_key
        Biological donor ID column in ``adata.obs``.
    identity_key
        Disjoint cell-identity column in ``adata.obs``.
    group_key
        Condition column in ``adata.obs`` (alias for ``stratum_key``).
    sample_key
        Optional visit/capture sample ID column for repeated-measures cohorts.
    stratum_key
        Optional alias for ``group_key``.
    covariates
        Optional donor-level covariate DataFrame.
    covariate_keys
        Optional sample-constant covariate columns in ``adata.obs``.
    contrast_groups
        Optional ``(ref, alt)`` tuple when the group column has >2 levels.
    reference
        Optional reference group level.
    pseudocount
        Pseudocount added to cell counts before CLR transform (default ``0.5``).

    Returns
    -------
    pandas.DataFrame
        Per-identity abundance table with ``mean_prop_ref``, ``mean_prop_alt``,
        ``prop_diff``, ``clr_shift``, ``clr_se``, 95% CIs, ``clr_p``, ``clr_fdr``,
        ``wilcoxon_p``, and ``wilcoxon_fdr``.
    """
    d_levels, d_code, k_levels, k_code, g_vec, ref, alt, cov_df, _, subj_by_d, use_lmm = (
        _prep_baseline(
            adata,
            donor_key,
            identity_key,
            group_key,
            stratum_key,
            covariates,
            covariate_keys,
            sample_key,
            contrast_groups,
            reference,
            _identities,
            _cell_keep,
        )
    )
    n_d, n_k = len(d_levels), len(k_levels)
    counts = np.bincount(d_code * n_k + k_code, minlength=n_d * n_k).reshape(n_d, n_k).astype(float)
    props = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    log_c = np.log(counts + pseudocount)
    clr = log_c - log_c.mean(axis=1, keepdims=True)
    design_x, _ = _design(g_vec, cov_df, d_levels)
    clr_b, clr_se, _, clr_dof = (
        _lmm_gls(design_x, clr, subj_by_d) if use_lmm else _ols(design_x, clr)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        clr_p = 2.0 * sps.t.sf(np.abs(clr_b / clr_se), clr_dof)
        t_crit = sps.t.ppf(0.975, clr_dof)

    ref_m, alt_m = g_vec == 0.0, g_vec == 1.0
    wilc_p = np.full(n_k, np.nan)
    paired = sorted(set(subj_by_d[ref_m]) & set(subj_by_d[alt_m])) if use_lmm else []
    for ki in range(n_k):
        if len(paired) >= 3:
            diffs = np.array(
                [
                    props[alt_m & (subj_by_d == u), ki].mean()
                    - props[ref_m & (subj_by_d == u), ki].mean()
                    for u in paired
                ]
            )
            wilc_p[ki] = float(sps.wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
        elif ref_m.sum() >= 2 and alt_m.sum() >= 2:
            wilc_p[ki] = float(sps.mannwhitneyu(props[alt_m, ki], props[ref_m, ki]).pvalue)
    return pd.DataFrame(
        {
            "identity": k_levels,
            "reference": ref,
            "comparison": alt,
            "mean_prop_ref": props[ref_m].mean(axis=0),
            "mean_prop_alt": props[alt_m].mean(axis=0),
            "prop_diff": props[alt_m].mean(axis=0) - props[ref_m].mean(axis=0),
            "clr_shift": clr_b,
            "clr_se": clr_se,
            "clr_low": clr_b - t_crit * clr_se,
            "clr_high": clr_b + t_crit * clr_se,
            "clr_p": clr_p,
            "clr_fdr": _bh(clr_p),
            "wilcoxon_p": wilc_p,
            "wilcoxon_fdr": _bh(wilc_p),
            "n_ref": int(ref_m.sum()),
            "n_alt": int(alt_m.sum()),
        }
    )


@dataclass
class InterpretationBridge:
    """Unified interpretation linking braidlet decomposition to standard DE and DA.

    Attributes
    ----------
    summary
        Per-programme regime table combining variance shares, contrast splits, DE gene
        precision/coverage, and DA concordance.
    programme_de
        Overlap between each programme's top loading genes and significant per-identity DE.
    identity_de_coverage
        Fraction of per-identity DE genes captured by top programme loadings.
    identity_da_bridge
        Alignment between per-identity CLR differential abundance and contrast
        compositional contributions.
    """

    summary: pd.DataFrame
    programme_de: pd.DataFrame
    identity_de_coverage: pd.DataFrame
    identity_da_bridge: pd.DataFrame

    def write(self, directory) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in (
            ("interpretation.csv", self.summary),
            ("programme_de_overlap.csv", self.programme_de),
            ("identity_de_coverage.csv", self.identity_de_coverage),
            ("identity_da_bridge.csv", self.identity_da_bridge),
        ):
            df.to_csv(out / name, index=False)
        return out


_classify_regime = classify_regime


def bridge_interpretation(
    analysis,
    de_df: pd.DataFrame | None = None,
    da_df: pd.DataFrame | None = None,
    *,
    de: pd.DataFrame | None = None,
    da: pd.DataFrame | None = None,
    top_k: int = 30,
    fdr_cutoff: float = 0.05,
) -> InterpretationBridge:
    """Link braidlet variance decomposition and contrast outputs to standard DE/DA."""
    de_df = de if de is not None else de_df
    da_df = da if da is not None else da_df
    checks = (
        analysis.programme_checks.set_index("programme")
        if analysis.programme_checks is not None and len(analysis.programme_checks)
        else None
    )
    batch_df = (
        analysis.batch_sensitivity.set_index(["stratum", "programme"])
        if analysis.batch_sensitivity is not None and len(analysis.batch_sensitivity)
        else None
    )
    split_df = (
        analysis.contrast.split[analysis.contrast.split["resolution"] == "identity"].set_index(
            "programme"
        )
        if analysis.contrast is not None and len(analysis.contrast.split)
        else None
    )

    top_genes, repro_progs = {}, set()
    if analysis.genes is not None and len(analysis.genes):
        for prog, sub in analysis.genes.groupby("programme", sort=False):
            top_genes[str(prog)] = sub.reindex(
                sub["loading"].abs().sort_values(ascending=False).index
            ).head(top_k)
            if (
                checks is None
                or prog not in checks.index
                or (
                    not bool(checks.loc[prog, "technical_flag"])
                    and float(checks.loc[prog, "reproducibility"]) >= 0.8
                )
            ):
                repro_progs.add(str(prog))

    prog_de_rows, cov_rows = [], []
    if de_df is not None and len(de_df):
        shift_map = (
            {
                (str(r["programme"]), str(r["identity"])): (float(r["shift"]), float(r["fdr"]))
                for _, r in analysis.contrast.shift.iterrows()
            }
            if (analysis.contrast is not None and len(analysis.contrast.shift))
            else {}
        )
        repro_union = {
            g for p in repro_progs if p in top_genes for g in top_genes[p]["gene"].astype(str)
        }
        for ident, d_sub in de_df.groupby("identity", sort=True):
            sig_g = set(d_sub.loc[d_sub["fdr"] < fdr_cutoff, "gene"].astype(str))
            n_sig, n_in = len(sig_g), len(sig_g & repro_union)
            cov_rows.append(
                (str(ident), n_sig, n_in, n_sig - n_in, float(n_in / n_sig) if n_sig else np.nan)
            )
            d_idx = (
                d_sub.sort_values("fdr", na_position="last")
                .drop_duplicates("gene")
                .set_index("gene")
            )
            for prog, g_sub in top_genes.items():
                pres = g_sub[g_sub["gene"].isin(d_idx.index)]
                if pres.empty:
                    continue
                matched = d_idx.loc[pres["gene"]]
                sfc = matched["log2fc"].to_numpy(float) * np.sign(pres["loading"].to_numpy(float))
                dsig = matched["fdr"].to_numpy(float) < fdr_cutoff
                psh, pfdr = shift_map.get((prog, str(ident)), (np.nan, np.nan))
                prog_de_rows.append(
                    (
                        prog,
                        str(ident),
                        len(pres),
                        int(dsig.sum()),
                        float(dsig.mean()),
                        float(np.nanmean(sfc)),
                        psh,
                        pfdr,
                    )
                )

    programme_de = pd.DataFrame(
        prog_de_rows,
        columns=[
            "programme",
            "identity",
            "n_top_tested",
            "n_top_de",
            "de_overlap_frac",
            "mean_signed_log2fc",
            "programme_shift",
            "programme_fdr",
        ],
    )
    identity_de_coverage = pd.DataFrame(
        cov_rows,
        columns=[
            "identity",
            "n_de_total",
            "n_de_in_programmes",
            "n_de_uncaptured",
            "de_coverage_frac",
        ],
    )

    da_rows = []
    adj = getattr(analysis.contrast, "adjusted", None) if analysis.contrast is not None else None
    if da_df is not None and len(da_df) and adj is not None and len(adj):
        if da_df["identity"].astype(str).duplicated().any():
            raise ValueError("da_df contains duplicate identity rows; filter to one contrast first")
        da_idx = da_df.assign(_i=da_df["identity"].astype(str)).set_index("_i")
        for _, ar in adj.iterrows():
            ident = str(ar["identity"])
            dr = da_idx.loc[ident] if ident in da_idx.index else None
            da_rows.append(
                (
                    str(ar["programme"]),
                    ident,
                    float(dr["clr_shift"]) if dr is not None else np.nan,
                    float(dr["clr_fdr"]) if dr is not None else np.nan,
                    float(dr["wilcoxon_fdr"]) if dr is not None else np.nan,
                    float(dr["prop_diff"]) if dr is not None else np.nan,
                    float(ar["shapley_composition_contrib"]),
                    float(ar["shapley_activity_contrib"]),
                )
            )
    identity_da_bridge = pd.DataFrame(
        da_rows,
        columns=[
            "programme",
            "identity",
            "clr_shift",
            "clr_fdr",
            "wilcoxon_fdr",
            "prop_diff",
            "shapley_composition_contrib",
            "shapley_activity_contrib",
        ],
    )

    sum_rows = []
    for _, r in analysis.components.iterrows():
        st, prog = str(r["stratum"]), str(r["programme"])
        repro = (
            float(checks.loc[prog, "reproducibility"])
            if (checks is not None and prog in checks.index)
            else np.nan
        )
        tech = (
            bool(checks.loc[prog, "technical_flag"])
            if (checks is not None and prog in checks.index)
            else False
        )
        bflag = (
            bool(batch_df.loc[(st, prog), "batch_flag"])
            if (batch_df is not None and (st, prog) in batch_df.index)
            else False
        )
        ctot = (
            float(split_df.loc[prog, "total"])
            if (split_df is not None and prog in split_df.index)
            else np.nan
        )
        cash = (
            float(split_df.loc[prog, "activity"] / ctot)
            if (
                split_df is not None
                and prog in split_df.index
                and np.isfinite(ctot)
                and abs(ctot) > 1e-12
            )
            else np.nan
        )
        sub_de = programme_de[programme_de["programme"] == prog]
        max_ov = float(sub_de["de_overlap_frac"].max()) if len(sub_de) else np.nan
        sum_rows.append(
            (
                st,
                prog,
                int(r["n_donors"]),
                float(r["observed"]),
                float(r["composition_share"]),
                float(r["activity_share"]),
                float(r["interaction_share"]),
                float(r["delta_share"]),
                repro,
                tech,
                bflag,
                ctot,
                cash,
                max_ov,
                _classify_regime(r, tech, repro),
            )
        )
    summary = pd.DataFrame(
        sum_rows,
        columns=[
            "stratum",
            "programme",
            "n_donors",
            "observed_var",
            "composition_share",
            "activity_share",
            "interaction_share",
            "delta_share",
            "reproducibility",
            "technical_flag",
            "batch_flag",
            "contrast_total",
            "contrast_activity_share",
            "max_identity_de_overlap",
            "regime",
        ],
    )
    return InterpretationBridge(summary, programme_de, identity_de_coverage, identity_da_bridge)


__all__ = [
    "InterpretationBridge",
    "bridge_interpretation",
    "differential_abundance",
    "pseudobulk_de",
]
