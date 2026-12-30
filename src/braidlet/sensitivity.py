"""Fixed-score sensitivity to the reference, donor support, and batch structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ._core import eb_shrink_stratum_moments
from .stats import decompose, fraction_covariance

REFERENCE_COLUMNS = [
    "standardised_var_raw",
    "standardised_var",
    "spread_change_raw",
    "spread_change",
    "ordering_spearman_raw",
    "permutation_mean_delta_raw",
    "delta_vs_permutation_raw",
]
_BATCH_COLS = [
    "stratum",
    "programme",
    "unadjusted_observed",
    "unadjusted_delta",
    "batch_pooled_composition",
    "batch_pooled_activity",
    "batch_pooled_interaction",
    "batch_pooled_delta",
    "delta_shift",
    "sign_reversed",
    "n_batches_used",
    "n_donors_used",
    "batch_flag",
]


def _rank_correlation(x, y):
    u = rankdata(x, axis=0)
    u = u - u.mean(axis=0)
    v = rankdata(y, axis=0)
    v = v - v.mean(axis=0)
    eps = 64 * np.finfo(float).eps
    varies = (np.ptp(x, axis=0) > eps * np.max(np.abs(x), axis=0)) & (
        np.ptp(y, axis=0) > eps * np.max(np.abs(y), axis=0)
    )
    denom = np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0)
    return np.divide(
        (u * v).sum(axis=0), denom, where=varies & (denom > 0), out=np.full(x.shape[1], np.nan)
    )


def reference_comparisons(
    comp,
    observed,
    common,
    sampling_var,
    *,
    n_indep: int | None = None,
    posterior: bool = False,
):
    """Separate the common mixture from the stratum's mean mixture."""
    n = len(observed)
    u = n if n_indep is None else int(n_indep)
    raw = common.var(axis=0)
    sgn = 1.0 if posterior else -1.0
    corrected = raw + sgn * (1 - 1 / n) * sampling_var.mean(axis=0)
    perm_mean = -comp.interaction_raw / max(u - 1, 1)
    return pd.DataFrame(
        {
            "standardised_var_raw": raw,
            "standardised_var": corrected,
            "spread_change_raw": comp.observed_raw - raw,
            "spread_change": comp.observed - corrected,
            "ordering_spearman_raw": _rank_correlation(observed, common),
            "permutation_mean_delta_raw": perm_mean,
            "delta_vs_permutation_raw": comp.delta_raw - perm_mean,
        }
    )


def support_curve(
    counts, p, m, noise, strata, names, min_cells, min_donors, thresholds, fraction=False
):
    """Vary the cell-count floor on a frozen map; the strictest panel is the intersection."""
    cuts = [min_cells, *thresholds]
    if any(not isinstance(x, (int, np.integer)) or x < 2 for x in cuts):
        raise ValueError("support_thresholds must contain integers >= 2")
    cuts = sorted(set(cuts))
    smallest, totals = counts.min(axis=1), counts.sum(axis=1)
    tables = []
    for stratum in np.unique(strata):
        pool = strata == stratum
        rows = []
        for cut in cuts:
            keep = pool & (smallest >= cut)
            excl = pool & ~keep
            n = int(keep.sum())
            frame = pd.DataFrame(
                {
                    "stratum": stratum,
                    "programme": names,
                    "min_cells": cut,
                    "selected": cut == min_cells,
                    "total": int(pool.sum()),
                    "supported": n,
                    "retained": n if n >= min_donors else 0,
                    "median_cells_supported": np.median(totals[keep]) if n else np.nan,
                    "median_cells_excluded": np.median(totals[excl]) if excl.any() else np.nan,
                    "delta": np.nan,
                    "delta_raw": np.nan,
                }
            )
            if n >= min_donors:
                fc = fraction_covariance(counts[keep]) if fraction else None
                frame[["delta", "delta_raw"]] = decompose(
                    p[keep], m[keep], noise[keep], fraction_cov=fc
                )[["delta", "delta_raw"]]
            rows.append(frame)
        common = rows[-1]
        for frame in rows:
            frame["intersection_retained"] = int(common.retained.iloc[0])
            frame["intersection_delta"] = common.delta
            frame["intersection_delta_raw"] = common.delta_raw
        tables.extend(rows)
    return pd.concat(tables, ignore_index=True)


def batch_stratified_decomposition(
    counts,
    p,
    m,
    noise,
    strata,
    batches,
    names,
    min_cells=2,
    min_donors=5,
    *,
    eb_shrink: bool = False,
    shift_tolerance=0.10,
) -> pd.DataFrame:
    """Compare unadjusted and donor-weighted batch-stratified decompositions per stratum."""
    counts = np.asarray(counts)
    p, m, noise = np.asarray(p, float), np.asarray(m, float), np.asarray(noise, float)
    strata = np.asarray(strata).astype(str)
    batches = np.asarray(batches).astype(str)
    names = np.asarray(names).astype(str)
    supported = (
        counts.sum(axis=1) >= max(min_cells, 2) if eb_shrink else counts.min(axis=1) >= min_cells
    )

    def _fit_subset(mask: np.ndarray) -> pd.DataFrame:
        if eb_shrink:
            ps, ms, vs, fc, _ = eb_shrink_stratum_moments(
                counts[mask], m[mask], noise[mask], min_cells=min_cells
            )
            return decompose(ps, ms, vs, fraction_cov=fc, posterior=True)
        return decompose(
            p[mask], m[mask], noise[mask], fraction_cov=fraction_covariance(counts[mask])
        )

    rows = []
    for s in np.unique(strata):
        s_mask = (strata == s) & supported
        if int(s_mask.sum()) < min_donors:
            continue
        unadj = _fit_subset(s_mask)
        ests, weights = [], []
        for b in np.unique(batches[s_mask]):
            b_mask = s_mask & (batches == b)
            n_b = int(b_mask.sum())
            if n_b >= min_donors:
                ests.append(_fit_subset(b_mask))
                weights.append(n_b)
        n_b_used, n_d_used = len(ests), int(sum(weights))
        if n_b_used == 0:
            for j, name in enumerate(names):
                rows.append(
                    (
                        s,
                        name,
                        float(unadj["observed"].iloc[j]),
                        float(unadj["delta"].iloc[j]),
                        np.nan,
                        np.nan,
                        np.nan,
                        np.nan,
                        np.nan,
                        False,
                        0,
                        0,
                        False,
                    )
                )
            continue
        w = np.asarray(weights, float)
        w /= w.sum()
        pooled = {
            c: w @ np.stack([e[c].to_numpy() for e in ests], axis=0)
            for c in ("composition", "activity", "interaction", "delta")
        }
        for j, name in enumerate(names):
            obs_j = float(unadj["observed"].iloc[j])
            u_d, b_d = float(unadj["delta"].iloc[j]), float(pooled["delta"][j])
            shift = b_d - u_d
            sign_rev = bool((u_d > 0 and b_d < 0) or (u_d < 0 and b_d > 0))
            tol = shift_tolerance * max(obs_j, 1e-12)
            flagged = bool((sign_rev and abs(shift) > 0.5 * tol) or abs(shift) > tol)
            rows.append(
                (
                    s,
                    name,
                    obs_j,
                    u_d,
                    float(pooled["composition"][j]),
                    float(pooled["activity"][j]),
                    float(pooled["interaction"][j]),
                    b_d,
                    shift,
                    sign_rev,
                    n_b_used,
                    n_d_used,
                    flagged,
                )
            )
    return pd.DataFrame(rows, columns=_BATCH_COLS)
