"""From counts to donor programmes, their variance decomposition and a group contrast."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from ._core import (
    BackedRowView,
    aggregate_donor_moments,
    check_finite_matrix,
    classify_regime,
    eb_shrink_stratum_moments,
    resolve_matrix,
)
from ._core import check_raw_counts as _check_raw_counts
from .sensitivity import (
    REFERENCE_COLUMNS,
    batch_stratified_decomposition,
    reference_comparisons,
    support_curve,
)
from .stats import component_shares, decompose, fraction_covariance
from .uncertainty import jackknife, pairing_permutation_test

if TYPE_CHECKING:
    from ._contrast import Contrast
    from .baselines import InterpretationBridge
    from .donor import DonorProgrammes

APPROXIMATE_BELOW = 30
LOW_RETENTION = 0.70

_EXPORT_TABLES = (
    "coverage",
    "profiles",
    "reference",
    "donors",
    "components",
    "genes",
    "stratum_reference",
    "support",
    "retention",
    "batch_sensitivity",
    "gene_screen",
    "programme_checks",
    "rank_choice",
)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass
class Analysis:
    """Tidy tables and diagnostics returned by :func:`braidlet.analyse` / :func:`braidlet.estimate`.

    Attributes
    ----------
    coverage
        Donor eligibility, batch assignment, and per-donor cell counts.
    profiles
        Per-donor, per-identity cell counts, proportions, and mean programme scores.
    reference
        Common mean identity proportions across retained donors.
    donors
        Per-donor observed and standardised programme scores alongside composition and
        activity coordinates.
    components
        Variance decomposition table (``observed``, ``composition``, ``activity``,
        ``interaction``, ``delta``, raw plug-in terms, shares, jackknife SEs / 95% CIs,
        and batch-blocked permutation ``delta_perm_p``).
    diagnostics
        Run settings, versions, ``support_mode``, cross-fit alignment metrics, and warnings.
    genes
        Optional per-programme gene loadings table.
    stratum_reference
        Optional per-stratum mean identity fractions.
    support
        Optional ``min_cells`` threshold sensitivity curve.
    retention
        Optional donor retention and cell-yield bias table.
    batch_sensitivity
        Optional batch-stratified variance decomposition sensitivity table.
    contrast
        Optional :class:`~braidlet.Contrast` for two-group or continuous exposures.
    gene_screen
        Optional genome-wide per-gene donor-signal screening table.
    programme_checks
        Optional per-programme split-half reproducibility, ``crossfit_min_cosine``, and QC flags.
    rank_choice
        Optional auto-rank split-half selection table.
    programmes
        Optional :class:`~braidlet.DonorProgrammes` learned during unsupervised discovery.
    de
        Optional pseudobulk differential expression table.
    da
        Optional donor-level differential abundance table.
    bridge
        Optional :class:`~braidlet.InterpretationBridge` linking variance regimes to DE/DA.
    milo_bridge
        Optional neighborhood-level bridge table from Milo, ``miloDE``, or ``LEMUR``.
    """

    coverage: pd.DataFrame
    profiles: pd.DataFrame
    reference: pd.DataFrame
    donors: pd.DataFrame
    components: pd.DataFrame
    diagnostics: dict
    genes: pd.DataFrame | None = None
    stratum_reference: pd.DataFrame | None = None
    support: pd.DataFrame | None = None
    retention: pd.DataFrame | None = None
    batch_sensitivity: pd.DataFrame | None = None
    contrast: Contrast | None = None
    gene_screen: pd.DataFrame | None = None
    programme_checks: pd.DataFrame | None = None
    rank_choice: pd.DataFrame | None = None
    programmes: DonorProgrammes | None = None
    de: pd.DataFrame | None = None
    da: pd.DataFrame | None = None
    bridge: InterpretationBridge | None = None
    milo_bridge: pd.DataFrame | None = None

    def write(self, directory, *, overwrite: bool = False) -> Path:
        """Write reviewable artifacts to a directory (fails if it exists unless overwrite=True)."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=overwrite)
        for key in _EXPORT_TABLES:
            df = getattr(self, key)
            if df is not None:
                df.to_csv(out / f"{key}.csv", index=False)
        (out / "diagnostics.json").write_text(
            json.dumps(self.diagnostics, indent=2, allow_nan=False, default=_json_default) + "\n",
            encoding="utf-8",
        )
        if self.programmes is not None and hasattr(self.programmes, "save"):
            self.programmes.save(out / "programmes.npz")
        if self.contrast is not None:
            self.contrast.write(out / "contrast")
        if any(x is not None for x in (self.de, self.da, self.bridge, self.milo_bridge)):
            b_dir = out / "baselines"
            b_dir.mkdir(parents=True, exist_ok=True)
            for fname, df in (
                ("de.csv", self.de),
                ("da.csv", self.da),
                ("milo_bridge.csv", self.milo_bridge),
            ):
                if df is not None:
                    df.to_csv(b_dir / fname, index=False)
            if self.bridge is not None and hasattr(self.bridge, "write"):
                self.bridge.write(b_dir)
        return out

    def plot(
        self,
        directory,
        formats=("pdf", "png"),
        *,
        de=None,
        da=None,
        bridge=None,
        milo_bridge=None,
        coexpression=None,
    ):
        """Write figures and source data to ``directory``."""
        from .pl import plot_all

        return plot_all(
            self,
            directory,
            formats=formats,
            de=self.de if de is None else de,
            da=self.da if da is None else da,
            bridge=self.bridge if bridge is None else bridge,
            milo_bridge=self.milo_bridge if milo_bridge is None else milo_bridge,
            coexpression=coexpression,
        )

    def bridge_with(
        self,
        *,
        de=None,
        da=None,
        milo_da=None,
        milode=None,
        lemur=None,
        cell_identities=None,
        auto_adapt: bool = True,
        top_k: int = 30,
        fdr_cutoff: float = 0.05,
    ) -> Analysis:
        """Auto-adapt and attach DE, DA, Milo/miloDE, and/or LEMUR tables in place."""
        from .adapters import bridge

        return bridge(
            self,
            de=de,
            da=da,
            milo_da=milo_da,
            milode=milode,
            lemur=lemur,
            cell_identities=cell_identities,
            auto_adapt=auto_adapt,
            attach=True,
            top_k=top_k,
            fdr_cutoff=fdr_cutoff,
        )

    def _top_genes_map(self, n: int = 5) -> dict[str, str]:
        if self.programmes is not None and hasattr(self.programmes, "top_genes"):
            tg = self.programmes.top_genes(n=n)
            pos = tg[tg["direction"] == "+"]
            return (
                pos.groupby("programme", sort=False)["gene"]
                .apply(lambda s: ", ".join(s.astype(str).tolist()[:n]))
                .to_dict()
            )
        if self.genes is not None and len(self.genes):
            pos = self.genes[self.genes["loading"] > 0].sort_values(
                ["programme", "loading"], ascending=[True, False]
            )
            return (
                pos.groupby("programme", sort=False)["gene"]
                .apply(lambda s: ", ".join(s.astype(str).tolist()[:n]))
                .to_dict()
            )
        return {}

    def summary(self) -> pd.DataFrame:
        """Summary table of variance shares, top genes, flags, and contrast splits."""
        if self.bridge is not None and hasattr(self.bridge, "summary"):
            base = self.bridge.summary.copy()
            if "delta_perm_p" in self.components.columns and "delta_perm_p" not in base.columns:
                p_map = self.components.set_index(["stratum", "programme"])["delta_perm_p"]
                base["delta_perm_p"] = [
                    float(p_map.loc[(s, p)]) if (s, p) in p_map.index else np.nan
                    for s, p in zip(base["stratum"], base["programme"], strict=True)
                ]
        else:
            cols = [
                c
                for c in (
                    "stratum",
                    "programme",
                    "n_donors",
                    "observed",
                    "composition_share",
                    "activity_share",
                    "interaction_share",
                    "delta_share",
                    "delta_share_low",
                    "delta_share_high",
                    "delta_perm_p",
                )
                if c in self.components.columns
            ]
            base = self.components[cols].copy()

        if base.empty:
            return base

        tg_map = self._top_genes_map(n=5)
        if tg_map and "top_genes" not in base.columns:
            base["top_genes"] = [tg_map.get(str(p), "") for p in base["programme"]]

        if self.programme_checks is not None and len(self.programme_checks):
            chk = self.programme_checks.set_index("programme")
            for col in ("reproducibility", "technical_flag"):
                if col in chk.columns and col not in base.columns:
                    base[col] = [
                        chk.loc[str(p), col] if str(p) in chk.index else np.nan
                        for p in base["programme"]
                    ]

        if self.batch_sensitivity is not None and len(self.batch_sensitivity):
            bf = self.batch_sensitivity.set_index(["stratum", "programme"])["batch_flag"]
            if "batch_flag" not in base.columns:
                base["batch_flag"] = [
                    bool(bf.loc[(s, p)]) if (s, p) in bf.index else False
                    for s, p in zip(base["stratum"], base["programme"], strict=True)
                ]

        if self.contrast is not None and len(self.contrast.split):
            sp = self.contrast.split
            sp_id = sp[sp["resolution"] == "identity"].set_index("programme")
            for src_col, dst_col in (
                ("bulk_shift", "contrast_bulk_shift"),
                ("pairing_cov_shift", "contrast_pairing_cov_shift"),
                ("total", "contrast_total"),
                ("composition", "contrast_composition"),
                ("activity", "contrast_activity"),
                ("direct_ref", "direct_ref"),
                ("indirect_ref", "indirect_ref"),
                ("interaction_shift", "interaction_shift"),
                ("interaction_share", "interaction_share"),
                ("total_fdr", "total_fdr"),
                ("excluded_fraction_mass", "contrast_excluded_fraction_mass"),
            ):
                if src_col in sp_id.columns and dst_col not in base.columns:
                    base[dst_col] = [
                        float(sp_id.loc[str(p), src_col]) if str(p) in sp_id.index else np.nan
                        for p in base["programme"]
                    ]

        if "regime" not in base.columns:
            base["regime"] = [
                classify_regime(
                    r,
                    bool(r.get("technical_flag", False)),
                    float(r.get("reproducibility", np.nan)),
                )
                for _, r in base.iterrows()
            ]
        return base


def _check_cell_index(*inputs):
    indices = [v.index for v in inputs if isinstance(v, (pd.Series, pd.DataFrame))]
    for axis in indices:
        if not axis.is_unique or axis.to_frame(index=False).isna().any().any():
            raise ValueError("Require unique, non-missing cell indices")
        if not axis.equals(indices[0]):
            raise ValueError(
                "Cell indices differ in content or order. Align explicitly before analysis."
            )


def _names(values, name: str, size: int) -> np.ndarray:
    a = (
        np.asarray(values, dtype=object)
        if isinstance(values, (list, tuple))
        else np.asarray(values)
    )
    if a.shape != (size,) or pd.isna(a).any():
        raise ValueError(f"{name} must be a complete vector of length {size}")
    strings = np.asarray(a, dtype=str)
    if (np.char.strip(strings) == "").any() or len(pd.unique(a)) != len(np.unique(strings)):
        raise ValueError(f"{name} has empty or ambiguous labels")
    return strings


def _retention(counts, means, by_donor, supported, names):
    n_cells = counts.sum(axis=1)
    safe = np.where(counts[:, :, None] > 0, means, 0.0)
    pooled = (counts[:, :, None] * safe).sum(axis=1) / n_cells[:, None]
    rows = []
    for s in np.unique(by_donor):
        r = by_donor == s
        for j, name in enumerate(names):
            y = pooled[r, j]
            keep = supported[r]
            ok = r.sum() >= 3 and np.ptp(y) > 0 and np.ptp(n_cells[r]) > 0
            rho = spearmanr(n_cells[r], y).statistic if ok else np.nan
            rows.append(
                {
                    "stratum": s,
                    "programme": name,
                    "n_donors": int(r.sum()),
                    "n_retained": int(keep.sum()),
                    "retained_share": float(keep.mean()),
                    "median_cells_retained": float(np.median(n_cells[r][keep]))
                    if keep.any()
                    else np.nan,
                    "median_cells_excluded": float(np.median(n_cells[r][~keep]))
                    if (~keep).any()
                    else np.nan,
                    "mean_score_retained": float(y[keep].mean()) if keep.any() else np.nan,
                    "mean_score_excluded": float(y[~keep].mean()) if (~keep).any() else np.nan,
                    "var_score_retained": float(y[keep].var()) if keep.any() else np.nan,
                    "var_score_excluded": float(y[~keep].var()) if (~keep).any() else np.nan,
                    "spearman_cells_score": float(rho) if np.isfinite(rho) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _optional_version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _eb_shrink_stratum(
    counts_s: np.ndarray,
    means_s: np.ndarray,
    vars_s: np.ndarray,
    *,
    min_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Within-stratum EB Dirichlet-Multinomial proportions + vectorized BLUP means & variances."""
    return eb_shrink_stratum_moments(counts_s, means_s, vars_s, min_cells=min_cells)


def estimate(
    scores,
    donors,
    identities,
    *,
    strata=None,
    batches=None,
    subjects=None,
    names=None,
    min_cells=2,
    min_donors=5,
    eb_shrink: bool = False,
    reference=None,
    identity_levels=None,
    support_thresholds=(2, 5, 10, 20),
    n_permutations: int = 199,
    seed: int = 0,
) -> Analysis:
    """Decompose fixed cell scores on disjoint identities with jackknife & permutation inference.

    Parameters
    ----------
    scores
        Finite 2-D array or DataFrame of shape ``(n_cells, n_programmes)`` holding
        pre-computed cell-level programme scores.
    donors
        Sample or donor identifier for each cell (length ``n_cells``).
    identities
        Disjoint cell-identity label for each cell (length ``n_cells``).
    strata
        Optional donor-level group labels; decomposition is run separately per stratum.
    batches
        Optional donor-level batch labels used for batch-blocked permutation tests and
        batch-stratified sensitivity analysis.
    subjects
        Optional biological subject identifier when ``donors`` holds repeated visits
        or captures per subject.
    names
        Optional unique programme names (inferred from ``scores.columns`` when a DataFrame).
    min_cells
        Minimum cells per ``(donor, identity)`` required for complete-case support
        (default ``2``).
    min_donors
        Minimum eligible donors required per stratum (default ``5``).
    eb_shrink
        If ``True``, apply within-stratum Empirical-Bayes Dirichlet–Multinomial and
        Gaussian BLUP shrinkage with ``posterior=True`` expectation so 100% of donors
        are retained even under structural zeros.
    reference
        Optional custom reference proportion vector across ``identity_levels``.
    identity_levels
        Optional explicit ordered list of identity labels.
    support_thresholds
        Tuple of ``min_cells`` thresholds evaluated in ``Analysis.support``.
    n_permutations
        Number of batch/subject-blocked permutations for ``delta_perm_p`` (default ``199``).
    seed
        Random seed for deterministic permutations.

    Returns
    -------
    Analysis
        Result container holding ``components``, ``donors``, ``profiles``, ``coverage``,
        ``retention``, ``support``, ``batch_sensitivity``, and ``diagnostics``.
    """
    _check_cell_index(scores, donors, identities, strata, batches, subjects)
    for key, v, floor in [("min_cells", min_cells, 2), ("min_donors", min_donors, 3)]:
        if not isinstance(v, (int, np.integer)) or v < floor:
            raise ValueError(f"{key} must be an integer >= {floor}")
    if isinstance(scores, pd.DataFrame) and names is None:
        names = scores.columns
    if np.ma.isMaskedArray(scores) and np.ma.getmask(scores).any():
        raise ValueError("scores contain masked values")
    x = np.asarray(scores)
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("scores must be a finite nonempty cells by programmes matrix")
    x = x.astype(float, copy=False)
    n, j = x.shape
    if names is None:
        names = [f"P{i + 1}" for i in range(j)]
    names = _names(names, "programme names", j)
    if np.unique(names).size != j:
        raise ValueError("programme names must be unique")
    donor_str = _names(donors, "donors", n)
    label = _names(identities, "identities", n)
    if identity_levels is None:
        levels = None
    else:
        levels = _names(identity_levels, "identity_levels", len(identity_levels))
        if np.unique(levels).size != len(levels):
            raise ValueError("identity_levels must be unique")
    try:
        who, levels, counts, means, variances = aggregate_donor_moments(
            x, donor_str, label, identity_levels=levels
        )
    except ValueError as exc:
        if "identity_levels" in str(exc):
            raise ValueError(
                "identity_levels omits observed cells. Subset cells explicitly."
            ) from exc
        raise
    k, nd = len(levels), len(who)
    d = pd.Index(who).get_indexer(donor_str)
    strata = np.full(n, "all") if strata is None else _names(strata, "strata", n)
    by_donor = np.empty(nd, dtype=object)
    by_donor[d] = strata
    if (by_donor[d] != strata).any():
        raise ValueError("A donor spans strata. Resolve repeated visits before analysis.")

    batch_by_donor = None
    if batches is not None:
        b_arr = _names(batches, "batches", n)
        batch_by_donor = np.empty(nd, dtype=object)
        batch_by_donor[d] = b_arr
        if (batch_by_donor[d] != b_arr).any():
            raise ValueError("A donor spans multiple batches. Resolve batch assignment first.")

    subj_by_donor = None
    if subjects is not None:
        s_arr = _names(subjects, "subjects", n)
        subj_by_donor = np.empty(nd, dtype=object)
        subj_by_donor[d] = s_arr
        if (subj_by_donor[d] != s_arr).any():
            raise ValueError("A donor/sample spans multiple subjects.")

    p = counts / counts.sum(1, keepdims=True)
    supported = (
        counts.sum(axis=1) >= max(min_cells, 2) if eb_shrink else counts.min(axis=1) >= min_cells
    )
    included = supported.copy()
    for s in np.unique(by_donor):
        rows = by_donor == s
        n_indep = (
            len(np.unique(subj_by_donor[rows & supported]))
            if subj_by_donor is not None
            else int(supported[rows].sum())
        )
        if n_indep < min_donors:
            included[rows] = False

    if reference is not None:
        ref = {str(key): float(value) for key, value in reference.items()}
        if len(ref) != len(reference) or set(ref) != set(levels):
            raise ValueError("reference must include exactly the target identities")
        weights = np.array([ref[key] for key in levels])
        if (
            not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.isclose(weights.sum(), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError("reference shares must be nonnegative and sum to one")
    else:
        weights = p[included].mean(0) if included.any() else np.full(k, np.nan)

    cov_dict = {
        "stratum": by_donor,
        "donor": who,
        "n_cells": counts.sum(1),
        "smallest_group": counts.min(1),
        "included": included,
        "reason": np.select(
            [~supported, ~included],
            ["insufficient_cells", "insufficient_donors"],
            default="included",
        ),
    }
    if batch_by_donor is not None:
        cov_dict["batch"] = batch_by_donor
    coverage = pd.DataFrame(cov_dict)
    profiles = pd.DataFrame(
        {
            "stratum": np.repeat(by_donor, k * j),
            "donor": np.repeat(who, k * j),
            "included": np.repeat(included, k * j),
            "identity": np.tile(np.repeat(levels, j), nd),
            "programme": np.tile(names, nd * k),
            "cells": np.repeat(counts.ravel(), j),
            "fraction": np.repeat(p.ravel(), j),
            "mean": means.ravel(),
            "variance_of_mean": variances.ravel(),
        }
    )
    refs = pd.DataFrame({"identity": levels, "fraction": weights})
    retention = _retention(counts, means, by_donor, included, names)
    support = support_curve(
        counts,
        p,
        means,
        variances,
        by_donor,
        names,
        min_cells,
        min_donors,
        support_thresholds,
        fraction=True,
    )
    batch_sensitivity = None
    if batch_by_donor is not None:
        batch_sensitivity = batch_stratified_decomposition(
            counts,
            p,
            means,
            variances,
            by_donor,
            batch_by_donor,
            names,
            min_cells=min_cells,
            min_donors=min_donors,
            eb_shrink=eb_shrink,
        )

    local_weights = []
    donor_scores = []
    summaries = []
    shrink_diag: dict[str, dict] = {}
    for s in np.unique(by_donor[included]):
        rows = included & (by_donor == s)
        if eb_shrink:
            ps, ms, vs, fc, s_info = _eb_shrink_stratum(
                counts[rows], means[rows], variances[rows], min_cells=min_cells
            )
            shrink_diag[str(s)] = s_info
        else:
            ps, ms, vs = p[rows], means[rows], variances[rows]
            fc = fraction_covariance(counts[rows])
        subj_s = None if subj_by_donor is None else subj_by_donor[rows]
        # Equal-donor weights when a donor has uneven repeated samples inside the same stratum.
        w_s = None
        n_indep_s = len(ps)
        if subj_s is not None:
            uniq_u, inv_u, cnt_u = np.unique(subj_s, return_inverse=True, return_counts=True)
            n_indep_s = len(uniq_u)
            if len(uniq_u) < len(ps) and np.ptp(cnt_u) > 0:
                w_s = 1.0 / (len(uniq_u) * cnt_u[inv_u])
        comp = decompose(ps, ms, vs, weights=w_s, fraction_cov=fc, posterior=eb_shrink)
        shares = component_shares(comp)
        refit_fn = None
        if eb_shrink:
            c_s, m_s_raw, v_s_raw = counts[rows], means[rows], variances[rows]

            def _eb_refit(keep, _c=c_s, _m=m_s_raw, _v=v_s_raw):
                return _eb_shrink_stratum(_c[keep], _m[keep], _v[keep], min_cells=min_cells)[:4]

            refit_fn = _eb_refit
        sens = jackknife(
            ps,
            ms,
            vs,
            weights=w_s,
            fraction_cov=fc,
            subjects=subj_s,
            posterior=eb_shrink,
            refit_fn=refit_fn,
        )
        perm_cols = None
        if n_permutations > 0 and len(ps) >= 3:
            b_s = None if batch_by_donor is None else batch_by_donor[rows]
            pt = pairing_permutation_test(
                ps,
                ms,
                vs,
                weights=w_s,
                fraction_cov=fc,
                batches=b_s,
                subjects=subj_s,
                posterior=eb_shrink,
                n_permutations=n_permutations,
                seed=seed,
            )
            perm_cols = pd.DataFrame(
                {
                    "delta_perm_p": pt["perm_p"].to_numpy(),
                    "delta_vs_perm": pt["delta_vs_perm"].to_numpy(),
                }
            )
        local = ps.mean(0) if w_s is None else (w_s @ ps)
        local_weights.append(
            pd.DataFrame(
                {"stratum": s, "identity": levels, "fraction": local, "common_fraction": weights}
            )
        )
        observed = np.einsum("dk,dkj->dj", ps, ms)
        common = np.einsum("k,dkj->dj", weights, ms)
        common_noise = np.einsum("k,dkj->dj", weights**2, vs)
        comparisons = reference_comparisons(
            comp, observed, common, common_noise, n_indep=n_indep_s, posterior=eb_shrink
        )
        parts_t = [comp, shares, sens]
        if perm_cols is not None:
            parts_t.append(perm_cols)
        parts_t.append(comparisons)
        table = pd.concat(parts_t, axis=1)
        table["interval_scope"] = (
            "exploratory_95_eb_shrunk_within_stratum"
            if eb_shrink
            else "exploratory_95_fixed_map_and_support"
        )
        table["support_mode"] = "eb_shrunk" if eb_shrink else "complete_case"
        table["common_reference"] = "custom" if reference is not None else "pooled"
        table["support_changed"] = support.loc[support.stratum == s, "retained"].nunique() > 1
        table.insert(0, "n_donors", len(ps))
        table.insert(0, "programme", names)
        table.insert(0, "stratum", s)
        table["negative_component"] = (
            comp[["composition", "activity", "interaction", "observed", "independent"]] < 0
        ).any(axis=1) | (table.standardised_var < 0)
        table["interval_approximate"] = n_indep_s < APPROXIMATE_BELOW
        eligible = int((by_donor == s).sum())
        table["n_donors_eligible"] = eligible
        table["retained_share"] = len(ps) / eligible
        table["flag_low_retention"] = len(ps) / eligible < LOW_RETENTION
        table["eb_delta_attenuation"] = (
            np.asarray(s_info["eb_delta_attenuation_est"], dtype=np.float64)
            if eb_shrink
            else np.full(j, np.nan, dtype=np.float64)
        )
        summaries.append(table)
        m_bar_local = ms.mean(0) if w_s is None else np.einsum("d,dkj->kj", w_s, ms)
        comp_term = np.einsum("dk,kj->dj", ps - local[None, :], m_bar_local)
        act_term = np.einsum("k,dkj->dj", local, ms - m_bar_local[None, :, :])
        donor_scores.append(
            pd.DataFrame(
                {
                    "stratum": s,
                    "donor": np.repeat(who[rows], j),
                    "programme": np.tile(names, len(ps)),
                    "observed": observed.ravel(),
                    "standardised": common.ravel(),
                    "stratum_standardised": np.einsum("k,dkj->dj", local, ms).ravel(),
                    "stratum_standardised_sampling_var": np.einsum(
                        "k,dkj->dj", local**2, vs
                    ).ravel(),
                    "composition_only": (ps @ m_bar_local).ravel(),
                    "comp_term": comp_term.ravel(),
                    "act_term": act_term.ravel(),
                    "observed_sampling_var": np.einsum("dk,dkj->dj", ps**2, vs).ravel(),
                    "standardised_sampling_var": common_noise.ravel(),
                }
            )
        )

    donor_cols = [
        "stratum",
        "donor",
        "programme",
        "observed",
        "standardised",
        "stratum_standardised",
        "stratum_standardised_sampling_var",
        "composition_only",
        "comp_term",
        "act_term",
        "observed_sampling_var",
        "standardised_sampling_var",
    ]
    metrics = ["observed", "independent", "composition", "activity", "interaction", "delta"]
    share_cols = ["composition_share", "activity_share", "interaction_share", "delta_share"]
    jk_cols = [
        "delta_se",
        "delta_low",
        "delta_high",
        "max_influence",
        "sign_flip",
        "degenerate",
        "delta_bc",
        "delta_bc_low",
        "delta_bc_high",
        "observed_se",
        "composition_se",
        "composition_low",
        "composition_high",
        "activity_se",
        "activity_low",
        "activity_high",
        "interaction_se",
        "interaction_low",
        "interaction_high",
        "composition_share_se",
        "activity_share_se",
        "interaction_share_se",
        "delta_share_se",
        "delta_share_low",
        "delta_share_high",
    ]
    perm_schema = ["delta_perm_p", "delta_vs_perm"] if n_permutations > 0 else []
    component_cols = [
        "stratum",
        "programme",
        "n_donors",
        *metrics,
        *[m + "_raw" for m in metrics],
        *share_cols,
        *jk_cols,
        *perm_schema,
        *REFERENCE_COLUMNS,
        "interval_scope",
        "support_mode",
        "common_reference",
        "support_changed",
        "negative_component",
        "interval_approximate",
        "n_donors_eligible",
        "retained_share",
        "flag_low_retention",
        "eb_delta_attenuation",
    ]
    donor_table = (
        pd.concat(donor_scores, ignore_index=True)
        if donor_scores
        else pd.DataFrame(columns=donor_cols)
    )
    components = (
        pd.concat(summaries, ignore_index=True)
        if summaries
        else pd.DataFrame(columns=component_cols)
    )
    local_table = (
        pd.concat(local_weights, ignore_index=True)
        if local_weights
        else pd.DataFrame(columns=["stratum", "identity", "fraction", "common_fraction"])
    )

    warnings = [
        "Grouping defines the comparison. Stability alone cannot establish biological identity.",
        "The pairing gap describes this panel. Its sign alone cannot establish dependence.",
    ]
    if not included.all():
        warnings.append(
            "Support restrictions change the target population. Inspect coverage and support."
        )
    if components.support_changed.any():
        warnings.append(
            "Donor eligibility varies across cell thresholds. Compare the intersection."
        )
    if components.negative_component.any():
        warnings.append(
            "At least one corrected variance is negative. Inspect raw values and precision."
        )
    if len(components):
        small = sorted(components.loc[components.interval_approximate, "stratum"].unique())
        if small:
            warnings.append(
                f"Fewer than {APPROXIMATE_BELOW} donors in {', '.join(map(str, small))}. "
                "Intervals there are approximate."
            )
        low = sorted(components.loc[components.flag_low_retention, "stratum"].unique())
        if low:
            warnings.append(
                f"Fewer than {LOW_RETENTION:.0%} of donors passed the cell support rule in "
                f"{', '.join(map(str, low))}. Inspect retained_share and retention.csv."
            )
        if ((components.delta_low <= 0) & (components.delta_high >= 0)).any():
            warnings.append(
                "Some Delta intervals include zero. Read them as inconclusive, not as independence."
            )
    if eb_shrink and shrink_diag:
        max_imp = max(v["imputed_cell_frac"] for v in shrink_diag.values())
        min_att = min(min(v["eb_delta_attenuation_est"]) for v in shrink_diag.values())
        warnings.append(
            f"Empirical-Bayes shrinkage mode retained {int(included.sum())}/{nd} donors; "
            f"up to {max_imp:.1%} of donor-by-identity cells had < {min_cells} cells and were "
            "shrunk within stratum toward the stratum mean."
        )
        if min_att < 0.75:
            warnings.append(
                f"Independent-prior EB shrinkage attenuates coupling Delta conservatively "
                f"(minimum estimated reliability product gamma_p*gamma_m = {min_att:.2f}); "
                "inspect eb_delta_attenuation in components.csv."
            )
    if (
        batch_sensitivity is not None
        and len(batch_sensitivity)
        and batch_sensitivity.batch_flag.any()
    ):
        flagged_progs = sorted(
            batch_sensitivity.loc[batch_sensitivity.batch_flag, "programme"].unique()
        )
        warnings.append(
            "Batch-stratified decomposition shifts or reverses Delta for "
            f"{', '.join(flagged_progs)}. Inspect batch_sensitivity.csv."
        )

    from . import __version__ as _package_version

    diagnostics = {
        "status": "ok" if included.all() else ("partial" if included.any() else "unsupported"),
        "warnings": warnings,
        "support_thresholds": sorted(int(x) for x in support.min_cells.unique()),
        "component_reference": "mean captured fraction within each included stratum",
        "permutation_reference": "raw profiles only, one-to-one pairing without replacement",
        "alignment": "exact ordered index where labelled, positional for arrays",
        "cells": n,
        "donors": nd,
        "retained": int(included.sum()),
        "min_cells": int(min_cells),
        "min_donors": int(min_donors),
        "reference": "custom" if reference is not None else "included donor mean across strata",
        "target": "expected fractions, conditional on fixed disjoint groups and fixed score map",
        "uncertainty": "exploratory delete-one donor intervals. Fit and support are held fixed.",
        "batch_stratified": batch_by_donor is not None,
        "clustered_jackknife": (subj_by_donor is not None and len(np.unique(subj_by_donor)) < nd),
        "support_mode": "eb_shrunk" if eb_shrink else "complete_case",
        "eb_shrink": shrink_diag if eb_shrink else None,
        "n_permutations": int(n_permutations),
        "interval_approximate_below_donors": APPROXIMATE_BELOW,
        "python": platform.python_version(),
        "versions": {
            "braidlet": _package_version,
            **{
                key: _optional_version(key)
                for key in ("numpy", "scipy", "pandas", "anndata", "matplotlib")
            },
        },
    }
    return Analysis(
        coverage,
        profiles,
        refs,
        donor_table,
        components,
        diagnostics,
        stratum_reference=local_table,
        support=support,
        retention=retention,
        batch_sensitivity=batch_sensitivity,
    )


def _donor_covariates(adata, donor_key, covariate_keys):
    if not covariate_keys:
        return None
    obs = adata.obs[[donor_key, *covariate_keys]].astype({donor_key: str})
    per = obs.groupby(donor_key, observed=True)[list(covariate_keys)].nunique(dropna=False)
    if (per > 1).any().any():
        raise ValueError("covariate_keys must be constant within each donor")
    cov = obs.drop_duplicates(donor_key).set_index(donor_key)[list(covariate_keys)]
    for c in cov:
        if isinstance(cov[c].dtype, pd.CategoricalDtype):
            cov[c] = cov[c].astype(str)
    return cov


def _apply_rare_identity_strategy(
    labels: np.ndarray,
    donors: np.ndarray,
    *,
    strategy: str,
    min_cells: int,
    min_donor_frac: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Handle rare cell identities via dropping, collapsing, or within-stratum EB shrinkage."""
    if strategy not in ("drop_donors", "collapse_other", "drop_identities", "shrink"):
        raise ValueError(
            'rare_identity_strategy must be "drop_donors", "collapse_other", '
            '"drop_identities", or "shrink"'
        )
    keep_mask = np.ones(len(labels), dtype=bool)
    info = {
        "rare_identity_strategy": strategy,
        "min_donor_frac": float(min_donor_frac),
        "rare_identities": [],
        "rare_fraction_mass": 0.0,
    }
    if strategy in ("drop_donors", "shrink"):
        return labels, keep_mask, info

    d_levels, d_idx = np.unique(donors, return_inverse=True)
    k_levels, k_idx = np.unique(labels, return_inverse=True)
    counts = np.bincount(d_idx * len(k_levels) + k_idx, minlength=len(d_levels) * len(k_levels))
    counts = counts.reshape(len(d_levels), len(k_levels))
    frac_supported = (counts >= min_cells).mean(axis=0)
    rare = k_levels[frac_supported < min_donor_frac]
    if len(rare) == 0 or len(rare) == len(k_levels):
        return labels, keep_mask, info

    is_rare = np.isin(labels, rare)
    info["rare_identities"] = rare.tolist()
    info["rare_fraction_mass"] = float(is_rare.mean())
    if strategy == "collapse_other":
        new_labels = np.where(is_rare, "Other", labels)
        other_counts = np.bincount(d_idx[is_rare], minlength=len(d_levels))
        if (other_counts >= min_cells).mean() >= min_donor_frac:
            return new_labels, keep_mask, info
        # Collapsed "Other" still lacks donor support -> drop those rare cells.
        info["collapsed_other_dropped"] = True
        keep_mask = ~is_rare
        return labels[keep_mask], keep_mask, info
    # strategy == "drop_identities"
    keep_mask = ~is_rare
    return labels[keep_mask], keep_mask, info


def analyse(
    adata,
    donor_key,
    *,
    identity_key,
    sample_key=None,
    stratum_key=None,
    batch_key=None,
    subject_key=None,
    layer=None,
    use_raw: bool = False,
    normalized: bool = False,
    covariate_keys=None,
    gene_symbol_col=None,
    scores_obsm=None,
    gene_sets=None,
    n_programmes="auto",
    n_genes=3000,
    species: str = "auto",
    size_factors: str = "scran",
    screen_in_folds: bool = True,
    centre_within_donor: bool = False,
    rare_identity_strategy: str = "drop_donors",
    min_donor_frac: float = 0.8,
    contrast=None,
    contrast_groups=None,
    coarse_identities=None,
    baselines: bool = False,
    min_cells=2,
    min_donors=5,
    reference=None,
    identity_levels=None,
    support_thresholds=(2, 5, 10, 20),
    n_permutations: int = 199,
    store=False,
    key_added: str = "braidlet",
    seed=0,
) -> Analysis:
    """Learn donor programmes (or score external signatures) and decompose donor variance.

    Runs the complete donor-level workflow from raw single-cell UMI counts (in-memory or
    ``backed="r"`` HDF5 ``AnnData``) to cross-fitted programme discovery (or curated
    ``gene_sets`` / ``scores_obsm`` scoring), noise-corrected four-way variance
    decomposition, two-group or continuous Kitagawa–Oaxaca / Shapley contrasts,
    optional DE/DA baselines, and diagnostic tables.

    Parameters
    ----------
    adata
        Single-cell ``AnnData`` object containing nonnegative raw UMI counts in ``X``
        (or in ``layer`` / ``adata.raw``). Supports ``backed="r"`` mode.
    donor_key
        Column in ``adata.obs`` giving the biological donor ID.
    identity_key
        Column in ``adata.obs`` giving disjoint cell-type or lineage annotations (required).
    sample_key
        Optional column in ``adata.obs`` giving capture/visit sample IDs when donors
        contribute repeated longitudinal or multi-sample observations.
    stratum_key
        Optional donor-constant categorical group column (e.g., disease status or
        timepoint). Two levels automatically trigger :func:`braidlet.contrast`. For
        continuous numeric exposures (e.g., age or severity), pass cell scores to
        :func:`braidlet.contrast` with ``exposure_type="continuous"``.
    batch_key
        Optional donor-constant batch/site/pool column used for batch-blocked permutation
        tests and :func:`braidlet.tl.batch_stratified_decomposition`.
    subject_key
        Optional alias for biological subject ID when ``donor_key`` holds sample IDs.
    layer
        Optional ``adata.layers`` key containing counts (or log-expression when
        ``normalized=True``).
    use_raw
        If ``True``, read counts from ``adata.raw``.
    normalized
        If ``True``, treat the expression matrix as pre-normalised log expression
        (supported with ``gene_sets`` or ``scores_obsm``).
    covariate_keys
        Optional sample-constant columns in ``adata.obs`` regressed out during programme
        discovery and contrast estimation.
    gene_symbol_col
        Optional column in ``adata.var`` storing gene symbols when ``adata.var_names``
        contains Ensembl IDs.
    scores_obsm
        Optional key in ``adata.obsm`` holding pre-computed cell scores (bypasses
        programme discovery).
    gene_sets
        Optional dictionary ``{name: [genes]}`` or path to a ``.gmt`` file of curated
        signatures (bypasses unsupervised discovery).
    n_programmes
        Number of programmes to discover, or ``"auto"`` (default) to maximise split-half
        reproducible factors at cosine ``>= 0.8``.
    n_genes
        Number of top donor-signal genes retained by :func:`braidlet.tl.gene_screen`
        (default ``3000``).
    species
        Species for automated technical-gene QC (``"auto"``, ``"human"``, ``"mouse"``,
        or ``"none"``).
    size_factors
        Cell scaling method: ``"scran"`` (default pooled deconvolution) or ``"library"``.
    screen_in_folds
        If ``True`` (default), re-run gene screening strictly inside each cross-fit donor
        half to avoid gene-selection optimism.
    centre_within_donor
        If ``True``, apply Frisch–Waugh within-donor centring during programme discovery
        for paired longitudinal designs.
    rare_identity_strategy
        Handling for rare identities failing ``min_cells`` in ``< min_donor_frac`` of
        donors: ``"drop_donors"`` (complete case), ``"collapse_other"``,
        ``"drop_identities"``, or ``"shrink"`` (within-stratum Empirical-Bayes shrinkage).
    min_donor_frac
        Minimum fraction of donors meeting ``min_cells`` for an identity to be considered
        well-supported (default ``0.8``).
    contrast
        Boolean override controlling whether :func:`braidlet.contrast` runs automatically.
    contrast_groups
        Optional ``(ref, alt)`` tuple specifying two strata to contrast when
        ``stratum_key`` has more than two levels.
    coarse_identities
        Optional mapping ``{fine_label: coarse_label}`` to run an annotation-granularity
        sensitivity check inside the contrast.
    baselines
        If ``True``, also run built-in :func:`braidlet.pseudobulk_de`,
        :func:`braidlet.differential_abundance`, and :func:`braidlet.bridge`.
    min_cells
        Minimum cells per ``(donor, identity)`` cell (default ``2``).
    min_donors
        Minimum donors per stratum (default ``5``).
    reference
        Optional custom reference proportion vector.
    identity_levels
        Optional explicit ordered identity levels.
    support_thresholds
        Thresholds evaluated in ``Analysis.support``.
    n_permutations
        Number of batch/subject-blocked permutations for ``delta_perm_p`` (default ``199``).
    store
        If ``True``, store identity labels and cell scores on an in-memory ``adata``.
    key_added
        Prefix for keys written when ``store=True`` (default ``"braidlet"``).
    seed
        Random seed for deterministic splits and permutations.

    Returns
    -------
    Analysis
        Container holding all tidy tables, optional ``contrast``, learned ``programmes``,
        ``diagnostics``, and ``.write()`` / ``.plot()`` / ``.bridge_with()`` methods.

    Examples
    --------
    >>> import braidlet as bl
    >>> adata = bl.simulate("two_group", n_donors=40, cells_per_donor=120, seed=0)
    >>> res = bl.analyse(
    ...     adata,
    ...     donor_key="donor",
    ...     stratum_key="stratum",
    ...     identity_key="identity",
    ...     batch_key="batch",
    ...     covariate_keys=["batch"],
    ... )
    >>> res.summary().head()
    """
    from .donor import discover_programmes, read_gmt, score_gene_sets

    if identity_key is None or identity_key not in adata.obs:
        raise ValueError(
            "identity_key is required and must exist in adata.obs; supply cell-type labels."
        )
    if scores_obsm is not None and gene_sets is not None:
        raise ValueError("Pass at most one of scores_obsm or gene_sets")
    if normalized and scores_obsm is None and gene_sets is None:
        raise ValueError(
            "normalized=True is supported with gene_sets or scores_obsm; unsupervised "
            "programme discovery requires raw UMI counts (pass raw counts or layer='counts')."
        )
    if (
        not adata.obs_names.is_unique
        or not adata.var_names.is_unique
        or adata.obs_names.hasnans
        or adata.var_names.hasnans
    ):
        raise ValueError("Require unique cell IDs and gene identifiers")
    id_store_key = f"{key_added}_identity"
    sc_store_key = f"{key_added}_scores"
    if store and (
        adata.is_view or adata.isbacked or id_store_key in adata.obs or sc_store_key in adata.obsm
    ):
        raise ValueError(f"Store on a fresh in-memory AnnData copy with unused {key_added!r} keys")

    strata = None if stratum_key is None else adata.obs[stratum_key]
    if strata is not None:
        if strata.isna().any():
            raise ValueError(f"stratum_key {stratum_key!r} contains missing values")
        if pd.api.types.is_numeric_dtype(strata) and not pd.api.types.is_bool_dtype(strata):
            n_uniq_s = int(strata.nunique(dropna=True))
            if n_uniq_s > 2:
                # Reject continuous numeric strata where every/most donors form tiny strata.
                n_don_raw = int(adata.obs[sample_key or donor_key].nunique())
                if n_uniq_s > max(4, n_don_raw // max(min_donors, 2)):
                    raise ValueError(
                        f"stratum_key {stratum_key!r} looks like a continuous numeric variable "
                        f"({n_uniq_s} unique values across {n_don_raw} samples). "
                        "Run bl.analyse(..., stratum_key=None) and pass the numeric exposure to "
                        "bl.contrast(..., exposure_type='continuous') instead."
                    )
    batches = None if batch_key is None else adata.obs[batch_key]
    obs_sample_key = sample_key if sample_key is not None else donor_key
    obs_subject_key = donor_key if sample_key is not None else subject_key
    subjects = None if obs_subject_key is None else adata.obs[obs_subject_key]
    donors = adata.obs[obs_sample_key]
    x, gene_names = resolve_matrix(
        adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
    )
    if scores_obsm is None:
        if normalized:
            check_finite_matrix(x)
        else:
            _check_raw_counts(x)

    extra_warnings: list[str] = []
    raw_id = adata.obs[identity_key]
    if raw_id.isna().any():
        raise ValueError(f"identity_key {identity_key!r} contains missing values")
    labels = raw_id.astype(str).to_numpy()

    donor_arr = np.asarray(donors).astype(str)
    labels, cell_keep, rare_info = _apply_rare_identity_strategy(
        labels,
        donor_arr,
        strategy=rare_identity_strategy,
        min_cells=min_cells,
        min_donor_frac=min_donor_frac,
    )
    if rare_info["rare_identities"]:
        extra_warnings.append(
            f"rare_identity_strategy={rare_identity_strategy!r} affected "
            f"{len(rare_info['rare_identities'])} rare identity(ies) "
            f"({', '.join(rare_info['rare_identities'])}; "
            f"cell fraction = {rare_info['rare_fraction_mass']:.3f})."
        )
    if not cell_keep.all():
        donor_arr = donor_arr[cell_keep]
        donors = donors.iloc[cell_keep]
        if strata is not None:
            strata = strata.iloc[cell_keep]
        if batches is not None:
            batches = batches.iloc[cell_keep]
        if subjects is not None:
            subjects = subjects.iloc[cell_keep]
        is_backed_x = not sparse.issparse(x) and not isinstance(x, np.ndarray)
        x = BackedRowView(x, cell_keep) if is_backed_x else x[cell_keep]

    levels = (
        np.unique(labels)
        if identity_levels is None
        else _names(identity_levels, "identity_levels", len(identity_levels))
    )

    if subjects is not None:
        n_donors_u = len(np.unique(donor_arr))
        n_subj_u = len(np.unique(np.asarray(subjects).astype(str)))
        if n_subj_u < n_donors_u:
            extra_warnings.append(
                f"Detected repeated measures: {n_donors_u} samples ({obs_sample_key!r}) across "
                f"{n_subj_u} independent donors ({obs_subject_key!r}). Using donor-grouped "
                "cross-fitting, leave-one-donor-out jackknife, and (1|donor) paired GLS."
            )

    def _donor_map(vals):
        if vals is None:
            return None
        s = pd.Series(np.asarray(vals).astype(str), index=donor_arr)
        return s[~s.index.duplicated()].to_dict()

    strata_map, subject_map = _donor_map(strata), _donor_map(subjects)
    cov = _donor_covariates(adata, obs_sample_key, covariate_keys)

    found = None
    gene_set_table = None
    if scores_obsm is not None:
        raw_s = adata.obsm[scores_obsm]
        if isinstance(raw_s, pd.DataFrame):
            names, scores = raw_s.columns.astype(str).tolist(), raw_s.to_numpy(dtype=float)
        else:
            scores = np.asarray(raw_s, dtype=float)
            if scores.ndim == 1:
                scores = scores[:, None]
            names = [f"{scores_obsm}_{j + 1}" for j in range(scores.shape[1])]
        if not cell_keep.all():
            scores = scores[cell_keep]
        extra_warnings.append(
            f"External scores from obsm[{scores_obsm!r}] bypass cross-fit loading QC; "
            "ensure external factors were not overfit to these donors."
        )
        discovery_diag = {"mode": "external_obsm", "scores_obsm": scores_obsm}
    elif gene_sets is not None:
        gs_dict = read_gmt(gene_sets) if isinstance(gene_sets, (str, Path)) else gene_sets
        scores, names = score_gene_sets(x, gene_names, gs_dict, normalized=normalized)
        avail = set(gene_names.tolist())
        gs_rows = []
        for s_name in names:
            matched = [str(g) for g in gs_dict[s_name] if str(g) in avail]
            wt = 1.0 / max(len(matched), 1)
            for rank_i, g in enumerate(matched, start=1):
                gs_rows.append((s_name, "+", rank_i, g, wt))
        if gs_rows:
            gene_set_table = pd.DataFrame(
                gs_rows, columns=["programme", "direction", "rank", "gene", "loading"]
            )
        discovery_diag = {
            "mode": "gene_sets",
            "n_sets": len(names),
            "normalized": bool(normalized),
        }
    else:
        found = discover_programmes(
            x,
            gene_names,
            donor_arr,
            labels,
            strata=strata_map,
            covariates=cov,
            subjects=subject_map,
            centre_within_donor=centre_within_donor,
            size_factors=size_factors,
            screen_in_folds=screen_in_folds,
            n_programmes=n_programmes,
            n_genes=n_genes,
            species=species,
            min_cells=min_cells,
            available_case=(rare_identity_strategy == "shrink"),
            seed=seed,
        )
        scores = found.scores
        if not np.isfinite(scores).all():
            raise ValueError("Some cells were not scored; every donor must have counts")
        names = [f"P{j + 1}" for j in range(scores.shape[1])]
        discovery_diag = found.diagnostics

    result = estimate(
        scores,
        donors,
        labels,
        strata=strata,
        batches=batches,
        subjects=subjects,
        names=names,
        min_cells=min_cells,
        min_donors=min_donors,
        eb_shrink=(rare_identity_strategy == "shrink"),
        reference=reference,
        identity_levels=levels,
        support_thresholds=support_thresholds,
        n_permutations=n_permutations,
        seed=seed,
    )
    diag = result.diagnostics
    diag.update(
        mode="provided-identities",
        layer=layer,
        discovery=discovery_diag,
        rare_identities=rare_info,
    )
    diag["warnings"].extend(extra_warnings)
    if found is not None:
        diag["warnings"].extend(found.diagnostics.get("warnings", []))
        for j in found.diagnostics["unreproduced"]:
            diag["warnings"].append(
                f"{j} did not reproduce in donor halves (cosine < 0.8); treat it as unstable."
            )
        for j in found.diagnostics["technical_flagged"]:
            diag["warnings"].append(
                f"{j} looks technical (technical gene families or library size); "
                "check programme_checks.csv."
            )
        result.genes = found.genes_table()
        checks = found.technical.copy()
        checks.insert(1, "reproducibility", found.reproducibility)
        cf_min = found.diagnostics.get("crossfit_min_cosine")
        if cf_min and len(cf_min) == len(checks):
            checks.insert(2, "crossfit_min_cosine", cf_min)
            checks.insert(3, "explained", found.programmes.explained)
        else:
            checks.insert(2, "explained", found.programmes.explained)
        result.programme_checks = checks
        result.gene_screen = found.screen
        result.rank_choice = found.rank_table
        result.programmes = found.programmes
    elif gene_set_table is not None:
        result.genes = gene_set_table
    if store:
        if cell_keep.all():
            adata.obs[id_store_key] = pd.Categorical(labels)
            adata.obsm[sc_store_key] = scores
        else:
            full_id = pd.Series(pd.NA, index=adata.obs_names, dtype="object")
            full_id.iloc[cell_keep] = labels
            adata.obs[id_store_key] = pd.Categorical(full_id)
            full_scores = np.full((adata.n_obs, scores.shape[1]), np.nan, dtype=np.float64)
            full_scores[cell_keep] = scores
            adata.obsm[sc_store_key] = full_scores
        adata.uns[key_added] = {
            "programmes": list(names),
            "support_mode": diag["support_mode"],
            "n_cells_retained": int(cell_keep.sum()),
            "version": diag["versions"]["braidlet"],
        }

    if contrast is not False and strata is not None:
        strata_str = np.asarray(strata).astype(str)
        group_levels = sorted(set(strata_str))
        if contrast_groups is not None:
            cg = tuple(str(g) for g in contrast_groups)
            if len(cg) != 2 or cg[0] == cg[1] or not set(cg).issubset(group_levels):
                raise ValueError(
                    f"contrast_groups {cg} must name two distinct levels in {group_levels}"
                )
            sel = np.isin(strata_str, cg)
            c_scores, c_donors, c_labels = scores[sel], donor_arr[sel], labels[sel]
            c_groups = pd.Series(strata_str[sel], index=c_donors)
            c_groups = c_groups[~c_groups.index.duplicated()]
            c_cov = None if cov is None else cov.loc[c_groups.index]
            c_ref, run_contrast = cg[0], True
        elif len(group_levels) == 2 or contrast is not None:
            c_scores, c_donors, c_labels = scores, donor_arr, labels
            c_groups = pd.Series(strata_str, index=donor_arr)
            c_groups = c_groups[~c_groups.index.duplicated()]
            c_cov = cov
            c_ref, run_contrast = None if contrast in (None, True) else contrast, True
        else:
            run_contrast = False

        if run_contrast:
            from ._contrast import contrast as _contrast

            result.contrast = _contrast(
                c_scores,
                c_donors,
                c_labels,
                c_groups,
                subjects=subject_map,
                covariates=c_cov,
                names=names,
                min_cells=min_cells,
                identity_levels=levels,
                reference=c_ref,
                coarse=coarse_identities,
                n_permutations=n_permutations,
                seed=seed,
            )
            diag["contrast"] = result.contrast.diagnostics
            diag["warnings"].extend(result.contrast.diagnostics.get("warnings", []))
    if baselines and stratum_key is not None:
        strata_str_all = np.asarray(strata).astype(str)
        if len(set(strata_str_all)) == 2 or contrast_groups is not None:
            from .baselines import bridge_interpretation, differential_abundance, pseudobulk_de

            b_donor_key = obs_subject_key if obs_subject_key is not None else donor_key
            b_sample_key = obs_sample_key if obs_subject_key is not None else None
            rare_mod = bool(rare_info["rare_identities"])
            b_kw = dict(
                sample_key=b_sample_key,
                stratum_key=stratum_key,
                covariate_keys=covariate_keys,
                contrast_groups=contrast_groups,
                reference=None if contrast in (None, True, False) else contrast,
                _identities=labels if rare_mod else None,
                _cell_keep=cell_keep if rare_mod else None,
            )
            result.de = pseudobulk_de(
                adata,
                b_donor_key,
                identity_key,
                gene_symbol_col=gene_symbol_col,
                layer=layer,
                use_raw=use_raw,
                min_cells=min_cells,
                min_donors=min_donors,
                **b_kw,
            )
            result.da = differential_abundance(adata, b_donor_key, identity_key, **b_kw)
            result.bridge = bridge_interpretation(result, de=result.de, da=result.da)
    diag.update(
        sample_key=obs_sample_key,
        donor_key=donor_key,
        stratum_key=stratum_key,
        batch_key=batch_key,
        subject_key=obs_subject_key,
    )
    return result
