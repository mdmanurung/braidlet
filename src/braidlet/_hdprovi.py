"""Zero-dependency adapters for HDProVI DRVI split-additive RNA decoder outputs.

Supports:
  - Multi-seed ``hdprovi.consensus_drvi_programs()`` outputs (default count-space
    projection of learned positive gene scores onto raw UMI counts for formal
    donor-level inference, or opt-in latent-dimension ablation / knockout usages
    with an explicit posterior-shrinkage warning).
  - Single-seed ``HDProVI.get_split_effects()`` outputs (count-space projection
    of directional active-versus-inactive differential gene scores, or filtered
    non-vanished ``X_hdprovi_z`` with an explicit inactive-offset and phantom-
    activity warning).
  - Duck-typed ``MuData`` resolution with strict row alignment across ``obs``,
    ``X``, ``layers``, ``raw``, ``obsm``, and ``obsp`` (no ``hdprovi``, ``torch``,
    or ``mudata`` imports required).

In ``diagnostics`` / ``model.metadata["hdprovi_drvi"]``, ``posterior_caveat=True``
marks models built from neural posterior coordinates (``score_source="usage"`` or
``"z"``) whose donor-level p-values and intervals are exploratory/conditional due
to variational shrinkage, encoder denoising, and cross-donor training dependence.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Safely parse booleans from bool, 0/1 numeric, or string values; NaN -> False."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0.0) != 0.0).astype(bool)
    lowered = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "1.0": True,
        "yes": True,
        "t": True,
        "false": False,
        "0": False,
        "0.0": False,
        "no": False,
        "f": False,
        "": False,
    }
    parsed = lowered.map(mapping)
    bad = series.notna() & parsed.isna()
    if bool(bad.any()):
        sample = series.loc[bad].iloc[:3].tolist()
        raise ValueError(f"Cannot coerce values to bool: {sample!r}")
    return parsed.fillna(False).astype(bool)


def _json_safe(obj):
    """Recursively convert NumPy scalars/arrays to JSON-serializable Python types."""
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class _MergedMapping(Mapping):
    """Read-only view resolving keys from a primary mapping, then a fallback mapping."""

    def __init__(self, primary: Mapping, fallback: Mapping, *, expected_rows: int | None = None):
        self._primary = primary
        self._fallback = fallback
        self._expected_rows = expected_rows

    def __getitem__(self, key):
        val = self._primary[key] if key in self._primary else self._fallback[key]
        if self._expected_rows is not None and hasattr(val, "shape") and len(val.shape) >= 1:
            if int(val.shape[0]) != self._expected_rows:
                raise ValueError(
                    f"MuData mapping entry {key!r} has {int(val.shape[0])} rows, "
                    f"expected {self._expected_rows} to match MuData.obs."
                )
        return val

    def __iter__(self):
        seen = set()
        for k in self._primary:
            seen.add(k)
            yield k
        for k in self._fallback:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(self._primary.keys()) | set(self._fallback.keys()))

    def __contains__(self, key: object) -> bool:
        return key in self._primary or key in self._fallback


class _MuDataView:
    """Zero-copy duck-typed AnnData facade over a MuData object and one modality.

    Guarantees exact row-for-row alignment between ``obs`` and ``X``/``layers``/
    ``raw``/``obsm``/``obsp`` even when ``mdata.obs_names`` is permuted or a
    strict subset of ``mdata.mod[modality].obs_names``.
    """

    def __init__(self, mdata, modality: str = "rna") -> None:
        mod_map = getattr(mdata, "mod", None)
        if not isinstance(mod_map, Mapping) or len(mod_map) == 0:
            raise ValueError("MuData object has an empty or invalid .mod mapping")
        if modality not in mod_map:
            avail = sorted(str(k) for k in mod_map.keys())
            raise KeyError(
                f"Modality {modality!r} not found in MuData.mod; available modalities: {avail}"
            )
        mod_ad = mod_map[modality]
        top_obs = mdata.obs
        mod_obs = mod_ad.obs
        top_idx = pd.Index(top_obs.index.astype(str))
        mod_idx = pd.Index(mod_obs.index.astype(str))
        if not top_idx.is_unique:
            raise ValueError("MuData.obs_names contains duplicate cell barcodes.")
        if not mod_idx.is_unique:
            raise ValueError(
                f"MuData.mod[{modality!r}].obs_names contains duplicate cell barcodes."
            )

        if not top_idx.equals(mod_idx):
            if not top_idx.isin(mod_idx).all():
                raise ValueError(
                    f"MuData.obs index does not align with MuData.mod[{modality!r}].obs"
                )
            if bool(getattr(mod_ad, "isbacked", False)):
                raise ValueError(
                    f"Backed MuData.mod[{modality!r}] obs_names do not match MuData.obs_names "
                    "in order and length; align modality rows before passing backed MuData."
                )
            pos = mod_idx.get_indexer(top_idx)
            try:
                mod_ad = mod_ad[pos]
            except Exception as exc:  # pragma: no cover - exotic custom duck-type
                raise ValueError(
                    f"MuData.mod[{modality!r}] could not be row-aligned to MuData.obs_names; "
                    "align modality order first."
                ) from exc
            mod_obs = mod_ad.obs.copy()
            mod_obs.index = top_obs.index
        elif not top_obs.index.equals(mod_obs.index):
            # Identical stringified barcodes in identical order, differing index dtype.
            mod_obs = mod_obs.copy()
            mod_obs.index = top_obs.index

        extra_cols = [c for c in mod_obs.columns if c not in top_obs.columns]
        if extra_cols:
            merged_obs = pd.concat([top_obs, mod_obs[extra_cols]], axis=1)
        else:
            merged_obs = top_obs

        n_obs = int(len(merged_obs))
        if hasattr(mod_ad.X, "shape") and int(mod_ad.X.shape[0]) != n_obs:
            raise ValueError(
                f"Aligned MuData.mod[{modality!r}].X has {int(mod_ad.X.shape[0])} rows, "
                f"expected {n_obs}."
            )

        self.X = mod_ad.X
        self.layers = getattr(mod_ad, "layers", {})
        self.raw = getattr(mod_ad, "raw", None)
        self.var = mod_ad.var
        self.var_names = mod_ad.var_names
        self.obs = merged_obs
        self.obs_names = merged_obs.index
        self.obsm = _MergedMapping(
            getattr(mdata, "obsm", {}), getattr(mod_ad, "obsm", {}), expected_rows=n_obs
        )
        self.obsp = _MergedMapping(
            getattr(mdata, "obsp", {}), getattr(mod_ad, "obsp", {}), expected_rows=n_obs
        )
        self.n_obs = n_obs
        self.n_vars = int(len(mod_ad.var))
        self.modality = str(modality)


def resolve_mudata_view(adata, *, modality: str = "rna"):
    """Return ``adata`` unchanged for AnnData, or a row-aligned facade for duck-typed MuData."""
    mod_map = getattr(adata, "mod", None)
    if isinstance(mod_map, Mapping) and len(mod_map) > 0:
        return _MuDataView(adata, modality=modality)
    return adata


@dataclass(frozen=True)
class WeightedGeneProgrammes:
    """Lightweight ``DonorProgrammes``-compatible projection for weighted gene programs."""

    genes: np.ndarray
    weights: np.ndarray  # (n_programs, n_genes), L1-normalized positive weights
    feature_names: tuple[str, ...]
    center: np.ndarray | None = None
    median_total: float | None = None
    reference: np.ndarray | None = None
    reference_genes: np.ndarray | None = None
    allow_missing_genes: bool = True


@dataclass
class DRVIProgramSpec:
    """Normalized HDProVI DRVI gene-program bundle ready for ``Braidlet`` fitting."""

    feature_names: tuple[str, ...]
    source_kind: str  # "consensus_drvi" | "single_seed_split_effects"
    score_source: str  # "usage" | "raw_counts" | "z"
    transform: str  # "log1p" | "none"
    scores: pd.DataFrame | None
    weighted_programmes: WeightedGeneProgrammes | None
    genes_df: pd.DataFrame
    programme_checks: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)


def _extract_top_positive_genes(
    series: pd.Series,
    *,
    top_n_genes: int,
    min_gene_score: float,
) -> pd.Series:
    """Return deduplicated, finite top-K genes with score > min_gene_score."""
    s = pd.to_numeric(series, errors="coerce")
    s = s[np.isfinite(s.to_numpy(dtype=np.float64, na_value=np.nan))]
    pos = s[s > float(min_gene_score)].sort_values(ascending=False, kind="mergesort")
    if len(pos) == 0:
        return pos
    pos = pos[~pd.Index(pos.index.astype(str)).duplicated(keep="first")]
    return pos.head(max(1, int(top_n_genes)))


def _build_weighted_programmes(
    gene_scores_df: pd.DataFrame,
    selected_cols: Sequence[str],
    *,
    top_n_genes: int,
    min_gene_score: float,
    require_nonempty: bool,
) -> tuple[pd.DataFrame, WeightedGeneProgrammes | None]:
    """Extract deduplicated top-K positive gene loadings and L1-normalized weights."""
    if float(min_gene_score) < 0.0:
        raise ValueError(f"min_gene_score must be >= 0.0; got {min_gene_score!r}.")
    genes_rows: list[dict[str, object]] = []
    prog_weight_maps: list[dict[str, float]] = []
    all_genes: list[str] = []

    col_str_map = {str(c): c for c in gene_scores_df.columns}
    for col in selected_cols:
        col_key = col_str_map[str(col)]
        top = _extract_top_positive_genes(
            gene_scores_df[col_key], top_n_genes=top_n_genes, min_gene_score=min_gene_score
        )
        if len(top) == 0:
            if require_nonempty:
                raise ValueError(
                    f"DRVI program {col!r} has no finite genes with score > {min_gene_score}; "
                    "cannot project onto raw counts."
                )
            prog_weight_maps.append({})
            continue
        tot = float(top.sum())
        w_map: dict[str, float] = {}
        for g_name, val in top.items():
            g_str = str(g_name)
            v_f = float(val)
            genes_rows.append({"feature": str(col), "gene": g_str, "loading": v_f})
            w_map[g_str] = v_f / tot if tot > 0.0 else 1.0 / len(top)
            all_genes.append(g_str)
        prog_weight_maps.append(w_map)

    genes_df = pd.DataFrame(genes_rows, columns=["feature", "gene", "loading"])
    if not require_nonempty:
        return genes_df, None

    uniq_genes = list(dict.fromkeys(all_genes))
    g_idx = {g: i for i, g in enumerate(uniq_genes)}
    w_mat = np.zeros((len(selected_cols), len(uniq_genes)), dtype=np.float64)
    for p_i, w_map in enumerate(prog_weight_maps):
        for g_str, wt in w_map.items():
            w_mat[p_i, g_idx[g_str]] = wt

    proj = WeightedGeneProgrammes(
        genes=np.asarray(uniq_genes, dtype=str),
        weights=w_mat,
        feature_names=tuple(str(c) for c in selected_cols),
        allow_missing_genes=True,
    )
    return genes_df, proj


def _adapt_consensus_drvi(
    drvi_output: Mapping[str, object],
    *,
    adata=None,
    score_source: str,
    transform: str,
    tiers: Sequence[str] | str | None,
    programs: Sequence[str] | None,
    top_n_genes: int,
    min_gene_score: float,
    batch_eta2_flag: float,
    library_corr_flag: float,
    max_sample_share_flag: float,
) -> DRVIProgramSpec:
    resolved_source = "raw_counts" if score_source == "auto" else score_source
    if resolved_source not in ("usage", "raw_counts"):
        raise ValueError(
            f"For consensus_drvi_programs() output, score_source must be 'auto', 'usage', "
            f"or 'raw_counts'; got {score_source!r}."
        )
    if transform not in ("log1p", "none"):
        raise ValueError(f"transform must be 'log1p' or 'none'; got {transform!r}.")

    programs_df = drvi_output["programs"]
    usage_df = drvi_output["usage"]
    gene_scores_df = drvi_output["gene_scores"]
    if not (
        isinstance(programs_df, pd.DataFrame)
        and isinstance(usage_df, pd.DataFrame)
        and isinstance(gene_scores_df, pd.DataFrame)
    ):
        raise TypeError(
            "consensus_drvi_programs() dict must contain DataFrames for "
            "'programs', 'usage', and 'gene_scores'."
        )

    sub_prog = programs_df.copy()
    sub_prog.index = pd.Index(sub_prog.index.astype(str))
    if not sub_prog.index.is_unique:
        raise ValueError("consensus_drvi_programs()['programs'].index contains duplicate names.")

    if programs is not None:
        req = [str(p) for p in programs]
        missing_p = [p for p in req if p not in sub_prog.index]
        if missing_p:
            raise KeyError(f"Requested DRVI programs not found: {missing_p}")
        sub_prog = sub_prog.loc[req]
    elif tiers is not None:
        tier_list = [str(tiers)] if isinstance(tiers, str) else [str(t) for t in tiers]
        if "tier" not in sub_prog.columns:
            raise KeyError("consensus_drvi_programs()['programs'] is missing 'tier' column")
        sub_prog = sub_prog[sub_prog["tier"].astype(str).isin(tier_list)]

    if sub_prog.empty:
        counts_by_tier = (
            programs_df["tier"].astype(str).value_counts().to_dict()
            if "tier" in programs_df.columns
            else {}
        )
        raise ValueError(
            f"No HDProVI DRVI programs remain after filtering (tiers={tiers!r}, "
            f"programs={programs!r}; available tier counts: {counts_by_tier})."
        )

    selected = [str(x) for x in sub_prog.index.tolist()]
    genes_df, weighted_proj = _build_weighted_programmes(
        gene_scores_df,
        selected,
        top_n_genes=top_n_genes,
        min_gene_score=min_gene_score,
        require_nonempty=(resolved_source == "raw_counts"),
    )

    scores_out: pd.DataFrame | None = None
    if resolved_source == "usage":
        extra_msg = (
            " Applying transform='log1p' to already log-scale knockout usages (nats) applies a "
            "second concave compression that reduces activity share relative to composition; pass "
            "transform='none' to preserve linear nat scale."
            if transform == "log1p"
            else ""
        )
        warnings.warn(
            "Using score_source='usage' decomposes HDProVI neural posterior knockout usages "
            "subject to hierarchical KL shrinkage on sample effects, encoder denoising of "
            "within-donor variance, and cross-donor training dependence; treat p-values and "
            "intervals as exploratory, or use score_source='raw_counts' (default) for formal "
            f"donor-level count-space inference.{extra_msg}",
            UserWarning,
            stacklevel=3,
        )
        u_col_map = {str(c): c for c in usage_df.columns}
        missing_u = [p for p in selected if p not in u_col_map]
        if missing_u:
            raise KeyError(f"Selected DRVI programs missing from usage table: {missing_u}")
        u_sub = usage_df[[u_col_map[p] for p in selected]].copy()
        u_sub.columns = selected
        u_idx = pd.Index(u_sub.index.astype(str))
        if not u_idx.is_unique:
            raise ValueError(
                "consensus_drvi_programs()['usage'].index contains duplicate cell barcodes."
            )
        if adata is not None:
            obs_idx = pd.Index(adata.obs_names.astype(str))
            if not obs_idx.is_unique:
                raise ValueError("adata.obs_names contains duplicate cell barcodes.")
            if not obs_idx.equals(u_idx):
                missing_cells = obs_idx.difference(u_idx)
                if len(missing_cells) > 0:
                    sample_miss = missing_cells[:3].tolist()
                    raise KeyError(
                        f"{len(missing_cells)} cells in adata.obs_names are missing from "
                        f"consensus_drvi_programs()['usage'].index (e.g. {sample_miss})"
                    )
                u_sub.index = u_idx
                u_sub = u_sub.reindex(obs_idx)
                u_sub.index = adata.obs_names
        arr = u_sub.to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("consensus_drvi_programs()['usage'] contains NaN or infinite values")
        if transform == "log1p":
            min_val = float(arr.min()) if arr.size else 0.0
            if min_val < -1e-6:
                raise ValueError(
                    f"consensus_drvi_programs()['usage'] contains negative values "
                    f"(min={min_val:.4g}); transform='log1p' requires non-negative usages."
                )
            arr = np.log1p(np.maximum(arr, 0.0))
        scores_out = pd.DataFrame(arr, index=u_sub.index, columns=selected)

    checks = sub_prog.copy()
    checks.insert(0, "programme", selected)
    if "mean_usage_corr" in checks.columns and "seed_fraction" in checks.columns:
        repro = pd.to_numeric(checks["mean_usage_corr"], errors="coerce")
        fallback = pd.to_numeric(checks["seed_fraction"], errors="coerce")
        checks["reproducibility"] = repro.where(repro.notna(), fallback)
    elif "seed_fraction" in checks.columns:
        checks["reproducibility"] = pd.to_numeric(checks["seed_fraction"], errors="coerce")
    else:
        checks["reproducibility"] = np.nan

    lib_r = (
        pd.to_numeric(checks["library_corr"], errors="coerce")
        if "library_corr" in checks.columns
        else pd.Series(np.nan, index=checks.index)
    )
    b_eta = (
        pd.to_numeric(checks["batch_eta2"], errors="coerce")
        if "batch_eta2" in checks.columns
        else pd.Series(np.nan, index=checks.index)
    )
    m_share = (
        pd.to_numeric(checks["max_sample_share"], errors="coerce")
        if "max_sample_share" in checks.columns
        else pd.Series(np.nan, index=checks.index)
    )
    checks["technical_checked"] = (b_eta.notna() | lib_r.notna() | m_share.notna()).to_numpy(
        dtype=bool
    )
    checks["technical_flag"] = (
        (b_eta >= float(batch_eta2_flag)).fillna(False)
        | (lib_r.abs() >= float(library_corr_flag)).fillna(False)
        | (m_share >= float(max_sample_share_flag)).fillna(False)
    ).to_numpy(dtype=bool)
    checks = checks.reset_index(drop=True)

    diag = {
        "source_model": "hdprovi_drvi",
        "source_kind": "consensus_drvi",
        "score_source": resolved_source,
        "transform": transform if resolved_source == "usage" else "none",
        "n_programs_input": int(len(programs_df)),
        "n_programs_selected": int(len(selected)),
        "n_technical_checked": int(checks["technical_checked"].sum()),
        "n_technical_flagged": int(checks["technical_flag"].sum()),
        "technical_thresholds": {
            "batch_eta2_flag": float(batch_eta2_flag),
            "library_corr_flag": float(library_corr_flag),
            "max_sample_share_flag": float(max_sample_share_flag),
        },
        "posterior_caveat": resolved_source == "usage",
    }
    if "summary" in drvi_output and isinstance(drvi_output["summary"], Mapping):
        diag["hdprovi_summary"] = _json_safe(dict(drvi_output["summary"]))

    return DRVIProgramSpec(
        feature_names=tuple(selected),
        source_kind="consensus_drvi",
        score_source=resolved_source,
        transform=transform if resolved_source == "usage" else "none",
        scores=scores_out,
        weighted_programmes=weighted_proj,
        genes_df=genes_df,
        programme_checks=checks,
        diagnostics=diag,
    )


def _adapt_single_seed_split_effects(
    drvi_output: Mapping[str, object],
    *,
    adata=None,
    score_source: str,
    programs: Sequence[str] | None,
    hide_vanished: bool,
    top_n_genes: int,
    min_gene_score: float,
    z_obsm_key: str,
) -> DRVIProgramSpec:
    resolved_source = "raw_counts" if score_source == "auto" else score_source
    if resolved_source == "usage":
        raise ValueError(
            "Single-seed get_split_effects() output does not contain per-cell knockout usages. "
            "Pass score_source='raw_counts' (recommended), score_source='z' (with X_hdprovi_z), "
            "or use multi-seed hdprovi.consensus_drvi_programs()."
        )
    if resolved_source not in ("raw_counts", "z"):
        raise ValueError(
            f"For single-seed get_split_effects() output, score_source must be 'auto', "
            f"'raw_counts', or 'z'; got {score_source!r}."
        )
    if float(min_gene_score) < 0.0:
        raise ValueError(f"min_gene_score must be >= 0.0; got {min_gene_score!r}.")

    stats_df = drvi_output["stats"]
    scores_df = drvi_output["scores"]
    if not (isinstance(stats_df, pd.DataFrame) and isinstance(scores_df, pd.DataFrame)):
        raise TypeError(
            "get_split_effects() dict must contain DataFrames for 'stats' and 'scores'."
        )

    st = stats_df.copy()
    if hide_vanished:
        if "vanished" in st.columns:
            st = st[~_coerce_bool_series(st["vanished"])]
        if "max" in st.columns and "min" in st.columns:
            z_span = pd.to_numeric(st["max"], errors="coerce") - pd.to_numeric(
                st["min"], errors="coerce"
            )
            st = st[~(z_span.notna() & (z_span <= 1e-6))]
    if st.empty:
        raise ValueError("All single-seed DRVI splits were flagged vanished or collapsed.")

    if resolved_source == "raw_counts":
        title_idx = st.set_index(st["title"].astype(str)) if "title" in st.columns else None
        active_titles = set(title_idx.index.tolist()) if title_idx is not None else None
        avail_cols = [str(c) for c in scores_df.columns]
        if active_titles is not None:
            filtered_cols: list[str] = []
            for c in avail_cols:
                is_dir = len(c) > 1 and c[-1] in ("+", "-")
                base = c[:-1] if is_dir else c
                if base not in active_titles:
                    continue
                if hide_vanished and is_dir and title_idx is not None:
                    row = title_idx.loc[base]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    dir_col = (
                        "vanished_positive_direction"
                        if c[-1] == "+"
                        else "vanished_negative_direction"
                    )
                    if dir_col in row.index:
                        val_v = bool(_coerce_bool_series(pd.Series([row[dir_col]])).iloc[0])
                        if val_v:
                            continue
                filtered_cols.append(c)
            avail_cols = filtered_cols

        dropped_empty: list[str] = []
        if programs is not None:
            req = [str(p) for p in programs]
            missing_p = [p for p in req if p not in avail_cols]
            if missing_p:
                raise KeyError(f"Requested single-seed DRVI split programs not found: {missing_p}")
            selected = req
        else:
            col_str_map = {str(c): c for c in scores_df.columns}
            selected = []
            for c in avail_cols:
                top_c = _extract_top_positive_genes(
                    scores_df[col_str_map[c]],
                    top_n_genes=top_n_genes,
                    min_gene_score=min_gene_score,
                )
                if len(top_c) > 0:
                    selected.append(c)
                else:
                    dropped_empty.append(c)
            if dropped_empty:
                warnings.warn(
                    f"Skipping {len(dropped_empty)} empty single-seed DRVI split pole(s) with "
                    f"no genes > {min_gene_score}: {dropped_empty[:5]}.",
                    UserWarning,
                    stacklevel=3,
                )
        if not selected:
            raise ValueError("No active directional split score columns remain after filtering.")

        genes_df, weighted_proj = _build_weighted_programmes(
            scores_df,
            selected,
            top_n_genes=top_n_genes,
            min_gene_score=min_gene_score,
            require_nonempty=True,
        )
        check_rows = []
        for col in selected:
            base = col[:-1] if (len(col) > 1 and col[-1] in ("+", "-")) else col
            direction = col[-1] if (len(col) > 1 and col[-1] in ("+", "-")) else ""
            rec: dict[str, object] = {"programme": col, "title": base, "direction": direction}
            if title_idx is not None and base in title_idx.index:
                row = title_idx.loc[base]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                meta_keys = (
                    "original_dim_id",
                    "reconstruction_effect",
                    "donor_var_fraction",
                    "vanished",
                )
                for k_col in meta_keys:
                    if k_col in row.index:
                        rec[k_col] = row[k_col]
            rec["reproducibility"] = np.nan
            rec["technical_checked"] = False
            rec["technical_flag"] = False
            check_rows.append(rec)
        checks = pd.DataFrame(check_rows)
        return DRVIProgramSpec(
            feature_names=tuple(selected),
            source_kind="single_seed_split_effects",
            score_source="raw_counts",
            transform="none",
            scores=None,
            weighted_programmes=weighted_proj,
            genes_df=genes_df,
            programme_checks=checks,
            diagnostics={
                "source_model": "hdprovi_drvi",
                "source_kind": "single_seed_split_effects",
                "score_source": "raw_counts",
                "n_programs_selected": int(len(selected)),
                "dropped_empty_poles": dropped_empty,
                "posterior_caveat": False,
            },
        )

    # resolved_source == "z": raw single-seed X_hdprovi_z (warn on MoG offsets & caveats!)
    if adata is None or z_obsm_key not in adata.obsm:
        raise KeyError(
            f"score_source='z' requires adata with obsm[{z_obsm_key!r}] "
            "(run model.populate_adata(adata) first)."
        )
    warnings.warn(
        "Using single-seed raw HDProVI latent coordinates (X_hdprovi_z) can suffer from "
        "non-zero inactive offsets under HDProVI's mixture-of-Gaussians prior, decoder-silent "
        "phantom variance in inactive cell types, bipolar cancellation across +/- split poles, "
        "and seed-specific fragmentation. Prefer multi-seed consensus_drvi_programs() or "
        "score_source='raw_counts' for formal donor-level inference.",
        UserWarning,
        stacklevel=3,
    )
    if programs is not None:
        req = [str(p) for p in programs]
        st_idx = st.copy()
        st_idx["_title_str"] = st_idx["title"].astype(str)
        avail_set = set(st_idx["_title_str"].tolist())
        missing_p = [p for p in req if p not in avail_set]
        if missing_p:
            raise KeyError(f"Requested single-seed split titles not found: {missing_p}")
        st = (
            st_idx.drop_duplicates("_title_str", keep="first")
            .set_index("_title_str")
            .loc[req]
            .reset_index(drop=True)
        )

    dim_ids = st["original_dim_id"].to_numpy(dtype=np.int64)
    titles = [str(t) for t in st["title"].tolist()]
    if len(dim_ids) == 0:
        raise ValueError("No single-seed split dimensions selected.")
    z_mat = np.asarray(adata.obsm[z_obsm_key], dtype=np.float64)
    if z_mat.ndim != 2 or z_mat.shape[0] != adata.n_obs:
        raise ValueError(
            f"obsm[{z_obsm_key!r}] shape {z_mat.shape} incompatible with adata.n_obs={adata.n_obs}."
        )
    if int(dim_ids.min()) < 0 or int(dim_ids.max()) >= z_mat.shape[1]:
        raise ValueError(
            f"Split original_dim_id range [{int(dim_ids.min())}, {int(dim_ids.max())}] "
            f"out of bounds for obsm[{z_obsm_key!r}] with {z_mat.shape[1]} columns."
        )
    z_sel = z_mat[:, dim_ids]
    if not np.isfinite(z_sel).all():
        raise ValueError(f"obsm[{z_obsm_key!r}] contains NaN or infinite values.")
    scores_out = pd.DataFrame(z_sel, index=adata.obs_names, columns=titles)

    # Map directional '+' (positive loading) and '-' (negative loading) gene scores to each split,
    # deduplicating genes present on both poles by dominant magnitude.
    col_str_map = {str(c): c for c in scores_df.columns}
    g_rows: list[dict[str, object]] = []
    for t_nm in titles:
        has_pos = f"{t_nm}+" in col_str_map
        has_neg = f"{t_nm}-" in col_str_map
        if has_pos or has_neg:
            k_pole = (
                max(1, int(top_n_genes) // 2) if (has_pos and has_neg) else max(1, int(top_n_genes))
            )
            best_gene: dict[str, float] = {}
            for suffix, sign in (("+", 1.0), ("-", -1.0)):
                cname = f"{t_nm}{suffix}"
                if cname not in col_str_map:
                    continue
                top = _extract_top_positive_genes(
                    scores_df[col_str_map[cname]],
                    top_n_genes=k_pole,
                    min_gene_score=min_gene_score,
                )
                for g_nm, val in top.items():
                    g_s = str(g_nm)
                    signed_v = sign * float(val)
                    if g_s not in best_gene or abs(signed_v) > abs(best_gene[g_s]):
                        best_gene[g_s] = signed_v
            for g_s, signed_v in best_gene.items():
                g_rows.append({"feature": t_nm, "gene": g_s, "loading": signed_v})
        elif t_nm in col_str_map:
            top = _extract_top_positive_genes(
                scores_df[col_str_map[t_nm]],
                top_n_genes=top_n_genes,
                min_gene_score=min_gene_score,
            )
            for g_nm, val in top.items():
                g_rows.append({"feature": t_nm, "gene": str(g_nm), "loading": float(val)})
    genes_df = pd.DataFrame(g_rows, columns=["feature", "gene", "loading"])

    checks = st.copy().reset_index(drop=True)
    checks.insert(0, "programme", titles)
    checks["reproducibility"] = np.nan
    checks["technical_checked"] = False
    checks["technical_flag"] = False

    return DRVIProgramSpec(
        feature_names=tuple(titles),
        source_kind="single_seed_split_effects",
        score_source="z",
        transform="none",
        scores=scores_out,
        weighted_programmes=None,
        genes_df=genes_df,
        programme_checks=checks,
        diagnostics={
            "source_model": "hdprovi_drvi",
            "source_kind": "single_seed_split_effects",
            "score_source": "z",
            "z_obsm_key": str(z_obsm_key),
            "n_programs_selected": int(len(titles)),
            "posterior_caveat": True,
        },
    )


def adapt_hdprovi_drvi(
    drvi_output: Mapping[str, object],
    *,
    adata=None,
    score_source: str = "auto",
    transform: str = "log1p",
    tiers: Sequence[str] | str | None = ("reproducible",),
    programs: Sequence[str] | None = None,
    hide_vanished: bool = True,
    top_n_genes: int = 50,
    min_gene_score: float = 0.0,
    z_obsm_key: str = "X_hdprovi_z",
    modality: str = "rna",
    batch_eta2_flag: float = 0.25,
    library_corr_flag: float = 0.50,
    max_sample_share_flag: float = 0.80,
) -> DRVIProgramSpec:
    """Adapt an HDProVI DRVI output dict into a ``DRVIProgramSpec`` for ``braidlet``.

    Accepts either:
      - Multi-seed ``hdprovi.consensus_drvi_programs()`` dict (keys ``programs``,
        ``usage``, ``gene_scores``), or
      - Single-seed ``HDProVI.get_split_effects()`` dict (keys ``stats``,
        ``scores``, ``top_genes``).

    With ``score_source="auto"``, both inputs default to ``"raw_counts"`` (count-space
    L1-normalized projection of learned positive gene scores for formal donor-level
    inference). Pass ``score_source="usage"`` (consensus) or ``score_source="z"``
    (single-seed) to decompose neural posterior coordinates directly with an explicit
    warning.
    """
    if not isinstance(drvi_output, Mapping):
        raise TypeError(
            "drvi_output must be a dict returned by hdprovi.consensus_drvi_programs() "
            "or HDProVI.get_split_effects()."
        )
    ad_view = None if adata is None else resolve_mudata_view(adata, modality=modality)
    keys = set(drvi_output.keys())
    if {"programs", "usage", "gene_scores"}.issubset(keys):
        return _adapt_consensus_drvi(
            drvi_output,
            adata=ad_view,
            score_source=score_source,
            transform=transform,
            tiers=tiers,
            programs=programs,
            top_n_genes=top_n_genes,
            min_gene_score=min_gene_score,
            batch_eta2_flag=batch_eta2_flag,
            library_corr_flag=library_corr_flag,
            max_sample_share_flag=max_sample_share_flag,
        )
    if {"stats", "scores", "top_genes"}.issubset(keys):
        return _adapt_single_seed_split_effects(
            drvi_output,
            adata=ad_view,
            score_source=score_source,
            programs=programs,
            hide_vanished=hide_vanished,
            top_n_genes=top_n_genes,
            min_gene_score=min_gene_score,
            z_obsm_key=z_obsm_key,
        )
    raise ValueError(
        "Unrecognized HDProVI DRVI dict schema. Expected either consensus_drvi_programs() "
        "keys {'programs', 'usage', 'gene_scores'} or get_split_effects() keys "
        "{'stats', 'scores', 'top_genes'}; got keys "
        f"{sorted(str(k) for k in keys)}."
    )
