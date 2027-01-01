"""Unified v1.0 public API: ``bl.fit()`` and the ``Braidlet`` model container."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ._audit import (
    AUDIT_CHUNK_SIZE,
    AnnotationAuditResult,
    annotate_telescoping_qc,
    annotation_audit,
)
from ._bridge import BridgeResult, run_bridge
from ._hdprovi import _json_safe, adapt_hdprovi_drvi, resolve_mudata_view
from ._model import (
    ActivityTreeFit,
    TLNTreeFit,
    TreeContrastResult,
    aggregate_tier_posteriors,
    fit_stratum_variance_batch,
    fit_tree_contrast,
)
from ._stream import (
    CellTypeTree,
    SufficientStats,
    stream_from_anndata,
    stream_from_scores,
)


def _genes_df_from_gene_sets(gene_sets: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    rows = [
        {"feature": str(name), "gene": str(g), "loading": 1.0}
        for name, gl in gene_sets.items()
        for g in gl
    ]
    return pd.DataFrame(rows, columns=["feature", "gene", "loading"])


def _genes_df_from_programmes(prog) -> pd.DataFrame | None:
    if prog is None or getattr(prog, "loadings", None) is None:
        return None
    loadings = np.asarray(prog.loadings, dtype=np.float64)
    gnames = [str(g) for g in prog.genes]
    pnames = [f"P{i + 1}" for i in range(loadings.shape[0])]
    rows = []
    for p_i, p_nm in enumerate(pnames):
        order = np.argsort(np.abs(loadings[p_i]))[::-1][:50]
        for g_i in order:
            rows.append(
                {
                    "feature": p_nm,
                    "gene": gnames[int(g_i)],
                    "loading": float(loadings[p_i, int(g_i)]),
                }
            )
    return pd.DataFrame(rows, columns=["feature", "gene", "loading"])


class Braidlet:
    """Unified cell-level Tree-Structured Bilinear Hierarchical Mixed Model.

    Constructed via :func:`braidlet.fit`, :meth:`Braidlet.from_h5ad`,
    :meth:`Braidlet.from_hdprovi_drvi`, :meth:`Braidlet.from_scores`, or restored
    offline via :meth:`Braidlet.load`.

    Holds immutable cell-level sufficient statistics (extract-and-detach: never pins
    an ``AnnData``, ``MuData``, or ``backed='r'`` HDF5 handle in RAM) and exposes one
    consistent interface for multi-tier variance partitioning, zero-leakage contrasts,
    bottom-up branch decomposition, donor coordinates, chunked annotation audits, and
    DE/DA/Milo/HDProVI bridging.
    """

    def __init__(
        self,
        stats: SufficientStats,
        *,
        donor_key: str = "donor",
        sample_key: str | None = None,
        identity_key: str | Sequence[str] = "identity",
        batch_key: str | None = None,
        genes: pd.DataFrame | None = None,
        programmes=None,
        programme_checks: pd.DataFrame | None = None,
        audit: AnnotationAuditResult | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.stats = stats
        self.donor_key = str(donor_key)
        self.sample_key = None if sample_key is None else str(sample_key)
        self.identity_key: str | tuple[str, ...] = (
            str(identity_key)
            if isinstance(identity_key, str)
            else tuple(str(x) for x in identity_key)
        )
        self.batch_key = None if batch_key is None else str(batch_key)
        self.genes = genes
        self.programmes = programmes
        self.programme_checks = programme_checks
        self.audit = audit
        self.metadata: dict = {} if metadata is None else dict(metadata)

        self._last_variance: pd.DataFrame | None = None
        self._last_tln: TLNTreeFit | None = None
        self._last_act: dict[int, ActivityTreeFit] | None = None
        self._contrasts: dict[str, TreeContrastResult] = {}
        self._last_contrast: TreeContrastResult | None = None
        self._last_bridge: BridgeResult | None = None

    @property
    def tree(self) -> CellTypeTree:
        """Cell-type hierarchy (``CellTypeTree``)."""
        return self.stats.tree

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Names of the fitted biological programmes / gene sets / features."""
        return tuple(str(x) for x in self.stats.feature_names)

    @property
    def n_donors(self) -> int:
        return self.stats.n_donors

    @property
    def n_samples(self) -> int:
        return self.stats.n_samples

    @property
    def is_longitudinal(self) -> bool:
        return self.stats.is_longitudinal

    def __repr__(self) -> str:
        tiers = " -> ".join(f"{t}({len(self.tree.tier_nodes[t])})" for t in self.tree.tier_names)
        return (
            f"Braidlet(donors={self.n_donors}, samples={self.n_samples}, "
            f"features={len(self.feature_names)}, tree=[{tiers}])"
        )

    # Constructors -------------------------------------------------------------
    @classmethod
    def from_h5ad(
        cls,
        adata_or_path,
        donor_key: str,
        identity_key: str | Sequence[str],
        *,
        identity_tree: Mapping[str, str] | None = None,
        sample_key: str | None = None,
        batch_key: str | None = None,
        gene_sets: Mapping[str, Sequence[str]] | Path | str | None = None,
        programmes=None,
        drvi: Mapping[str, object] | None = None,
        drvi_score_source: str = "auto",
        drvi_transform: str = "log1p",
        drvi_tiers: Sequence[str] | str | None = ("reproducible",),
        drvi_programs: Sequence[str] | None = None,
        drvi_hide_vanished: bool = True,
        drvi_top_n_genes: int = 50,
        drvi_min_gene_score: float = 0.0,
        drvi_z_obsm_key: str = "X_hdprovi_z",
        scores_obsm: str | None = None,
        scores_obs: str | Sequence[str] | None = None,
        genes: Sequence[str] | None = None,
        feature_names: Sequence[str] | None = None,
        layer: str | None = None,
        use_raw: bool = False,
        normalized: bool = False,
        modality: str = "rna",
        gene_symbol_col: str | None = None,
        size_factors: str = "scran",
        meta_cols: Sequence[str] | str = "auto",
        on_collision: str = "error",
        missing_tokens: Sequence[str] | None = None,
        chunk_size: int = 8_192,
        n_genes_screen: int = 3_000,
        species: str = "auto",
        seed: int = 0,
        audit_probs_obsm: str | None = None,
        audit_conf_obs: Mapping[str, str] | None = None,
        audit_tier_probs_obsm: Mapping[str, str] | None = None,
        audit_connectivities_obsp: str | None = None,
        audit_exposure: str | None = None,
        audit_ref: str | None = None,
    ) -> Braidlet:
        """Fit a ``Braidlet`` model directly from an ``AnnData``, ``MuData``, or ``.h5ad`` path.

        Streams cells once (supporting ``backed='r'`` HDF5) into immutable sufficient
        statistics and immediately detaches the input object.

        Parameters
        ----------
        adata_or_path
            In-memory ``AnnData``, duck-typed ``MuData`` (resolved via ``modality``),
            or path to a ``.h5ad`` file opened in ``backed='r'`` mode.
        donor_key
            Column in ``obs`` identifying biological donors.
        identity_key
            Single cell-type column or ordered coarse-to-fine sequence of columns
            defining the cell-type hierarchy.
        drvi
            Optional dict returned by ``hdprovi.consensus_drvi_programs()`` or
            ``HDProVI.get_split_effects()``; delegates to :meth:`Braidlet.from_hdprovi_drvi`.
            For full DRVI QC threshold controls, call :meth:`Braidlet.from_hdprovi_drvi`
            directly.
        drvi_score_source
            ``"auto"`` (defaults to ``"raw_counts"`` for formal count-space inference),
            ``"raw_counts"``, ``"usage"`` (consensus only), or ``"z"`` (single-seed only).
        drvi_transform
            Transform applied when ``drvi_score_source="usage"`` (``"log1p"`` or ``"none"``).
        drvi_tiers
            Consensus DRVI reproducibility tiers to keep (default ``("reproducible",)``).
        drvi_programs
            Explicit list of DRVI program or split names to keep.
        drvi_hide_vanished
            Drop vanished/collapsed single-seed DRVI splits (default ``True``).
        drvi_top_n_genes
            Number of top positive genes extracted per DRVI program (default ``50``).
        drvi_min_gene_score
            Minimum gene-score cutoff for DRVI gene extraction (default ``0.0``).
        drvi_z_obsm_key
            ``obsm`` key holding single-seed latent coordinates when
            ``drvi_score_source="z"`` (default ``"X_hdprovi_z"``).
        modality
            Modality key extracted when ``adata_or_path`` is a duck-typed ``MuData``
            (default ``"rna"``).

        Returns
        -------
        Braidlet
            Detached fitted model container.
        """
        import anndata as ad

        if drvi is not None:
            conflict = [
                nm
                for nm, val in (
                    ("gene_sets", gene_sets),
                    ("programmes", programmes),
                    ("scores_obsm", scores_obsm),
                    ("scores_obs", scores_obs),
                    ("genes", genes),
                )
                if val is not None
            ]
            if conflict:
                raise ValueError(
                    f"Pass drvi=... alone without conflicting feature sources {conflict}."
                )
            return cls.from_hdprovi_drvi(
                adata_or_path,
                drvi,
                donor_key=donor_key,
                identity_key=identity_key,
                score_source=drvi_score_source,
                transform=drvi_transform,
                tiers=drvi_tiers,
                programs=drvi_programs,
                hide_vanished=drvi_hide_vanished,
                top_n_genes=drvi_top_n_genes,
                min_gene_score=drvi_min_gene_score,
                z_obsm_key=drvi_z_obsm_key,
                feature_names=feature_names,
                modality=modality,
                identity_tree=identity_tree,
                sample_key=sample_key,
                batch_key=batch_key,
                layer=layer,
                use_raw=use_raw,
                normalized=normalized,
                gene_symbol_col=gene_symbol_col,
                size_factors=size_factors,
                meta_cols=meta_cols,
                on_collision=on_collision,
                missing_tokens=missing_tokens,
                chunk_size=chunk_size,
                audit_probs_obsm=audit_probs_obsm,
                audit_conf_obs=audit_conf_obs,
                audit_tier_probs_obsm=audit_tier_probs_obsm,
                audit_connectivities_obsp=audit_connectivities_obsp,
                audit_exposure=audit_exposure,
                audit_ref=audit_ref,
            )

        opened_path = None
        if isinstance(adata_or_path, (str, Path)):
            opened_path = Path(adata_or_path)
            adata = ad.read_h5ad(opened_path, backed="r")
        else:
            adata = resolve_mudata_view(adata_or_path, modality=modality)

        try:
            gs_map: Mapping[str, Sequence[str]] | None = None
            if isinstance(gene_sets, (str, Path)):
                from .donor import read_gmt

                gs_map = read_gmt(gene_sets)
            elif gene_sets is not None:
                gs_map = gene_sets

            prog_obj = None
            prog_genes_df = None
            prog_checks_df = None

            # Stage-1 decoupled programme discovery when requested explicitly ("auto" or int)
            # or when no explicit feature source (gene_sets/scores_obsm/scores_obs/genes) is given.
            no_explicit_source = (
                gs_map is None
                and scores_obsm is None
                and scores_obs is None
                and genes is None
                and programmes is None
            )
            if no_explicit_source:
                programmes = "auto"

            if isinstance(programmes, (str, int)):
                from ._core import resolve_matrix
                from .donor import discover_programmes

                n_p = programmes if isinstance(programmes, str) else int(programmes)
                # Use coarsest tier for Stage-1 discovery if multi-column identity_key is provided.
                id_for_disc = (
                    identity_key if isinstance(identity_key, str) else list(identity_key)[0]
                )
                x_disc, g_disc = resolve_matrix(
                    adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
                )
                obs_d = adata.obs
                s_col = donor_key if sample_key is None else sample_key
                id_vals_disc = obs_d[id_for_disc].astype(str).to_numpy()
                if isinstance(identity_key, str) and identity_tree is not None:
                    id_vals_disc = np.asarray(
                        [str(identity_tree.get(v, v)) for v in id_vals_disc], dtype=str
                    )
                subj_map = None
                if sample_key is not None:
                    s_series = obs_d[s_col].astype(str)
                    d_series = obs_d[donor_key].astype(str)
                    subj_map = (
                        pd.DataFrame({"_s": s_series.to_numpy(), "_d": d_series.to_numpy()})
                        .drop_duplicates("_s")
                        .set_index("_s")["_d"]
                        .to_dict()
                    )
                disc = discover_programmes(
                    x_disc,
                    g_disc,
                    obs_d[s_col].astype(str).to_numpy(),
                    id_vals_disc,
                    subjects=subj_map,
                    n_programmes=n_p,
                    n_genes=n_genes_screen,
                    species=species,
                    size_factors=size_factors,
                    available_case=True,
                    screen_in_folds=True,
                    seed=seed,
                )
                prog_obj = disc.programmes
                prog_genes_df = _genes_df_from_programmes(prog_obj)
                prog_checks_df = disc.technical.copy() if disc.technical is not None else None
                if prog_checks_df is not None and len(disc.reproducibility) == len(prog_checks_df):
                    prog_checks_df["reproducibility"] = np.asarray(disc.reproducibility, float)
            elif programmes is not None:
                prog_obj = programmes
                prog_genes_df = _genes_df_from_programmes(prog_obj)
            elif gs_map is not None:
                prog_genes_df = _genes_df_from_gene_sets(gs_map)

            if gs_map is None and genes is not None:
                gs_map = {str(g): [str(g)] for g in genes}

            # Ensure batch_key is preserved in sample_obs when explicit meta_cols list is given.
            mc_use: Sequence[str] | str = meta_cols
            if isinstance(meta_cols, (list, tuple)) and batch_key is not None:
                if batch_key not in meta_cols:
                    mc_use = (*meta_cols, batch_key)

            stream_kw: dict = {
                "identity_tree": identity_tree,
                "sample_key": sample_key,
                "gene_sets": gs_map,
                "programmes": prog_obj,
                "scores_obsm": scores_obsm,
                "scores_obs": scores_obs,
                "layer": layer,
                "use_raw": use_raw,
                "normalized": normalized,
                "modality": modality,
                "gene_symbol_col": gene_symbol_col,
                "size_factors": size_factors,
                "meta_cols": mc_use,
                "on_collision": on_collision,
                "chunk_size": chunk_size,
            }
            if missing_tokens is not None:
                stream_kw["missing_tokens"] = missing_tokens
            stats = stream_from_anndata(adata, donor_key, identity_key, **stream_kw)
            if feature_names is not None:
                fn_arr = np.asarray([str(x) for x in feature_names], dtype=str)
                if len(fn_arr) != stats.n_features:
                    raise ValueError(
                        f"feature_names has {len(fn_arr)} entries, expected {stats.n_features}"
                    )
                if len(set(fn_arr.tolist())) != len(fn_arr):
                    raise ValueError("feature_names must contain unique names.")
                stats = dataclasses.replace(stats, feature_names=fn_arr)

            model = cls(
                stats,
                donor_key=donor_key,
                sample_key=sample_key,
                identity_key=identity_key,
                batch_key=batch_key,
                genes=prog_genes_df,
                programmes=prog_obj,
                programme_checks=prog_checks_df,
                metadata={
                    "source_path": str(opened_path) if opened_path is not None else None,
                    "on_collision": on_collision,
                    "size_factors": size_factors,
                    "modality": modality,
                },
            )

            # Optional in-pass chunked annotation audit before detaching AnnData!
            if any(
                x is not None
                for x in (
                    audit_probs_obsm,
                    audit_conf_obs,
                    audit_tier_probs_obsm,
                    audit_connectivities_obsp,
                )
            ):
                model.annotation_audit(
                    adata,
                    probs_obsm=audit_probs_obsm,
                    conf_obs=audit_conf_obs,
                    tier_probs_obsm=audit_tier_probs_obsm,
                    connectivities_obsp=audit_connectivities_obsp,
                    exposure=audit_exposure,
                    ref=audit_ref,
                    batch_key=batch_key,
                )
            return model
        finally:
            if opened_path is not None and getattr(adata, "file", None) is not None:
                adata.file.close()

    @classmethod
    def from_hdprovi_drvi(
        cls,
        adata_or_path,
        drvi_output: Mapping[str, object],
        donor_key: str,
        identity_key: str | Sequence[str],
        *,
        score_source: str = "auto",
        transform: str = "log1p",
        tiers: Sequence[str] | str | None = ("reproducible",),
        programs: Sequence[str] | None = None,
        hide_vanished: bool = True,
        top_n_genes: int = 50,
        min_gene_score: float = 0.0,
        z_obsm_key: str = "X_hdprovi_z",
        batch_eta2_flag: float = 0.25,
        library_corr_flag: float = 0.50,
        max_sample_share_flag: float = 0.80,
        feature_names: Sequence[str] | None = None,
        modality: str = "rna",
        identity_tree: Mapping[str, str] | None = None,
        sample_key: str | None = None,
        batch_key: str | None = None,
        layer: str | None = None,
        use_raw: bool = False,
        normalized: bool = False,
        gene_symbol_col: str | None = None,
        size_factors: str = "scran",
        meta_cols: Sequence[str] | str = "auto",
        on_collision: str = "error",
        missing_tokens: Sequence[str] | None = None,
        chunk_size: int = 8_192,
        audit_probs_obsm: str | None = None,
        audit_conf_obs: Mapping[str, str] | None = None,
        audit_tier_probs_obsm: Mapping[str, str] | None = None,
        audit_connectivities_obsp: str | None = None,
        audit_exposure: str | None = None,
        audit_ref: str | None = None,
    ) -> Braidlet:
        """Fit a ``Braidlet`` model from HDProVI DRVI split-additive RNA decoder outputs.

        Accepts either multi-seed ``hdprovi.consensus_drvi_programs()`` dicts or
        single-seed ``HDProVI.get_split_effects()`` dicts alongside an ``AnnData``,
        ``backed='r'`` ``.h5ad`` path, or duck-typed ``MuData`` object with zero
        dependency on ``hdprovi``, ``torch``, or ``mudata``.

        Parameters
        ----------
        adata_or_path
            In-memory ``AnnData``, duck-typed ``MuData`` (resolved via ``modality``),
            or path to a ``.h5ad`` file opened in ``backed='r'`` mode.
        drvi_output
            Dict returned by ``hdprovi.consensus_drvi_programs()`` or
            ``HDProVI.get_split_effects()``.
        donor_key
            Column in ``obs`` identifying biological donors.
        identity_key
            Single cell-type column or ordered coarse-to-fine sequence of columns.
        score_source
            ``"auto"`` (defaults to ``"raw_counts"`` for shrinkage-free formal
            donor-level inference), ``"raw_counts"``, ``"usage"`` (consensus knockout
            usages, opt-in with posterior caveat warning), or ``"z"`` (single-seed raw
            latent coordinates, opt-in with inactive-offset warning).
        transform
            Optional transform for ``score_source="usage"``: ``"log1p"`` or ``"none"``.
        tiers
            Consensus DRVI reproducibility tiers to keep (default ``("reproducible",)``);
            pass ``None`` to keep all tiers.
        programs
            Explicit list of DRVI program or split names to keep (overrides ``tiers``).
        hide_vanished
            Exclude vanished/collapsed single-seed DRVI splits and vanished directional
            poles (default ``True``).
        top_n_genes
            Maximum positive genes extracted per program (default ``50``).
        min_gene_score
            Minimum non-negative gene score required for inclusion (default ``0.0``).
        z_obsm_key
            ``obsm`` key storing single-seed latent coordinates when
            ``score_source="z"`` (default ``"X_hdprovi_z"``).
        batch_eta2_flag, library_corr_flag, max_sample_share_flag
            Thresholds used to flag technical-confounded consensus DRVI programs in
            ``model.programme_checks["technical_flag"]`` (defaults ``0.25``, ``0.50``,
            ``0.80``).
        feature_names
            Optional unique replacement names matching the selected program count.
        modality
            Modality key extracted when ``adata_or_path`` is a duck-typed ``MuData``
            (default ``"rna"``).

        Returns
        -------
        Braidlet
            Detached fitted model container with ``model.metadata["hdprovi_drvi"]``
            and ``model.programme_checks`` populated.
        """
        import anndata as ad

        opened_path = None
        if isinstance(adata_or_path, (str, Path)):
            opened_path = Path(adata_or_path)
            adata = ad.read_h5ad(opened_path, backed="r")
        else:
            adata = resolve_mudata_view(adata_or_path, modality=modality)

        try:
            spec = adapt_hdprovi_drvi(
                drvi_output,
                adata=adata,
                score_source=score_source,
                transform=transform,
                tiers=tiers,
                programs=programs,
                hide_vanished=hide_vanished,
                top_n_genes=top_n_genes,
                min_gene_score=min_gene_score,
                z_obsm_key=z_obsm_key,
                modality=modality,
                batch_eta2_flag=batch_eta2_flag,
                library_corr_flag=library_corr_flag,
                max_sample_share_flag=max_sample_share_flag,
            )

            mc_use: Sequence[str] | str = meta_cols
            if isinstance(meta_cols, (list, tuple)) and batch_key is not None:
                if batch_key not in meta_cols:
                    mc_use = (*meta_cols, batch_key)

            if spec.score_source == "raw_counts":
                if spec.weighted_programmes is None:
                    raise RuntimeError(
                        "Internal error: score_source='raw_counts' produced no weighted_programmes."
                    )
                stream_kw: dict = {
                    "identity_tree": identity_tree,
                    "sample_key": sample_key,
                    "programmes": spec.weighted_programmes,
                    "layer": layer,
                    "use_raw": use_raw,
                    "normalized": normalized,
                    "modality": modality,
                    "gene_symbol_col": gene_symbol_col,
                    "size_factors": size_factors,
                    "meta_cols": mc_use,
                    "on_collision": on_collision,
                    "chunk_size": chunk_size,
                }
                if missing_tokens is not None:
                    stream_kw["missing_tokens"] = missing_tokens
                stats = stream_from_anndata(adata, donor_key, identity_key, **stream_kw)
            else:
                if spec.scores is None:
                    raise RuntimeError(
                        f"Internal error: score_source={spec.score_source!r} produced no scores."
                    )
                sc_kw: dict = {
                    "identity_tree": identity_tree,
                    "sample_key": sample_key,
                    "feature_names": spec.feature_names,
                    "meta_cols": mc_use,
                    "on_collision": on_collision,
                    "chunk_size": chunk_size,
                }
                if missing_tokens is not None:
                    sc_kw["missing_tokens"] = missing_tokens
                stats = stream_from_scores(
                    spec.scores.to_numpy(dtype=np.float64),
                    adata.obs,
                    donor_key=donor_key,
                    identity_key=identity_key,
                    **sc_kw,
                )

            genes_df = spec.genes_df
            checks_df = spec.programme_checks
            weighted_prog = spec.weighted_programmes
            if feature_names is not None:
                fn_arr = np.asarray([str(x) for x in feature_names], dtype=str)
                if len(fn_arr) != stats.n_features:
                    raise ValueError(
                        f"feature_names has {len(fn_arr)} entries, expected {stats.n_features}"
                    )
                if len(set(fn_arr.tolist())) != len(fn_arr):
                    raise ValueError("feature_names must contain unique names.")
                rename_map = dict(zip(stats.feature_names.tolist(), fn_arr.tolist(), strict=True))
                stats = dataclasses.replace(stats, feature_names=fn_arr)
                if weighted_prog is not None:
                    weighted_prog = dataclasses.replace(
                        weighted_prog, feature_names=tuple(fn_arr.tolist())
                    )
                if genes_df is not None and not genes_df.empty:
                    genes_df = genes_df.copy()
                    genes_df["feature"] = (
                        genes_df["feature"].astype(str).map(lambda x: rename_map.get(x, x))
                    )
                if checks_df is not None and not checks_df.empty and "programme" in checks_df:
                    checks_df = checks_df.copy()
                    checks_df["programme"] = (
                        checks_df["programme"].astype(str).map(lambda x: rename_map.get(x, x))
                    )

            model = cls(
                stats,
                donor_key=donor_key,
                sample_key=sample_key,
                identity_key=identity_key,
                batch_key=batch_key,
                genes=genes_df,
                programmes=weighted_prog,
                programme_checks=checks_df,
                metadata={
                    "source_path": str(opened_path) if opened_path is not None else None,
                    "on_collision": on_collision,
                    "size_factors": size_factors if spec.score_source == "raw_counts" else "none",
                    "modality": modality,
                    "hdprovi_drvi": spec.diagnostics,
                },
            )
            if any(
                x is not None
                for x in (
                    audit_probs_obsm,
                    audit_conf_obs,
                    audit_tier_probs_obsm,
                    audit_connectivities_obsp,
                )
            ):
                model.annotation_audit(
                    adata,
                    probs_obsm=audit_probs_obsm,
                    conf_obs=audit_conf_obs,
                    tier_probs_obsm=audit_tier_probs_obsm,
                    connectivities_obsp=audit_connectivities_obsp,
                    exposure=audit_exposure,
                    ref=audit_ref,
                    batch_key=batch_key,
                )
            return model
        finally:
            if opened_path is not None and getattr(adata, "file", None) is not None:
                adata.file.close()

    @classmethod
    def from_scores(
        cls,
        scores: np.ndarray | pd.DataFrame,
        obs: pd.DataFrame,
        donor_key: str,
        identity_key: str | Sequence[str],
        *,
        identity_tree: Mapping[str, str] | None = None,
        sample_key: str | None = None,
        batch_key: str | None = None,
        feature_names: Sequence[str] | None = None,
        meta_cols: Sequence[str] | str = "auto",
        on_collision: str = "error",
        missing_tokens: Sequence[str] | None = None,
        genes: pd.DataFrame | None = None,
    ) -> Braidlet:
        """Fit a ``Braidlet`` model from pre-computed cell-by-feature scores and ``obs``."""
        if isinstance(scores, pd.DataFrame):
            if feature_names is None:
                feature_names = [str(c) for c in scores.columns]
            sc_arr = scores.to_numpy(dtype=np.float64)
        else:
            sc_arr = np.asarray(scores, dtype=np.float64)
        mc_use: Sequence[str] | str = meta_cols
        if isinstance(meta_cols, (list, tuple)) and batch_key is not None:
            if batch_key not in meta_cols:
                mc_use = (*meta_cols, batch_key)

        stats = stream_from_scores(
            sc_arr,
            obs,
            donor_key=donor_key,
            identity_key=identity_key,
            identity_tree=identity_tree,
            sample_key=sample_key,
            feature_names=feature_names,
            meta_cols=mc_use,
            on_collision=on_collision,
            missing_tokens=missing_tokens,
        )
        return cls(
            stats,
            donor_key=donor_key,
            sample_key=sample_key,
            identity_key=identity_key,
            batch_key=batch_key,
            genes=genes,
        )

    # Core Analytical Queries --------------------------------------------------
    def variance(
        self,
        *,
        by: str | None = None,
        tier: str | None = "all",
        batch_key: str | None = "__default__",
        batch_mode: str = "adjust",
        n_permutations: int = 199,
        max_exact_loo: int = 100,
        n_delete_d_folds: int = 50,
        seed: int = 0,
        n_jobs: int = 1,
    ) -> pd.DataFrame:
        """Multi-tier variance partitioning ``V_obs = C + A + I + Delta`` with jackknife CIs.

        Caches the TLN composition fit and LOO folds once across all features and tiers.
        When ``by`` names a categorical stratum column in ``sample_obs``, fits every
        stratum independently (zero cross-stratum shrinkage leakage). Pass ``n_jobs > 1``
        (or ``-1`` for all CPUs) to parallelize feature fits across spawned worker processes.
        """
        b_col = self.batch_key if batch_key == "__default__" else batch_key
        if b_col is not None and b_col not in self.stats.sample_obs.columns:
            b_col = None

        if by is None:
            vdf, tln_f, act_f = fit_stratum_variance_batch(
                self.stats,
                tier=tier,
                batch_col=b_col,
                batch_mode=batch_mode,
                n_permutations=n_permutations,
                max_exact_loo=max_exact_loo,
                n_delete_d_folds=n_delete_d_folds,
                seed=seed,
                n_jobs=n_jobs,
            )
            vdf.insert(0, "stratum", "all")
            self._last_variance = vdf
            self._last_tln = tln_f
            self._last_act = act_f
            return vdf

        if by not in self.stats.sample_obs.columns:
            raise KeyError(f"Stratum column {by!r} not in sample_obs")
        raw_s = self.stats.sample_obs[by]
        levels = sorted(raw_s.dropna().astype(str).unique().tolist())
        frames = []
        last_tln = None
        last_act = None
        for lvl in levels:
            mask = (~raw_s.isna()).to_numpy() & (raw_s.astype(str).to_numpy() == lvl)
            if int(mask.sum()) < 4:
                continue
            sub_st = self.stats.subset_samples(mask)
            v_sub, last_tln, last_act = fit_stratum_variance_batch(
                sub_st,
                tier=tier,
                batch_col=b_col,
                batch_mode=batch_mode,
                n_permutations=n_permutations,
                max_exact_loo=max_exact_loo,
                n_delete_d_folds=n_delete_d_folds,
                seed=seed,
                n_jobs=n_jobs,
            )
            v_sub.insert(0, "stratum", lvl)
            frames.append(v_sub)

        if not frames:
            out = pd.DataFrame(columns=["stratum", "feature", "tier", "observed"])
        else:
            out = pd.concat(frames, ignore_index=True)
        self._last_variance = out
        if last_tln is not None:
            self._last_tln = last_tln
            self._last_act = last_act
        return out

    def contrast(
        self,
        exposure: str | pd.Series,
        *,
        ref: str | None = None,
        contrast_groups: tuple[str, str] | None = None,
        covariates: Sequence[str] | pd.DataFrame | None = None,
        exposure_type: str = "auto",
        min_donors_per_arm: int = 3,
        n_permutations: int = 499,
        seed: int = 0,
    ) -> TreeContrastResult:
        """Zero-leakage donor-level contrast on adaptive frontier ``F`` + ``P::other``."""
        res = fit_tree_contrast(
            self.stats,
            exposure,
            reference=ref,
            contrast_groups=contrast_groups,
            covariates=covariates,
            exposure_type=exposure_type,
            min_donors_per_arm=min_donors_per_arm,
            n_permutations=n_permutations,
            seed=seed,
        )
        key = exposure if isinstance(exposure, str) else "__series__"
        self._contrasts[key] = res
        self._last_contrast = res
        return res

    def telescoping(
        self,
        exposure: str | pd.Series | None = None,
        *,
        ref: str | None = None,
        contrast_groups: tuple[str, str] | None = None,
        covariates: Sequence[str] | pd.DataFrame | None = None,
        audit: AnnotationAuditResult | bool | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Exact bottom-up multi-tier parent-to-child shift telescoping table."""
        if exposure is not None:
            con = self.contrast(
                exposure,
                ref=ref,
                contrast_groups=contrast_groups,
                covariates=covariates,
                **kwargs,
            )
        elif self._last_contrast is not None:
            con = self._last_contrast
        else:
            raise ValueError("Run m.contrast(exposure) or pass exposure=... to m.telescoping()")

        tele = con.telescoping.copy()
        aud_obj = (
            self.audit
            if audit is True
            else (audit if isinstance(audit, AnnotationAuditResult) else None)
        )
        if aud_obj is not None:
            tele = annotate_telescoping_qc(tele, con.celltypes, aud_obj)
        return tele

    def celltypes(
        self,
        exposure: str | pd.Series | None = None,
        *,
        tier: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Per-node composition and activity summary (from contrast if available, else baseline)."""
        if exposure is not None:
            con = self.contrast(exposure, **kwargs)
            df = con.celltypes.copy()
        elif self._last_contrast is not None:
            df = self._last_contrast.celltypes.copy()
        else:
            nc, ns, _, _ = self.stats.roll_up()
            means = self.stats.node_means(nc, ns)
            root_n = np.maximum(nc[:, self.tree.root].astype(np.float64), 1.0)
            rows = []
            node_tier_map: dict[int, str] = {}
            for tn in self.tree.tier_names:
                for nd in self.tree.tier_nodes[tn]:
                    node_tier_map.setdefault(int(nd), tn)
            for v in range(self.tree.n_nodes - 1):
                cnt_v = nc[:, v]
                p_v = float(np.mean(cnt_v / root_n))
                n_obs = int(np.sum(cnt_v > 0))
                for r_i, fn in enumerate(self.feature_names):
                    m_v = means[:, v, r_i]
                    rows.append(
                        {
                            "node": str(self.tree.node_names[v]),
                            "parent": str(self.tree.node_names[int(self.tree.parent[v])]),
                            "tier": node_tier_map.get(v, self.tree.tier_names[-1]),
                            "is_leaf": v < self.tree.n_leaves,
                            "feature": fn,
                            "n_cells_total": int(cnt_v.sum()),
                            "n_samples_obs": n_obs,
                            "mean_prop": p_v,
                            "mean_activity": float(np.nanmean(m_v))
                            if np.isfinite(m_v).any()
                            else np.nan,
                        }
                    )
            df = pd.DataFrame(rows)

        if tier is not None:
            if tier not in self.tree.tier_nodes:
                raise KeyError(f"tier {tier!r} not in {self.tree.tier_names}")
            keep_names = set(self.tree.node_names[self.tree.tier_nodes[tier]].tolist())
            df = df[df["node"].isin(keep_names)].reset_index(drop=True)
        return df

    def donors(self, *, tier: str | None = None) -> pd.DataFrame:
        """Per-sample / per-donor bulk, composition, and activity coordinates."""
        if self._last_tln is None or self._last_act is None:
            self.variance(
                tier=self.tree.tier_names[-1] if tier is None else tier,
                n_permutations=0,
                max_exact_loo=0,
                n_delete_d_folds=0,
            )
        assert self._last_tln is not None and self._last_act is not None
        t_use = self.tree.tier_names[-1] if tier is None else tier
        if t_use not in self.tree.tier_nodes:
            raise KeyError(f"tier {t_use!r} not in {self.tree.tier_names}")

        tln = self._last_tln
        s_n = self.stats.n_samples
        # Only align when cached fit matches full stats sample count
        if tln.pi_hat.shape[0] != s_n:
            self.variance(tier=t_use, n_permutations=0, max_exact_loo=0, n_delete_d_folds=0)
            assert self._last_tln is not None and self._last_act is not None
            tln = self._last_tln

        rows = []
        for r_i, fn in enumerate(self.feature_names):
            act = self._last_act[r_i]
            if t_use == self.tree.tier_names[-1]:
                pt, mt = tln.pi_hat, act.mu_hat
            else:
                pt, _, mt, _ = aggregate_tier_posteriors(
                    self.tree, tln, act.mu_hat, act.v_mu, self.tree.tier_nodes[t_use]
                )
            p_bar = pt.mean(axis=0)
            m_bar = mt.mean(axis=0)
            bulk = np.einsum("sl,sl->s", pt, mt)
            comp_c = (pt - p_bar[None, :]) @ m_bar
            act_c = (mt - m_bar[None, :]) @ p_bar
            for s_i in range(s_n):
                rec = {
                    "sample_id": str(self.stats.sample_ids[s_i]),
                    "donor_id": str(self.stats.donor_ids[s_i]),
                    "feature": fn,
                    "tier": t_use,
                    "bulk_hat": float(bulk[s_i]),
                    "composition_coord": float(comp_c[s_i]),
                    "activity_coord": float(act_c[s_i]),
                    "global_xi": float(act.xi_hat[s_i]),
                }
                for mc in self.stats.sample_obs.columns:
                    rec[mc] = self.stats.sample_obs.iloc[s_i][mc]
                rows.append(rec)
        return pd.DataFrame(rows)

    def annotation_audit(
        self,
        adata,
        *,
        probs_obsm: str | None = None,
        conf_obs: Mapping[str, str] | None = None,
        tier_probs_obsm: Mapping[str, str] | None = None,
        connectivities_obsp: str | None = None,
        exposure: str | None = None,
        ref: str | None = None,
        contrast_groups: tuple[str, str] | None = None,
        batch_key: str | None = "__default__",
        covariates: Sequence[str] = (),
        cell_scores: np.ndarray | None = None,
        chunk_size: int = AUDIT_CHUNK_SIZE,
    ) -> AnnotationAuditResult:
        """Detach-aware chunked 4-mode threshold-free annotation audit."""
        adata = resolve_mudata_view(adata, modality=str(self.metadata.get("modality", "rna")))
        obs = adata.obs
        # Map cell rows cleanly to leaf codes of self.tree.
        id_cols = (
            [self.identity_key] if isinstance(self.identity_key, str) else list(self.identity_key)
        )
        tmp_tree, lc = CellTypeTree.from_obs(
            obs,
            id_cols if len(id_cols) > 1 else id_cols[0],
            on_collision=self.metadata.get("on_collision", "error"),
        )
        # Re-index leaf codes to self.tree.leaf_names (guards against subset/reordered labels).
        leaf_idx_map = {str(nm): i for i, nm in enumerate(self.tree.leaf_names)}
        lc_mapped = np.array(
            [leaf_idx_map.get(str(tmp_tree.leaf_names[int(c)]), -1) for c in lc], dtype=np.int64
        )
        if (lc_mapped < 0).any():
            raise ValueError(
                "adata contains leaf labels absent from the fitted Braidlet tree; "
                "pass the matching AnnData used in bl.fit()."
            )

        probs_mat = adata.obsm[probs_obsm] if probs_obsm is not None else None
        tp_map = (
            {str(k): adata.obsm[v] for k, v in tier_probs_obsm.items()}
            if tier_probs_obsm is not None
            else None
        )
        conn = adata.obsp[connectivities_obsp] if connectivities_obsp is not None else None
        b_col = self.batch_key if batch_key == "__default__" else batch_key

        # Compute baseline node means from self.stats for analytical leakage bounds.
        nc, ns, _, _ = self.stats.roll_up()
        n_means = np.nanmean(self.stats.node_means(nc, ns), axis=0)

        res = annotation_audit(
            obs,
            self.tree,
            lc_mapped,
            self.donor_key,
            probs=probs_mat,
            conf_obs_keys=conf_obs,
            tier_probs_obsm=tp_map,
            connectivities=conn,
            cell_scores=cell_scores,
            feature_names=self.feature_names,
            node_means_ref=n_means,
            sample_key=self.sample_key,
            exposure_key=exposure,
            reference=ref,
            contrast_groups=contrast_groups,
            batch_key=b_col,
            covariate_keys=covariates,
            chunk_size=chunk_size,
        )
        self.audit = res
        return res

    def bridge(
        self,
        *,
        de=None,
        da=None,
        milo=None,
        milode=None,
        lemur=None,
        cell_identities=None,
        auto_adapt: bool = True,
        top_k: int = 30,
        fdr_cutoff: float = 0.05,
    ) -> BridgeResult:
        """Link this ``Braidlet`` model to external DE/DA/Milo/miloDE/LEMUR tables."""
        res = run_bridge(
            feature_names=self.feature_names,
            genes_df=self.genes,
            variance_df=self._last_variance,
            contrast_res=self._last_contrast,
            de=de,
            da=da,
            milo=milo,
            milode=milode,
            lemur=lemur,
            cell_identities=cell_identities,
            auto_adapt=auto_adapt,
            top_k=top_k,
            fdr_cutoff=fdr_cutoff,
        )
        self._last_bridge = res
        return res

    def summary(self) -> pd.DataFrame:
        """Concise feature-level summary combining variance decomposition & latest contrast."""
        vdf = self._last_variance
        if vdf is None:
            vdf = self.variance(
                tier=self.tree.tier_names[-1],
                n_permutations=0,
                max_exact_loo=0,
                n_delete_d_folds=0,
            )
        finest = self.tree.tier_names[-1]
        sub_v = vdf[vdf["tier"] == finest].copy() if "tier" in vdf.columns else vdf.copy()
        keep_cols = [
            c
            for c in (
                "stratum",
                "feature",
                "tier",
                "observed",
                "composition_share",
                "activity_share",
                "interaction_share",
                "delta_share",
                "delta_perm_p",
                "global_axis_selected",
            )
            if c in sub_v.columns
        ]
        out = sub_v[keep_cols].copy()
        if self._last_contrast is not None and not self._last_contrast.donor_split.empty:
            sp = self._last_contrast.donor_split[
                ["feature", "bulk_shift", "composition", "activity", "composition_p", "activity_p"]
            ].rename(
                columns={
                    "composition": "contrast_comp",
                    "activity": "contrast_act",
                    "composition_p": "contrast_comp_p",
                    "activity_p": "contrast_act_p",
                }
            )
            out = out.merge(sp, on="feature", how="left")
        return out.reset_index(drop=True)

    # Persistence (Extract-and-Detach Offline Save/Load) -----------------------
    def save(self, directory: str | Path) -> Path:
        """Save immutable sufficient statistics and cached model outputs to disk."""
        out = Path(directory)
        self.stats.save(out)
        meta = {
            "braidlet_api_version": "1.0.0",
            "donor_key": self.donor_key,
            "sample_key": self.sample_key,
            "identity_key": list(self.identity_key)
            if isinstance(self.identity_key, tuple)
            else self.identity_key,
            "batch_key": self.batch_key,
            "metadata": self.metadata,
        }
        (out / "braidlet_meta.json").write_text(
            json.dumps(_json_safe(meta), indent=2) + "\n", encoding="utf-8"
        )
        if self.genes is not None:
            self.genes.to_csv(out / "genes.csv", index=False)
        if self.programme_checks is not None:
            self.programme_checks.to_csv(out / "programme_checks.csv", index=False)
        if self._last_variance is not None:
            self._last_variance.to_csv(out / "variance.csv", index=False)
        if self._last_contrast is not None:
            self._last_contrast.donor_split.to_csv(out / "contrast_split.csv", index=False)
            self._last_contrast.celltypes.to_csv(out / "contrast_celltypes.csv", index=False)
            self._last_contrast.telescoping.to_csv(out / "contrast_telescoping.csv", index=False)
        return out

    @classmethod
    def load(cls, directory: str | Path) -> Braidlet:
        """Restore a detached ``Braidlet`` model for instant offline querying."""
        src = Path(directory)
        stats = SufficientStats.load(src)
        meta_path = src / "braidlet_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        genes_df = pd.read_csv(src / "genes.csv") if (src / "genes.csv").exists() else None
        checks_df = (
            pd.read_csv(src / "programme_checks.csv")
            if (src / "programme_checks.csv").exists()
            else None
        )
        m = cls(
            stats,
            donor_key=meta.get("donor_key", "donor"),
            sample_key=meta.get("sample_key"),
            identity_key=meta.get("identity_key", "identity"),
            batch_key=meta.get("batch_key"),
            genes=genes_df,
            programme_checks=checks_df,
            metadata=meta.get("metadata", {}),
        )
        if (src / "variance.csv").exists():
            m._last_variance = pd.read_csv(src / "variance.csv")
        return m


def fit(
    adata_or_path,
    donor_key: str,
    identity_key: str | Sequence[str],
    **kwargs,
) -> Braidlet:
    """Fit a ``Braidlet`` model directly from an ``AnnData``, ``MuData``, or ``.h5ad`` path.

    Parameters
    ----------
    adata_or_path
        In-memory ``AnnData``, duck-typed ``MuData``, or path to a ``.h5ad`` file.
    donor_key
        Column in ``obs`` identifying biological donors.
    identity_key
        Single cell-type column or ordered coarse-to-fine sequence of columns.
    **kwargs
        Forwarded to :meth:`Braidlet.from_h5ad` (including ``drvi=...``,
        ``drvi_score_source=...``, ``modality=...``, ``gene_sets=...``, and
        ``programmes=...``).

    Returns
    -------
    Braidlet
        Detached fitted model container.
    """
    return Braidlet.from_h5ad(adata_or_path, donor_key, identity_key, **kwargs)
