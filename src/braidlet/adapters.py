"""External DE, DA, Milo, miloDE, and LEMUR adapters + unified bridge."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pick(df: pd.DataFrame, explicit: str | None, candidates: tuple[str, ...], kind: str):
    if explicit is not None:
        if explicit not in df.columns:
            raise ValueError(f"Column {explicit!r} not found in {kind} table")
        return explicit
    return next((c for c in candidates if c in df.columns), None)


def _num(df: pd.DataFrame, col: str | None, default=np.nan):
    if col is None or col not in df.columns:
        return default
    return pd.to_numeric(df[col], errors="coerce")


def adapt_de_table(
    df: pd.DataFrame,
    *,
    identity_col: str | None = None,
    gene_col: str | None = None,
    log2fc_col: str | None = None,
    fdr_col: str | None = None,
    p_col: str | None = None,
    default_identity: str = "all",
) -> pd.DataFrame:
    """Adapt an external DE table (dreamlet, PyDESeq2/DESeq2, scanpy, edgeR) to braidlet schema."""
    de_gene_cands = ("gene", "names", "ID", "gene_symbol", "gene_id", "feature", "index")
    if (
        gene_col is None
        and not any(c in df.columns for c in de_gene_cands)
        and not isinstance(df.index, pd.RangeIndex)
    ):
        out = df.reset_index()
    elif df.index.name and gene_col is None and "gene" not in df.columns:
        out = df.reset_index()
    else:
        out = df
    g = _pick(out, gene_col, de_gene_cands, "DE")
    fc = _pick(
        out, log2fc_col, ("log2fc", "logFC", "log2FoldChange", "logfoldchanges", "beta"), "DE"
    )
    q = _pick(out, fdr_col, ("fdr", "adj.P.Val", "padj", "pvals_adj", "FDR", "qvalue"), "DE")
    pv = _pick(out, p_col, ("p", "P.Value", "pvalue", "pvals", "PValue"), "DE")
    ic = _pick(out, identity_col, ("identity", "assay", "cell_type", "cluster", "group"), "DE")
    if not (g and fc and q):
        raise ValueError("DE table must provide gene, log2fc, and fdr columns")
    q_s = _num(out, q)
    return pd.DataFrame(
        {
            "identity": out[ic].astype(str) if ic else default_identity,
            "gene": out[g].astype(str),
            "log2fc": _num(out, fc),
            "fdr": q_s,
            "p": _num(out, pv) if pv else q_s,
            "n_donors": _num(out, "n_donors", 0),
        }
    )


def adapt_da_table(
    df: pd.DataFrame,
    *,
    identity_col: str | None = None,
    shift_col: str | None = None,
    fdr_col: str | None = None,
    se_col: str | None = None,
    reference: str = "ref",
    comparison: str = "alt",
) -> pd.DataFrame:
    """Adapt an external DA table (crumblr, scCODA, propeller) to braidlet schema."""
    out = (
        df.reset_index()
        if (df.index.name and identity_col is None and "identity" not in df)
        else df
    )
    ic = _pick(out, identity_col, ("identity", "cell_type", "Cell Type", "cluster", "index"), "DA")
    sc = _pick(out, shift_col, ("clr_shift", "logFC", "Final Parameter", "effect", "beta"), "DA")
    qc = _pick(
        out, fdr_col, ("clr_fdr", "adj.P.Val", "FDR", "fdr", "padj", "Inclusion probability"), "DA"
    )
    sec = _pick(out, se_col, ("clr_se", "SE", "se", "std_err"), "DA")
    if not (ic and sc and qc):
        raise ValueError("DA table must provide identity, shift, and fdr columns")
    sh, se, q_raw = _num(out, sc), _num(out, sec), _num(out, qc)
    q_fdr = np.clip(1.0 - q_raw, 0.0, 1.0) if qc == "Inclusion probability" else q_raw
    ref_s = str(out["reference"].iloc[0]) if ("reference" in out and len(out)) else reference
    cmp_s = str(out["comparison"].iloc[0]) if ("comparison" in out and len(out)) else comparison
    return pd.DataFrame(
        {
            "identity": out[ic].astype(str),
            "reference": ref_s,
            "comparison": cmp_s,
            "mean_prop_ref": _num(out, "mean_prop_ref"),
            "mean_prop_alt": _num(out, "mean_prop_alt"),
            "prop_diff": _num(out, "prop_diff"),
            "clr_shift": sh,
            "clr_se": se,
            "clr_low": sh - 1.96 * se if sec else np.nan,
            "clr_high": sh + 1.96 * se if sec else np.nan,
            "clr_p": _num(out, "clr_p", q_fdr),
            "clr_fdr": q_fdr,
            "wilcoxon_p": _num(out, "wilcoxon_p"),
            "wilcoxon_fdr": _num(out, "wilcoxon_fdr"),
        }
    )


def adapt_milo_da(
    milo_obs,
    *,
    annotation_col: str = "nhood_annotation",
    logfc_col: str = "logFC",
    fdr_col: str = "SpatialFDR",
    frac_col: str = "nhood_annotation_frac",
    fdr_cutoff: float = 0.10,
    exclude_mixed: bool = True,
    min_annotation_frac: float = 0.5,
) -> pd.DataFrame:
    """Summarise pertpy/miloR neighborhood DA (`nhood_adata.obs`) to disjoint lineages."""
    if isinstance(milo_obs, pd.DataFrame):
        df = milo_obs.copy()
    elif isinstance(getattr(milo_obs, "mod", None), dict) and "milo" in milo_obs.mod:
        df = milo_obs.mod["milo"].obs.copy()
    elif hasattr(milo_obs, "obs"):
        df = milo_obs.obs.copy()
    else:
        df = pd.DataFrame(milo_obs).copy()
    for col in (annotation_col, logfc_col, fdr_col):
        if col not in df.columns:
            raise ValueError(f"Column {col!r} not found in Milo DA table")
    df[annotation_col] = df[annotation_col].astype(str)
    if exclude_mixed:
        df = df[df[annotation_col] != "Mixed"]
    if frac_col in df.columns:
        df = df[pd.to_numeric(df[frac_col], errors="coerce").fillna(0.0) >= min_annotation_frac]

    cols = [
        "identity",
        "n_nhoods",
        "n_nhoods_sig",
        "frac_nhoods_sig",
        "n_nhoods_up",
        "n_nhoods_down",
        "bidirectional_shift",
        "median_logfc",
        "mean_logfc",
        "max_abs_logfc",
        "min_spatial_fdr",
        "clr_shift",
        "clr_fdr",
        "wilcoxon_fdr",
        "prop_diff",
    ]
    rows = []
    for ident, sub in df.groupby(annotation_col, sort=True):
        lfc = pd.to_numeric(sub[logfc_col], errors="coerce").to_numpy(float)
        fdr = pd.to_numeric(sub[fdr_col], errors="coerce").to_numpy(float)
        ok = np.isfinite(lfc) & np.isfinite(fdr)
        if not ok.any():
            continue
        lfc, fdr = lfc[ok], fdr[ok]
        sig = fdr < fdr_cutoff
        n_up, n_dn = int((sig & (lfc > 0)).sum()), int((sig & (lfc < 0)).sum())
        med, mfdr = float(np.median(lfc)), float(np.min(fdr))
        rows.append(
            (
                str(ident),
                int(ok.sum()),
                int(sig.sum()),
                float(sig.mean()),
                n_up,
                n_dn,
                bool(n_up > 0 and n_dn > 0),
                med,
                float(np.mean(lfc)),
                float(np.max(np.abs(lfc))),
                mfdr,
                med,
                mfdr,
                np.nan,
                np.nan,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def adapt_milode(
    milode_df: pd.DataFrame,
    *,
    identity_col: str | None = None,
    nhood_col: str | None = None,
    gene_col: str | None = None,
    logfc_col: str | None = None,
    fdr_col: str | None = None,
    fdr_cutoff: float = 0.05,
) -> pd.DataFrame:
    """Summarise per-neighborhood miloDE results to (identity, gene) with uniformity metrics."""
    out = pd.DataFrame(milode_df).copy()
    if out.index.name and gene_col is None and "gene" not in out:
        out = out.reset_index()
    ic = _pick(
        out, identity_col, ("identity", "nhood_annotation", "cell_type", "cluster"), "miloDE"
    )
    nc = _pick(out, nhood_col, ("nhood", "nhood_id", "Nhood", "neighborhood"), "miloDE")
    gc = _pick(out, gene_col, ("gene", "ID", "gene_symbol", "names", "feature"), "miloDE")
    fc = _pick(out, logfc_col, ("logFC", "log2fc", "log2FoldChange", "beta"), "miloDE")
    qc = _pick(
        out,
        fdr_col,
        (
            "pval_corrected_across_nhoods",
            "pval_corrected_across_genes",
            "SpatialFDR",
            "fdr",
            "padj",
        ),
        "miloDE",
    )
    if not (ic and gc and fc and qc):
        raise ValueError(
            "miloDE table must provide identity, gene, logFC, and corrected p/FDR columns"
        )
    out["_ident"], out["_gene"] = out[ic].astype(str), out[gc].astype(str)
    out["_fc"], out["_fdr"] = _num(out, fc), _num(out, qc)
    out["_nh"] = out[nc].astype(str) if nc else np.arange(len(out)).astype(str)

    cols = [
        "identity",
        "gene",
        "n_nhoods_tested",
        "n_nhoods_de",
        "frac_nhoods_de",
        "uniform_de",
        "log2fc",
        "max_abs_log2fc",
        "fdr",
        "p",
        "n_donors",
    ]
    rows = []
    for (ident, gene), sub in out.groupby(["_ident", "_gene"], sort=True):
        sub_ok = sub[np.isfinite(sub["_fc"]) & np.isfinite(sub["_fdr"])]
        if sub_ok.empty:
            continue
        n_nh = int(sub_ok["_nh"].nunique())
        n_de = int(sub_ok.loc[sub_ok["_fdr"] < fdr_cutoff, "_nh"].nunique())
        frac = float(n_de / max(n_nh, 1))
        fcs, mfdr = sub_ok["_fc"].to_numpy(float), float(sub_ok["_fdr"].min())
        rows.append(
            (
                str(ident),
                str(gene),
                n_nh,
                n_de,
                frac,
                bool(frac >= 0.5),
                float(np.median(fcs)),
                float(np.max(np.abs(fcs))),
                mfdr,
                mfdr,
                0,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def adapt_lemur(
    lemur_df: pd.DataFrame,
    *,
    cell_identities: pd.Series | dict | None = None,
    identity_col: str | None = None,
    neighborhood_col: str = "neighborhood",
    gene_col: str | None = None,
    logfc_col: str | None = None,
    fdr_col: str | None = None,
    did_lfc_col: str | None = None,
    did_fdr_col: str | None = None,
    min_purity: float = 0.5,
    fdr_cutoff: float = 0.05,
    default_identity: str = "all",
) -> pd.DataFrame:
    """Adapt Bioconductor ``lemur::find_de_neighborhoods()`` output to braidlet DE/micro schema."""
    out = pd.DataFrame(lemur_df).copy()
    if out.index.name and gene_col is None and "name" not in out and "gene" not in out:
        out = out.reset_index()
    gc = _pick(out, gene_col, ("name", "gene", "gene_symbol", "ID", "feature"), "LEMUR")
    fc = _pick(out, logfc_col, ("lfc", "log2fc", "logFC", "beta"), "LEMUR")
    qc = _pick(out, fdr_col, ("adj_pval", "padj", "fdr", "FDR", "pval"), "LEMUR")
    ic = _pick(
        out,
        identity_col,
        ("identity", "lineage", "cell_type", "nhood_annotation", "cluster"),
        "LEMUR",
    )
    dlfc = _pick(out, did_lfc_col, ("did_lfc",), "LEMUR")
    dfdr = _pick(out, did_fdr_col, ("did_adj_pval", "did_pval"), "LEMUR")
    if not (gc and fc and qc):
        raise ValueError("LEMUR table must provide gene, lfc/log2fc, and adj_pval/fdr columns")

    id_map = (
        cell_identities.astype(str).to_dict()
        if isinstance(cell_identities, pd.Series)
        else (
            {str(k): str(v) for k, v in cell_identities.items()}
            if cell_identities is not None
            else None
        )
    )
    idents = []
    for _, row in out.iterrows():
        if ic is not None and pd.notna(row[ic]):
            idents.append(str(row[ic]))
        elif id_map is not None and neighborhood_col in out:
            raw = row[neighborhood_col]
            cells = (
                [c.strip() for c in raw.split(",") if c.strip()]
                if isinstance(raw, str)
                else (
                    [str(c) for c in raw]
                    if isinstance(raw, (list, tuple, np.ndarray, pd.Index))
                    else []
                )
            )
            mapped = [id_map[c] for c in cells if c in id_map]
            if mapped:
                vc = pd.Series(mapped).value_counts()
                idents.append(
                    str(vc.index[0]) if float(vc.iloc[0] / len(mapped)) >= min_purity else "Mixed"
                )
            else:
                idents.append(default_identity)
        else:
            idents.append(default_identity)

    out["_ident"], out["_gene"] = idents, out[gc].astype(str)
    out["_fc"], out["_fdr"] = _num(out, fc), _num(out, qc)
    out["_dlfc"], out["_dfdr"] = _num(out, dlfc), _num(out, dfdr)
    out = out[out["_ident"] != "Mixed"]

    cols = [
        "identity",
        "gene",
        "n_nhoods_tested",
        "n_nhoods_de",
        "frac_nhoods_de",
        "uniform_de",
        "localized_did_de",
        "log2fc",
        "max_abs_log2fc",
        "did_lfc",
        "did_fdr",
        "fdr",
        "p",
        "n_donors",
    ]
    rows = []
    for (ident, gene), sub in out.groupby(["_ident", "_gene"], sort=True):
        sub_ok = sub[np.isfinite(sub["_fc"]) & np.isfinite(sub["_fdr"])]
        if sub_ok.empty:
            continue
        n_nh = len(sub_ok)
        n_de = int((sub_ok["_fdr"] < fdr_cutoff).sum())
        frac = float(n_de / max(n_nh, 1))
        fcs, mfdr = sub_ok["_fc"].to_numpy(float), float(sub_ok["_fdr"].min())
        has_dfdr = np.isfinite(sub_ok["_dfdr"]).any()
        did_sig = bool(has_dfdr and float(np.nanmin(sub_ok["_dfdr"])) < fdr_cutoff)
        rows.append(
            (
                str(ident),
                str(gene),
                n_nh,
                n_de,
                frac,
                bool(frac >= 0.5 and not did_sig),
                did_sig,
                float(np.median(fcs)),
                float(np.max(np.abs(fcs))),
                float(np.nanmedian(sub_ok["_dlfc"]))
                if np.isfinite(sub_ok["_dlfc"]).any()
                else np.nan,
                float(np.nanmin(sub_ok["_dfdr"])) if has_dfdr else np.nan,
                mfdr,
                mfdr,
                0,
            )
        )
    return pd.DataFrame(rows, columns=cols)


def bridge_milo(
    analysis,
    milo_da_df: pd.DataFrame | None = None,
    milode_df: pd.DataFrame | None = None,
    *,
    milo_da: pd.DataFrame | None = None,
    milode: pd.DataFrame | None = None,
    top_k: int = 30,
    fdr_cutoff: float = 0.05,
) -> pd.DataFrame:
    """Dissect braidlet within-lineage activity into Milo sub-state DA vs uniform DE/LEMUR."""
    milo_da_df = milo_da if milo_da is not None else milo_da_df
    milode_df = milode if milode is not None else milode_df
    shift_map = (
        {
            (str(r["programme"]), str(r["identity"])): (float(r["shift"]), float(r["fdr"]))
            for _, r in analysis.contrast.shift.iterrows()
        }
        if (analysis.contrast is not None and len(analysis.contrast.shift))
        else {}
    )
    top_genes = {}
    if analysis.genes is not None and len(analysis.genes):
        for prog, sub in analysis.genes.groupby("programme", sort=False):
            top = sub.reindex(sub["loading"].abs().sort_values(ascending=False).index).head(top_k)
            top_genes[str(prog)] = set(top["gene"].astype(str))
    progs = list(top_genes) or analysis.components["programme"].astype(str).unique().tolist()
    idents: set[str] = set()
    for df in (analysis.reference, milo_da_df, milode_df):
        if df is not None and len(df):
            idents.update(df["identity"].astype(str))
    da_idx = None
    if milo_da_df is not None and len(milo_da_df):
        if milo_da_df["identity"].astype(str).duplicated().any():
            raise ValueError(
                "milo_da_df contains duplicate identity rows; filter to one contrast first"
            )
        da_idx = milo_da_df.assign(_i=milo_da_df["identity"].astype(str)).set_index("_i")

    cols = [
        "programme",
        "identity",
        "programme_shift",
        "programme_fdr",
        "milo_frac_nhoods_sig",
        "milo_n_up",
        "milo_n_down",
        "milo_bidirectional",
        "milode_mean_frac_nhoods_de",
        "milode_top_gene_de_frac",
        "activity_mechanism",
    ]
    rows = []
    for prog in progs:
        g_set = top_genes.get(prog, set())
        for ident in sorted(idents):
            p_sh, p_fdr = shift_map.get((prog, ident), (np.nan, np.nan))
            frac_da, bidir, n_up, n_dn = np.nan, False, 0, 0
            if da_idx is not None and ident in da_idx.index:
                dr = da_idx.loc[ident]
                frac_da, bidir = float(dr["frac_nhoods_sig"]), bool(dr["bidirectional_shift"])
                n_up, n_dn = int(dr["n_nhoods_up"]), int(dr["n_nhoods_down"])
            mean_unif, frac_top = np.nan, np.nan
            if milode_df is not None and len(milode_df) and g_set:
                sd = milode_df[
                    (milode_df["identity"].astype(str) == ident)
                    & (milode_df["gene"].astype(str).isin(g_set))
                ]
                if len(sd):
                    mean_unif = float(sd["frac_nhoods_de"].mean())
                    frac_top = float((sd["fdr"] < fdr_cutoff).mean())
            has_da = bool((np.isfinite(frac_da) and frac_da >= 0.20) or bidir)
            has_de = bool(np.isfinite(mean_unif) and mean_unif >= 0.35)
            mech = (
                "mixed_substate_and_de"
                if (has_da and has_de)
                else "substate_abundance_shift"
                if has_da
                else "uniform_transcriptional_shift"
                if has_de
                else "no_micro_shift"
            )
            rows.append(
                (prog, ident, p_sh, p_fdr, frac_da, n_up, n_dn, bidir, mean_unif, frac_top, mech)
            )
    return pd.DataFrame(rows, columns=cols)


def bridge(
    analysis,
    *,
    de=None,
    da=None,
    milo_da=None,
    milode=None,
    lemur=None,
    cell_identities=None,
    auto_adapt: bool = True,
    attach: bool = True,
    top_k: int = 30,
    fdr_cutoff: float = 0.05,
):
    """Unified one-call bridge from external or built-in DE, DA, Milo, miloDE, and LEMUR.

    Auto-adapts standard column schemas from ``PyDESeq2``/``DESeq2``, ``dreamlet``,
    ``edgeR``, ``scanpy``, ``crumblr``, ``scCODA``, ``propeller``, ``Milo``/``pertpy``,
    ``miloDE``, and ``LEMUR`` and links them to ``braidlet`` variance/contrast regimes.

    Parameters
    ----------
    analysis
        An :class:`~braidlet.Analysis` instance returned by :func:`braidlet.analyse`.
    de
        Optional external or built-in per-identity differential expression table.
    da
        Optional external or built-in differential abundance table.
    milo_da
        Optional Milo neighborhood DA table (or ``milo_adata.obs`` / ``mdata["milo"].obs``).
    milode
        Optional ``miloDE`` neighborhood-level differential expression table.
    lemur
        Optional ``LEMUR`` latent-embedding differential expression table.
    cell_identities
        Optional cell-to-identity mapping required when adapting raw ``LEMUR``
        neighborhoods without an explicit identity column.
    auto_adapt
        If ``True`` (default), automatically normalise external tool column names.
    attach
        If ``True`` (default), attach adapted tables and bridge summaries directly onto
        ``analysis`` and return ``analysis``; otherwise return the bridge object(s).
    top_k
        Number of top programme loading genes checked for DE overlap (default ``30``).
    fdr_cutoff
        FDR significance threshold used for overlap and coverage counts (default ``0.05``).

    Returns
    -------
    Analysis or InterpretationBridge
        The updated ``analysis`` when ``attach=True``, otherwise the
        :class:`~braidlet.InterpretationBridge` (or tuple ``(bridge, milo_bridge)``).
    """
    from .baselines import bridge_interpretation

    if (
        de is not None
        and auto_adapt
        and not {"identity", "gene", "log2fc", "fdr"}.issubset(de.columns)
    ):
        de = adapt_de_table(de)
    if (
        da is not None
        and auto_adapt
        and not {"identity", "clr_shift", "clr_fdr"}.issubset(da.columns)
    ):
        da = adapt_da_table(da)
    if (
        milo_da is not None
        and auto_adapt
        and (
            not isinstance(milo_da, pd.DataFrame)
            or not {"identity", "frac_nhoods_sig", "bidirectional_shift"}.issubset(milo_da.columns)
        )
    ):
        milo_da = adapt_milo_da(milo_da)
    if (
        milode is not None
        and auto_adapt
        and not {"identity", "gene", "frac_nhoods_de", "fdr"}.issubset(milode.columns)
    ):
        milode = adapt_milode(milode, fdr_cutoff=fdr_cutoff)
    if (
        lemur is not None
        and auto_adapt
        and not {"identity", "gene", "frac_nhoods_de", "localized_did_de", "fdr"}.issubset(
            lemur.columns
        )
    ):
        lemur = adapt_lemur(lemur, cell_identities=cell_identities, fdr_cutoff=fdr_cutoff)

    micro_de = milode if milode is not None else lemur
    de_use = de if de is not None else micro_de
    da_use = da if da is not None else milo_da
    interp = (
        bridge_interpretation(analysis, de=de_use, da=da_use, top_k=top_k, fdr_cutoff=fdr_cutoff)
        if (de_use is not None or da_use is not None)
        else None
    )
    mb = (
        bridge_milo(analysis, milo_da=milo_da, milode=micro_de, top_k=top_k, fdr_cutoff=fdr_cutoff)
        if (milo_da is not None or micro_de is not None)
        else None
    )
    if not attach:
        return interp if mb is None else (interp, mb)
    if de is not None:
        analysis.de = de
    elif lemur is not None and analysis.de is None:
        analysis.de = lemur
    if da is not None:
        analysis.da = da
    if interp is not None:
        analysis.bridge = interp
    if mb is not None:
        analysis.milo_bridge = mb
    return analysis
