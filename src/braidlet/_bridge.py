"""External DE, DA, Milo, miloDE, and LEMUR adapters + unified v1.0 bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class BridgeResult:
    """Unified interpretation bridge linking a v1.0 ``Braidlet`` fit to external DE/DA/Milo."""

    programme_de: pd.DataFrame
    identity_de_coverage: pd.DataFrame
    identity_da: pd.DataFrame
    milo_activity: pd.DataFrame | None = None
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    diagnostics: dict = field(default_factory=dict)

    def write(self, directory) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.programme_de.to_csv(out / "bridge_programme_de.csv", index=False)
        self.identity_de_coverage.to_csv(out / "bridge_identity_de_coverage.csv", index=False)
        self.identity_da.to_csv(out / "bridge_identity_da.csv", index=False)
        if self.milo_activity is not None:
            self.milo_activity.to_csv(out / "bridge_milo_activity.csv", index=False)
        self.summary.to_csv(out / "bridge_summary.csv", index=False)
        return out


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
    df: pd.DataFrame | dict[str, pd.DataFrame],
    *,
    identity_col: str | None = None,
    gene_col: str | None = None,
    log2fc_col: str | None = None,
    fdr_col: str | None = None,
    p_col: str | None = None,
    default_identity: str = "all",
) -> pd.DataFrame:
    """Adapt external DE output (PyDESeq2 dict/MultiIndex, dreamlet, HDProVI, DESeq2, edgeR)."""
    if isinstance(df, dict):
        # Unwrap HDProVI.differential_expression() dict {"rna": DataFrame, "protein": DataFrame}
        if (
            "rna" in df
            and set(df.keys()).issubset({"rna", "protein"})
            and isinstance(df["rna"], pd.DataFrame)
        ):
            return adapt_de_table(
                df["rna"],
                identity_col=identity_col,
                gene_col=gene_col,
                log2fc_col=log2fc_col,
                fdr_col=fdr_col,
                p_col=p_col,
                default_identity=default_identity,
            )
        frames = []
        for ident_key, sub in df.items():
            if sub is None or len(sub) == 0:
                continue
            frames.append(
                adapt_de_table(
                    sub,
                    identity_col=identity_col,
                    gene_col=gene_col,
                    log2fc_col=log2fc_col,
                    fdr_col=fdr_col,
                    p_col=p_col,
                    default_identity=str(ident_key),
                )
            )
        if not frames:
            return pd.DataFrame(columns=["identity", "gene", "log2fc", "fdr", "p", "n_donors"])
        return pd.concat(frames, ignore_index=True)

    de_gene_cands = ("gene", "names", "ID", "gene_symbol", "gene_id", "feature", "index", "level_1")
    de_id_cands = ("identity", "assay", "cell_type", "cluster", "node", "level_0")

    if isinstance(df.index, pd.MultiIndex):
        out = df.reset_index()
        # Handle unnamed MultiIndex (identity, gene)
        if identity_col is None and not any(c in out.columns for c in de_id_cands):
            if "level_0" in out.columns:
                out = out.rename(columns={"level_0": "identity"})
        if gene_col is None and not any(
            c in out.columns for c in ("gene", "names", "ID", "gene_symbol", "gene_id", "feature")
        ):
            if "level_1" in out.columns:
                out = out.rename(columns={"level_1": "gene"})
    elif (
        gene_col is None
        and not any(
            c in df.columns for c in ("gene", "names", "ID", "gene_symbol", "gene_id", "feature")
        )
        and not isinstance(df.index, pd.RangeIndex)
    ):
        out = df.reset_index()
        if "index" in out.columns and "gene" not in out.columns:
            out = out.rename(columns={"index": "gene"})
        elif df.index.name and df.index.name in out.columns and "gene" not in out.columns:
            out = out.rename(columns={df.index.name: "gene"})
    else:
        out = df

    g = _pick(out, gene_col, de_gene_cands, "DE")
    fc = _pick(
        out,
        log2fc_col,
        ("log2fc", "logFC", "log2FoldChange", "eb_lfc", "raw_lfc", "logfoldchanges", "beta"),
        "DE",
    )
    q = _pick(
        out,
        fdr_col,
        ("fdr", "adj.P.Val", "padj", "eb_fdr", "pvals_adj", "FDR", "qvalue"),
        "DE",
    )
    pv = _pick(out, p_col, ("p", "P.Value", "pvalue", "eb_pvalue", "pvals", "PValue"), "DE")
    # Only treat scanpy's "group" as cell-type identity when no explicit default_identity was given
    # (avoids misreading two-group condition columns as cell types in per-cell-type scanpy DE).
    id_cands = (*de_id_cands, "group") if default_identity == "all" else de_id_cands
    ic = _pick(out, identity_col, id_cands, "DE")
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
    p_col: str | None = None,
    se_col: str | None = None,
    reference: str = "ref",
    comparison: str = "alt",
) -> pd.DataFrame:
    """Adapt external DA output (crumblr, HDProVI, scCODA, propeller) to braidlet schema."""
    da_id_cands = ("identity", "node", "cell_type", "Cell Type", "cluster", "index")
    if (
        identity_col is None
        and not any(c in df.columns for c in da_id_cands)
        and not isinstance(df.index, pd.RangeIndex)
    ):
        out = df.reset_index()
        if df.index.name and df.index.name in out.columns and "identity" not in out.columns:
            out = out.rename(columns={df.index.name: "identity"})
    else:
        out = df
    ic = _pick(out, identity_col, da_id_cands, "DA")
    sc = _pick(
        out,
        shift_col,
        ("clr_shift", "logFC", "log2fc", "Final Parameter", "effect", "beta", "t"),
        "DA",
    )
    qc = _pick(
        out, fdr_col, ("clr_fdr", "adj.P.Val", "FDR", "fdr", "padj", "Inclusion probability"), "DA"
    )
    pc = _pick(out, p_col, ("clr_p", "P.Value", "pvalue", "p", "PValue"), "DA")
    sec = _pick(out, se_col, ("clr_se", "SE", "se", "std_err"), "DA")
    if not (ic and sc and qc):
        raise ValueError("DA table must provide identity, shift, and fdr columns")
    sh, se, q_raw = _num(out, sc), _num(out, sec), _num(out, qc)
    q_fdr = np.clip(1.0 - q_raw, 0.0, 1.0) if qc == "Inclusion probability" else q_raw
    p_vals = _num(out, pc) if pc else q_fdr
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
            "clr_p": p_vals,
            "clr_fdr": q_fdr,
        }
    )


def adapt_hdprovi_split_tests(
    df: pd.DataFrame,
    *,
    fdr_cutoff: float | None = None,
    hide_vanished: bool = True,
) -> pd.DataFrame:
    """Adapt ``HDProVI.test_split_effects()`` output into a normalized split-comparison table."""
    from ._hdprovi import _coerce_bool_series

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame returned by HDProVI.test_split_effects()")
    out = df.copy()
    split_cands = ("split", "title", "feature", "program")
    split_col = next((c for c in split_cands if c in out.columns), None)
    if split_col is None:
        if isinstance(out.index, pd.RangeIndex):
            raise ValueError(
                "HDProVI split test table must provide a 'split' column (or 'title'/'feature') "
                "or a non-RangeIndex containing split names."
            )
        idx_name = out.index.name or "index"
        out = out.reset_index()
        out = out.rename(columns={idx_name: "split"})
    elif split_col != "split":
        out = out.rename(columns={split_col: "split"})

    for req in ("eb_effect", "eb_pvalue", "eb_fdr"):
        if req not in out.columns:
            raise ValueError(f"HDProVI split test table missing required column {req!r}")

    vanished_mask = (
        _coerce_bool_series(out["vanished"])
        if "vanished" in out.columns
        else pd.Series(False, index=out.index, dtype=bool)
    )
    if hide_vanished:
        out = out.loc[~vanished_mask].copy()
        vanished_mask = vanished_mask.loc[out.index]

    eb_fdr = pd.to_numeric(out["eb_fdr"], errors="coerce")
    if fdr_cutoff is not None:
        is_sig = (eb_fdr < float(fdr_cutoff)).fillna(False)
    elif "is_sig" in out.columns:
        is_sig = _coerce_bool_series(out["is_sig"])
    else:
        is_sig = (eb_fdr < 0.05).fillna(False)
    res = pd.DataFrame(
        {
            "feature": out["split"].astype(str),
            "original_dim_id": (
                pd.to_numeric(out["original_dim_id"], errors="coerce")
                if "original_dim_id" in out.columns
                else np.nan
            ),
            "hdprovi_eb_effect": pd.to_numeric(out["eb_effect"], errors="coerce"),
            "hdprovi_eb_t": (
                pd.to_numeric(out["eb_t_stat"], errors="coerce")
                if "eb_t_stat" in out.columns
                else np.nan
            ),
            "hdprovi_p": pd.to_numeric(out["eb_pvalue"], errors="coerce"),
            "hdprovi_fdr": eb_fdr,
            "hdprovi_sig": is_sig.to_numpy(dtype=bool),
            "donor_var_fraction": (
                pd.to_numeric(out["donor_var_fraction"], errors="coerce")
                if "donor_var_fraction" in out.columns
                else np.nan
            ),
            "vanished": vanished_mask.to_numpy(dtype=bool),
            "top_genes_pos": (
                out["top_genes_pos"].astype(str) if "top_genes_pos" in out.columns else ""
            ),
            "top_genes_neg": (
                out["top_genes_neg"].astype(str) if "top_genes_neg" in out.columns else ""
            ),
        }
    )
    return res.reset_index(drop=True)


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
    """Summarise pertpy/miloR neighborhood DA (``nhood_adata.obs``) to cell-type identities."""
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
    """Summarise per-neighborhood miloDE results to ``(identity, gene)`` with uniformity stats."""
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
    """Adapt Bioconductor ``lemur::find_de_neighborhoods()`` output to braidlet DE schema."""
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


def run_bridge(
    *,
    feature_names: tuple[str, ...],
    genes_df: pd.DataFrame | None,
    variance_df: pd.DataFrame | None,
    contrast_res=None,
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
    """Link a v1.0 ``Braidlet`` model to external DE/DA/Milo/miloDE/LEMUR tables."""
    if de is not None and auto_adapt:
        if isinstance(de, dict) or not {"identity", "gene", "log2fc", "fdr"}.issubset(de.columns):
            de = adapt_de_table(de)
    if da is not None and auto_adapt:
        if not {"identity", "clr_shift", "clr_fdr"}.issubset(da.columns):
            da = adapt_da_table(da)
    if milo is not None and auto_adapt:
        if not isinstance(milo, pd.DataFrame) or not {
            "identity",
            "frac_nhoods_sig",
            "bidirectional_shift",
        }.issubset(milo.columns):
            milo = adapt_milo_da(milo, fdr_cutoff=max(fdr_cutoff, 0.10))
    if milode is not None and auto_adapt:
        if not {"identity", "gene", "frac_nhoods_de", "fdr"}.issubset(milode.columns):
            milode = adapt_milode(milode, fdr_cutoff=fdr_cutoff)
    if lemur is not None and auto_adapt:
        if not {"identity", "gene", "frac_nhoods_de", "localized_did_de", "fdr"}.issubset(
            lemur.columns
        ):
            lemur = adapt_lemur(lemur, cell_identities=cell_identities, fdr_cutoff=fdr_cutoff)

    micro_de = milode if milode is not None else lemur
    de_use = de if de is not None else micro_de
    da_use = da if da is not None else milo

    # Build top-gene map per feature/programme (from DonorProgrammes loadings or gene_sets).
    top_genes: dict[str, pd.DataFrame] = {}
    if genes_df is not None and len(genes_df):
        p_col = "programme" if "programme" in genes_df.columns else "feature"
        for prog, sub in genes_df.groupby(p_col, sort=False):
            if "loading" in sub.columns:
                top_genes[str(prog)] = sub.reindex(
                    sub["loading"].abs().sort_values(ascending=False).index
                ).head(top_k)
            else:
                top_genes[str(prog)] = sub.assign(loading=1.0).head(top_k)

    # Extract per-(feature, node) activity shifts and frontier contributions from v1.0 contrast.
    shift_map: dict[tuple[str, str], tuple[float, float]] = {}
    ct_df = getattr(contrast_res, "celltypes", None) if contrast_res is not None else None
    if ct_df is not None and len(ct_df):
        for r in ct_df.itertuples(index=False):
            shift_map[(str(r.feature), str(r.node))] = (
                float(r.activity_shift),
                float(r.activity_fdr) if np.isfinite(r.activity_fdr) else float(r.activity_p),
            )

    prog_de_rows, cov_rows = [], []
    if de_use is not None and len(de_use):
        gene_union = {g for g_sub in top_genes.values() for g in g_sub["gene"].astype(str)}
        for ident, d_sub in de_use.groupby("identity", sort=True):
            sig_g = set(d_sub.loc[d_sub["fdr"] < fdr_cutoff, "gene"].astype(str))
            n_sig, n_in = len(sig_g), len(sig_g & gene_union)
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

    prog_de_df = pd.DataFrame(
        prog_de_rows,
        columns=[
            "feature",
            "identity",
            "n_top_tested",
            "n_top_de",
            "de_overlap_frac",
            "mean_signed_log2fc",
            "braidlet_activity_shift",
            "braidlet_activity_fdr",
        ],
    )
    cov_df = pd.DataFrame(
        cov_rows,
        columns=[
            "identity",
            "n_de_total",
            "n_de_in_features",
            "n_de_uncaptured",
            "de_coverage_frac",
        ],
    )

    # Link external DA to braidlet node-level composition & activity shifts.
    da_rows = []
    if da_use is not None and len(da_use):
        if da_use["identity"].astype(str).duplicated().any():
            raise ValueError("da table contains duplicate identity rows; filter to one contrast")
        da_idx = da_use.assign(_i=da_use["identity"].astype(str)).set_index("_i")
        if ct_df is not None and len(ct_df):
            for r in ct_df.itertuples(index=False):
                ident = str(r.node)
                dr = da_idx.loc[ident] if ident in da_idx.index else None
                if dr is None:
                    continue
                da_rows.append(
                    (
                        str(r.feature),
                        ident,
                        float(dr["clr_shift"]),
                        float(dr["clr_fdr"]),
                        float(r.clr_shift),
                        float(r.clr_p),
                        float(r.prop_shift),
                        float(r.activity_shift),
                    )
                )
        else:
            for ident, dr in da_idx.iterrows():
                da_rows.append(
                    (
                        "all",
                        str(ident),
                        float(dr["clr_shift"]),
                        float(dr["clr_fdr"]),
                        np.nan,
                        np.nan,
                        np.nan,
                        np.nan,
                    )
                )
    da_bridge_df = pd.DataFrame(
        da_rows,
        columns=[
            "feature",
            "identity",
            "external_clr_shift",
            "external_clr_fdr",
            "braidlet_clr_shift",
            "braidlet_clr_p",
            "braidlet_prop_shift",
            "braidlet_activity_shift",
        ],
    )

    # Milo / micro-state activity dissection (sub-state turnover vs uniform DE).
    milo_df = None
    if milo is not None or micro_de is not None:
        idents: set[str] = set()
        for src in (milo, micro_de):
            if src is not None and len(src):
                idents.update(src["identity"].astype(str))
        if ct_df is not None and len(ct_df):
            idents.update(ct_df["node"].astype(str))
        m_idx = (
            milo.assign(_i=milo["identity"].astype(str)).set_index("_i")
            if (milo is not None and len(milo))
            else None
        )
        m_rows = []
        for feat in feature_names:
            g_set = set(top_genes[feat]["gene"].astype(str)) if feat in top_genes else set()
            for ident in sorted(idents):
                p_sh, p_fdr = shift_map.get((feat, ident), (np.nan, np.nan))
                frac_da, bidir, n_up, n_dn = np.nan, False, 0, 0
                if m_idx is not None and ident in m_idx.index:
                    dr = m_idx.loc[ident]
                    frac_da = float(dr["frac_nhoods_sig"])
                    bidir = bool(dr["bidirectional_shift"])
                    n_up, n_dn = int(dr["n_nhoods_up"]), int(dr["n_nhoods_down"])
                mean_unif, frac_top = np.nan, np.nan
                if micro_de is not None and len(micro_de) and g_set:
                    sd = micro_de[
                        (micro_de["identity"].astype(str) == ident)
                        & (micro_de["gene"].astype(str).isin(g_set))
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
                m_rows.append(
                    (
                        feat,
                        ident,
                        p_sh,
                        p_fdr,
                        frac_da,
                        n_up,
                        n_dn,
                        bidir,
                        mean_unif,
                        frac_top,
                        mech,
                    )
                )
        milo_df = pd.DataFrame(
            m_rows,
            columns=[
                "feature",
                "identity",
                "braidlet_activity_shift",
                "braidlet_activity_fdr",
                "milo_frac_nhoods_sig",
                "milo_n_up",
                "milo_n_down",
                "milo_bidirectional",
                "micro_mean_frac_nhoods_de",
                "micro_top_gene_de_frac",
                "activity_mechanism",
            ],
        )

    # Feature-level summary combining variance/contrast with external overlap.
    sum_rows = []
    split_df = getattr(contrast_res, "donor_split", None) if contrast_res is not None else None
    sp_idx = split_df.set_index("feature") if (split_df is not None and len(split_df)) else None
    var_idx = (
        variance_df.drop_duplicates("feature", keep="last").set_index("feature")
        if (variance_df is not None and len(variance_df))
        else None
    )
    for feat in feature_names:
        sub_de = prog_de_df[prog_de_df["feature"] == feat]
        max_ov = float(sub_de["de_overlap_frac"].max()) if len(sub_de) else np.nan
        v_obs = (
            float(var_idx.loc[feat, "observed"])
            if (var_idx is not None and feat in var_idx.index)
            else np.nan
        )
        c_sh = (
            float(var_idx.loc[feat, "composition_share"])
            if (var_idx is not None and feat in var_idx.index)
            else np.nan
        )
        a_sh = (
            float(var_idx.loc[feat, "activity_share"])
            if (var_idx is not None and feat in var_idx.index)
            else np.nan
        )
        ctot = (
            float(sp_idx.loc[feat, "total"])
            if (sp_idx is not None and feat in sp_idx.index)
            else np.nan
        )
        cact = (
            float(sp_idx.loc[feat, "activity"])
            if (sp_idx is not None and feat in sp_idx.index)
            else np.nan
        )
        sum_rows.append((feat, v_obs, c_sh, a_sh, ctot, cact, max_ov))

    summary_df = pd.DataFrame(
        sum_rows,
        columns=[
            "feature",
            "observed_variance",
            "composition_share",
            "activity_share",
            "contrast_total",
            "contrast_activity",
            "max_de_overlap_frac",
        ],
    )
    return BridgeResult(
        programme_de=prog_de_df,
        identity_de_coverage=cov_df,
        identity_da=da_bridge_df,
        milo_activity=milo_df,
        summary=summary_df,
        diagnostics={
            "has_de": de_use is not None,
            "has_da": da_use is not None,
            "has_milo": milo is not None,
            "fdr_cutoff": float(fdr_cutoff),
            "top_k": int(top_k),
        },
    )
