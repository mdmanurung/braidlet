"""Headless matplotlib figures for braidlet."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Plotting requires matplotlib. Install with: pip install 'braidlet[plot]'"
    ) from exc

PALETTE = {
    "composition": "#0072B2",
    "activity": "#E69F00",
    "interaction": "#009E73",
    "delta": "#D55E00",
    "neutral": "#666666",
    "positive": "#B2182B",
    "negative": "#2166AC",
    "flagged": "#CC79A7",
}
_CYCLE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999")


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.title.set_fontsize(10.0)
    ax.xaxis.label.set_fontsize(9.0)
    ax.yaxis.label.set_fontsize(9.0)


def _new_figure(nrows=1, ncols=2, figsize=(10.5, 4.4)):
    fig = Figure(figsize=figsize, dpi=150)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols)


def _save_fig(fig: Figure, stem: Path, formats=("pdf", "png")) -> list[Path]:
    stem = Path(stem)
    paths = []
    for fmt in formats:
        p = stem.with_suffix(f".{fmt}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    return paths


def _pick_progs(analysis, max_n=4) -> list[str]:
    chk = analysis.programme_checks
    if chk is not None and len(chk):
        good = chk.loc[(~chk["technical_flag"]) & (chk["reproducibility"] >= 0.8), "programme"]
        return (good if len(good) else chk["programme"]).astype(str).tolist()[:max_n]
    return analysis.components["programme"].astype(str).unique().tolist()[:max_n]


def _prog_annotations(analysis, max_genes: int = 3) -> tuple[dict[str, str], dict[str, str]]:
    """Build top-3 positive gene snippets and QC status tags per programme."""
    genes_map = analysis._top_genes_map(n=max_genes) if hasattr(analysis, "_top_genes_map") else {}
    tags_map: dict[str, str] = {}
    chk = getattr(analysis, "programme_checks", None)
    if chk is not None and len(chk):
        for _, r in chk.iterrows():
            p = str(r["programme"])
            tags = []
            if bool(r.get("technical_flag", False)):
                tags.append("tech")
            rep = r.get("reproducibility", np.nan)
            if np.isfinite(rep) and float(rep) < 0.8:
                tags.append("low-rep")
            if tags:
                tags_map[p] = " [" + ",".join(tags) + "]"
    return genes_map, tags_map


def plot_decomposition(analysis):
    """Two-panel variance share bars and Delta forest plot with 95% jackknife CIs."""
    df = analysis.components.copy()
    if df.empty:
        raise ValueError("No estimable components to plot")
    genes_map, tags_map = _prog_annotations(analysis, max_genes=3)
    labels = []
    for s, p in zip(df["stratum"].astype(str), df["programme"].astype(str), strict=True):
        gs = genes_map.get(p, "")
        tg = tags_map.get(p, "")
        labels.append(f"{s} : {p}" + (f" ({gs})" if gs else "") + tg)
    df["label"] = labels
    y = np.arange(len(df))
    width_in = 12.0 if genes_map else 10.8
    fig, (ax1, ax2) = _new_figure(1, 2, figsize=(width_in, max(3.6, 0.48 * len(df) + 1.6)))

    parts = [
        ("composition_share", PALETTE["composition"], "Composition"),
        ("activity_share", PALETTE["activity"], "Activity"),
        ("interaction_share", PALETTE["interaction"], "Interaction"),
        ("delta_share", PALETTE["delta"], "Pairing (Δ)"),
    ]
    pos_l, neg_l = np.zeros(len(df)), np.zeros(len(df))
    for col, color, lbl in parts:
        vals = np.nan_to_num(df[col].to_numpy(float), nan=0.0)
        pos, neg = np.where(vals >= 0, vals, 0.0), np.where(vals < 0, vals, 0.0)
        ax1.barh(y, pos, left=pos_l, color=color, height=0.68, label=lbl)
        ax1.barh(y, neg, left=neg_l, color=color, height=0.68)
        pos_l += pos
        neg_l += neg
    ax1.axvline(0, color="#222222", lw=0.8)
    ax1.axvline(1, color="#888888", lw=0.8, ls="--")
    ax1.set_yticks(y, df["label"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of observed variance")
    ax1.set_title("Variance decomposition shares")
    _style_ax(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8)

    obs = df["observed"].to_numpy(float)
    ds = df["delta_share"].to_numpy(float)
    lo = df["delta_share_low"].to_numpy(float)
    hi = df["delta_share_high"].to_numpy(float)
    bc = np.divide(
        df["delta_bc"].to_numpy(float), obs, out=np.full(len(df), np.nan), where=obs != 0
    )
    ok = np.isfinite(ds) & np.isfinite(lo) & np.isfinite(hi)
    ax2.axvline(0, color="#222222", lw=0.9, ls="--")
    if ok.any():
        ax2.hlines(y[ok], lo[ok], hi[ok], color=PALETTE["delta"], lw=1.8)
        ax2.scatter(
            ds[ok], y[ok], color=PALETTE["delta"], s=34, zorder=3, label="Δ / obs (95% JK CI)"
        )
    bc_ok = np.isfinite(bc)
    if bc_ok.any():
        ax2.scatter(
            bc[bc_ok],
            y[bc_ok],
            facecolors="white",
            edgecolors="black",
            marker="D",
            s=26,
            zorder=4,
            label="Bias-corrected Δ",
        )
    if "delta_perm_p" in df.columns:
        for yi, (d_i, hi_i, p_i) in enumerate(
            zip(ds, hi, df["delta_perm_p"].to_numpy(float), strict=True)
        ):
            if np.isfinite(p_i) and p_i < 0.05 and np.isfinite(hi_i):
                ax2.text(
                    max(d_i, hi_i) + 0.02,
                    yi,
                    "*",
                    va="center",
                    color=PALETTE["delta"],
                    fontweight="bold",
                )
    ax2.set_yticks(y, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Pairing gap Δ (share of observed variance)")
    ax2.set_title("Pairing gap Δ with 95% jackknife CI")
    _style_ax(ax2)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8)
    fig.subplots_adjust(wspace=0.12, bottom=0.22)
    return fig, df


def plot_pairing(analysis, *, stratum: str | None = None, programme: str | None = None):
    """Donor composition-vs-activity scatter (colored by batch) and per-identity coupling."""
    comp = analysis.components
    if comp is None or comp.empty:
        raise ValueError("No estimable components to plot pairing anatomy")
    if stratum is None or programme is None:
        repro = set(_pick_progs(analysis, max_n=20))
        cand = comp[comp["programme"].astype(str).isin(repro)]
        cand = cand if len(cand) else comp
        pick = cand.reindex(cand["delta_share"].abs().sort_values(ascending=False).index).iloc[0]
        stratum = str(pick["stratum"]) if stratum is None else str(stratum)
        programme = str(pick["programme"]) if programme is None else str(programme)

    prof = analysis.profiles[
        analysis.profiles["included"]
        & (analysis.profiles["stratum"].astype(str) == stratum)
        & (analysis.profiles["programme"].astype(str) == programme)
    ]
    if prof.empty:
        raise ValueError(
            f"No included donor profiles for stratum={stratum!r}, programme={programme!r}"
        )

    p_mat = prof.pivot(index="donor", columns="identity", values="fraction")
    m_mat = prof.pivot(index="donor", columns="identity", values="mean")
    common_d = p_mat.index.intersection(m_mat.index)
    p_vals = p_mat.loc[common_d].to_numpy(float)
    m_vals = m_mat.loc[common_d].to_numpy(float)
    idents = p_mat.columns.astype(str).tolist()
    p_bar, m_bar = np.nanmean(p_vals, axis=0), np.nanmean(m_vals, axis=0)

    # Prefer exact EB-shrunk / subject-weighted coordinates from analysis.donors when available.
    don_sub = analysis.donors[
        (analysis.donors["stratum"].astype(str) == stratum)
        & (analysis.donors["programme"].astype(str) == programme)
    ]
    if (
        len(don_sub)
        and "comp_term" in don_sub.columns
        and "act_term" in don_sub.columns
        and don_sub["comp_term"].notna().any()
    ):
        donor_df = don_sub[["donor", "comp_term", "act_term"]].copy()
        donor_df["donor"] = donor_df["donor"].astype(str)
        c_term = donor_df["comp_term"].to_numpy(float)
        a_term = donor_df["act_term"].to_numpy(float)
    else:
        c_term = np.nansum((p_vals - p_bar[None, :]) * m_bar[None, :], axis=1)
        a_term = np.nansum(p_bar[None, :] * (m_vals - m_bar[None, :]), axis=1)
        donor_df = pd.DataFrame(
            {"donor": common_d.astype(str), "comp_term": c_term, "act_term": a_term}
        )
    if "batch" in analysis.coverage.columns:
        b_map = analysis.coverage.set_index("donor")["batch"].astype(str).to_dict()
        donor_df["batch"] = [b_map.get(d, "NA") for d in donor_df["donor"]]

    fig, (ax1, ax2) = _new_figure(1, 2, figsize=(10.8, 4.3))
    ax1.axhline(0, color="#999999", lw=0.7, ls=":")
    ax1.axvline(0, color="#999999", lw=0.7, ls=":")
    if "batch" in donor_df.columns and donor_df["batch"].nunique() > 1:
        for bi, (b, sub) in enumerate(donor_df.groupby("batch", sort=True)):
            ax1.scatter(
                sub["comp_term"],
                sub["act_term"],
                color=_CYCLE[bi % len(_CYCLE)],
                s=42,
                alpha=0.88,
                edgecolors="white",
                lw=0.4,
                label=str(b),
            )
        ax1.legend(title="Batch", frameon=False, fontsize=8, title_fontsize=8)
    else:
        ax1.scatter(
            c_term,
            a_term,
            color=PALETTE["composition"],
            s=42,
            alpha=0.88,
            edgecolors="white",
            lw=0.4,
        )
    ok = np.isfinite(c_term) & np.isfinite(a_term)
    if ok.sum() >= 3 and np.ptp(c_term[ok]) > 0 and np.ptp(a_term[ok]) > 0:
        slope, icpt = np.polyfit(c_term[ok], a_term[ok], 1)
        xs = np.linspace(c_term[ok].min(), c_term[ok].max(), 40)
        ax1.plot(xs, slope * xs + icpt, color="#222222", lw=1.2, ls="--")
        r_val = float(np.corrcoef(c_term[ok], a_term[ok])[0, 1])
        row_c = comp[
            (comp["stratum"].astype(str) == stratum) & (comp["programme"].astype(str) == programme)
        ]
        dsh = float(row_c["delta_share"].iloc[0]) if len(row_c) else np.nan
        txt = f"r = {r_val:+.2f}" + (f"\nΔ share = {dsh:+.1%}" if np.isfinite(dsh) else "")
        ax1.text(
            0.04,
            0.94,
            txt,
            transform=ax1.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#888888", "alpha": 0.9},
        )
    ax1.set_xlabel("Donor composition term  (p_d − p̄)ᵀ m̄")
    ax1.set_ylabel("Donor activity term  p̄ᵀ (m_d − m̄)")
    ax1.set_title(f"Pairing anatomy: {stratum} : {programme}")
    _style_ax(ax1)

    coup_rows = []
    for ki, ident in enumerate(idents):
        pk, mk = p_vals[:, ki], m_vals[:, ki]
        ok_k = np.isfinite(pk) & np.isfinite(mk)
        rk = (
            float(np.corrcoef(pk[ok_k], mk[ok_k])[0, 1])
            if (ok_k.sum() >= 3 and np.ptp(pk[ok_k]) > 0 and np.ptp(mk[ok_k]) > 0)
            else np.nan
        )
        coup_rows.append({"identity": ident, "mean_fraction": float(p_bar[ki]), "corr": rk})
    cdf = pd.DataFrame(coup_rows).sort_values("corr", na_position="first").reset_index(drop=True)
    y2 = np.arange(len(cdf))
    ax2.axvline(0, color="#222222", lw=0.9)
    for yi, r in cdf.iterrows():
        rv = float(r["corr"])
        if not np.isfinite(rv):
            continue
        col = PALETTE["positive"] if rv >= 0 else PALETTE["negative"]
        ax2.hlines(yi, 0, rv, color=col, lw=2.0)
        ax2.scatter([rv], [yi], color=col, s=46, zorder=3)
        ax2.text(
            rv + (0.04 if rv >= 0 else -0.04),
            yi,
            f"p̄={r['mean_fraction']:.0%}",
            va="center",
            ha="left" if rv >= 0 else "right",
            fontsize=7.5,
            color="#444444",
        )
    ax2.set_yticks(y2, cdf["identity"])
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_xlabel("Within-identity Pearson r(fraction, mean score)")
    ax2.set_title("Per-identity fraction–activity coupling")
    _style_ax(ax2)
    fig.subplots_adjust(wspace=0.30)
    return fig, {"donors": donor_df, "coupling": cdf}


def plot_contrast(contrast):
    """Shapley & Kitagawa-Oaxaca split bars and CLR abundance vs within-identity shift scatter."""
    split = contrast.split[contrast.split["resolution"] == "identity"].copy().reset_index(drop=True)
    if split.empty:
        raise ValueError("Contrast split table is empty")
    fig, (ax1, ax2) = _new_figure(1, 2, figsize=(10.8, 4.3))

    x = np.arange(len(split))
    w = 0.25
    ax1.axhline(0, color="#222222", lw=0.8)
    for off, col, se_col, color, lbl in (
        (-w, "composition", "composition_se", PALETTE["composition"], "Composition"),
        (0.0, "activity", "activity_se", PALETTE["activity"], "Activity"),
        (w, "total", "total_se", PALETTE["neutral"], "Total"),
    ):
        ax1.bar(
            x + off,
            split[col],
            width=w,
            yerr=split.get(se_col),
            capsize=3,
            color=color,
            label=lbl,
            error_kw={"lw": 0.9},
        )
    if "interaction_shift" in split.columns and np.isfinite(split["interaction_shift"]).any():
        ax1.scatter(
            x + w,
            split["interaction_shift"],
            marker="D",
            s=26,
            color=PALETTE["delta"],
            zorder=5,
            label="Interaction shift",
        )
    ax1.set_xticks(x, split["programme"])
    ax1.set_ylabel("Adjusted group difference (±1 JK SE)")
    ax1.set_title("Shapley & Kitagawa-Oaxaca contrast split")
    _style_ax(ax1)
    ax1.legend(frameon=False, fontsize=8)

    merged = contrast.shift.merge(
        contrast.composition[["identity", "clr_shift", "fdr"]], on="identity", suffixes=("", "_clr")
    )
    sig = merged["fdr"].fillna(1.0) < 0.05
    ax2.axhline(0, color="#888888", lw=0.8, ls="--")
    ax2.axvline(0, color="#888888", lw=0.8, ls="--")
    ax2.scatter(
        merged.loc[~sig, "clr_shift"],
        merged.loc[~sig, "shift"],
        color="#999999",
        s=34,
        alpha=0.75,
        label="FDR ≥ 0.05",
    )
    ax2.scatter(
        merged.loc[sig, "clr_shift"],
        merged.loc[sig, "shift"],
        color=PALETTE["delta"],
        s=44,
        alpha=0.92,
        label="FDR < 0.05",
    )
    top = (
        merged[sig]
        .reindex(merged.loc[sig, "shift"].abs().sort_values(ascending=False).index)
        .head(8)
    )
    for _, r in top.iterrows():
        ax2.annotate(
            f"{r['identity']} ({r['programme']})",
            (r["clr_shift"], r["shift"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.2,
        )
    ax2.set_xlabel("Identity CLR abundance shift")
    ax2.set_ylabel("Within-identity programme shift")
    ax2.set_title("Abundance vs expression shift per identity")
    _style_ax(ax2)
    ax2.legend(frameon=False, fontsize=8)
    fig.subplots_adjust(wspace=0.28)
    return fig, {"split": split, "scatter": merged}


def plot_coexpression(
    coexpr,
    *,
    stratum: str | None = None,
    top_pairs: int = 12,
    max_heatmap_features: int = 40,
    out_path: str | Path | None = None,
    formats: tuple[str, ...] = ("pdf", "png"),
):
    """3-panel bilinear co-expression figure: edge attribution, ``|r_C|`` vs ``|r_A|``, heatmap."""
    pairs = coexpr.pairs
    if pairs is None or pairs.empty:
        fig, ax = _new_figure(1, 1, figsize=(6.0, 3.0))
        ax.text(0.5, 0.5, "No estimable co-expression pairs", ha="center", va="center")
        ax.axis("off")
        if out_path is not None:
            _save_fig(fig, Path(out_path), formats=formats)
        return fig, {"pairs": pd.DataFrame()}

    strata = list(coexpr.matrices.keys()) or pairs["stratum"].astype(str).unique().tolist()
    strat = strata[0] if stratum is None else str(stratum)
    if strat not in set(pairs["stratum"].astype(str)):
        raise ValueError(f"Stratum {strat!r} not found in coexpression result ({strata})")

    sub = pairs[pairs["stratum"].astype(str) == strat].copy()
    sub["pair"] = sub["feature_a"].astype(str) + " - " + sub["feature_b"].astype(str)
    sub_fin = sub[np.isfinite(sub["r_obs"])].copy()
    col_c, col_a, col_i, col_d = (
        PALETTE["composition"],
        PALETTE["activity"],
        PALETTE["interaction"],
        PALETTE["delta"],
    )

    fig, axes = _new_figure(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(wspace=0.42, top=0.80)

    # Panel a: Top-K edge signed attribution bars.
    ax = axes[0]
    _style_ax(ax)
    top_df = (
        sub_fin.reindex(sub_fin["r_obs"].abs().sort_values(ascending=False).index)
        .head(max(1, int(top_pairs)))
        .reset_index(drop=True)
    )
    ax.axvline(0.0, color="#444444", lw=0.8)
    min_x, max_x = 0.0, 0.0
    for ri, (_, row) in enumerate(top_df.iterrows()):
        p_l, n_l = 0.0, 0.0
        for col_k, col_h in (("r_C", col_c), ("r_A", col_a), ("r_I", col_i), ("r_Delta", col_d)):
            v = float(row[col_k])
            if not np.isfinite(v) or abs(v) < 1e-6:
                continue
            if v >= 0:
                ax.barh(ri, v, left=p_l, height=0.62, color=col_h, edgecolor="white", lw=0.4)
                p_l += v
            else:
                ax.barh(ri, v, left=n_l, height=0.62, color=col_h, edgecolor="white", lw=0.4)
                n_l += v
        ro = float(row["r_obs"])
        min_x, max_x = min(min_x, n_l, ro), max(max_x, p_l, ro)
        ax.scatter(ro, ri, color="#111111", marker="D", s=18, zorder=5)
        fdr_v = row.get("r_Delta_fdr", np.nan)
        pv = fdr_v if np.isfinite(fdr_v) else row.get("delta_perm_p", np.nan)
        if np.isfinite(pv) and pv < 0.05:
            ax.text(
                max(ro, p_l) + 0.04,
                ri,
                "*",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color=col_d,
            )
    ax.set_yticks(np.arange(len(top_df)), top_df["pair"], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.10 if min_x >= -0.02 else min(-1.08, min_x - 0.12), max(1.14, max_x + 0.14))
    ax.set_xlabel("Additive share of bulk correlation (r_obs)")
    n_don = int(top_df["n_donors"].iloc[0]) if len(top_df) else 0
    ax.set_title(f"{strat} top edges (n = {n_don} donors)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="x", color="#EAEAEA", lw=0.6)

    # Panel b: |r_C| vs |r_A| edge classifier.
    ax = axes[1]
    _style_ax(ax)
    strong = sub_fin[sub_fin["regime"] != "weak"]
    plot_b = strong if len(strong) else sub_fin
    max_b = float(max(plot_b["r_C"].abs().max(), plot_b["r_A"].abs().max())) if len(plot_b) else 1.0
    lim_b = max(1.05, max_b + 0.08)
    ax.plot([0, lim_b], [0, lim_b], color="#666666", lw=0.8, ls="--", zorder=1)
    for rk, lbl, cr, mk in (
        ("compositional", "Compositional C", col_c, "o"),
        ("regulatory", "Regulatory GRN A", col_a, "s"),
        ("coupled_mixed", "Coupled / Mixed", col_d, "^"),
        ("weak", "Below strong_r", "#BBBBBB", "."),
    ):
        dr = plot_b[plot_b["regime"] == rk]
        if len(dr):
            ax.scatter(
                dr["r_C"].abs(),
                dr["r_A"].abs(),
                color=cr,
                marker=mk,
                s=24,
                alpha=0.82,
                edgecolor="white",
                lw=0.3,
                zorder=3,
                label=f"{lbl} ({len(dr)}, {100 * len(dr) / len(plot_b):.0f}%)",
            )
    ax.set_xlim(-0.03, lim_b)
    ax.set_ylim(-0.03, lim_b)
    ax.set_xlabel("|Compositional Simpson's paradox r_C|")
    ax.set_ylabel("|True within-lineage GRN r_A|")
    ax.set_title(
        f"{strat}: {'strong edges' if len(strong) else 'pairs'} (n = {len(plot_b)})",
        fontsize=9.0,
        fontweight="bold",
    )
    ax.grid(color="#EAEAEA", lw=0.6)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.88,
            loc="upper right",
            fontsize=6.5,
        )

    # Panel c: Split-triangle heatmap (Upper = Bulk r_obs, Lower = GRN r_A).
    ax = axes[2]
    md = coexpr.matrices.get(strat, {})
    if "r_obs" in md and "r_A" in md and len(md["r_obs"]) >= 2:
        ro_df, ra_df = md["r_obs"], md["r_A"]
        feats = list(ro_df.index)
        if len(feats) > max_heatmap_features:
            va = np.abs(np.nan_to_num(ro_df.to_numpy(float), nan=0.0))
            np.fill_diagonal(va, 0.0)
            ki = np.sort(np.argsort(va.mean(axis=1))[::-1][:max_heatmap_features])
            feats, ro_df, ra_df = [feats[i] for i in ki], ro_df.iloc[ki, ki], ra_df.iloc[ki, ki]
        n_f = len(feats)
        sp_m = np.full((n_f, n_f), np.nan)
        iu, il = np.triu_indices(n_f, k=1), np.tril_indices(n_f, k=-1)
        sp_m[iu], sp_m[il] = (
            np.clip(ro_df.to_numpy(float), -1, 1)[iu],
            np.clip(ra_df.to_numpy(float), -1, 1)[il],
        )
        im = ax.imshow(
            sp_m,
            cmap=mpl.colormaps["RdBu_r"].with_extremes(bad="#F5F5F5"),
            vmin=-1,
            vmax=1,
            interpolation="nearest",
        )
        ax.plot([-0.5, n_f - 0.5], [-0.5, n_f - 0.5], color="#222222", lw=0.8)
        ticks = np.arange(n_f) if n_f <= 20 else np.arange(0, n_f, max(1, n_f // 10))
        ax.set_xticks(ticks, [feats[i] for i in ticks], rotation=90, fontsize=6.0)
        ax.set_yticks(ticks, [feats[i] for i in ticks], fontsize=6.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6.5)
        cbar.set_label("r", fontsize=7.5)
        ax.set_title("Bulk r_obs (top) vs GRN r_A (bot)", fontsize=9.0, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "Matrix unavailable", ha="center", va="center")
        ax.axis("off")

    fig.legend(
        handles=[
            Patch(color=col_c, label="Compositional C"),
            Patch(color=col_a, label="Regulatory GRN A"),
            Patch(color=col_i, label="Interaction I"),
            Patch(color=col_d, label="Coupling Delta"),
            Line2D(
                [0],
                [0],
                marker="D",
                color="w",
                markerfacecolor="#111111",
                ms=4.5,
                label="Bulk r_obs",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=5,
        frameon=False,
        fontsize=7.5,
    )
    if out_path is not None:
        _save_fig(fig, Path(out_path), formats=formats)
    return fig, {"pairs": sub_fin, "top_pairs": top_df}


def plot_bridge(analysis, *, de=None, da=None, bridge=None, milo_bridge=None):
    """2x2 integrated synthesis linking braidlet variance/contrast to DE, DA, and Milo/LEMUR."""
    from .baselines import bridge_interpretation

    if bridge is None:
        bridge = bridge_interpretation(analysis, de=de, da=da)
    fig, axes = _new_figure(2, 2, figsize=(11.6, 8.2))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    progs = _pick_progs(analysis, max_n=6)

    # Panel A: Within-cohort variance shares vs two-group contrast shares.
    comp = analysis.components[analysis.components["programme"].astype(str).isin(progs)]
    strat = comp.groupby("stratum")["n_donors"].max().idxmax() if len(comp) else ""
    sub_a = comp[comp["stratum"] == strat].set_index("programme").reindex(progs).dropna(how="all")
    spl = (
        analysis.contrast.split[analysis.contrast.split["resolution"] == "identity"].set_index(
            "programme"
        )
        if (analysis.contrast is not None and len(analysis.contrast.split))
        else None
    )
    ya = np.arange(len(sub_a))
    for yi, (p, r) in enumerate(sub_a.iterrows()):
        raw = [
            abs(float(r[c]))
            for c in ("composition_share", "activity_share", "interaction_share", "delta_share")
        ]
        tot = max(sum(raw), 1e-12)
        left = 0.0
        for v, ck, lbl in zip(
            raw,
            ("composition", "activity", "interaction", "delta"),
            ("Composition", "Activity", "Interaction", "Pairing (Δ)"),
            strict=True,
        ):
            ax_a.barh(
                yi - 0.17,
                v / tot,
                left=left,
                height=0.30,
                color=PALETTE[ck],
                label=lbl if yi == 0 else None,
            )
            left += v / tot
        if spl is not None and p in spl.index:
            cs, as_ = abs(float(spl.loc[p, "composition"])), abs(float(spl.loc[p, "activity"]))
            ct = max(cs + as_, 1e-12)
            ax_a.barh(
                yi + 0.17,
                cs / ct,
                height=0.30,
                color=PALETTE["composition"],
                alpha=0.55,
                hatch="///",
                edgecolor="white",
            )
            ax_a.barh(
                yi + 0.17,
                as_ / ct,
                left=cs / ct,
                height=0.30,
                color=PALETTE["activity"],
                alpha=0.55,
                hatch="///",
                edgecolor="white",
            )
    ax_a.set_yticks(ya, sub_a.index)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1.05)
    ax_a.set_xlabel("Share (solid = within-cohort var, hatched = group contrast)")
    ax_a.set_title(f"A. Within-{strat} variance vs two-group contrast")
    _style_ax(ax_a)
    ax_a.legend(frameon=False, fontsize=7.5, ncol=2)

    # Panel B: Programme x identity shift heatmap + DE overlap bubbles.
    if analysis.contrast is not None and len(analysis.contrast.shift):
        sh_piv = (
            analysis.contrast.shift[analysis.contrast.shift["programme"].astype(str).isin(progs)]
            .pivot(index="programme", columns="identity", values="shift")
            .reindex(progs)
        )
        ov_piv = (
            bridge.programme_de.pivot(
                index="programme", columns="identity", values="de_overlap_frac"
            ).reindex(index=sh_piv.index, columns=sh_piv.columns)
            if len(bridge.programme_de)
            else None
        )
        lim = max(float(np.nanmax(np.abs(sh_piv.to_numpy(float)))), 1e-6)
        im = ax_b.imshow(sh_piv.to_numpy(float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax_b.set_yticks(np.arange(len(sh_piv.index)), sh_piv.index)
        ax_b.set_xticks(np.arange(len(sh_piv.columns)), sh_piv.columns, rotation=30, ha="right")
        if ov_piv is not None:
            for ri in range(len(sh_piv.index)):
                for ci in range(len(sh_piv.columns)):
                    ov = float(ov_piv.iloc[ri, ci])
                    if np.isfinite(ov):
                        ax_b.scatter(
                            [ci],
                            [ri],
                            s=30 + 260 * ov,
                            facecolors="none",
                            edgecolors="black",
                            lw=1.0,
                        )
                        ax_b.text(ci, ri, f"{ov:.0%}", ha="center", va="center", fontsize=6.5)
        fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04, label="Programme shift")
        ax_b.set_title("B. Activity shift (color) & DE overlap (circle %)")
    else:
        ax_b.text(0.5, 0.5, "No contrast shift table", ha="center", va="center")
        ax_b.axis("off")

    # Panel C: Standard DA CLR shift vs braidlet Shapley composition impact.
    dab = bridge.identity_da_bridge
    if len(dab):
        sub_c = dab[dab["programme"].astype(str).isin(progs)]
        ax_c.axhline(0, color="#999999", lw=0.8, ls="--")
        ax_c.axvline(0, color="#999999", lw=0.8, ls="--")
        for pi, (p, grp) in enumerate(sub_c.groupby("programme", sort=False)):
            ax_c.scatter(
                grp["clr_shift"],
                grp["shapley_composition_contrib"],
                color=_CYCLE[pi % len(_CYCLE)],
                s=46,
                label=str(p),
            )
        for _, r in (
            sub_c.reindex(
                sub_c["shapley_composition_contrib"].abs().sort_values(ascending=False).index
            )
            .head(6)
            .iterrows()
        ):
            ax_c.annotate(
                f"{r['identity']} ({r['programme']})",
                (r["clr_shift"], r["shapley_composition_contrib"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.0,
            )
        ax_c.set_xlabel("Standard DA: identity CLR shift")
        ax_c.set_ylabel("Shapley composition contribution")
        ax_c.set_title("C. Standard DA vs bulk composition impact")
        _style_ax(ax_c)
        ax_c.legend(frameon=False, fontsize=8)
    else:
        ax_c.text(0.5, 0.5, "Supply da= to bridge DA shifts", ha="center", va="center")
        ax_c.axis("off")

    # Panel D: DE coverage OR Milo/LEMUR sub-state mechanism counts.
    cov = bridge.identity_de_coverage
    if len(cov):
        cov_s = cov.sort_values("n_de_total", ascending=True)
        yd = np.arange(len(cov_s))
        ax_d.barh(
            yd,
            cov_s["n_de_in_programmes"],
            color=PALETTE["activity"],
            label="In reproducible programmes",
        )
        ax_d.barh(
            yd,
            cov_s["n_de_uncaptured"],
            left=cov_s["n_de_in_programmes"],
            color="#CCCCCC",
            label="Lineage-specific residual DE",
        )
        ax_d.set_yticks(yd, cov_s["identity"])
        ax_d.set_xlabel("Significant DE genes (FDR < 0.05)")
        ax_d.set_title("D. DE gene coverage by braidlet programmes")
        _style_ax(ax_d)
        ax_d.legend(frameon=False, fontsize=8)
    elif milo_bridge is not None and len(milo_bridge):
        vc = milo_bridge["activity_mechanism"].value_counts()
        ax_d.barh(np.arange(len(vc)), vc.to_numpy(), color=PALETTE["composition"])
        ax_d.set_yticks(np.arange(len(vc)), vc.index)
        ax_d.set_xlabel("Programme x identity pairs")
        ax_d.set_title("D. Milo / miloDE / LEMUR mechanism split")
        _style_ax(ax_d)
    else:
        ax_d.text(0.5, 0.5, "Supply de= or milo/lemur to populate", ha="center", va="center")
        ax_d.axis("off")

    fig.subplots_adjust(wspace=0.30, hspace=0.36)
    return fig, {
        "summary": bridge.summary,
        "programme_de": bridge.programme_de,
        "identity_de_coverage": bridge.identity_de_coverage,
        "identity_da_bridge": bridge.identity_da_bridge,
    }


def plot_all(
    analysis,
    out_dir,
    formats=("pdf", "png"),
    *,
    de=None,
    da=None,
    bridge=None,
    milo_bridge=None,
    coexpression=None,
) -> list[Path]:
    """Generate up to 5 core figures and source_data CSVs under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = out / "source_data"
    src.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if analysis.components is not None and len(analysis.components):
        fig, data = plot_decomposition(analysis)
        written.extend(_save_fig(fig, out / "decomposition", formats=formats))
        data.to_csv(src / "decomposition.csv", index=False)

        if analysis.profiles is not None and len(analysis.profiles):
            fig, pdata = plot_pairing(analysis)
            written.extend(_save_fig(fig, out / "pairing", formats=formats))
            pdata["donors"].to_csv(src / "pairing_donors.csv", index=False)
            pdata["coupling"].to_csv(src / "pairing_coupling.csv", index=False)

    if analysis.contrast is not None:
        fig, data = plot_contrast(analysis.contrast)
        written.extend(_save_fig(fig, out / "contrast", formats=formats))
        data["split"].to_csv(src / "contrast_split.csv", index=False)
        data["scatter"].to_csv(src / "contrast_scatter.csv", index=False)

    if any(
        x is not None and (not isinstance(x, pd.DataFrame) or len(x) > 0)
        for x in (de, da, bridge, milo_bridge)
    ):
        fig, bdata = plot_bridge(analysis, de=de, da=da, bridge=bridge, milo_bridge=milo_bridge)
        written.extend(_save_fig(fig, out / "bridge", formats=formats))
        bdata["summary"].to_csv(src / "bridge_summary.csv", index=False)

    if coexpression is not None and len(coexpression.pairs):
        fig, cdata = plot_coexpression(coexpression)
        written.extend(_save_fig(fig, out / "coexpression", formats=formats))
        cdata["pairs"].to_csv(src / "coexpression_pairs.csv", index=False)
    return written


decomposition = plot_decomposition
pairing = plot_pairing
contrast = plot_contrast
coexpression = plot_coexpression
bridge = plot_bridge
all = plot_all

__all__ = [
    "PALETTE",
    "all",
    "bridge",
    "coexpression",
    "contrast",
    "decomposition",
    "pairing",
    "plot_all",
    "plot_bridge",
    "plot_coexpression",
    "plot_contrast",
    "plot_decomposition",
    "plot_pairing",
]
