"""Unified headless scientific figures for ``braidlet`` v1.0 (lazy matplotlib).

Six functions operating directly on a :class:`~braidlet.Braidlet` model (or
:class:`~braidlet._bridge.BridgeResult`):
  - ``variance``: Stacked ``V_obs = C + A + I + Delta`` shares + Delta 95% CI forest.
  - ``telescoping``: Parent shift decomposed into child intrinsic DE + sub-lineage turnover.
  - ``pairing``: Donor composition vs activity coordinate scatter (every donor a point).
  - ``contrast``: Zero-leakage Kitagawa–Oaxaca / Shapley split bars with bulk-shift marker.
  - ``celltypes``: Node-level abundance (CLR) vs within-cell-type activity shifts.
  - ``bridge``: External DE/DA concordance against ``braidlet`` shifts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Plotting requires matplotlib. Install with: pip install 'braidlet[plot]'"
    ) from exc

# Colorblind-safe Okabe-Ito palette keyed by semantic role.
PALETTE = {
    "composition": "#0072B2",
    "activity": "#E69F00",
    "interaction": "#009E73",
    "delta": "#D55E00",
    "intrinsic": "#E69F00",
    "turnover": "#0072B2",
    "bulk": "#111111",
    "composite": "#CC79A7",
    "neutral": "#666666",
    "positive": "#B2182B",
    "negative": "#2166AC",
}
_CAT_CYCLE = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
    "#999999",
)
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8.5)
    ax.title.set_fontsize(10.0)
    ax.xaxis.label.set_fontsize(9.0)
    ax.yaxis.label.set_fontsize(9.0)


def _new_fig(nrows: int = 1, ncols: int = 2, figsize: tuple[float, float] = (10.5, 4.2)):
    fig = Figure(figsize=figsize, dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols)
    return fig, axes


def _maybe_save(fig: Figure, df: pd.DataFrame, save: str | Path | None) -> None:
    if save is None:
        return
    stem = Path(save)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{fmt}"), dpi=300, bbox_inches="tight")
    df.to_csv(stem.with_suffix(".csv"), index=False)


def _p_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def variance(
    model,
    *,
    tier: str | None = None,
    save: str | Path | None = None,
):
    """Two-panel variance decomposition shares and pairing gap ``Delta`` with 95% CI."""
    vdf = model._last_variance if hasattr(model, "_last_variance") else model
    if vdf is None:
        vdf = model.variance()
    df = vdf.copy()
    if df.empty:
        raise ValueError("No variance rows available to plot")
    if tier is not None and "tier" in df.columns:
        df = df[df["tier"] == tier].copy()
    elif "tier" in df.columns and df["tier"].nunique() > 1:
        # Show all strata x features x tiers clearly labeled
        pass

    has_st = "stratum" in df.columns and df["stratum"].nunique() > 1
    has_t = "tier" in df.columns and df["tier"].nunique() > 1
    labels = []
    for r in df.itertuples(index=False):
        parts = []
        if has_st:
            parts.append(str(r.stratum))
        parts.append(str(r.feature))
        if has_t:
            parts.append(f"[{r.tier}]")
        labels.append(" : ".join(parts))
    df["label"] = labels
    y = np.arange(len(df))
    fig, (ax1, ax2) = _new_fig(1, 2, figsize=(11.0, max(3.6, 0.45 * len(df) + 1.5)))

    comp_cols = [
        ("composition_share", PALETTE["composition"], "Composition (C)"),
        ("activity_share", PALETTE["activity"], "Activity (A)"),
        ("interaction_share", PALETTE["interaction"], "Interaction (I)"),
        ("delta_share", PALETTE["delta"], "Pairing (Δ)"),
    ]
    pos_l = np.zeros(len(df))
    neg_l = np.zeros(len(df))
    for col, color, lbl in comp_cols:
        vals = np.nan_to_num(df[col].to_numpy(float), nan=0.0)
        pos = np.where(vals >= 0, vals, 0.0)
        neg = np.where(vals < 0, vals, 0.0)
        ax1.barh(y, pos, left=pos_l, color=color, height=0.66, label=lbl)
        ax1.barh(y, neg, left=neg_l, color=color, height=0.66)
        pos_l += pos
        neg_l += neg
    ax1.axvline(0.0, color="#222222", lw=0.8)
    ax1.axvline(1.0, color="#888888", lw=0.8, ls="--")
    ax1.set_yticks(y, df["label"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Share of observed variance ($V_{\\mathrm{obs}}$)")
    ax1.set_title("Variance decomposition shares")
    _style_ax(ax1)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8)

    ds = df["delta_share"].to_numpy(float)
    lo = df["delta_share_low"].to_numpy(float) if "delta_share_low" in df.columns else ds
    hi = df["delta_share_high"].to_numpy(float) if "delta_share_high" in df.columns else ds
    ok = np.isfinite(ds)
    ax2.axvline(0.0, color="#222222", lw=0.9, ls="--")
    ci_ok = ok & np.isfinite(lo) & np.isfinite(hi)
    if ci_ok.any():
        ax2.hlines(y[ci_ok], lo[ci_ok], hi[ci_ok], color=PALETTE["delta"], lw=1.8)
    if ok.any():
        ax2.scatter(
            ds[ok], y[ok], color=PALETTE["delta"], s=36, zorder=3, label="Δ / $V_{\\mathrm{obs}}$"
        )
    if "delta_perm_p" in df.columns:
        for yi, (d_i, hi_i, p_i) in enumerate(
            zip(
                ds,
                np.where(np.isfinite(hi), hi, ds),
                df["delta_perm_p"].to_numpy(float),
                strict=True,
            )
        ):
            st = _p_stars(p_i)
            if st and np.isfinite(d_i):
                ax2.text(
                    max(d_i, hi_i) + 0.02,
                    yi,
                    st,
                    va="center",
                    color=PALETTE["delta"],
                    fontweight="bold",
                    fontsize=9,
                )
    ax2.set_yticks(y, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Pairing share ($\\Delta / V_{\\mathrm{obs}}$)")
    ax2.set_title("Pairing gap Δ (95% jackknife CI)")
    _style_ax(ax2)
    fig.subplots_adjust(wspace=0.12, bottom=0.22)
    _maybe_save(fig, df, save)
    return fig


def telescoping(
    model,
    *,
    feature: str | None = None,
    save: str | Path | None = None,
):
    """Exact bottom-up parent-to-child shift telescoping bars (intrinsic vs turnover)."""
    tdf = model.telescoping() if hasattr(model, "telescoping") else model
    df = tdf.copy()
    if df.empty:
        raise ValueError("No multi-tier telescoping rows available (requires >=2 tiers)")
    if feature is not None:
        df = df[df["feature"].astype(str) == str(feature)].copy()
        if df.empty:
            raise ValueError(f"Feature {feature!r} not found in telescoping table")

    df = df.sort_values("parent_activity_shift", key=np.abs, ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    show_feat = df["feature"].nunique() > 1
    labels = []
    for r in df.itertuples(index=False):
        tag = " [+other]" if bool(getattr(r, "has_residual_other", False)) else ""
        qc = getattr(r, "telescoping_qc_status", None)
        qtag = f" [{qc}]" if (qc is not None and qc != "clean") else ""
        lbl = f"{r.parent} : {r.feature}" if show_feat else str(r.parent)
        labels.append(f"{lbl}{tag}{qtag}")

    fig, ax = _new_fig(1, 1, figsize=(8.2, max(3.4, 0.48 * len(df) + 1.4)))
    intr = df["child_intrinsic_shift"].to_numpy(float)
    turn = df["sublineage_turnover_shift"].to_numpy(float)
    tot = df["parent_activity_shift"].to_numpy(float)

    pos_l = np.zeros(len(df))
    neg_l = np.zeros(len(df))
    for vals, color, lbl in (
        (intr, PALETTE["intrinsic"], "Child intrinsic activation"),
        (turn, PALETTE["turnover"], "Sub-lineage turnover"),
    ):
        pos = np.where(vals >= 0, vals, 0.0)
        neg = np.where(vals < 0, vals, 0.0)
        ax.barh(y, pos, left=pos_l, color=color, height=0.62, label=lbl)
        ax.barh(y, neg, left=neg_l, color=color, height=0.62)
        pos_l += pos
        neg_l += neg

    ax.scatter(
        tot, y, color=PALETTE["bulk"], marker="D", s=34, zorder=4, label="Parent activity shift"
    )
    ax.axvline(0.0, color="#222222", lw=0.9, ls="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Parent shift decomposition (score units)")
    ax.set_title("Multi-tier branch telescoping")
    _style_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.22)
    _maybe_save(fig, df, save)
    return fig


def pairing(
    model,
    *,
    feature: str | None = None,
    tier: str | None = None,
    color_by: str | None = None,
    save: str | Path | None = None,
):
    """Donor-level scatter of composition vs activity coordinates (one point per sample)."""
    ddf = model.donors(tier=tier) if hasattr(model, "donors") else model
    df = ddf.copy()
    if df.empty:
        raise ValueError("No donor coordinates available")
    feat = str(df["feature"].iloc[0]) if feature is None else str(feature)
    df = df[df["feature"].astype(str) == feat].copy()
    if df.empty:
        raise ValueError(f"Feature {feat!r} not found in donor coordinates")

    fig, ax = _new_fig(1, 1, figsize=(5.8, 4.8))
    ax.axvline(0.0, color="#888888", lw=0.8, ls="--")
    ax.axhline(0.0, color="#888888", lw=0.8, ls="--")

    if color_by is not None and color_by in df.columns:
        groups = sorted(df[color_by].dropna().astype(str).unique().tolist())
        for gi, grp in enumerate(groups):
            sub = df[df[color_by].astype(str) == grp]
            ax.scatter(
                sub["composition_coord"],
                sub["activity_coord"],
                color=_CAT_CYCLE[gi % len(_CAT_CYCLE)],
                marker=_MARKERS[gi % len(_MARKERS)],
                s=36,
                alpha=0.85,
                label=f"{grp} (n={len(sub)})",
            )
        ax.legend(frameon=False, fontsize=8, loc="best")
    else:
        ax.scatter(
            df["composition_coord"],
            df["activity_coord"],
            color=PALETTE["composition"],
            s=36,
            alpha=0.85,
            label=f"Samples (n={len(df)})",
        )

    c_v = df["composition_coord"].to_numpy(float)
    a_v = df["activity_coord"].to_numpy(float)
    if len(c_v) >= 3 and np.std(c_v) > 1e-12 and np.std(a_v) > 1e-12:
        r_val = float(np.corrcoef(c_v, a_v)[0, 1])
        ax.set_title(f"{feat}: donor pairing anatomy ($r = {r_val:+.2f}$, $n = {len(df)}$)")
    else:
        ax.set_title(f"{feat}: donor pairing anatomy ($n = {len(df)}$)")
    ax.set_xlabel("Composition coordinate $\\langle \\hat\\pi_s - \\bar\\pi, \\bar\\mu \\rangle$")
    ax.set_ylabel("Activity coordinate $\\langle \\bar\\pi, \\hat\\mu_s - \\bar\\mu \\rangle$")
    _style_ax(ax)
    _maybe_save(fig, df, save)
    return fig


def contrast(
    model,
    *,
    save: str | Path | None = None,
):
    """Zero-leakage contrast decomposition (composition, activity, interaction, bulk shift)."""
    con = getattr(model, "_last_contrast", model)
    if con is None or not hasattr(con, "donor_split"):
        raise ValueError("Run model.contrast(exposure) first or pass a TreeContrastResult")
    df = con.donor_split.copy()
    if df.empty:
        raise ValueError("Contrast split table is empty")

    y = np.arange(len(df))
    fig, ax = _new_fig(1, 1, figsize=(8.4, max(3.4, 0.55 * len(df) + 1.5)))
    pos_l = np.zeros(len(df))
    neg_l = np.zeros(len(df))
    for col, color, lbl in (
        ("composition", PALETTE["composition"], "Composition"),
        ("activity", PALETTE["activity"], "Activity"),
        ("interaction_shift", PALETTE["interaction"], "Interaction shift"),
    ):
        vals = np.nan_to_num(df[col].to_numpy(float), nan=0.0)
        pos = np.where(vals >= 0, vals, 0.0)
        neg = np.where(vals < 0, vals, 0.0)
        ax.barh(y, pos, left=pos_l, color=color, height=0.60, label=lbl)
        ax.barh(y, neg, left=neg_l, color=color, height=0.60)
        pos_l += pos
        neg_l += neg

    ax.scatter(
        df["bulk_shift"].to_numpy(float),
        y,
        color=PALETTE["bulk"],
        marker="D",
        s=36,
        zorder=4,
        label="Bulk shift",
    )
    ax.axvline(0.0, color="#222222", lw=0.9, ls="--")

    labels = []
    for r in df.itertuples(index=False):
        st_c = _p_stars(float(r.composition_p))
        st_a = _p_stars(float(r.activity_p))
        suffix = f" [C:{st_c or 'ns'}, A:{st_a or 'ns'}]"
        labels.append(f"{r.feature}{suffix}")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    exp_t = str(df["exposure_type"].iloc[0]) if "exposure_type" in df.columns else "contrast"
    ax.set_xlabel(
        "Exposure shift (score units)" if exp_t == "binary" else "Slope per unit exposure"
    )
    ax.set_title("Donor-level contrast decomposition (adaptive frontier F)")
    _style_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.22)
    _maybe_save(fig, df, save)
    return fig


def celltypes(
    model,
    *,
    feature: str | None = None,
    top_n: int = 18,
    frontier_only: bool = True,
    save: str | Path | None = None,
):
    """Dual panel: per-node abundance (CLR shift) and within-cell-type activity shift."""
    con = getattr(model, "_last_contrast", model)
    if con is None or not hasattr(con, "celltypes"):
        raise ValueError("Run model.contrast(exposure) first or pass a TreeContrastResult")
    df = con.celltypes.copy()
    if frontier_only and "in_frontier" in df.columns:
        df = df[df["in_frontier"]].copy()
    feat = str(df["feature"].iloc[0]) if feature is None else str(feature)
    df = df[df["feature"].astype(str) == feat].copy()
    if df.empty:
        raise ValueError(f"No celltype rows for feature {feat!r}")

    df["_score"] = np.nan_to_num(df["activity_shift"].abs(), nan=0.0) + np.nan_to_num(
        df["clr_shift"].abs(), nan=0.0
    )
    df = df.sort_values("_score", ascending=False).head(top_n).reset_index(drop=True)
    y = np.arange(len(df))

    fig, (ax1, ax2) = _new_fig(1, 2, figsize=(10.8, max(3.8, 0.38 * len(df) + 1.5)))
    is_comp = (
        df["is_composite"].to_numpy(bool)
        if "is_composite" in df.columns
        else np.zeros(len(df), bool)
    )

    clr = df["clr_shift"].to_numpy(float)
    clr_se = df["clr_se"].to_numpy(float) if "clr_se" in df.columns else np.full(len(df), np.nan)
    ax1.axvline(0.0, color="#222222", lw=0.8, ls="--")
    for i in range(len(df)):
        if not np.isfinite(clr[i]):
            continue
        col = PALETTE["composite"] if is_comp[i] else PALETTE["composition"]
        if np.isfinite(clr_se[i]):
            ax1.hlines(
                y[i], clr[i] - 1.96 * clr_se[i], clr[i] + 1.96 * clr_se[i], color=col, lw=1.6
            )
        ax1.scatter(clr[i], y[i], color=col, s=34, zorder=3)
    ax1.set_yticks(y, df["node"].astype(str))
    ax1.invert_yaxis()
    ax1.set_xlabel("Abundance shift (CLR ± 95% CI)")
    ax1.set_title(f"{feat}: abundance shift")
    _style_ax(ax1)

    act = df["activity_shift"].to_numpy(float)
    act_se = df["activity_se"].to_numpy(float)
    ax2.axvline(0.0, color="#222222", lw=0.8, ls="--")
    for i in range(len(df)):
        if not np.isfinite(act[i]):
            continue
        col = PALETTE["composite"] if is_comp[i] else PALETTE["activity"]
        if np.isfinite(act_se[i]):
            ax2.hlines(
                y[i], act[i] - 1.96 * act_se[i], act[i] + 1.96 * act_se[i], color=col, lw=1.6
            )
        ax2.scatter(act[i], y[i], color=col, s=34, zorder=3)
    ax2.set_yticks(y, [""] * len(df))
    ax2.invert_yaxis()
    ax2.set_xlabel("Within-node activity shift (± 95% CI)")
    ax2.set_title(f"{feat}: activity shift")
    _style_ax(ax2)
    fig.subplots_adjust(wspace=0.10)
    _maybe_save(fig, df.drop(columns=["_score"]), save)
    return fig


def bridge(
    bridge_res,
    *,
    save: str | Path | None = None,
):
    """Two-panel bridge view: DE overlap vs activity shift and external DA vs braidlet CLR."""
    if hasattr(bridge_res, "_last_bridge") and bridge_res._last_bridge is not None:
        bridge_res = bridge_res._last_bridge
    pde = bridge_res.programme_de
    ida = bridge_res.identity_da

    fig, (ax1, ax2) = _new_fig(1, 2, figsize=(10.4, 4.3))
    if pde is not None and not pde.empty:
        ok = np.isfinite(pde["braidlet_activity_shift"]) & np.isfinite(pde["de_overlap_frac"])
        sub = pde[ok]
        ax1.axvline(0.0, color="#888888", lw=0.8, ls="--")
        ax1.scatter(
            sub["braidlet_activity_shift"],
            sub["de_overlap_frac"],
            color=PALETTE["activity"],
            s=36,
            alpha=0.85,
        )
        ax1.set_xlabel("braidlet activity shift")
        ax1.set_ylabel("Top-gene DE overlap fraction")
        ax1.set_title(f"External DE concordance ($n = {len(sub)}$)")
    else:
        ax1.text(0.5, 0.5, "No external DE table attached", ha="center", va="center")
        ax1.set_title("External DE concordance")
    _style_ax(ax1)

    if ida is not None and not ida.empty:
        ok = np.isfinite(ida["external_clr_shift"]) & np.isfinite(ida["braidlet_clr_shift"])
        sub = ida[ok].drop_duplicates(subset=["identity"])
        ax2.axvline(0.0, color="#888888", lw=0.8, ls="--")
        ax2.axhline(0.0, color="#888888", lw=0.8, ls="--")
        ax2.scatter(
            sub["external_clr_shift"],
            sub["braidlet_clr_shift"],
            color=PALETTE["composition"],
            s=38,
            alpha=0.85,
        )
        ax2.set_xlabel("External DA shift (CLR / logFC)")
        ax2.set_ylabel("braidlet TLN CLR shift")
        ax2.set_title(f"External DA concordance ($n = {len(sub)}$)")
    else:
        ax2.text(0.5, 0.5, "No external DA table attached", ha="center", va="center")
        ax2.set_title("External DA concordance")
    _style_ax(ax2)

    fig.tight_layout()
    _maybe_save(fig, bridge_res.summary, save)
    return fig


__all__ = ["PALETTE", "bridge", "celltypes", "contrast", "pairing", "telescoping", "variance"]
