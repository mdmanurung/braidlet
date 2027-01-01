#!/usr/bin/env python3
"""Render braidlet v1.0.0 Stephenson 2021 + TMS Spleen proof figures in house plotnine style.

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet UV_LINK_MODE=copy uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python scripts/02_render-proof-figures.py \
      runs/v1_proof_figures/tables runs/v1_proof_figures

Outputs (in <out_dir>, 3 files per figure):
  fig1_v1_stephenson_telescoping.{pdf,png,csv}
  fig2_v1_variance_and_longitudinal.{pdf,png,csv}
  fig3_v1_audit_and_tms.{pdf,png,csv}
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from plotnine import (
    aes,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    geom_col,
    geom_hline,
    geom_point,
    geom_text,
    geom_tile,
    ggplot,
    labs,
    position_dodge,
    scale_colour_manual,
    scale_fill_manual,
    theme,
    theme_classic,
)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
GREY = "#7F7F7F"

PRETTY_FEAT = {
    "ISG_IFN": "Type I IFN",
    "Myeloid_Alarmin": "Myeloid alarmin",
    "Cytotoxic": "Cytotoxic",
    "Plasmablast": "Plasmablast",
    "T_Naive": "Naive T",
}
PRETTY_PARENT = {
    "B_lineage": "B lineage",
    "CD8_T": "CD8+ T",
    "Myeloid": "Myeloid",
    "NK": "NK",
    "Unconv_T": "Unconv. T",
}


def _fdr_star(val: float) -> str:
    if pd.isna(val):
        return ""
    if val < 0.01:
        return "**"
    if val <= 0.05:
        return "*"
    return ""


def _house_theme() -> theme:
    return theme_classic(base_size=8) + theme(
        axis_title=element_text(size=8),
        axis_text=element_text(size=7, colour="black"),
        plot_title=element_text(size=8.2, face="bold"),
        legend_title=element_text(size=7.5),
        legend_text=element_text(size=6.8),
        legend_position="bottom",
        axis_line=element_line(colour="black", size=0.6),
        strip_background=element_blank(),
    )


def _compose(plots: list[tuple[str, object]], out_stem: Path, src_df: pd.DataFrame) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    n = len(plots)
    fig, axes = plt.subplots(1, n, figsize=(183 / 25.4, 78 / 25.4), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (letter, p) in zip(axes, plots, strict=True):
        p_fig = p.draw()
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(p_fig)
        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())
        plt.close(p_fig)
        ax.imshow(buf)
        ax.axis("off")
        ax.text(
            0.01, 0.99, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top"
        )
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    src_df.to_csv(f"{out_stem}.csv", index=False)


def _melt_with_fdr(df: pd.DataFrame, axes_cols: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        feat = PRETTY_FEAT.get(str(r["feature"]), str(r["feature"]))
        for val_col, fdr_col, lbl in axes_cols:
            v = float(r[val_col])
            fdr = float(r[fdr_col]) if fdr_col in df.columns else np.nan
            rows.append(
                {
                    "feature": feat,
                    "axis": lbl,
                    "value": v,
                    "fdr": fdr,
                    "star": _fdr_star(fdr),
                }
            )
    out = pd.DataFrame(rows)
    span = max(float(out["value"].abs().max()), 1e-6)
    out["star_y"] = np.where(
        out["value"] >= 0, out["value"] + 0.06 * span, out["value"] - 0.06 * span
    )
    return out


def main() -> None:
    tab_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_proof_figures/tables")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/v1_proof_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: COVID contrast + 6->42 hierarchical lineage decomposition + severity cancellation
    cov = pd.read_csv(tab_dir / "fig1_covid_contrast.csv")
    tele = pd.read_csv(tab_dir / "fig1_covid_telescoping.csv")
    sev = pd.read_csv(tab_dir / "fig1_severity_slopes.csv")

    d1a = _melt_with_fdr(
        cov,
        [
            ("composition", "composition_fdr", "Composition"),
            ("activity", "activity_fdr", "Intrinsic expr."),
        ],
    )
    p1a = (
        ggplot(d1a, aes(x="feature", y="value", fill="axis"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + geom_text(
            aes(y="star_y", label="star"),
            position=position_dodge(width=0.72),
            size=7,
            colour="black",
        )
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"Composition": BLUE, "Intrinsic expr.": ORANGE})
        + labs(
            title="COVID-19 vs Healthy (6→42, 100% cells)",
            x="",
            y="Exposure shift (* FDR≤0.05, ** <0.01)",
            fill="",
        )
        + _house_theme()
    )

    tele_sel = tele[
        ((tele["parent"] == "CD8_T") & (tele["feature"] == "Cytotoxic"))
        | ((tele["parent"] == "NK") & (tele["feature"] == "Cytotoxic"))
        | ((tele["parent"] == "Myeloid") & (tele["feature"] == "Myeloid_Alarmin"))
        | ((tele["parent"] == "B_lineage") & (tele["feature"] == "Plasmablast"))
    ].copy()
    tele_sel["label"] = (
        tele_sel["parent"].map(lambda x: PRETTY_PARENT.get(str(x), str(x)))
        + ": "
        + tele_sel["feature"].map(lambda x: PRETTY_FEAT.get(str(x), str(x)))
    )
    d1b = tele_sel.melt(
        id_vars=["label"],
        value_vars=["child_intrinsic_shift", "sublineage_turnover_shift"],
        var_name="component",
        value_name="shift",
    )
    d1b["component"] = d1b["component"].map(
        {
            "child_intrinsic_shift": "Within-subtype expr.",
            "sublineage_turnover_shift": "Fine-subtype comp.",
        }
    )
    p1b = (
        ggplot(d1b, aes(x="label", y="shift", fill="component"))
        + geom_col(width=0.62)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(
            values={"Within-subtype expr.": ORANGE, "Fine-subtype comp.": BLUE}
        )
        + labs(
            title="Hierarchical lineage decomposition (6→42)",
            x="",
            y="Broad-lineage shift decomposition",
            fill="",
        )
        + _house_theme()
    )

    d1c = _melt_with_fdr(
        sev,
        [
            ("composition", "composition_fdr", "Composition"),
            ("activity", "activity_fdr", "Intrinsic expr."),
            ("total", "total_fdr", "Model total"),
        ],
    )
    p1c = (
        ggplot(d1c, aes(x="feature", y="value", fill="axis"))
        + geom_col(position=position_dodge(width=0.75), width=0.65)
        + geom_text(
            aes(y="star_y", label="star"),
            position=position_dodge(width=0.75),
            size=6.5,
            colour="black",
        )
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(
            values={"Composition": BLUE, "Intrinsic expr.": ORANGE, "Model total": GREY}
        )
        + labs(
            title="Clinical severity 0–5 slope cancellation",
            x="",
            y="Slope per severity step (* FDR≤0.05)",
            fill="",
        )
        + _house_theme()
    )
    _compose(
        [("a", p1a), ("b", p1b), ("c", p1c)],
        out_dir / "fig1_v1_stephenson_telescoping",
        pd.concat(
            [d1a.assign(panel="a"), d1b.assign(panel="b"), d1c.assign(panel="c")],
            ignore_index=True,
        ),
    )

    # Fig 2: Multi-tier variance shares (COVID-19) + 6->42 transfer + Paired D0->D28
    vdf = pd.read_csv(tab_dir / "fig1_curated_variance_tiers.csv")
    v_cov = vdf[(vdf["stratum"] == "Covid") & (vdf["tier"] == "author_cell_type")].copy()
    v_cov["feature"] = v_cov["feature"].map(lambda x: PRETTY_FEAT.get(str(x), str(x)))
    d2a = v_cov.melt(
        id_vars=["feature"],
        value_vars=["composition_share", "activity_share", "interaction_share", "delta_share"],
        var_name="component",
        value_name="share",
    )
    d2a["component"] = d2a["component"].map(
        {
            "composition_share": "Comp. (C)",
            "activity_share": "Expr. (A)",
            "interaction_share": "Inter. (I)",
            "delta_share": "Coupling (Δ)",
        }
    )
    p2a = (
        ggplot(d2a, aes(x="feature", y="share", fill="component"))
        + geom_col(width=0.62)
        + coord_flip()
        + scale_fill_manual(
            values={
                "Comp. (C)": BLUE,
                "Expr. (A)": ORANGE,
                "Inter. (I)": GREEN,
                "Coupling (Δ)": VERMILION,
            }
        )
        + labs(
            title="COVID-19 42-subtype variance (Site-adjusted)",
            x="",
            y="Share of total variance",
            fill="",
        )
        + _house_theme()
    )

    d2b = v_cov.melt(
        id_vars=["feature"],
        value_vars=["delta_comp_from_coarse", "delta_act_from_coarse", "delta_delta_from_coarse"],
        var_name="transfer",
        value_name="shift",
    )
    d2b["transfer"] = d2b["transfer"].map(
        {
            "delta_comp_from_coarse": "ΔC (6→42)",
            "delta_act_from_coarse": "ΔA (6→42)",
            "delta_delta_from_coarse": "ΔΔ (6→42)",
        }
    )
    p2b = (
        ggplot(d2b, aes(x="feature", y="shift", fill="transfer"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(
            values={"ΔC (6→42)": BLUE, "ΔA (6→42)": ORANGE, "ΔΔ (6→42)": VERMILION}
        )
        + labs(
            title="Exact 6→42 variance transfer (constant total)",
            x="",
            y="Variance transfer",
            fill="",
        )
        + _house_theme()
    )

    paired = pd.read_csv(tab_dir / "fig2_paired_curated.csv")
    d2c = _melt_with_fdr(
        paired,
        [
            ("composition", "composition_fdr", "Composition"),
            ("activity", "activity_fdr", "Intrinsic expr."),
        ],
    )
    p2c = (
        ggplot(d2c, aes(x="feature", y="value", fill="axis"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + geom_text(
            aes(y="star_y", label="star"),
            position=position_dodge(width=0.72),
            size=7,
            colour="black",
        )
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"Composition": BLUE, "Intrinsic expr.": ORANGE})
        + labs(
            title="Paired Day 0→28 curated shifts (n = 10)",
            x="",
            y="Day 28 − Day 0 shift (* FDR≤0.05)",
            fill="",
        )
        + _house_theme()
    )
    _compose(
        [("a", p2a), ("b", p2b), ("c", p2c)],
        out_dir / "fig2_v1_variance_and_longitudinal",
        pd.concat(
            [d2a.assign(panel="a"), d2b.assign(panel="b"), d2c.assign(panel="c")],
            ignore_index=True,
        ),
    )

    # Fig 3: Donor abundance-expression coupling + 5x5 kNN boundary audit tile + TMS spleen
    dc = pd.read_csv(tab_dir / "fig3_donor_coords.csv")
    feat_pick = "P4" if "P4" in set(dc["feature"]) else str(dc["feature"].iloc[0])
    dc_p = dc[dc["feature"] == feat_pick].copy()
    dc_p["Status_lbl"] = dc_p["Status"].map({"Covid": "COVID-19", "Healthy": "Healthy"})
    feat_lbl = "P4: Type I IFN" if feat_pick == "P4" else feat_pick
    p3a = (
        ggplot(dc_p, aes(x="composition_coord", y="activity_coord", colour="Status_lbl"))
        + geom_point(size=1.8, alpha=0.85)
        + scale_colour_manual(values={"COVID-19": VERMILION, "Healthy": BLUE})
        + labs(
            title=f"Abundance–expression coupling ({feat_lbl})",
            x="Composition coordinate",
            y="Intrinsic expression coordinate",
            colour="",
        )
        + _house_theme()
    )

    qc = pd.read_csv(tab_dir / "fig4_telescoping_qc.csv").copy()
    qc["parent_lbl"] = qc["parent"].map(lambda x: PRETTY_PARENT.get(str(x), str(x)))
    qc["feature_lbl"] = qc["feature"].map(lambda x: PRETTY_FEAT.get(str(x), str(x)))
    qc["status_lbl"] = qc["telescoping_qc_status"].map(
        {
            "clean": "Clean",
            "caution_bleed": "Caution: overlap",
            "artifact_risk": "Artifact risk",
        }
    )
    p3b = (
        ggplot(qc, aes(x="feature_lbl", y="parent_lbl", fill="status_lbl"))
        + geom_tile(colour="white", size=0.6)
        + scale_fill_manual(
            values={
                "Clean": GREEN,
                "Caution: overlap": ORANGE,
                "Artifact risk": VERMILION,
            }
        )
        + labs(
            title="6→42 nearest-neighbor boundary audit",
            x="",
            y="",
            fill="",
        )
        + _house_theme()
        + theme(axis_text_x=element_text(angle=35, ha="right", size=6.5, colour="black"))
    )

    tms_path = tab_dir / "fig5_tms_variance.csv"
    panels = [("a", p3a), ("b", p3b)]
    srcs = [dc_p.assign(panel="a"), qc.assign(panel="b")]
    if tms_path.exists():
        tms_v = pd.read_csv(tms_path)
        tms_f = tms_v[tms_v["tier"] == tms_v["tier"].iloc[-1]].copy()
        d3c = tms_f.melt(
            id_vars=["feature"],
            value_vars=["composition_share", "activity_share", "delta_share"],
            var_name="component",
            value_name="share",
        )
        d3c["component"] = d3c["component"].map(
            {
                "composition_share": "Comp. (C)",
                "activity_share": "Expr. (A)",
                "delta_share": "Coupling (Δ)",
            }
        )
        p3c = (
            ggplot(d3c, aes(x="feature", y="share", fill="component"))
            + geom_col(width=0.6)
            + coord_flip()
            + scale_fill_manual(
                values={
                    "Comp. (C)": BLUE,
                    "Expr. (A)": ORANGE,
                    "Coupling (Δ)": VERMILION,
                }
            )
            + labs(
                title="Mouse spleen smoke check (n = 13)",
                x="",
                y="Share of total variance",
                fill="",
            )
            + _house_theme()
        )
        panels.append(("c", p3c))
        srcs.append(d3c.assign(panel="c"))

    _compose(panels, out_dir / "fig3_v1_audit_and_tms", pd.concat(srcs, ignore_index=True))
    print(f"[DONE] Rendered v1.0.0 proof figures -> {out_dir}")


if __name__ == "__main__":
    main()
