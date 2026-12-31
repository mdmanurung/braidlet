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


def _house_theme() -> theme:
    return theme_classic(base_size=8) + theme(
        axis_title=element_text(size=8),
        axis_text=element_text(size=7, colour="black"),
        plot_title=element_text(size=8.5, face="bold"),
        legend_title=element_text(size=7.5),
        legend_text=element_text(size=7),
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


def main() -> None:
    tab_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_proof_figures/tables")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs/v1_proof_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: COVID contrast + 6->42 exact telescoping + severity cancellation
    cov = pd.read_csv(tab_dir / "fig1_covid_contrast.csv")
    tele = pd.read_csv(tab_dir / "fig1_covid_telescoping.csv")
    sev = pd.read_csv(tab_dir / "fig1_severity_slopes.csv")

    d1a = cov.melt(
        id_vars=["feature"],
        value_vars=["composition", "activity"],
        var_name="axis",
        value_name="shift",
    )
    p1a = (
        ggplot(d1a, aes(x="feature", y="shift", fill="axis"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"composition": BLUE, "activity": ORANGE})
        + labs(
            title="COVID vs Healthy (6→42, 0% mass lost)", x="", y="Exposure shift (score)", fill=""
        )
        + _house_theme()
    )

    tele_sel = tele[
        ((tele["parent"] == "CD8_T") & (tele["feature"] == "Cytotoxic"))
        | ((tele["parent"] == "NK") & (tele["feature"] == "Cytotoxic"))
        | ((tele["parent"] == "Myeloid") & (tele["feature"] == "Myeloid_Alarmin"))
        | ((tele["parent"] == "B_lineage") & (tele["feature"] == "Plasmablast"))
    ].copy()
    tele_sel["label"] = tele_sel["parent"] + " : " + tele_sel["feature"]
    d1b = tele_sel.melt(
        id_vars=["label"],
        value_vars=["child_intrinsic_shift", "sublineage_turnover_shift"],
        var_name="component",
        value_name="shift",
    )
    d1b["component"] = d1b["component"].map(
        {
            "child_intrinsic_shift": "Child intrinsic",
            "sublineage_turnover_shift": "Sub-lineage turnover",
        }
    )
    p1b = (
        ggplot(d1b, aes(x="label", y="shift", fill="component"))
        + geom_col(width=0.62)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"Child intrinsic": ORANGE, "Sub-lineage turnover": BLUE})
        + labs(
            title="Exact 6→42 telescoping (res < 1e-15)",
            x="",
            y="Parent shift decomposition",
            fill="",
        )
        + _house_theme()
    )

    d1c = sev.melt(
        id_vars=["feature"],
        value_vars=["composition", "activity", "total"],
        var_name="axis",
        value_name="slope",
    )
    p1c = (
        ggplot(d1c, aes(x="feature", y="slope", fill="axis"))
        + geom_col(position=position_dodge(width=0.75), width=0.65)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"composition": BLUE, "activity": ORANGE, "total": GREY})
        + labs(title="Severity 0–5 slope cancellation", x="", y="Slope per severity step", fill="")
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

    # Fig 2: Multi-tier variance shares (Covid) + Global/Branch/Leaf + Paired D0->D28
    vdf = pd.read_csv(tab_dir / "fig1_curated_variance_tiers.csv")
    v_cov = vdf[(vdf["stratum"] == "Covid") & (vdf["tier"] == "author_cell_type")].copy()
    d2a = v_cov.melt(
        id_vars=["feature"],
        value_vars=["composition_share", "activity_share", "interaction_share", "delta_share"],
        var_name="component",
        value_name="share",
    )
    d2a["component"] = d2a["component"].map(
        {
            "composition_share": "C",
            "activity_share": "A",
            "interaction_share": "I",
            "delta_share": "Δ",
        }
    )
    p2a = (
        ggplot(d2a, aes(x="feature", y="share", fill="component"))
        + geom_col(width=0.62)
        + coord_flip()
        + scale_fill_manual(values={"C": BLUE, "A": ORANGE, "I": GREEN, "Δ": VERMILION})
        + labs(title="Covid 42-subtype variance (Site-adjusted)", x="", y="Share of V_obs", fill="")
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
            title="Exact 6→42 variance transfer (V_obs const)", x="", y="Variance transfer", fill=""
        )
        + _house_theme()
    )

    paired = pd.read_csv(tab_dir / "fig2_paired_curated.csv")
    d2c = paired.melt(
        id_vars=["feature"],
        value_vars=["composition", "activity"],
        var_name="axis",
        value_name="shift",
    )
    p2c = (
        ggplot(d2c, aes(x="feature", y="shift", fill="axis"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + geom_hline(yintercept=0.0, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"composition": BLUE, "activity": ORANGE})
        + labs(title="Paired D0→D28 (U = 10, Webb-6)", x="", y="D28 − D0 shift", fill="")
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

    # Fig 3: Unsupervised donor pairing + kNN audit QC + TMS mouse spleen
    dc = pd.read_csv(tab_dir / "fig3_donor_coords.csv")
    feat_pick = "P4" if "P4" in set(dc["feature"]) else str(dc["feature"].iloc[0])
    dc_p = dc[dc["feature"] == feat_pick].copy()
    feat_lbl = "P4: Type I IFN" if feat_pick == "P4" else feat_pick
    p3a = (
        ggplot(dc_p, aes(x="composition_coord", y="activity_coord", colour="Status"))
        + geom_point(size=1.8, alpha=0.85)
        + scale_colour_manual(values={"Covid": VERMILION, "Healthy": BLUE})
        + labs(
            title=f"Donor pairing ({feat_lbl}, n = 113)",
            x="Composition coord",
            y="Activity coord",
            colour="",
        )
        + _house_theme()
    )

    qc = pd.read_csv(tab_dir / "fig4_telescoping_qc.csv")
    qc_counts = qc["telescoping_qc_status"].value_counts().reset_index()
    qc_counts.columns = ["status", "count"]
    p3b = (
        ggplot(qc_counts, aes(x="status", y="count", fill="status"))
        + geom_col(width=0.55)
        + scale_fill_manual(
            values={"clean": GREEN, "caution_bleed": ORANGE, "artifact_risk": VERMILION},
            guide=None,
        )
        + labs(title="6→42 kNN telescoping QC", x="", y="Parent × feature pairs")
        + _house_theme()
    )

    tms_path = tab_dir / "fig5_tms_variance.csv"
    panels = [("a", p3a), ("b", p3b)]
    srcs = [dc_p.assign(panel="a"), qc_counts.assign(panel="b")]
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
                "composition_share": "Composition (C)",
                "activity_share": "Activity (A)",
                "delta_share": "Pairing (Δ)",
            }
        )
        p3c = (
            ggplot(d3c, aes(x="feature", y="share", fill="component"))
            + geom_col(width=0.6)
            + coord_flip()
            + scale_fill_manual(
                values={
                    "Composition (C)": BLUE,
                    "Activity (A)": ORANGE,
                    "Pairing (Δ)": VERMILION,
                }
            )
            + labs(title="TMS Mouse Spleen (n = 13, scran)", x="", y="Share of V_obs", fill="")
            + _house_theme()
        )
        panels.append(("c", p3c))
        srcs.append(d3c.assign(panel="c"))

    _compose(panels, out_dir / "fig3_v1_audit_and_tms", pd.concat(srcs, ignore_index=True))
    print(f"[DONE] Rendered v1.0.0 proof figures -> {out_dir}")


if __name__ == "__main__":
    main()
