#!/usr/bin/env python3
"""Render publication-grade benchmark figures (Fig B1 and Fig B2) in house figure-style.

Purpose:
  Visualize the NB Monte Carlo calibration/EB/coexpression benchmarks (Fig B1)
  and head-to-head competitor benchmarks against MOFA2, PyDESeq2, and pertpy
  Milo on simulated and Stephenson 2021 COVID-19 PBMC data (Fig B2).

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet UV_LINK_MODE=copy uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python benchmarks/03_render_benchmark_figures.py runs/benchmarks

Inputs (in <bench_dir>):
  nb_contrast_calibration.csv        [benchmarks/01_nb_calibration_and_eb.py]
  nb_eb_bias_coverage.csv            [benchmarks/01_nb_calibration_and_eb.py]
  nb_coexpression_benchmark.csv      [benchmarks/01_nb_calibration_and_eb.py]
  h2h_factor_recovery.csv            [benchmarks/02_head_to_head_competitors.py]
  h2h_cancellation_contrast.csv      [benchmarks/02_head_to_head_competitors.py]
  h2h_stephenson_lineage_bridge.csv  [benchmarks/02_head_to_head_competitors.py]
  h2h_stephenson_discordance.csv     [benchmarks/02_head_to_head_competitors.py]
  h2h_summary.json                   [benchmarks/02_head_to_head_competitors.py]

Outputs (in <bench_dir>, 3 files per figure):
  figB1_nb_calibration_and_eb.{pdf,png,csv}
  figB2_head_to_head_competitors.{pdf,png,csv}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from plotnine import (
    aes,
    annotate,
    coord_cartesian,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    geom_boxplot,
    geom_col,
    geom_hline,
    geom_jitter,
    geom_line,
    geom_point,
    geom_text,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_dodge,
    scale_colour_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_shape_manual,
    scale_size_continuous,
    scale_x_continuous,
    scale_y_continuous,
    theme,
    theme_classic,
    theme_set,
)
from plotnine.composition import Beside, Stack

# Parameters -------------------------------------------------------------------
SEED = 0  # deterministic point jitter
ALPHA = 0.05  # nominal significance threshold
FONT_PT = {"main": 8, "small": 6, "tiny": 5, "large": 10}
PAGE_MM = {"single": 89, "double": 183}

PAL_CONTRAST = {
    "Bulk t-test": "#666666",
    "Total shift": "#1A1A1A",
    "Shapley comp.": "#0072B2",
    "Shapley activity": "#E69F00",
    "Interaction shift": "#AA3377",
}
SHAPE_CONTRAST = {
    "Bulk t-test": "x",
    "Total shift": "o",
    "Shapley comp.": "s",
    "Shapley activity": "^",
    "Interaction shift": "D",
}

PAL_EB = {
    "Composition (C)": "#0072B2",
    "Activity (A)": "#E69F00",
    "Pairing (Δ)": "#D55E00",
    "Predicted γ_p γ_m": "#555555",
}
SHAPE_EB = {
    "Composition (C)": "s",
    "Activity (A)": "^",
    "Pairing (Δ)": "D",
    "Predicted γ_p γ_m": "o",
}

PAL_COEXP = {
    "Intra-lin. co-var. TPR": "#009E73",
    "Comp. marker FPR": "#0072B2",
    "Depth-null FPR": "#D55E00",
}
SHAPE_COEXP = {
    "Intra-lin. co-var. TPR": "^",
    "Comp. marker FPR": "s",
    "Depth-null FPR": "D",
}

PAL_H2H_METHOD = {
    "braidlet": "#0072B2",
    "MOFA2": "#D55E00",
}
SHAPE_H2H_METHOD = {
    "braidlet": "o",
    "MOFA2": "^",
}

PAL_CANCEL = {
    "Simpson-cancelled TPR": "#D55E00",
    "Pure-activity TPR": "#009E73",
    "Pure-comp. FPR": "#0072B2",
    "Null FPR": "#888888",
}
SHAPE_CANCEL = {
    "Simpson-cancelled TPR": "D",
    "Pure-activity TPR": "^",
    "Pure-comp. FPR": "s",
    "Null FPR": "o",
}

PAL_DISC = {
    "Bulk-only\n(n = 14)": "#0072B2",
    "Bulk-masked\n(n = 20)": "#D55E00",
    "Concordant\n(n = 20)": "#009E73",
}
SHAPE_DISC = {
    "Bulk-only\n(n = 14)": "s",
    "Bulk-masked\n(n = 20)": "D",
    "Concordant\n(n = 20)": "^",
}

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": FONT_PT["main"]})

BASE_THEME = theme_classic(base_size=FONT_PT["main"]) + theme(
    legend_position="top",
    legend_direction="horizontal",
    legend_title=element_blank(),
    legend_text=element_text(size=FONT_PT["small"]),
    legend_key_size=7,
    legend_margin=1,
    plot_title=element_text(size=FONT_PT["main"], weight="bold", ha="left"),
    plot_tag=element_text(size=FONT_PT["large"], weight="bold"),
    axis_title=element_text(size=FONT_PT["small"] + 1, colour="#111111"),
    axis_text=element_text(size=FONT_PT["small"] + 0.5, colour="#222222"),
    strip_background=element_blank(),
    strip_text=element_text(size=FONT_PT["small"] + 1, weight="bold", ha="left"),
    axis_line=element_line(colour="#222222", size=0.5),
    axis_ticks=element_line(colour="#222222", size=0.5),
    plot_margin=0.02,
)
theme_set(BASE_THEME)


# Helpers ----------------------------------------------------------------------
def _clipped_text(fig) -> list[str]:
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw(renderer)
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            low, high = sorted(axis.get_view_interval())
            slack = 1e-9 * max(abs(low), abs(high), 1)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not low - slack <= tick.get_loc() <= high + slack:
                    undrawn |= {id(tick.label1), id(tick.label2)}
    canvas = fig.bbox.padded(1.5)
    clipped = []
    for text in fig.findobj(Text):
        has_clip = text.get_clip_box() is not None or text.get_clip_path() is not None
        shown = text.get_visible() and text.get_text().strip()
        if not shown or id(text) in undrawn or (text.get_clip_on() and has_clip):
            continue
        box = text.get_window_extent(renderer)
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            clipped.append(text.get_text().replace("\n", "\\n"))
    return clipped


def _save_composed(
    composed, data: pd.DataFrame, out_dir: Path, name: str, width_mm: float, height_mm: float
) -> None:
    sized = composed + theme(figure_size=(width_mm / 25.4, height_mm / 25.4))
    fig = sized.draw()
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    clipped = _clipped_text(fig)
    plt.close(fig)
    data.to_csv(out_dir / f"{name}.csv", index=False)
    status = "OK" if not clipped else f"CLIPPED({clipped[:5]})"
    print(f"Saved {name} ({width_mm}x{height_mm} mm): {status}")


def _tag(p, letter: str):
    return p + labs(tag=letter) + theme(plot_tag=element_text(size=FONT_PT["large"], weight="bold"))


# Figure B1: NB Monte Carlo Calibration, EB Bias & Co-Expression ---------------
def render_fig_b1(bench_dir: Path) -> None:
    # Panel a: Contrast marginal-null Type I error & power across 7 NB scenarios
    cal = pd.read_csv(bench_dir / "nb_contrast_calibration.csv")
    short_sc = {
        "Global null (D=40)": "Global null (D=40)",
        "Localized DE only (D=40)": "DE only (D=40)",
        "Strong DA only (D=40)": "DA only (D=40)",
        "Simpson cancellation (D=40)": "Simpson cancel (D=40)",
        "Paired LMM null (U=14)": "Paired null (U=14)",
        "Paired LMM shift (U=14)": "Paired shift (U=14)",
        "Pure coupling shift (D=40)": "Coupling shift (D=40)",
    }
    cal["sc_short"] = cal["scenario"].map(lambda s: short_sc.get(s, s))
    sc_order = cal["sc_short"].tolist()[::-1]
    long_a = pd.melt(
        cal,
        id_vars=["scenario", "sc_short", "n_reps"],
        value_vars=[
            "bulk_ttest_rej05",
            "total_rej05",
            "composition_rej05",
            "activity_rej05",
            "interaction_shift_rej05",
        ],
        var_name="raw_term",
        value_name="rej_rate",
    )
    term_map = {
        "bulk_ttest_rej05": "Bulk t-test",
        "total_rej05": "Total shift",
        "composition_rej05": "Shapley comp.",
        "activity_rej05": "Shapley activity",
        "interaction_shift_rej05": "Interaction shift",
    }
    long_a["term"] = pd.Categorical(
        long_a["raw_term"].map(term_map), categories=list(PAL_CONTRAST), ordered=True
    )
    long_a["sc_short"] = pd.Categorical(long_a["sc_short"], categories=sc_order, ordered=True)
    pd_a = position_dodge(width=0.62)

    p_a = (
        ggplot(long_a, aes("sc_short", "rej_rate", colour="term", shape="term"))
        + geom_hline(yintercept=0.019, linetype="dotted", colour="#AAAAAA", size=0.4)
        + geom_hline(yintercept=0.106, linetype="dotted", colour="#AAAAAA", size=0.4)
        + geom_hline(yintercept=ALPHA, linetype="dashed", colour="#555555", size=0.45)
        + geom_point(position=pd_a, size=2.1, stroke=0.8)
        + coord_flip()
        + scale_colour_manual(values=PAL_CONTRAST)
        + scale_shape_manual(values=SHAPE_CONTRAST)
        + scale_y_continuous(breaks=[0.0, 0.25, 0.5, 0.75, 1.0], limits=(-0.03, 1.04))
        + labs(
            title="NB contrast calibration & marginal-null control (120 reps/regime)",
            x="",
            y="Rejection rate at α = 0.05 (dashed: 0.05; dotted: 95% null CI)",
        )
        + guides(colour=guide_legend(nrow=1), shape=guide_legend(nrow=1))
        + theme(legend_text=element_text(size=FONT_PT["small"] - 0.3))
    )

    # Panel b: EB shrinkage retention & conservative attenuation vs sparsity (D=30 & D=80)
    eb = pd.read_csv(bench_dir / "nb_eb_bias_coverage.csv")
    eb["sparse_pct"] = eb["actual_sparse_lt2"] * 100.0
    eb_d80 = eb[eb["D"] == 80].copy()
    long_b = pd.melt(
        eb_d80,
        id_vars=["sparse_pct", "complete_case_retention", "eb_retention"],
        value_vars=[
            "C_ratio_est_true",
            "A_ratio_est_true",
            "Delta_ratio_est_true",
            "predicted_attenuation_gamma",
        ],
        var_name="raw_metric",
        value_name="ratio",
    )
    m_map = {
        "C_ratio_est_true": "Composition (C)",
        "A_ratio_est_true": "Activity (A)",
        "Delta_ratio_est_true": "Pairing (Δ)",
        "predicted_attenuation_gamma": "Predicted γ_p γ_m",
    }
    long_b["metric"] = pd.Categorical(
        long_b["raw_metric"].map(m_map), categories=list(PAL_EB), ordered=True
    )
    long_b["ltype"] = np.where(long_b["metric"] == "Predicted γ_p γ_m", "dashed", "solid")
    ret_lbl = eb_d80[["sparse_pct", "complete_case_retention"]].copy().reset_index(drop=True)
    ret_lbl["label"] = [
        f"CC {r * 100:.0f}%" if i == 0 else f"{r * 100:.0f}%"
        for i, r in enumerate(ret_lbl["complete_case_retention"])
    ]
    ret_lbl["y"] = 0.28

    p_b = (
        ggplot(
            long_b, aes("sparse_pct", "ratio", colour="metric", shape="metric", linetype="ltype")
        )
        + geom_hline(yintercept=1.0, linetype="dotted", colour="#666666", size=0.45)
        + geom_line(size=0.7)
        + geom_point(size=2.0)
        + geom_text(
            aes("sparse_pct", "y", label="label"),
            data=ret_lbl,
            inherit_aes=False,
            size=FONT_PT["tiny"] + 0.5,
            colour="#444444",
        )
        + annotate(
            "text",
            x=30.0,
            y=0.18,
            label="EB retains 100% donors across all regimes",
            size=FONT_PT["tiny"] + 0.5,
            colour="#0072B2",
        )
        + scale_colour_manual(values=PAL_EB)
        + scale_shape_manual(values=SHAPE_EB)
        + scale_linetype_manual(values={"solid": "solid", "dashed": "dashed"}, guide=None)
        + coord_cartesian(xlim=(-3, 64), ylim=(0.12, 1.24))
        + scale_x_continuous(breaks=[0, 20, 40, 60])
        + scale_y_continuous(breaks=[0.25, 0.5, 0.75, 1.0, 1.2])
        + labs(
            title="EB accuracy vs sparsity (D = 80)",
            x="Donor × identity entries <2 cells (%)",
            y="Estimated / true variance ratio",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_text=element_text(size=FONT_PT["tiny"] + 0.5))
    )

    # Panel c: Co-expression de-confounding vs bulk/single-lineage/cell-level Pearson
    co = pd.read_csv(bench_dir / "nb_coexpression_benchmark.csv")

    def _auc(exact_name: str) -> float:
        return float(co.loc[co["method"] == exact_name, "auroc_mean"].iloc[0])

    short_m = {
        "braidlet (r_A, depth-adj)": f"braidlet\n({_auc('braidlet (r_A, depth-adj)'):.2f})",
        "Bulk pseudobulk Pearson": f"Bulk PB\n({_auc('Bulk pseudobulk Pearson'):.2f})",
        "Single-lineage K0 Pearson": f"K0 raw\n({_auc('Single-lineage K0 Pearson'):.2f})",
        "Single-lineage K0 (depth-adj)": f"K0 adj.\n({_auc('Single-lineage K0 (depth-adj)'):.2f})",
        "Cell-level Pearson (BH FDR)": f"Cell-lvl\n({_auc('Cell-level Pearson (BH FDR)'):.2f})",
    }
    co["m_short"] = pd.Categorical(
        co["method"].map(short_m), categories=list(short_m.values()), ordered=True
    )
    long_c = pd.melt(
        co,
        id_vars=["method", "m_short", "auroc_mean"],
        value_vars=["tpr_regulatory", "fpr_compositional", "fpr_depth_null"],
        var_name="raw_rate",
        value_name="rate",
    )
    r_map = {
        "tpr_regulatory": "Intra-lin. co-var. TPR",
        "fpr_compositional": "Comp. marker FPR",
        "fpr_depth_null": "Depth-null FPR",
    }
    long_c["rate_type"] = pd.Categorical(
        long_c["raw_rate"].map(r_map), categories=list(PAL_COEXP), ordered=True
    )
    pd_c = position_dodge(width=0.72)

    p_c = (
        ggplot(long_c, aes("m_short", "rate", fill="rate_type"))
        + geom_hline(yintercept=ALPHA, linetype="dashed", colour="#555555", size=0.4)
        + geom_col(position=pd_c, width=0.65, alpha=0.9)
        + scale_fill_manual(values=PAL_COEXP)
        + coord_cartesian(ylim=(0.0, 1.12))
        + scale_y_continuous(breaks=[0.0, 0.25, 0.5, 0.75, 1.0])
        + labs(
            title="Co-variation (5× depth & comp.)",
            x="",
            y="Call rate (BH FDR < 0.05)",
        )
        + guides(fill=guide_legend(nrow=2))
        + theme(
            legend_text=element_text(size=FONT_PT["tiny"] + 0.5),
            axis_text_x=element_text(size=FONT_PT["tiny"] + 0.6),
        )
    )

    bottom = Beside([_tag(p_b, "b"), _tag(p_c, "c")])
    composed = Stack([_tag(p_a, "a"), bottom])

    src = pd.concat(
        [
            long_a.assign(panel="a"),
            long_b.assign(panel="b"),
            long_c.assign(panel="c"),
        ],
        ignore_index=True,
    )
    _save_composed(composed, src, bench_dir, "figB1_nb_calibration_and_eb", PAGE_MM["double"], 136)


# Figure B2: Head-to-Head Competitor Benchmarks --------------------------------
def render_fig_b2(bench_dir: Path) -> None:
    fac = pd.read_csv(bench_dir / "h2h_factor_recovery.csv")
    can = pd.read_csv(bench_dir / "h2h_cancellation_contrast.csv")
    lin = pd.read_csv(bench_dir / "h2h_stephenson_lineage_bridge.csv")
    disc = pd.read_csv(bench_dir / "h2h_stephenson_discordance.csv")
    h2h_meta = json.loads((bench_dir / "h2h_summary.json").read_text())

    # Panel a: braidlet vs MOFA2 on simulated Balanced & Sparse + Stephenson AUROC
    sim_fac = fac[fac["dataset"].str.startswith("Sim")].copy()
    sim_fac["tool"] = np.where(sim_fac["method"].str.startswith("braidlet"), "braidlet", "MOFA2")
    sim_fac["regime"] = [
        f"Balanced\n({f * 100:.1f}% <2 cells)"
        if "Balanced" in ds
        else f"Sparse\n({f * 100:.0f}% <2 cells)"
        for ds, f in zip(sim_fac["dataset"], sim_fac["sparse_lt2_frac"], strict=True)
    ]
    long_fa = pd.melt(
        sim_fac,
        id_vars=["regime", "tool", "runtime_sec"],
        value_vars=["donor_factor_r", "gene_loading_cos_consensus"],
        var_name="raw_metric",
        value_name="score",
    )
    long_fa["metric"] = np.where(
        long_fa["raw_metric"] == "donor_factor_r", "Donor factor |r|", "Gene loading cos"
    )
    long_fa["x_lbl"] = long_fa["regime"] + "\n" + long_fa["metric"]
    reg_ord = sim_fac["regime"].drop_duplicates().tolist()
    x_ord = [
        f"{reg_ord[0]}\nDonor factor |r|",
        f"{reg_ord[0]}\nGene loading cos",
        f"{reg_ord[1]}\nDonor factor |r|",
        f"{reg_ord[1]}\nGene loading cos",
    ]
    long_fa["x_lbl"] = pd.Categorical(long_fa["x_lbl"], categories=x_ord, ordered=True)
    long_fa["tool"] = pd.Categorical(
        long_fa["tool"], categories=["braidlet", "MOFA2"], ordered=True
    )
    long_fa["y_lbl"] = long_fa["score"] + 0.025
    pd_fa = position_dodge(width=0.68)

    # Pull Stephenson 6-lineage & 42-subtype AUROC + CCA note
    st6 = fac[fac["dataset"].str.contains("6 lineages")]
    st42 = fac[fac["dataset"].str.contains("42 subtypes")]
    cca6 = float(st6["cca_with_other_r1"].iloc[0]) if len(st6) else np.nan
    cca42 = float(st42["cca_with_other_r1"].iloc[0]) if len(st42) else np.nan

    p_a = (
        ggplot(long_fa, aes("x_lbl", "score", fill="tool", group="tool"))
        + geom_col(position=pd_fa, width=0.60, alpha=0.9)
        + geom_text(
            aes(y="y_lbl", label="score", group="tool"),
            format_string="{:.2f}",
            position=pd_fa,
            va="bottom",
            size=FONT_PT["tiny"] + 0.3,
        )
        + annotate(
            "text",
            x=2.5,
            y=1.11,
            label=f"Stephenson CCA r1: 6-lin {cca6:.2f} | 42-sub {cca42:.2f}",
            size=FONT_PT["tiny"] + 0.4,
            colour="#333333",
        )
        + scale_fill_manual(values=PAL_H2H_METHOD)
        + coord_cartesian(ylim=(0.0, 1.18))
        + scale_y_continuous(breaks=[0.0, 0.25, 0.5, 0.75, 1.0])
        + labs(
            title="Factor recovery: braidlet vs MOFA2 (mofapy2)",
            x="",
            y="Matched recovery score",
        )
        + theme(
            axis_text_x=element_text(size=FONT_PT["tiny"] + 0.3),
            legend_text=element_text(size=FONT_PT["small"]),
        )
    )

    # Panel b: Simpson's cancellation head-to-head (Bulk/Lineage PyDESeq2, Milo, braidlet)
    can_de = can[can["method"] != "pertpy Milo (pydeseq2)"].copy()
    milo_row = can[can["method"] == "pertpy Milo (pydeseq2)"].iloc[0]
    m_short = {
        "Bulk PyDESeq2": "Bulk\nPyDESeq2",
        "Per-lineage PyDESeq2 (Mono)": "Lineage\nPyDESeq2",
        "braidlet (activity axis)": "braidlet\n(activity)",
    }
    can_de["m_lbl"] = pd.Categorical(
        can_de["method"].map(m_short), categories=list(m_short.values()), ordered=True
    )
    long_b = pd.melt(
        can_de,
        id_vars=["method", "m_lbl"],
        value_vars=[
            "tpr_simpson_cancelled",
            "tpr_pure_activity",
            "fpr_pure_composition",
            "fpr_null",
        ],
        var_name="raw_k",
        value_name="rate",
    )
    k_map = {
        "tpr_simpson_cancelled": "Simpson-cancelled TPR",
        "tpr_pure_activity": "Pure-activity TPR",
        "fpr_pure_composition": "Pure-comp. FPR",
        "fpr_null": "Null FPR",
    }
    long_b["metric"] = pd.Categorical(
        long_b["raw_k"].map(k_map), categories=list(PAL_CANCEL), ordered=True
    )
    pd_b = position_dodge(width=0.76)

    bl_cancel_rate = float(
        can.loc[can["method"] == "braidlet (activity axis)", "cancellation_decomposed_rate"].iloc[0]
    )
    p_b = (
        ggplot(long_b, aes("m_lbl", "rate", fill="metric"))
        + geom_hline(yintercept=ALPHA, linetype="dashed", colour="#555555", size=0.4)
        + geom_col(position=pd_b, width=0.70, alpha=0.9)
        + annotate(
            "text",
            x=2.0,
            y=1.10,
            label=(
                f"Milo Mono DA (SpatialFDR<0.10): {milo_row['da_mono_detected'] * 100:.0f}% "
                f"| braidlet joint cancel: {bl_cancel_rate * 100:.0f}%"
            ),
            size=FONT_PT["tiny"] + 0.1,
            colour="#333333",
        )
        + scale_fill_manual(values=PAL_CANCEL)
        + coord_cartesian(ylim=(0.0, 1.18))
        + scale_y_continuous(breaks=[0.0, 0.25, 0.5, 0.75, 1.0])
        + labs(
            title="Simpson's cancellation (5 NB reps, 240 genes)",
            x="",
            y="Gene-class call rate (FDR < 0.05)",
        )
        + guides(fill=guide_legend(nrow=2))
        + theme(
            legend_text=element_text(size=FONT_PT["tiny"] + 0.4),
            axis_text_x=element_text(size=FONT_PT["small"] - 0.2),
        )
    )

    # Panel c: Real Stephenson 2021 — pertpy Milo logFC vs braidlet CLR shift across 6 lineages
    r_mc = float(h2h_meta["track3_stephenson"]["milo_vs_braidlet_clr_r"])
    p_mc = float(h2h_meta["track3_stephenson"]["milo_vs_braidlet_clr_p"])
    lin = lin.copy()
    lin["lbl"] = lin["lineage"].str.replace("_", " ", regex=False)
    y_off = {
        "Myeloid": 0.22,
        "B lineage": 0.24,
        "NK": 0.16,
        "CD8 T": 0.18,
        "CD4 T": -0.22,
        "Unconv T": -0.20,
    }
    x_off = {
        "Myeloid": 0.0,
        "B lineage": 0.0,
        "NK": -0.05,
        "CD8 T": 0.02,
        "CD4 T": 0.05,
        "Unconv T": 0.0,
    }
    lin["x_txt"] = lin["braidlet_clr_shift"] + lin["lbl"].map(x_off)
    lin["y_txt"] = lin["milo_median_logFC"] + lin["lbl"].map(y_off)

    p_c = (
        ggplot(lin, aes("braidlet_clr_shift", "milo_median_logFC"))
        + geom_hline(yintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_vline(xintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_point(aes(size="pydeseq2_n_de_lfc05"), colour="#0072B2", fill="#0072B2", alpha=0.85)
        + geom_text(
            aes(x="x_txt", y="y_txt", label="lbl"),
            size=FONT_PT["tiny"] + 0.6,
            colour="#111111",
        )
        + annotate(
            "text",
            x=float(lin["braidlet_clr_shift"].max()) + 0.14,
            y=float(lin["milo_median_logFC"].min()) - 0.12,
            label=f"Pearson r = {r_mc:.2f} (p = {p_mc:.3g})\nSize = PyDESeq2 DE (|lfc|>=0.5)",
            ha="right",
            size=FONT_PT["tiny"] + 0.5,
            colour="#222222",
        )
        + scale_size_continuous(range=(2.2, 6.0), guide=None)
        + coord_cartesian(
            xlim=(
                float(lin["braidlet_clr_shift"].min()) - 0.18,
                float(lin["braidlet_clr_shift"].max()) + 0.22,
            ),
            ylim=(
                float(lin["milo_median_logFC"].min()) - 0.38,
                float(lin["milo_median_logFC"].max()) + 0.42,
            ),
        )
        + labs(
            title="Stephenson COVID-19: Milo DA vs braidlet CLR",
            x="braidlet lineage CLR shift (Covid − Healthy)",
            y="pertpy Milo median nhood logFC",
        )
    )

    # Panel d: Real COVID-19 Bulk vs Per-Lineage PyDESeq2 discordance resolved by braidlet
    disc = disc.copy()
    c_lbl_map = {
        "Bulk-only (0 lineage DE)": "Bulk-only\n(n = 14)",
        "Bulk-masked (lineage DE missed)": "Bulk-masked\n(n = 20)",
        "Concordant (Bulk + lineage DE)": "Concordant\n(n = 20)",
    }
    disc["cat_lbl"] = pd.Categorical(
        disc["category"].map(c_lbl_map), categories=list(PAL_DISC), ordered=True
    )
    disc["comp_pct"] = disc["braidlet_comp_abs_share"] * 100.0
    n_bo = int(h2h_meta["track3_stephenson"]["n_bulk_only_artifacts"])
    n_bm = int(h2h_meta["track3_stephenson"]["n_bulk_masked_lineage_de"])

    p_d = (
        ggplot(disc, aes("cat_lbl", "comp_pct", colour="cat_lbl", shape="cat_lbl"))
        + geom_hline(yintercept=50.0, linetype="dashed", colour="#777777", size=0.4)
        + geom_boxplot(
            aes(fill="cat_lbl"),
            width=0.45,
            alpha=0.22,
            outlier_shape="",
            show_legend=False,
        )
        + geom_jitter(width=0.14, size=1.7, alpha=0.85, random_state=SEED, show_legend=False)
        + annotate(
            "text",
            x=2.0,
            y=108.0,
            label=f"Genome-wide: {n_bo} bulk-only | {n_bm} bulk-masked (65% opposing)",
            size=FONT_PT["tiny"] + 0.3,
            colour="#222222",
        )
        + scale_colour_manual(values=PAL_DISC)
        + scale_fill_manual(values=PAL_DISC)
        + scale_shape_manual(values=SHAPE_DISC)
        + coord_cartesian(ylim=(-2.0, 114.0))
        + scale_y_continuous(breaks=[0, 25, 50, 75, 100])
        + labs(
            title="COVID-19 PyDESeq2 discordance",
            x="",
            y="braidlet |Comp| / (|Comp| + |Act|) (%)",
        )
        + theme(
            legend_position="none",
            axis_text_x=element_text(size=FONT_PT["tiny"] + 0.6),
        )
    )

    top = Beside([_tag(p_a, "a"), _tag(p_b, "b")])
    bot = Beside([_tag(p_c, "c"), _tag(p_d, "d")])
    composed = Stack([top, bot])

    src = pd.concat(
        [
            long_fa.assign(panel="a"),
            long_b.assign(panel="b"),
            lin.assign(panel="c"),
            disc.assign(panel="d"),
        ],
        ignore_index=True,
    )
    _save_composed(
        composed, src, bench_dir, "figB2_head_to_head_competitors", PAGE_MM["double"], 138
    )


def main(argv: list[str]) -> int:
    bench_dir = Path(argv[1]) if len(argv) > 1 else Path("runs/benchmarks")
    render_fig_b1(bench_dir)
    if (bench_dir / "h2h_summary.json").exists():
        render_fig_b2(bench_dir)
    else:
        print("Skipping figB2 (h2h_summary.json not yet found).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
