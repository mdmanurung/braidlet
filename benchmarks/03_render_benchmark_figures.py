#!/usr/bin/env python3
"""Render braidlet v1.0.0 benchmark & head-to-head validation figures in house plotnine style.

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet UV_LINK_MODE=copy uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python benchmarks/03_render_benchmark_figures.py runs/v1_validation

Inputs:
  runs/v1_validation/nb_suite/s1_sparsity_closure.csv
  runs/v1_validation/nb_suite/s3_level1_endogeneity.csv
  runs/v1_validation/r1_null/r1_and_null_summary.json
  runs/v1_validation/h2h/{h2h_factor_recovery,h2h_cancellation_contrast,h2h_stephenson_discordance}.csv

Outputs (3 files per figure: .pdf, .png, .csv):
  runs/v1_validation/figures/figB1_v1_nb_validation.{pdf,png,csv}
  runs/v1_validation/figures/figB2_v1_head_to_head.{pdf,png,csv}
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
from plotnine import (
    aes,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    geom_col,
    geom_hline,
    ggplot,
    labs,
    position_dodge,
    scale_fill_manual,
    scale_y_continuous,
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
        plot_title=element_text(size=8.2, face="bold"),
        legend_title=element_text(size=7.5),
        legend_text=element_text(size=6.8),
        legend_position="bottom",
        axis_line=element_line(colour="black", size=0.6),
        strip_background=element_blank(),
    )


def _compose_and_save(
    plots: list[tuple[str, object]], out_stem: Path, source_df: pd.DataFrame
) -> None:
    """Render plotnine panels side-by-side at 183mm double-column width -> PDF, PNG, CSV."""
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
            0.01,
            0.99,
            letter,
            transform=ax.transAxes,
            fontsize=10,
            fontweight="bold",
            va="top",
            ha="left",
        )
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    source_df.to_csv(f"{out_stem}.csv", index=False)


def render_fig_b1(val_dir: Path, out_dir: Path) -> None:
    nb_dir = val_dir / "nb_suite"
    s1 = pd.read_csv(nb_dir / "s1_sparsity_closure.csv")
    s3 = pd.read_csv(nb_dir / "s3_level1_endogeneity.csv")
    r_null = json.loads((val_dir / "r1_null" / "r1_and_null_summary.json").read_text())

    # Panel a: S1 Extreme 60% sparsity 95% CI coverage
    s1_ext = s1[(s1["D"] == 80) & (s1["sparsity"] == "Extreme_60pct")].copy()
    regime_map = {
        "H0_global_shared": "Null: global shared",
        "H0_2block_orthog": "Null: two-block orthog.",
        "H1_amplified": "Positive coupling (H1)",
        "H1_buffered": "Negative coupling (H1)",
    }
    s1_ext["regime_lbl"] = s1_ext["regime"].map(lambda x: regime_map.get(str(x), str(x)))
    d_a = s1_ext.melt(
        id_vars=["regime_lbl"],
        value_vars=["v1_cov95_C", "v1_cov95_A", "v1_cov95_Delta"],
        var_name="component",
        value_name="coverage",
    )
    d_a["component"] = d_a["component"].map(
        {
            "v1_cov95_C": "Comp. (C)",
            "v1_cov95_A": "Intrinsic expr. (A)",
            "v1_cov95_Delta": "Coupling (Δ)",
        }
    )
    p_a = (
        ggplot(d_a, aes(x="regime_lbl", y="coverage", fill="component"))
        + geom_col(position=position_dodge(width=0.75), width=0.68)
        + geom_hline(yintercept=0.95, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(
            values={"Comp. (C)": BLUE, "Intrinsic expr. (A)": ORANGE, "Coupling (Δ)": VERMILION}
        )
        + scale_y_continuous(limits=(0, 1.05))
        + labs(
            title="S1: 95% CI coverage at 60% sparsity (D = 80)",
            x="",
            y="Empirical 95% CI coverage",
            fill="",
        )
        + _house_theme()
    )

    # Panel b: S3 Mean-variance confounding H0 FPR
    s3_h0 = s3[s3["scenario"].str.startswith("H0")].copy()
    s3_h0["label"] = s3_h0["method"].map(
        {
            "exogenous_depth_trend": "Exogenous NNLS (v1.0)",
            "pooled": "Pooled variance",
            "smyth_eb": "Smyth empirical Bayes",
            "raw_s2_over_n": "Raw s²/n (v0.9)",
        }
    )
    s3_h0["is_v1"] = np.where(s3_h0["method"] == "exogenous_depth_trend", "v1.0", "Other")
    p_b = (
        ggplot(s3_h0, aes(x="label", y="rej05", fill="is_v1"))
        + geom_col(width=0.62)
        + geom_hline(yintercept=0.05, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_fill_manual(values={"v1.0": BLUE, "Other": GREY}, guide=None)
        + labs(title="S3: Mean–variance confounding null FPR", x="", y="Empirical FPR (α = 0.05)")
        + _house_theme()
    )

    # Panel c: R-Null-1 real Stephenson 6->42 empirical FPR (100 within-Site perms)
    fpr_map = r_null["r_null1_fpr05"]
    d_c = pd.DataFrame(
        [
            {"axis": lbl, "fpr": float(fpr_map[key])}
            for key, lbl in (
                ("total_p", "Model total"),
                ("composition_p", "Composition"),
                ("activity_p", "Intrinsic expr."),
                ("direct_ref_p", "Direct ref. shift"),
                ("indirect_ref_p", "Indirect ref. shift"),
            )
        ]
    )
    p_c = (
        ggplot(d_c, aes(x="axis", y="fpr"))
        + geom_col(fill=GREEN, width=0.6)
        + geom_hline(yintercept=0.05, linetype="dashed", colour=GREY)
        + coord_flip()
        + scale_y_continuous(limits=(0, 0.10))
        + labs(title="R-Null-1: Real Stephenson 6→42 FPR", x="", y="Empirical FPR (100 perms)")
        + _house_theme()
    )

    src = pd.concat(
        [d_a.assign(panel="a"), s3_h0.assign(panel="b"), d_c.assign(panel="c")],
        ignore_index=True,
    )
    _compose_and_save([("a", p_a), ("b", p_b), ("c", p_c)], out_dir / "figB1_v1_nb_validation", src)


def render_fig_b2(val_dir: Path, out_dir: Path) -> None:
    h2h_dir = val_dir / "h2h"
    f1 = pd.read_csv(h2h_dir / "h2h_factor_recovery.csv")
    f2 = pd.read_csv(h2h_dir / "h2h_cancellation_contrast.csv")
    f3 = pd.read_csv(h2h_dir / "h2h_stephenson_discordance.csv")

    # Panel a: Track 1 simulated factor recovery (braidlet v1.0 vs MOFA2)
    sim1 = f1[f1["donor_factor_r"].notna()].copy()
    sim1["dataset_lbl"] = sim1["dataset"].replace(
        {
            "Sim Balanced (~0% <2 cells)": "Balanced (0.1% <2 cells)",
            "Sim Sparse (~40% <2 cells)": "Sparse (28.0% <2 cells)",
        }
    )
    sim1["is_bl"] = np.where(sim1["method"].str.contains("braidlet"), "braidlet v1.0", "MOFA2")
    p_a = (
        ggplot(sim1, aes(x="dataset_lbl", y="donor_factor_r", fill="is_bl"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + coord_flip()
        + scale_fill_manual(values={"braidlet v1.0": BLUE, "MOFA2": ORANGE})
        + scale_y_continuous(limits=(0, 1.05))
        + labs(title="Track 1: Donor factor recovery (|r|)", x="", y="Matched donor |r|", fill="")
        + _house_theme()
    )

    # Panel b: Track 2 Simpson's cancellation (pure-comp FPR vs opposing-shift TPR)
    f2_m = f2[f2["fpr_pure_composition"].notna()].copy()
    f2_m["method_lbl"] = f2_m["method"].replace(
        {"braidlet (activity axis)": "braidlet v1.0"}
    )
    d_b = f2_m.melt(
        id_vars=["method_lbl"],
        value_vars=["tpr_simpson_cancelled", "fpr_pure_composition"],
        var_name="metric",
        value_name="rate",
    )
    d_b["metric"] = d_b["metric"].map(
        {
            "tpr_simpson_cancelled": "Opposing-shift TPR",
            "fpr_pure_composition": "Pure-comp. FPR",
        }
    )
    p_b = (
        ggplot(d_b, aes(x="method_lbl", y="rate", fill="metric"))
        + geom_col(position=position_dodge(width=0.72), width=0.62)
        + coord_flip()
        + scale_fill_manual(values={"Opposing-shift TPR": GREEN, "Pure-comp. FPR": VERMILION})
        + scale_y_continuous(limits=(0, 1.05))
        + labs(
            title="Track 2: Opposing-shift TPR vs comp. FPR",
            x="",
            y="Rate (FDR < 0.05, n = 5 reps)",
            fill="",
        )
        + _house_theme()
    )

    # Panel c: Track 3 Stephenson PyDESeq2 discordance resolved by braidlet v1.0
    counts = f3["category"].value_counts().to_dict()
    d_c = (
        f3.groupby("category", as_index=False)["braidlet_comp_abs_share"]
        .median()
        .rename(columns={"braidlet_comp_abs_share": "med_comp_share"})
    )
    cat_short = {
        "Bulk-only (0 lineage DE)": f"Bulk-only (n = {counts.get('Bulk-only (0 lineage DE)', 14)})",
        "Bulk-masked (lineage DE missed)": (
            f"Bulk-masked (n = {counts.get('Bulk-masked (lineage DE missed)', 20)})"
        ),
        "Concordant (Bulk + lineage DE)": (
            f"Concordant (n = {counts.get('Concordant (Bulk + lineage DE)', 20)})"
        ),
    }
    d_c["cat_lbl"] = d_c["category"].map(lambda x: cat_short.get(str(x), str(x)))
    p_c = (
        ggplot(d_c, aes(x="cat_lbl", y="med_comp_share"))
        + geom_col(fill=PURPLE, width=0.6)
        + coord_flip()
        + scale_y_continuous(limits=(0, 1.0))
        + labs(
            title="Track 3: Stephenson PyDESeq2 discordance",
            x="",
            y="Median compositional share",
        )
        + _house_theme()
    )

    src = pd.concat(
        [sim1.assign(panel="a"), d_b.assign(panel="b"), d_c.assign(panel="c")],
        ignore_index=True,
    )
    _compose_and_save([("a", p_a), ("b", p_b), ("c", p_c)], out_dir / "figB2_v1_head_to_head", src)


def main() -> None:
    val_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_validation")
    out_dir = val_dir / "figures"
    render_fig_b1(val_dir, out_dir)
    if (val_dir / "h2h" / "h2h_factor_recovery.csv").exists():
        render_fig_b2(val_dir, out_dir)
    print(f"[DONE] Rendered v1.0.0 benchmark figures -> {out_dir}")


if __name__ == "__main__":
    main()
