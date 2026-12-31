#!/usr/bin/env python3
"""Render the 5 publication-grade Stephenson 2021 proof figures in house figure-style.

Run (uses cached plotnine + plotnine-extra without mutating .venv):
  MPLCONFIGDIR=/tmp/mpl_braidlet uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python scripts/02_render-proof-figures.py \
      runs/proof_figures/tables runs/proof_figures

Outputs (in <out_dir>, 3 files per figure):
  fig1_severity_cancellation.{pdf,png,csv}
  fig2_longitudinal_recovery.{pdf,png,csv}
  fig3_pairing_amplification.{pdf,png,csv}
  fig4_grn_coexpression_rewiring.{pdf,png,csv}
  fig5_resolution_and_eb_recovery.{pdf,png,csv}
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from mizani.bounds import squish
from plotnine import (
    aes,
    annotate,
    coord_cartesian,
    coord_flip,
    element_blank,
    element_line,
    element_text,
    facet_wrap,
    geom_abline,
    geom_boxplot,
    geom_col,
    geom_histogram,
    geom_hline,
    geom_line,
    geom_linerange,
    geom_point,
    geom_segment,
    geom_smooth,
    geom_text,
    geom_tile,
    geom_vline,
    ggplot,
    guide_colorbar,
    guide_legend,
    guides,
    labs,
    position_jitter,
    position_stack,
    scale_colour_manual,
    scale_fill_gradient2,
    scale_fill_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_x_discrete,
    scale_y_continuous,
    stat_summary,
    theme,
    theme_classic,
    theme_set,
)
from plotnine.composition import Beside, Stack
from scipy import stats as sps

# Figure style constants -------------------------------------------------------
FONT_PT = {"main": 8, "small": 6, "tiny": 5, "large": 10}
PAGE_MM = {"single": 89, "double": 183}
SEED = 0

PAL_MECH = {
    "Total": "#1A1A1A",
    "Composition": "#0072B2",
    "Indirect (comp.)": "#0072B2",
    "Activity": "#E69F00",
    "Direct (ref. comp.)": "#E69F00",
    "Interaction": "#009E73",
    "Interaction shift": "#009E73",
    "Pairing Δ": "#D55E00",
}

PAL_SITE = {
    "Cambridge": "#4477AA",
    "Ncl": "#228833",
    "Sanger": "#AA3377",
}
SHAPE_SITE = {"Cambridge": "o", "Ncl": "^", "Sanger": "s"}

PAL_REGIME = {
    "Compositional": "#0072B2",
    "Regulatory": "#E69F00",
    "Coupled / mixed": "#D55E00",
    "Weak": "#CFCFCF",
}

SIG_LABELS = {
    "Cytotoxic": "Cytotoxic",
    "Myeloid_Alarmin": "Myeloid alarmin",
    "Plasmablast": "Plasmablast",
    "ISG_IFN": "ISG / IFN",
}

matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": FONT_PT["main"]})

BASE_THEME = theme_classic(base_size=FONT_PT["main"]) + theme(
    legend_position="top",
    legend_direction="horizontal",
    legend_title=element_text(size=FONT_PT["small"] + 1, weight="bold"),
    legend_text=element_text(size=FONT_PT["small"] + 0.5),
    legend_key_size=8,
    legend_margin=2,
    plot_title=element_text(size=FONT_PT["main"], weight="bold", ha="left"),
    plot_tag=element_text(size=FONT_PT["large"], weight="bold"),
    axis_title=element_text(size=FONT_PT["main"], colour="#111111"),
    axis_text=element_text(size=FONT_PT["small"] + 1, colour="#222222"),
    strip_background=element_blank(),
    strip_text=element_text(size=FONT_PT["main"], weight="bold", ha="left"),
    axis_line=element_line(colour="#222222", size=0.5),
    axis_ticks=element_line(colour="#222222", size=0.5),
)
theme_set(BASE_THEME)


def _text_colour(fill: str) -> str:
    rgb = [int(fill.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#000000" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "#FFFFFF"


def _fmt_p(val: float) -> str:
    if not np.isfinite(val):
        return "NA"
    if val < 0.001:
        return f"{val:.1e}"
    if val < 0.01:
        return f"{val:.4f}"
    if val < 0.1:
        return f"{val:.3f}"
    return f"{val:.2f}"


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


# ------------------------------------------------------------------------------
# Figure 1: Continuous clinical severity Simpson's cancellation (113 donors)
# ------------------------------------------------------------------------------
def render_fig1(tbl_dir: Path, out_dir: Path) -> None:
    donors = pd.read_csv(tbl_dir / "fig1_donor_severity.csv")
    slopes = pd.read_csv(tbl_dir / "fig1_severity_slopes.csv")
    sev_order = ["Healthy", "Asymptomatic", "Mild", "Moderate", "Severe", "Critical"]
    donors["severity_cat"] = pd.Categorical(
        donors["severity_label"], categories=sev_order, ordered=True
    )
    donors["Site"] = pd.Categorical(
        donors["Site"], categories=["Cambridge", "Ncl", "Sanger"], ordered=True
    )
    n_by_sev = donors["severity_label"].value_counts().to_dict()
    sev_ticks = [f"{s}\n(n={n_by_sev.get(s, 0)})" for s in sev_order]

    # Separate n >= 10 (boxplot) vs n < 10 (median crossbar only, per figure-style).
    donors_box = donors[donors["severity_label"].map(n_by_sev) >= 10].copy()
    donors_few = donors[donors["severity_label"].map(n_by_sev) < 10].copy()

    cyto_row = slopes[slopes["programme"] == "Cytotoxic"].iloc[0]

    # Panel a: Bulk Cytotoxic vs severity (flat bulk regression).
    p_a = (
        ggplot(donors, aes("severity_num", "Cytotoxic"))
        + geom_boxplot(
            aes(group="severity_num"),
            data=donors_box,
            fill="#F2F2F2",
            colour="#666666",
            width=0.52,
            outlier_shape="",
            size=0.4,
        )
        + stat_summary(
            aes(group="severity_num"),
            data=donors_few,
            fun_y=np.median,
            fun_ymin=np.median,
            fun_ymax=np.median,
            geom="crossbar",
            width=0.52,
            colour="#333333",
            size=0.55,
        )
        + geom_point(
            aes(colour="Site", shape="Site"),
            position=position_jitter(width=0.16, height=0, random_state=SEED),
            size=1.35,
            alpha=0.85,
        )
        + geom_smooth(
            method="lm",
            se=True,
            colour="#444444",
            fill="#CCCCCC",
            linetype="dashed",
            size=0.65,
            alpha=0.28,
        )
        + annotate(
            "text",
            x=0.0,
            y=float(donors["Cytotoxic"].max()) * 1.05,
            label=(
                f"Total slope = {cyto_row['total']:+.4f}/step\n"
                f"FDR = {_fmt_p(cyto_row['total_fdr'])} (masked in bulk)"
            ),
            ha="left",
            va="top",
            size=FONT_PT["small"],
            colour="#222222",
        )
        + scale_colour_manual(values=PAL_SITE)
        + scale_shape_manual(values=SHAPE_SITE)
        + scale_x_continuous(breaks=list(range(6)), labels=sev_ticks)
        + coord_cartesian(ylim=(donors["Cytotoxic"].min() - 0.04, donors["Cytotoxic"].max() * 1.11))
        + labs(
            x="Clinical severity on collection day",
            y="Bulk cytotoxic score (log1p CP10K)",
            title="Bulk regression misses cytotoxic rise",
            colour="Site",
            shape="Site",
        )
        + theme(
            axis_text_x=element_text(size=FONT_PT["small"] - 0.2),
            legend_position="top",
        )
    )
    p_a = _tag(p_a, "a")

    # Panel b: NK + CD8 T fraction falling with severity (Composition).
    p_b = (
        ggplot(donors, aes("severity_num", "nk_cd8_pct"))
        + geom_point(
            aes(shape="Site"),
            colour="#0072B2",
            position=position_jitter(width=0.14, height=0, random_state=SEED),
            size=1.25,
            alpha=0.75,
            show_legend=False,
        )
        + geom_smooth(method="lm", se=True, colour="#0072B2", fill="#0072B2", size=0.75, alpha=0.16)
        + annotate(
            "text",
            x=5.0,
            y=float(donors["nk_cd8_pct"].max()) * 1.01,
            label=f"Composition = {cyto_row['composition']:+.4f}/step\n(NK + CD8 lymphopenia)",
            ha="right",
            va="top",
            size=FONT_PT["small"],
            colour="#005587",
        )
        + scale_shape_manual(values=SHAPE_SITE)
        + scale_x_continuous(
            breaks=list(range(6)), labels=["0\nHealthy", "1", "2", "3", "4", "5\nCritical"]
        )
        + labs(
            x="Ordinal severity (0 to 5)",
            y="NK + CD8 T (% of PBMCs)",
            title="Opposing composition decline",
        )
        + theme(axis_text_x=element_text(size=FONT_PT["small"]))
    )
    p_b = _tag(p_b, "b")

    # Panel c: Within-(NK+CD8 T) Cytotoxic expression rising with severity (Activity).
    donors_act = donors.dropna(subset=["within_nk_cd8_cytotoxic"]).copy()
    p_c = (
        ggplot(donors_act, aes("severity_num", "within_nk_cd8_cytotoxic"))
        + geom_point(
            aes(shape="Site"),
            colour="#E69F00",
            position=position_jitter(width=0.14, height=0, random_state=SEED),
            size=1.25,
            alpha=0.80,
            show_legend=False,
        )
        + geom_smooth(method="lm", se=True, colour="#C98000", fill="#E69F00", size=0.75, alpha=0.18)
        + annotate(
            "text",
            x=0.0,
            y=float(donors_act["within_nk_cd8_cytotoxic"].max()) * 1.02,
            label=(
                f"Activity = {cyto_row['activity']:+.4f}/step\n"
                f"FDR = {_fmt_p(cyto_row['activity_fdr'])}"
            ),
            ha="left",
            va="top",
            size=FONT_PT["small"],
            colour="#996300",
        )
        + scale_shape_manual(values=SHAPE_SITE)
        + scale_x_continuous(
            breaks=list(range(6)), labels=["0\nHealthy", "1", "2", "3", "4", "5\nCritical"]
        )
        + labs(
            x="Ordinal severity (0 to 5)",
            y="Within-NK/CD8 cytotoxic\n(log1p CP10K)",
            title="Masked per-cell activation",
        )
        + theme(axis_text_x=element_text(size=FONT_PT["small"]))
    )
    p_c = _tag(p_c, "c")

    # Panel d: Covariate-adjusted slope forest across all 4 signatures (explicit numeric offsets).
    sig_ord = ["ISG / IFN", "Plasmablast", "Myeloid alarmin", "Cytotoxic"]
    sig_idx = {s: float(i) for i, s in enumerate(sig_ord)}
    term_off = {"Total": 0.23, "Composition": 0.0, "Activity": -0.23}
    f_rows = []
    for _, r in slopes.iterrows():
        sig_lbl = SIG_LABELS.get(str(r["programme"]), str(r["programme"]))
        for term, lbl in (
            ("total", "Total"),
            ("composition", "Composition"),
            ("activity", "Activity"),
        ):
            fdr_v = float(r[f"{term}_fdr"])
            high_v = float(r[f"{term}_high"])
            f_rows.append(
                {
                    "signature": sig_lbl,
                    "x_pos": sig_idx[sig_lbl] + term_off[lbl],
                    "term": lbl,
                    "est": float(r[term]),
                    "low": float(r[f"{term}_low"]),
                    "high": high_v,
                    "lbl_y": high_v + 0.004,
                    "fdr": fdr_v,
                    "fdr_lbl": f"FDR={_fmt_p(fdr_v)}" if fdr_v < 0.05 else "",
                }
            )
    fdf = pd.DataFrame(f_rows)
    fdf["term"] = pd.Categorical(
        fdf["term"], categories=["Total", "Composition", "Activity"], ordered=True
    )

    x_max_f = float(fdf["high"].max())
    x_min_f = float(fdf["low"].min())
    p_d = (
        ggplot(fdf, aes("x_pos", "est", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.5)
        + geom_linerange(aes(ymin="low", ymax="high"), size=0.6)
        + geom_point(size=2.1)
        + geom_text(
            aes(x="x_pos", y="lbl_y", label="fdr_lbl", colour="term"),
            ha="left",
            size=FONT_PT["small"] - 0.3,
            show_legend=False,
        )
        + scale_x_continuous(breaks=[0.0, 1.0, 2.0, 3.0], labels=sig_ord)
        + coord_flip(xlim=(-0.45, 3.45), ylim=(x_min_f - 0.006, x_max_f + 0.046))
        + scale_colour_manual(
            values={"Total": "#1A1A1A", "Composition": "#0072B2", "Activity": "#E69F00"}
        )
        + scale_shape_manual(values={"Total": "D", "Composition": "o", "Activity": "s"})
        + labs(
            x="",
            y="Severity slope per step (95% jackknife CI)",
            title="Covariate-adjusted slope split",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=1), shape=guide_legend(nrow=1))
        + theme(legend_position="top")
    )
    p_d = _tag(p_d, "d")

    fig1 = Stack([Beside([p_a, p_b]), Beside([p_c, p_d])])
    src = pd.concat({"a_b_c_donors": donors, "d_slopes": fdf}, names=["panel"]).reset_index(level=0)
    _save_composed(fig1, src, out_dir, "fig1_severity_cancellation", PAGE_MM["double"], 124)


# ------------------------------------------------------------------------------
# Figure 2: Paired longitudinal recovery (D0 Acute -> D28 Convalescent, n=10)
# ------------------------------------------------------------------------------
def render_fig2(tbl_dir: Path, out_dir: Path) -> None:
    paired = pd.read_csv(tbl_dir / "fig2_paired_donors.csv")
    deltas = pd.read_csv(tbl_dir / "fig2_paired_deltas.csv")
    da = pd.read_csv(tbl_dir / "fig2_paired_da.csv")
    c_df = pd.read_csv(tbl_dir / "fig2_paired_contrast.csv")

    # Panel a: Paired slopegraphs for P1 (Type I IFN) and P3 (Cytotoxic).
    c_id = c_df[c_df["resolution"] == "identity"].set_index("programme")
    long_p = paired.melt(
        id_vars=["patient_id", "visit"],
        value_vars=["P1", "P3"],
        var_name="programme",
        value_name="score",
    )
    prog_names = {
        "P1": "P1: Type I IFN\n(IFI27, IFI44L, IFITM3)",
        "P3": "P3: Cytotoxic\n(NKG7, GNLY, GZMH)",
    }
    long_p["prog_label"] = pd.Categorical(
        long_p["programme"].map(prog_names),
        categories=[prog_names["P1"], prog_names["P3"]],
        ordered=True,
    )
    long_p["visit"] = pd.Categorical(long_p["visit"], categories=["D0", "D28"], ordered=True)

    facet_ann = pd.DataFrame(
        [
            {
                "prog_label": prog_names[p],
                "x": 1.5,
                "y": float(long_p.loc[long_p["programme"] == p, "score"].max())
                + 0.12 * float(np.ptp(long_p.loc[long_p["programme"] == p, "score"])),
                "label": f"LMM FDR = {_fmt_p(c_id.loc[p, 'total_fdr'])}",
            }
            for p in ("P1", "P3")
        ]
    )
    facet_ann["prog_label"] = pd.Categorical(
        facet_ann["prog_label"], categories=[prog_names["P1"], prog_names["P3"]], ordered=True
    )

    p_a = (
        ggplot(long_p, aes("visit", "score"))
        + geom_line(aes(group="patient_id"), colour="#999999", size=0.55, alpha=0.8)
        + geom_point(size=1.7, colour="#222222")
        + stat_summary(
            aes(colour="visit"),
            fun_y=np.median,
            fun_ymin=np.median,
            fun_ymax=np.median,
            geom="crossbar",
            width=0.36,
            size=0.75,
            show_legend=False,
        )
        + geom_text(
            aes(x="x", y="y", label="label"),
            data=facet_ann,
            size=FONT_PT["small"],
            colour="#111111",
            inherit_aes=False,
        )
        + facet_wrap("prog_label", scales="free_y")
        + scale_colour_manual(values={"D0": "#B2182B", "D28": "#2166AC"})
        + scale_x_discrete(labels={"D0": "D0 Acute\n(n = 10)", "D28": "D28 Conv.\n(n = 10)"})
        + scale_y_continuous(expand=(0.08, 0, 0.18, 0))
        + labs(x="", y="Donor programme score", title="Paired patient trajectories (D0 to D28)")
        + theme(strip_text=element_text(size=FONT_PT["small"] + 0.8, weight="bold"))
    )
    p_a = _tag(p_a, "a")

    # Panel b: Univariate paired CLR DA (0/6 significant at FDR < 0.05).
    da_p = da.sort_values("clr_shift").copy()
    lin_pretty = {
        "B_lineage": "B lineage",
        "CD4_T": "CD4 T",
        "CD8_T": "CD8 T",
        "Myeloid": "Myeloid",
        "NK": "NK / ILC",
        "Unconv_T": "Unconv. T",
    }
    da_p["label"] = pd.Categorical(
        da_p["identity"].map(lin_pretty),
        categories=da_p["identity"].map(lin_pretty).tolist(),
        ordered=True,
    )
    da_p["fdr_txt"] = da_p["clr_fdr"].map(lambda v: f"FDR={_fmt_p(v)}")
    da_p["sig"] = np.where(da_p["clr_fdr"] < 0.05, "FDR < 0.05", "NS (0/6 significant)")
    p_b = (
        ggplot(da_p, aes("label", "clr_shift", colour="sig"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.5)
        + geom_linerange(aes(ymin="clr_low", ymax="clr_high"), size=0.65)
        + geom_point(size=2.2)
        + geom_text(
            aes(y="clr_high", label="fdr_txt"),
            ha="left",
            nudge_y=0.06,
            size=FONT_PT["small"],
            colour="#444444",
            show_legend=False,
        )
        + coord_flip(
            ylim=(float(da_p["clr_low"].min()) - 0.12, float(da_p["clr_high"].max()) + 0.72)
        )
        + scale_colour_manual(values={"NS (0/6 significant)": "#777777", "FDR < 0.05": "#0072B2"})
        + labs(
            x="",
            y="Paired CLR shift, D28 − D0 (95% t-CI)",
            title="Univariate paired DA finds 0/6 hits",
            colour="",
        )
        + theme(legend_position="top")
    )
    p_b = _tag(p_b, "b")

    # Panel c: Paired LMM Kitagawa-Oaxaca decomposition (P1 & P3) with explicit numeric offsets.
    prog_ord = ["P3: Cytotoxic", "P1: Type I IFN"]
    prog_idx = {k: float(i) for i, k in enumerate(prog_ord)}
    term_off_2 = {
        "Total": 0.27,
        "Direct (ref. comp.)": 0.09,
        "Indirect (comp.)": -0.09,
        "Interaction shift": -0.27,
    }
    vw_rows = []
    for p in ("P3", "P1"):
        r = c_id.loc[p]
        plbl = "P1: Type I IFN" if p == "P1" else "P3: Cytotoxic"
        for col, term in (
            ("total", "Total"),
            ("direct_ref", "Direct (ref. comp.)"),
            ("indirect_ref", "Indirect (comp.)"),
            ("interaction_shift", "Interaction shift"),
        ):
            pv = float(r[f"{col}_p"])
            est = float(r[col])
            lo, hi = float(r[f"{col}_low"]), float(r[f"{col}_high"])
            vw_rows.append(
                {
                    "programme": plbl,
                    "x_pos": prog_idx[plbl] + term_off_2[term],
                    "term": term,
                    "est": est,
                    "low": lo,
                    "high": hi,
                    "p": pv,
                    "lbl_y": (lo - 0.12) if est < 0 else (hi + 0.12),
                    "p_lbl_pos": f"p={_fmt_p(pv)}" if (pv <= 0.05 and est >= 0) else "",
                    "p_lbl_neg": f"p={_fmt_p(pv)}" if (pv <= 0.05 and est < 0) else "",
                }
            )
    vdf = pd.DataFrame(vw_rows)
    vdf["term"] = pd.Categorical(
        vdf["term"],
        categories=["Total", "Direct (ref. comp.)", "Indirect (comp.)", "Interaction shift"],
        ordered=True,
    )
    p_c = (
        ggplot(vdf, aes("x_pos", "est", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.5)
        + geom_linerange(aes(ymin="low", ymax="high"), size=0.6)
        + geom_point(size=2.1)
        + geom_text(
            aes(x="x_pos", y="lbl_y", label="p_lbl_pos", colour="term"),
            ha="left",
            size=FONT_PT["small"] - 0.2,
            show_legend=False,
        )
        + geom_text(
            aes(x="x_pos", y="lbl_y", label="p_lbl_neg", colour="term"),
            ha="right",
            size=FONT_PT["small"] - 0.2,
            show_legend=False,
        )
        + scale_x_continuous(breaks=[0.0, 1.0], labels=prog_ord)
        + coord_flip(
            xlim=(-0.45, 1.45),
            ylim=(float(vdf["low"].min()) - 1.25, float(vdf["high"].max()) + 1.15),
        )
        + scale_colour_manual(
            values={
                "Total": "#1A1A1A",
                "Direct (ref. comp.)": "#E69F00",
                "Indirect (comp.)": "#0072B2",
                "Interaction shift": "#009E73",
            }
        )
        + scale_shape_manual(
            values={
                "Total": "D",
                "Direct (ref. comp.)": "s",
                "Indirect (comp.)": "o",
                "Interaction shift": "^",
            }
        )
        + labs(
            x="",
            y="Paired LMM shift, D28 − D0 (95% jackknife CI)",
            title="braidlet paired LMM Kitagawa-Oaxaca split",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_c = _tag(p_c, "c")

    # Panel d: Within-patient delta NK+CD8% vs delta P3 Cytotoxic score.
    r_val, p_val = sps.pearsonr(deltas["delta_nk_cd8_pct"], deltas["delta_P3"])
    rho_val, _ = sps.spearmanr(deltas["delta_nk_cd8_pct"], deltas["delta_P3"])
    p_d = (
        ggplot(deltas, aes("delta_nk_cd8_pct", "delta_P3"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#AAAAAA", size=0.45)
        + geom_vline(xintercept=0, linetype="dashed", colour="#AAAAAA", size=0.45)
        + geom_smooth(method="lm", se=True, colour="#0072B2", fill="#0072B2", alpha=0.16, size=0.7)
        + geom_point(size=2.2, colour="#0072B2")
        + annotate(
            "text",
            x=float(deltas["delta_nk_cd8_pct"].min()),
            y=float(deltas["delta_P3"].max()) * 1.04,
            label=(
                f"Pearson r = {r_val:.2f} (p = {_fmt_p(p_val)})\n"
                f"Spearman ρ = {rho_val:.2f} (n = 10)"
            ),
            ha="left",
            va="top",
            size=FONT_PT["small"],
            colour="#111111",
        )
        + labs(
            x="Δ NK + CD8 T (D28 − D0, percentage points)",
            y="Δ P3 cytotoxic score (D28 − D0)",
            title="Lymphocyte recovery drives P3 rebound",
        )
    )
    p_d = _tag(p_d, "d")

    fig2 = Stack([Beside([p_a, p_b]), Beside([p_c, p_d])])
    src = pd.concat(
        {"a_paired": long_p, "b_da": da_p, "c_vanderweele": vdf, "d_deltas": deltas},
        names=["panel"],
    ).reset_index(level=0)
    _save_composed(fig2, src, out_dir, "fig2_longitudinal_recovery", PAGE_MM["double"], 124)


# ------------------------------------------------------------------------------
# Figure 3: Donor-level abundance–activity pairing amplification Δ
# ------------------------------------------------------------------------------
def render_fig3(tbl_dir: Path, out_dir: Path) -> None:
    comp = pd.read_csv(tbl_dir / "fig3_components.csv")
    coup = pd.read_csv(tbl_dir / "fig3_p4_donor_coupling.csv")
    null_df = pd.read_csv(tbl_dir / "fig3_p4_null_deltas.csv")

    # Panel a: Covid (n=85) variance decomposition share bars for reproducible P1, P2, P4.
    cov = comp[
        (comp["stratum"] == "Covid") & (comp["programme"].isin(["P1", "P2", "P4"]))
    ].set_index("programme")
    hlth = comp[
        (comp["stratum"] == "Healthy") & (comp["programme"].isin(["P1", "P2", "P4"]))
    ].set_index("programme")

    prog_lbls = {}
    for p, nm in (("P1", "P1: Type I IFN"), ("P2", "P2: Myeloid alarmin"), ("P4", "P4: Cytotoxic")):
        fold = float(cov.loc[p, "observed"] / max(hlth.loc[p, "observed"], 1e-9))
        prog_lbls[p] = f"{nm}\n(V={cov.loc[p, 'observed']:.1f}, {fold:.1f}× Healthy)"

    bar_rows = []
    for p in ("P4", "P2", "P1"):
        r = cov.loc[p]
        for col, lbl in (
            ("composition_share", "Composition"),
            ("activity_share", "Activity"),
            ("interaction_share", "Interaction"),
            ("delta_share", "Pairing Δ"),
        ):
            pct = float(r[col]) * 100.0
            bar_rows.append({"programme": prog_lbls[p], "component": lbl, "pct": pct})
    bdf = pd.DataFrame(bar_rows)
    bdf["programme"] = pd.Categorical(
        bdf["programme"],
        categories=[prog_lbls["P4"], prog_lbls["P2"], prog_lbls["P1"]],
        ordered=True,
    )
    comp_ord = ["Pairing Δ", "Interaction", "Activity", "Composition"]
    bdf["component"] = pd.Categorical(bdf["component"], categories=comp_ord, ordered=True)

    # Compute segment midpoints for clean interior % labels on segments >= 12%.
    lbl_rows = []
    for prog, sub in bdf.groupby("programme", observed=True):
        # Cumulative midpoints matching position_stack(reverse=True):
        # Composition -> Activity -> Interaction -> Pairing Δ.
        sub_ord = (
            sub.set_index("component")
            .loc[["Composition", "Activity", "Interaction", "Pairing Δ"]]
            .reset_index()
        )
        cum = 0.0
        for _, rr in sub_ord.iterrows():
            w = float(rr["pct"])
            if w >= 12.0:
                fill_hex = PAL_MECH[str(rr["component"])]
                lbl_rows.append(
                    {
                        "programme": prog,
                        "component": rr["component"],
                        "x_mid": cum + 0.5 * w,
                        "txt": f"{w:.0f}%",
                        "tcol": _text_colour(fill_hex),
                    }
                )
            cum += w
    ldf = pd.DataFrame(lbl_rows)
    ldf["programme"] = pd.Categorical(
        ldf["programme"], categories=bdf["programme"].cat.categories, ordered=True
    )

    # Right-side delta_perm_p annotations.
    ann_p = pd.DataFrame(
        [
            {
                "programme": prog_lbls[p],
                "x": 103.0,
                "txt": f"Δ p={cov.loc[p, 'delta_perm_p']:.3f}"
                if cov.loc[p, "delta_perm_p"] < 0.05
                else f"Δ p={cov.loc[p, 'delta_perm_p']:.2f}",
            }
            for p in ("P1", "P2", "P4")
        ]
    )
    ann_p["programme"] = pd.Categorical(
        ann_p["programme"], categories=bdf["programme"].cat.categories, ordered=True
    )

    # Stack left-to-right: Composition, Activity, Interaction, Pairing Δ.
    bdf["component"] = pd.Categorical(
        bdf["component"],
        categories=["Composition", "Activity", "Interaction", "Pairing Δ"],
        ordered=True,
    )
    p_a = (
        ggplot(bdf, aes("programme", "pct", fill="component"))
        + geom_col(width=0.62, position=position_stack(reverse=True), colour="#FFFFFF", size=0.35)
        + geom_text(
            aes(x="programme", y="x_mid", label="txt"),
            data=ldf[ldf["tcol"] == "#FFFFFF"],
            colour="#FFFFFF",
            size=FONT_PT["small"],
            fontweight="bold",
            inherit_aes=False,
        )
        + geom_text(
            aes(x="programme", y="x_mid", label="txt"),
            data=ldf[ldf["tcol"] == "#000000"],
            colour="#000000",
            size=FONT_PT["small"],
            fontweight="bold",
            inherit_aes=False,
        )
        + geom_text(
            aes(x="programme", y="x", label="txt"),
            data=ann_p,
            ha="left",
            size=FONT_PT["small"] - 0.3,
            colour="#222222",
            inherit_aes=False,
        )
        + coord_flip(ylim=(0, 150))
        + scale_fill_manual(
            values={
                "Composition": "#0072B2",
                "Activity": "#E69F00",
                "Interaction": "#009E73",
                "Pairing Δ": "#D55E00",
            }
        )
        + scale_y_continuous(breaks=[0, 25, 50, 75, 100])
        + labs(
            x="",
            y="Share of COVID-19 variance (%)",
            title="Variance anatomy (Covid, n = 85)",
            fill="",
        )
        + guides(fill=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_a = _tag(p_a, "a")

    # Panel b: Donor-level coupling scatter for P4 in Covid (n = 85).
    coup["Site"] = pd.Categorical(
        coup["Site"], categories=["Cambridge", "Ncl", "Sanger"], ordered=True
    )
    r_c, p_c = sps.pearsonr(coup["comp_component"], coup["act_component"])
    p_b = (
        ggplot(coup, aes("comp_component", "act_component"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#AAAAAA", size=0.45)
        + geom_vline(xintercept=0, linetype="dashed", colour="#AAAAAA", size=0.45)
        + geom_smooth(method="lm", se=True, colour="#D55E00", fill="#D55E00", alpha=0.16, size=0.75)
        + geom_point(aes(colour="Site", shape="Site"), size=1.6, alpha=0.85)
        + annotate(
            "text",
            x=float(coup["comp_component"].min()),
            y=float(coup["act_component"].max()) * 1.04,
            label=f"r = {r_c:+.2f} (p = {_fmt_p(p_c)})\nSame donors expand &\nactivate NK/CD8",
            ha="left",
            va="top",
            size=FONT_PT["small"] - 0.2,
            colour="#111111",
        )
        + scale_colour_manual(values=PAL_SITE)
        + scale_shape_manual(values=SHAPE_SITE)
        + labs(
            x=r"Composition, $(p_d - \bar{p})^\top \bar{m}$",
            y=r"Activity, $\bar{p}^\top (m_d - \bar{m})$",
            title="P4 donor coupling (n = 85)",
            colour="Site",
            shape="Site",
        )
        + theme(legend_position="top")
    )
    p_b = _tag(p_b, "b")

    # Panel c: Site-blocked 999-draw permutation null calibration for P4 Delta.
    obs_d = float(null_df["observed_delta"].iloc[0])
    perm_p = float(null_df["perm_p"].iloc[0])
    p4_dshare = float(cov.loc["P4", "delta_share"] * 100.0)
    hist_max = int(np.histogram(null_df["null_delta"].to_numpy(float), bins=28)[0].max())
    p_c = (
        ggplot(null_df, aes("null_delta"))
        + geom_histogram(bins=28, fill="#D0D0D0", colour="#FFFFFF", size=0.3)
        + geom_vline(xintercept=0, linetype="dotted", colour="#666666", size=0.5)
        + geom_vline(xintercept=obs_d, linetype="dashed", colour="#D55E00", size=0.95)
        + annotate(
            "text",
            x=obs_d - 0.16,
            y=hist_max * 0.96,
            label=f"Observed Δ = {obs_d:+.2f}\n(+{p4_dshare:.1f}% variance)\np = {perm_p:.3f}",
            ha="right",
            va="top",
            size=FONT_PT["small"] - 0.2,
            colour="#B84700",
        )
        + coord_cartesian(
            xlim=(min(float(null_df["null_delta"].min()), -2.5), max(obs_d + 0.55, 4.4))
        )
        + labs(
            x="Site-blocked null Δ\n(999 permutations)",
            y="Permutation count",
            title="P4 null calibration",
        )
    )
    p_c = _tag(p_c, "c")

    fig3 = Beside([p_a, p_b, p_c])
    src = pd.concat(
        {"a_components": bdf, "b_donor_coupling": coup, "c_null_deltas": null_df}, names=["panel"]
    ).reset_index(level=0)
    _save_composed(fig3, src, out_dir, "fig3_pairing_amplification", PAGE_MM["double"], 96)


# ------------------------------------------------------------------------------
# Figure 4: Compositional illusion vs true GRN & paired longitudinal rewiring
# ------------------------------------------------------------------------------
def render_fig4(tbl_dir: Path, out_dir: Path) -> None:
    sent = pd.read_csv(tbl_dir / "fig4_sentinel_matrices.csv")
    pairs = pd.read_csv(tbl_dir / "fig4_covid_pairs.csv")
    long_g = pd.read_csv(tbl_dir / "fig4_longitudinal_grn.csv")

    # Panel a: 3-facet 16x16 sentinel correlation decomposition (r_obs, r_C, r_A).
    gene_order = sent.sort_values("idx_a")["gene_a"].drop_duplicates().tolist()
    h_long = sent.melt(
        id_vars=["gene_a", "gene_b", "idx_a", "idx_b"],
        value_vars=["r_obs", "r_C", "r_A"],
        var_name="component",
        value_name="corr",
    )
    # Blank the diagonal per figure-style correlation matrix rule.
    h_long.loc[h_long["gene_a"] == h_long["gene_b"], "corr"] = np.nan
    comp_map = {
        "r_obs": "Bulk correlation (r_obs)",
        "r_C": "Compositional component (r_C)",
        "r_A": "Regulatory component (r_A)",
    }
    h_long["panel_lbl"] = pd.Categorical(
        h_long["component"].map(comp_map),
        categories=[comp_map["r_obs"], comp_map["r_C"], comp_map["r_A"]],
        ordered=True,
    )
    h_long["gene_x"] = pd.Categorical(h_long["gene_b"], categories=gene_order, ordered=True)
    h_long["gene_y"] = pd.Categorical(h_long["gene_a"], categories=gene_order[::-1], ordered=True)

    p_a = (
        ggplot(h_long, aes("gene_x", "gene_y", fill="corr"))
        + geom_tile(colour="#FFFFFF", size=0.15)
        + geom_vline(xintercept=[4.5, 8.5, 12.5], colour="#222222", size=0.35)
        + geom_hline(yintercept=[4.5, 8.5, 12.5], colour="#222222", size=0.35)
        + facet_wrap("panel_lbl", nrow=1)
        + scale_fill_gradient2(
            low="#2166AC",
            mid="#FFFFFF",
            high="#B2182B",
            midpoint=0.0,
            limits=(-1.0, 1.0),
            breaks=[-1.0, -0.5, 0.0, 0.5, 1.0],
            oob=squish,
            na_value="#F4F4F4",
        )
        + labs(
            x="",
            y="",
            fill="Correlation\ncontribution",
            title=(
                "Sentinel 16-gene co-expression in COVID-19 "
                "(n = 85; T/B | Myeloid/Cyto | IFN | AP-1/NF-κB)"
            ),
        )
        + guides(
            fill=guide_colorbar(
                nbin=100,
                theme=theme(
                    legend_key_height=90,
                    legend_key_width=10,
                    legend_text=element_text(size=FONT_PT["small"]),
                ),
            )
        )
        + theme(
            axis_text_x=element_text(
                rotation=90, ha="center", va="top", size=FONT_PT["small"] - 0.3
            ),
            axis_text_y=element_text(size=FONT_PT["small"] - 0.3),
            legend_position="right",
            legend_direction="vertical",
            panel_spacing=0.04,
            plot_title=element_text(size=FONT_PT["main"] - 0.5, weight="bold", ha="left"),
            strip_text=element_text(size=FONT_PT["small"] + 1, weight="bold"),
        )
    )
    p_a = _tag(p_a, "a")

    # Panel b: Regime quadrant across all Covid pairs (|r_C| vs |r_A|).
    p_q = pairs.dropna(subset=["r_C", "r_A", "r_obs"]).copy()
    p_q["abs_rC"] = p_q["r_C"].abs()
    p_q["abs_rA"] = p_q["r_A"].abs()
    p_q["abs_r_obs"] = p_q["r_obs"].abs()
    strong_m = p_q["abs_r_obs"] >= 0.45
    n_strong = max(int(strong_m.sum()), 1)
    n_comp = int((p_q["regime"] == "compositional").sum())
    n_reg = int((p_q["regime"] == "regulatory").sum())
    n_coup = int((p_q["regime"] == "coupled_mixed").sum())
    reg_map = {
        "compositional": f"Compositional ({100 * n_comp / n_strong:.1f}%)",
        "regulatory": f"Regulatory ({100 * n_reg / n_strong:.1f}%)",
        "coupled_mixed": f"Coupled/mixed ({100 * n_coup / n_strong:.1f}%)",
        "weak": "Weak (|r_obs| < 0.45)",
    }
    p_q["regime_lbl"] = pd.Categorical(
        p_q["regime"].map(reg_map),
        categories=[
            reg_map["weak"],
            reg_map["coupled_mixed"],
            reg_map["regulatory"],
            reg_map["compositional"],
        ],
        ordered=True,
    )
    reg_pal = {
        reg_map["compositional"]: "#0072B2",
        reg_map["regulatory"]: "#E69F00",
        reg_map["coupled_mixed"]: "#D55E00",
        reg_map["weak"]: "#D4D4D4",
    }

    # Pick 6 landmark pairs with clean explicit label coordinates (zero overlap!).
    landmarks = [
        ("CD3D", "CD3E", "CD3D–CD3E", 0.68, 0.38),
        ("MS4A1", "CD79A", "MS4A1–CD79A", 0.68, 0.22),
        ("NKG7", "GNLY", "NKG7–GNLY (r_Δ=+0.29)", 0.26, 0.50),
        ("FOS", "JUNB", "FOS–JUNB", 0.22, 1.00),
        ("NFKBIA", "TNFAIP3", "NFKBIA–TNFAIP3 (r_Δ=−0.30)", 0.22, 0.85),
        ("STAT1", "ISG15", "STAT1–ISG15", 0.22, 0.68),
    ]
    lm_rows = []
    for fa, fb, lbl, tx, ty in landmarks:
        sub = p_q[
            ((p_q["feature_a"] == fa) & (p_q["feature_b"] == fb))
            | ((p_q["feature_a"] == fb) & (p_q["feature_b"] == fa))
        ]
        if len(sub):
            rr = sub.iloc[0]
            lm_rows.append(
                {
                    "x": float(rr["abs_rC"]),
                    "y": float(rr["abs_rA"]),
                    "tx": float(tx),
                    "ty": float(ty),
                    "label": lbl,
                }
            )
    lm_df = pd.DataFrame(lm_rows)

    p_b = (
        ggplot(p_q.sort_values("regime_lbl"), aes("abs_rC", "abs_rA", colour="regime_lbl"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", colour="#888888", size=0.45)
        + geom_point(size=1.15, alpha=0.82)
        + geom_segment(
            aes(x="x", y="y", xend="tx", yend="ty"),
            data=lm_df,
            colour="#333333",
            size=0.35,
            inherit_aes=False,
        )
        + geom_point(aes(x="x", y="y"), data=lm_df, colour="#111111", size=1.7, inherit_aes=False)
        + geom_text(
            aes(x="tx", y="ty", label="label"),
            data=lm_df,
            size=FONT_PT["small"] - 0.3,
            colour="#111111",
            ha="left",
            inherit_aes=False,
        )
        + scale_colour_manual(values=reg_pal)
        + coord_cartesian(xlim=(-0.02, 1.24), ylim=(-0.03, 1.14))
        + labs(
            x=r"Compositional contribution, $|r_C|$",
            y=r"Regulatory contribution, $|r_A|$",
            title=f"Covid edge regimes ({len(p_q)} gene pairs)",
            colour="",
        )
        + guides(colour=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_b = _tag(p_b, "b")

    # Panel c: Paired D0 -> D28 longitudinal GRN decoupling (explicit numeric x_pos).
    target_pairs = [
        ("ISG15", "IFIT3"),
        ("ISG15", "MX1"),
        ("IRF7", "IFIT3"),
        ("CD3D", "CD3E"),
    ]
    c_rows = []
    pair_order = []
    t_crit_9 = float(sps.t.ppf(0.975, 9))
    for fa, fb in target_pairs:
        sub = long_g[
            ((long_g["feature_a"] == fa) & (long_g["feature_b"] == fb))
            | ((long_g["feature_a"] == fb) & (long_g["feature_b"] == fa))
        ]
        if sub.empty:
            continue
        rr = sub.iloc[0]
        plbl = f"{fa}–{fb}\n({rr['r_obs_ref']:+.2f}→{rr['r_obs_target']:+.2f})"
        pair_order.append(plbl)
    pair_ord_rev = pair_order[::-1]
    pair_idx = {k: float(i) for i, k in enumerate(pair_ord_rev)}
    term_off_4 = {"Total Δr_obs": 0.24, "Compositional Δr_C": 0.0, "Regulatory Δr_A": -0.24}

    for fa, fb in target_pairs:
        sub = long_g[
            ((long_g["feature_a"] == fa) & (long_g["feature_b"] == fb))
            | ((long_g["feature_a"] == fb) & (long_g["feature_b"] == fa))
        ]
        if sub.empty:
            continue
        rr = sub.iloc[0]
        plbl = f"{fa}–{fb}\n({rr['r_obs_ref']:+.2f}→{rr['r_obs_target']:+.2f})"
        for col, term in (
            ("diff_r_obs", "Total Δr_obs"),
            ("diff_r_C", "Compositional Δr_C"),
            ("diff_r_A", "Regulatory Δr_A"),
        ):
            est = float(rr[col])
            se = float(rr[f"{col}_se"])
            pv = float(rr[f"{col}_p"])
            lo, hi = est - t_crit_9 * se, est + t_crit_9 * se
            c_rows.append(
                {
                    "pair": plbl,
                    "x_pos": pair_idx[plbl] + term_off_4[term],
                    "term": term,
                    "est": est,
                    "low": lo,
                    "high": hi,
                    "lbl_y": lo - 0.07,
                    "p": pv,
                    "p_lbl": f"p={_fmt_p(pv)}" if (term == "Regulatory Δr_A" and pv < 0.05) else "",
                }
            )
    cdf = pd.DataFrame(c_rows)
    cdf["term"] = pd.Categorical(
        cdf["term"],
        categories=["Total Δr_obs", "Compositional Δr_C", "Regulatory Δr_A"],
        ordered=True,
    )
    p_c = (
        ggplot(cdf, aes("x_pos", "est", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.5)
        + geom_linerange(aes(ymin="low", ymax="high"), size=0.6)
        + geom_point(size=2.1)
        + geom_text(
            aes(x="x_pos", y="lbl_y", label="p_lbl", colour="term"),
            ha="right",
            size=FONT_PT["small"] - 0.2,
            show_legend=False,
        )
        + scale_x_continuous(
            breaks=[float(i) for i in range(len(pair_ord_rev))], labels=pair_ord_rev
        )
        + coord_flip(
            xlim=(-0.45, len(pair_ord_rev) - 0.55),
            ylim=(float(cdf["low"].min()) - 0.72, max(float(cdf["high"].max()) + 0.18, 0.35)),
        )
        + scale_colour_manual(
            values={
                "Total Δr_obs": "#1A1A1A",
                "Compositional Δr_C": "#0072B2",
                "Regulatory Δr_A": "#E69F00",
            }
        )
        + scale_shape_manual(
            values={"Total Δr_obs": "D", "Compositional Δr_C": "o", "Regulatory Δr_A": "s"}
        )
        + labs(
            x="",
            y="Paired change, D28 − D0 (95% LOO t-CI)",
            title="Paired D0 to D28 IFN decoupling (n = 10)",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_c = _tag(p_c, "c")

    fig4 = Stack([p_a, Beside([p_b, p_c])])
    src = pd.concat(
        {"a_sentinel": h_long, "b_quadrant": p_q, "c_longitudinal": cdf}, names=["panel"]
    ).reset_index(level=0)
    _save_composed(fig4, src, out_dir, "fig4_grn_coexpression_rewiring", PAGE_MM["double"], 144)


# ------------------------------------------------------------------------------
# Figure 5: Annotation-resolution artifact & sparse 42-subtype EB recovery
# ------------------------------------------------------------------------------
def render_fig5(tbl_dir: Path, out_dir: Path) -> None:
    res_df = pd.read_csv(tbl_dir / "fig5_resolution_compare.csv")
    sp_df = pd.read_csv(tbl_dir / "fig5_sparsity_matrix.csv")
    ret_df = pd.read_csv(tbl_dir / "fig5_retention_curve.csv")
    f42 = pd.read_csv(tbl_dir / "fig5_fine42_vanderweele.csv")

    # Panel a: Resolution-artifact slopegraph across 4 coarse -> 6 lineages -> 42 subtypes (EB).
    sel_cur = res_df[
        (res_df["panel_group"] == "Curated signatures")
        & (res_df["feature"].isin(["ISG_IFN", "Myeloid_Alarmin", "Plasmablast"]))
    ].copy()
    sel_cur["label_short"] = sel_cur["feature"].map(
        {"ISG_IFN": "ISG / IFN", "Myeloid_Alarmin": "Myeloid alarmin", "Plasmablast": "Plasmablast"}
    )
    sel_p4 = res_df[
        (res_df["panel_group"] == "Unsupervised programmes") & (res_df["feature"] == "P4")
    ].copy()
    sel_p4["label_short"] = "P4 Cytotoxic (flagged)"
    slope_df = pd.concat([sel_cur, sel_p4], ignore_index=True)
    slope_df["comp_pct"] = slope_df["composition_share"] * 100.0
    slope_df["granularity"] = pd.Categorical(
        slope_df["granularity"],
        categories=["4 coarse", "6 lineages", "42 subtypes (EB)"],
        ordered=True,
    )
    slope_pal = {
        "Plasmablast": "#0072B2",
        "Myeloid alarmin": "#E69F00",
        "ISG / IFN": "#009E73",
        "P4 Cytotoxic (flagged)": "#D55E00",
    }
    p4_4 = float(
        sel_p4.loc[sel_p4["granularity"] == "4 coarse", "composition_share"].iloc[0] * 100.0
    )
    p4_6 = float(
        sel_p4.loc[sel_p4["granularity"] == "6 lineages", "composition_share"].iloc[0] * 100.0
    )
    pl_6 = float(
        sel_cur.loc[
            (sel_cur["feature"] == "Plasmablast") & (sel_cur["granularity"] == "6 lineages"),
            "composition_share",
        ].iloc[0]
        * 100.0
    )
    pl_42 = float(
        sel_cur.loc[
            (sel_cur["feature"] == "Plasmablast") & (sel_cur["granularity"] == "42 subtypes (EB)"),
            "composition_share",
        ].iloc[0]
        * 100.0
    )
    p_a = (
        ggplot(
            slope_df,
            aes(
                "granularity",
                "comp_pct",
                group="label_short",
                colour="label_short",
                shape="label_short",
            ),
        )
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.45)
        + geom_line(size=0.9)
        + geom_point(size=2.4)
        + annotate(
            "text",
            x=1.06,
            y=p4_4 + 2.5,
            label=f"P4: {p4_4:+.1f}%→{p4_6:+.1f}%",
            ha="left",
            va="bottom",
            size=FONT_PT["small"],
            colour="#B84700",
        )
        + annotate(
            "text",
            x=2.92,
            y=pl_42 + 3.0,
            label=f"Plasmablast: {pl_6:.0f}%→{pl_42:.0f}%",
            ha="right",
            va="bottom",
            size=FONT_PT["small"],
            colour="#005587",
        )
        + scale_colour_manual(values=slope_pal)
        + scale_shape_manual(
            values={
                "Plasmablast": "o",
                "Myeloid alarmin": "s",
                "ISG / IFN": "^",
                "P4 Cytotoxic (flagged)": "D",
            }
        )
        + coord_cartesian(ylim=(-8.0, 66.0))
        + labs(
            x="Annotation granularity",
            y="Composition share of shift (%)",
            title="Granularity shifts apparent composition",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_a = _tag(p_a, "a")

    # Panel b: Structural-zero sparsity across 113 donors x 42 subtypes.
    n_healthy = int(sp_df[sp_df["Status"] == "Healthy"]["patient_id"].nunique())
    sparse_pct = float((sp_df["n_cells"] < 2).mean() * 100.0)
    sp_df["status_cell"] = pd.Categorical(
        sp_df["status_cell"], categories=["Observed (>=2 cells)", "Sparse (<2 cells)"], ordered=True
    )
    p_b = (
        ggplot(sp_df, aes("subtype_rank", "donor_rank", fill="status_cell"))
        + geom_tile(raster=True)
        + geom_hline(yintercept=n_healthy - 0.5, colour="#111111", linetype="dashed", size=0.55)
        + annotate(
            "label",
            x=41.0,
            y=n_healthy / 2.0,
            label="Healthy (23)",
            ha="right",
            va="center",
            size=FONT_PT["small"] - 0.2,
            fill="#FFFFFF",
            alpha=0.88,
            label_size=0.2,
            colour="#111111",
        )
        + annotate(
            "label",
            x=41.0,
            y=n_healthy + (113 - n_healthy) * 0.68,
            label=f"Covid (90)\n{sparse_pct:.1f}% sparse",
            ha="right",
            va="center",
            size=FONT_PT["small"] - 0.2,
            fill="#FFFFFF",
            alpha=0.88,
            label_size=0.2,
            colour="#111111",
        )
        + scale_fill_manual(
            values={"Observed (>=2 cells)": "#0072B2", "Sparse (<2 cells)": "#E5E5E5"}
        )
        + scale_x_continuous(breaks=[0, 13, 27, 41], labels=["1", "14", "28", "42"])
        + scale_y_continuous(breaks=[0, 23, 68, 112], labels=["1", "24", "69", "113"])
        + labs(
            x="Fine subtypes ordered by prevalence (1 to 42)",
            y="Donors ordered by status (n = 113)",
            title="42-subtype structural-zero sparsity",
            fill="",
        )
        + theme(legend_position="top")
    )
    p_b = _tag(p_b, "b")

    # Panel c: Donor retention curve across min_cells thresholds.
    ret_ord = ["42 subtypes: EB shrink", "6 lineages: drop_donors", "42 subtypes: drop_donors"]
    ret_df["strategy"] = pd.Categorical(ret_df["strategy"], categories=ret_ord, ordered=True)
    ret_pal = {
        "42 subtypes: EB shrink": "#009E73",
        "6 lineages: drop_donors": "#0072B2",
        "42 subtypes: drop_donors": "#D55E00",
    }
    p_c = (
        ggplot(ret_df, aes("min_cells", "pct_retained", colour="strategy", shape="strategy"))
        + geom_vline(xintercept=2, linetype="dotted", colour="#888888", size=0.5)
        + geom_line(size=0.9)
        + geom_point(size=2.3)
        + annotate(
            "text",
            x=19.8,
            y=92.5,
            label="EB shrink: 113/113 (100%)",
            ha="right",
            va="top",
            size=FONT_PT["small"],
            colour="#007355",
        )
        + annotate(
            "text",
            x=3.0,
            y=8.5,
            label="drop_donors: 0/113 (0% at ≥2)",
            ha="left",
            va="bottom",
            size=FONT_PT["small"],
            colour="#B84700",
        )
        + scale_colour_manual(values=ret_pal)
        + scale_shape_manual(
            values={
                "42 subtypes: EB shrink": "s",
                "6 lineages: drop_donors": "o",
                "42 subtypes: drop_donors": "^",
            }
        )
        + scale_x_continuous(breaks=[1, 2, 5, 10, 20])
        + scale_y_continuous(breaks=[0, 25, 50, 75, 100], limits=(-4, 106))
        + labs(
            x="Minimum cells per donor × identity (min_cells)",
            y="Donors retained (%)",
            title="EB shrinkage rescues 100% of donors",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_c = _tag(p_c, "c")

    # Panel d: Fine 42-subtype Kitagawa-Oaxaca split (Covid - Healthy, n = 113) with explicit offsets.
    sig_ord_5 = ["Cytotoxic", "Plasmablast", "Myeloid alarmin", "ISG / IFN"]
    sig_idx_5 = {s: float(i) for i, s in enumerate(sig_ord_5)}
    term_off_5 = {
        "Total": 0.27,
        "Direct (ref. comp.)": 0.09,
        "Indirect (comp.)": -0.09,
        "Interaction shift": -0.27,
    }
    vw_rows = []
    for _, r in f42.iterrows():
        sig_lbl = SIG_LABELS.get(str(r["programme"]), str(r["programme"]))
        for col, term in (
            ("total", "Total"),
            ("direct_ref", "Direct (ref. comp.)"),
            ("indirect_ref", "Indirect (comp.)"),
            ("interaction_shift", "Interaction shift"),
        ):
            fdr_v = float(r[f"{col}_fdr"])
            hi_v = float(r[f"{col}_high"])
            vw_rows.append(
                {
                    "signature": sig_lbl,
                    "x_pos": sig_idx_5[sig_lbl] + term_off_5[term],
                    "term": term,
                    "est": float(r[col]),
                    "low": float(r[f"{col}_low"]),
                    "high": hi_v,
                    "lbl_y": hi_v + 0.015,
                    "fdr": fdr_v,
                    "fdr_lbl": f"FDR={_fmt_p(fdr_v)}"
                    if (term in ("Direct (ref. comp.)", "Indirect (comp.)") and fdr_v < 0.05)
                    else "",
                }
            )
    vdf = pd.DataFrame(vw_rows)
    vdf["term"] = pd.Categorical(
        vdf["term"],
        categories=["Total", "Direct (ref. comp.)", "Indirect (comp.)", "Interaction shift"],
        ordered=True,
    )
    p_d = (
        ggplot(vdf, aes("x_pos", "est", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#888888", size=0.5)
        + geom_linerange(aes(ymin="low", ymax="high"), size=0.55)
        + geom_point(size=2.0)
        + geom_text(
            aes(x="x_pos", y="lbl_y", label="fdr_lbl", colour="term"),
            ha="left",
            size=FONT_PT["small"] - 0.3,
            show_legend=False,
        )
        + scale_x_continuous(breaks=[0.0, 1.0, 2.0, 3.0], labels=sig_ord_5)
        + coord_flip(
            xlim=(-0.45, 3.45),
            ylim=(float(vdf["low"].min()) - 0.04, float(vdf["high"].max()) + 0.18),
        )
        + scale_colour_manual(
            values={
                "Total": "#1A1A1A",
                "Direct (ref. comp.)": "#E69F00",
                "Indirect (comp.)": "#0072B2",
                "Interaction shift": "#009E73",
            }
        )
        + scale_shape_manual(
            values={
                "Total": "D",
                "Direct (ref. comp.)": "s",
                "Indirect (comp.)": "o",
                "Interaction shift": "^",
            }
        )
        + labs(
            x="",
            y="Covid − Healthy shift on 42 subtypes (95% CI)",
            title="Fine 42-subtype Kitagawa-Oaxaca split",
            colour="",
            shape="",
        )
        + guides(colour=guide_legend(nrow=2), shape=guide_legend(nrow=2))
        + theme(legend_position="top")
    )
    p_d = _tag(p_d, "d")

    fig5 = Stack([Beside([p_a, p_b]), Beside([p_c, p_d])])
    src = pd.concat(
        {"a_resolution": slope_df, "b_sparsity": sp_df, "c_retention": ret_df, "d_fine42": vdf},
        names=["panel"],
    ).reset_index(level=0)
    _save_composed(fig5, src, out_dir, "fig5_resolution_and_eb_recovery", PAGE_MM["double"], 126)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: 02_render-proof-figures.py <tables_dir> <out_dir> [1 2 3 4 5]")
    tbl_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    fns = {
        "1": render_fig1,
        "2": render_fig2,
        "3": render_fig3,
        "4": render_fig4,
        "5": render_fig5,
    }
    wanted = sys.argv[3:] if len(sys.argv) > 3 else ["1", "2", "3", "4", "5"]
    for k in wanted:
        fns[k](tbl_dir, out_dir)
    print(f"RENDERED FIGURES {wanted} -> {out_dir}")


if __name__ == "__main__":
    main()
