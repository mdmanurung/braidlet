#!/usr/bin/env python3
"""Render the 4 publication-grade multi-atlas braidlet figures in house figure-style.

Purpose:
  Synthesize the cross-cohort braidlet 0.9.0 validations across OneK1K (n=981),
  Perez SLE (n=261), Indonesia PBMC (n=199), and Stephenson COVID-19 (n=113)
  into 4 double-column publication figures with paired source-data CSVs.

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python scripts/03_render-multi-atlas-figures.py runs/multi_atlas_figures

Inputs:
  runs/onek1k_2022/{retention_curve,aging_slopes_28_vs_6,donor_aging_trajectories,
    components,sex_contrast_split,donor_coupling_sex,grn_all981_pairs,
    grn_aging_differential}.csv                           [scripts/11_run-onek1k.py]
  runs/perez_sle_2022/{retention_curve,components,curated_sle_vs_normal_split,
    flare_vs_managed_contrast_split,sle_ancestry_contrast_split,grn_pairs,
    grn_differential}.csv                                 [scripts/12_run-perez-sle.py]
  runs/indonesia_2026/{retention_curve,components_curated_4strata,
    components_unsup_4strata,contrasts_curated_split,grn_ethnicity_block_pairs,
    grn_bali_env_block_pairs}.csv                         [scripts/10_run-indonesia.py]
  runs/proof_figures/tables/fig5_retention_curve.csv      [scripts/01_compute-proof-tables.py]

Outputs (in <out_dir>, 3 files per figure):
  figM1_retention_and_resolution.{pdf,png,csv}
  figM2_simpsons_cancellation_and_coupling.{pdf,png,csv}
  figM3_onek1k_aging_and_buffering.{pdf,png,csv}
  figM4_multi_atlas_grn_deconfounding.{pdf,png,csv}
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
    geom_col,
    geom_hline,
    geom_line,
    geom_linerange,
    geom_point,
    geom_segment,
    geom_smooth,
    geom_text,
    geom_vline,
    ggplot,
    guide_legend,
    guides,
    labs,
    position_dodge,
    position_stack,
    scale_colour_manual,
    scale_fill_manual,
    scale_linetype_manual,
    scale_shape_manual,
    scale_x_continuous,
    scale_y_continuous,
    theme,
    theme_classic,
    theme_set,
)
from plotnine.composition import Beside, Stack
from scipy import stats as sps

# Parameters -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SEED = 0  # deterministic ordering
STRONG_R = 0.45  # bulk |r_obs| cutoff for strong co-expression edges
FDR_CUTOFF = 0.05  # BH FDR threshold for significance callouts
FONT_PT = {"main": 8, "small": 6, "tiny": 5, "large": 10}
PAGE_MM = {"single": 89, "double": 183}

PAL_ATLAS = {
    "OneK1K (n=981)": "#0072B2",
    "Perez SLE (n=261)": "#D55E00",
    "Indonesia (n=199)": "#009E73",
    "Stephenson (n=113)": "#CC79A7",
}
SHAPE_ATLAS = {
    "OneK1K (n=981)": "o",
    "Perez SLE (n=261)": "^",
    "Indonesia (n=199)": "s",
    "Stephenson (n=113)": "D",
}

PAL_MECH = {
    "Total": "#1A1A1A",
    "Composition": "#0072B2",
    "Indirect (comp.)": "#0072B2",
    "Activity": "#E69F00",
    "Direct (ref. comp.)": "#E69F00",
}
SHAPE_MECH = {
    "Total": "o",
    "Composition": "s",
    "Indirect (comp.)": "s",
    "Activity": "^",
    "Direct (ref. comp.)": "^",
}

PAL_COUPLING = {
    "Δ > 0 (p < 0.05)": "#D55E00",
    "Δ < 0 (p < 0.05)": "#0072B2",
    "p >= 0.05": "#7F7F7F",
}
SHAPE_COUPLING = {
    "Δ > 0 (p < 0.05)": "^",
    "Δ < 0 (p < 0.05)": "v",
    "p >= 0.05": "o",
}

PAL_SEX = {
    "Female (n=565)": "#AA3377",
    "Male (n=416)": "#0072B2",
}
SHAPE_SEX = {"Female (n=565)": "o", "Male (n=416)": "^"}

PAL_REGIME = {
    "Compositional": "#0072B2",
    "Coupled / mixed": "#D55E00",
    "Intrinsic (r_A)": "#E69F00",
}

PAL_GRN_AGE = {
    "Bulk-only non-ISG": "#0072B2",
    "ISG (diff r_A < 0.05)": "#E69F00",
    "NS": "#CFCFCF",
}
SHAPE_GRN_AGE = {
    "Bulk-only non-ISG": "s",
    "ISG (diff r_A < 0.05)": "^",
    "NS": "o",
}

PAL_GRN_SLE = {
    "ISG↔T4 naive (r_Δ)": "#D55E00",
    "Intrinsic (r_A)": "#E69F00",
    "Both": "#AA3377",
    "NS": "#CFCFCF",
}
SHAPE_GRN_SLE = {
    "ISG↔T4 naive (r_Δ)": "D",
    "Intrinsic (r_A)": "^",
    "Both": "s",
    "NS": "o",
}

ISG_GENES = frozenset(
    {
        "ISG15",
        "IFI6",
        "IFI44L",
        "IFIT1",
        "IFIT2",
        "IFIT3",
        "IFITM1",
        "IFITM3",
        "MX1",
        "OAS1",
        "RSAD2",
        "IRF7",
        "STAT1",
        "XAF1",
        "LY6E",
        "IFI27",
    }
)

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


# Shared helpers ---------------------------------------------------------------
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


# Figure M1: Cross-atlas EB retention & resolution artifacts -------------------
def render_fig_m1(out_dir: Path) -> None:
    # Panel a: 4-atlas donor retention curves (fine subtypes: shrink vs drop_donors)
    ok_ret = pd.read_csv(ROOT / "runs/onek1k_2022/retention_curve.csv")
    ok_ret = ok_ret[ok_ret["granularity"] == "28_fine_subtypes"][
        ["min_cells", "strategy", "pct_retained"]
    ].copy()
    ok_ret["atlas"] = "OneK1K (n=981)"

    pz_ret = pd.read_csv(ROOT / "runs/perez_sle_2022/retention_curve.csv")
    pz_ret = pz_ret[pz_ret["strategy"].str.startswith("22 fine")].copy()
    pz_ret["strategy"] = np.where(
        pz_ret["strategy"].str.contains("shrink"), "shrink", "drop_donors"
    )
    pz_ret = pz_ret[["min_cells", "strategy", "pct_donors_retained"]].rename(
        columns={"pct_donors_retained": "pct_retained"}
    )
    pz_ret["atlas"] = "Perez SLE (n=261)"

    id_ret = pd.read_csv(ROOT / "runs/indonesia_2026/retention_curve.csv")
    id_ret = id_ret[(id_ret["unit"] == "donor_id") & (id_ret["resolution"] == "12_fine")][
        ["min_cells", "strategy", "pct_retained"]
    ].copy()
    id_ret["atlas"] = "Indonesia (n=199)"

    st_ret = pd.read_csv(ROOT / "runs/proof_figures/tables/fig5_retention_curve.csv")
    st_ret = st_ret[st_ret["strategy"].str.contains("42")].copy()
    st_ret["strategy"] = np.where(
        st_ret["strategy"].str.contains("shrink|EB", case=False), "shrink", "drop_donors"
    )
    st_ret = st_ret[["min_cells", "strategy", "pct_retained"]].copy()
    st_ret["atlas"] = "Stephenson (n=113)"

    ret_df = pd.concat([ok_ret, pz_ret, id_ret, st_ret], ignore_index=True)
    ret_df["atlas"] = pd.Categorical(ret_df["atlas"], categories=list(PAL_ATLAS), ordered=True)
    ret_df["mode"] = np.where(ret_df["strategy"] == "shrink", "EB shrink", "Drop donors")
    ret_df["mode"] = pd.Categorical(
        ret_df["mode"], categories=["EB shrink", "Drop donors"], ordered=True
    )

    p_a = (
        ggplot(
            ret_df, aes("min_cells", "pct_retained", colour="atlas", shape="atlas", linetype="mode")
        )
        + geom_vline(xintercept=2, linetype="dotted", colour="#888888", size=0.4)
        + geom_line(size=0.75)
        + geom_point(size=1.8)
        + scale_colour_manual(values=PAL_ATLAS)
        + scale_shape_manual(values=SHAPE_ATLAS)
        + scale_linetype_manual(values={"EB shrink": "solid", "Drop donors": "dashed"})
        + scale_x_continuous(breaks=[1, 2, 5, 10, 20])
        + scale_y_continuous(breaks=[0, 25, 50, 75, 100])
        + coord_cartesian(ylim=(-4, 110))
        + annotate(
            "text",
            x=11.5,
            y=87,
            label="EB shrink: 100% retained\n(1,554 / 1,554 donors)",
            size=FONT_PT["small"],
            colour="#222222",
            ha="center",
        )
        + annotate(
            "text",
            x=11.5,
            y=28,
            label="Complete-case (min=2):\n8.3% (129 / 1,554)",
            size=FONT_PT["small"],
            colour="#444444",
            ha="center",
        )
        + labs(
            title="Donor retention on fine subtypes",
            x="Min cells per donor-identity (cells)",
            y="Donors retained (%)",
        )
        + guides(
            colour=guide_legend(nrow=2, byrow=True),
            shape=guide_legend(nrow=2, byrow=True),
            linetype=guide_legend(nrow=1),
        )
        + theme(legend_position="top", legend_box="vertical")
    )

    # Panel b: Cross-atlas coarse vs fine composition share dumbbell
    ok_age = pd.read_csv(ROOT / "runs/onek1k_2022/aging_slopes_28_vs_6.csv")
    ok_age = ok_age[ok_age["resolution"] == "identity"]
    pz_sle = pd.read_csv(ROOT / "runs/perez_sle_2022/curated_sle_vs_normal_split.csv")
    id_cur = pd.read_csv(ROOT / "runs/indonesia_2026/contrasts_curated_split.csv")

    res_rows = []
    for prog, lbl in [
        ("Cytotoxic_Senescent", "OneK1K aging: Cytotoxic"),
        ("P4", "OneK1K aging: P4"),
        ("Naive_T", "OneK1K aging: Naive T"),
        ("P1", "OneK1K aging: P1 (act->null)"),
        ("ISG_IFN", "OneK1K aging: ISG (act->null)"),
    ]:
        c_val = float(
            ok_age[(ok_age["granularity"] == "6_coarse_full") & (ok_age["programme"] == prog)][
                "composition_share"
            ].iloc[0]
        )
        f_val = float(
            ok_age[
                (ok_age["granularity"] == "28_fine_with_coarse_check")
                & (ok_age["programme"] == prog)
            ]["composition_share"].iloc[0]
        )
        res_rows.append({"label": lbl, "coarse_pct": 100 * c_val, "fine_pct": 100 * f_val})

    pz_c_panel = (
        "author_coarse10_ctcov267_matched"
        if (pz_sle["panel"] == "author_coarse10_ctcov267_matched").any()
        else "author_coarse10_all274"
    )
    pz_c = float(
        pz_sle[(pz_sle["panel"] == pz_c_panel) & (pz_sle["programme"] == "CytoT_GZMH")][
            "composition_share"
        ].iloc[0]
    )
    pz_f = float(
        pz_sle[
            (pz_sle["panel"] == "fine22_ctcov267_sensitivity")
            & (pz_sle["programme"] == "CytoT_GZMH")
        ]["composition_share"].iloc[0]
    )
    res_rows.append(
        {"label": "Perez SLE: CytoT GZMH", "coarse_pct": 100 * pz_c, "fine_pct": 100 * pz_f}
    )

    id_sub = id_cur[
        (id_cur["contrast"] == "papuan_highland_vs_lowland") & (id_cur["programme"] == "Cytotoxic")
    ]
    id_c = float(id_sub[id_sub["resolution"] == "coarse"]["composition_share"].iloc[0])
    id_f = float(id_sub[id_sub["resolution"] == "identity"]["composition_share"].iloc[0])
    res_rows.append(
        {"label": "Indonesia highland: Cyto.", "coarse_pct": 100 * id_c, "fine_pct": 100 * id_f}
    )

    res_df = pd.DataFrame(res_rows)
    res_df["shift_pp"] = res_df["fine_pct"] - res_df["coarse_pct"]
    res_df = res_df.sort_values("shift_pp", ascending=True).reset_index(drop=True)
    res_df["label"] = pd.Categorical(
        res_df["label"], categories=res_df["label"].tolist(), ordered=True
    )
    res_df["shift_lbl"] = res_df["shift_pp"].map(lambda v: f"+{v:.0f} pp")
    res_long = pd.concat(
        [
            res_df[["label", "coarse_pct"]]
            .rename(columns={"coarse_pct": "pct"})
            .assign(res="Coarse (6–10)"),
            res_df[["label", "fine_pct"]]
            .rename(columns={"fine_pct": "pct"})
            .assign(res="Fine (12–28)"),
        ],
        ignore_index=True,
    )
    res_long["res"] = pd.Categorical(
        res_long["res"], categories=["Coarse (6–10)", "Fine (12–28)"], ordered=True
    )

    p_b = (
        ggplot(res_df)
        + geom_vline(xintercept=0, linetype="dotted", colour="#AAAAAA", size=0.4)
        + geom_segment(
            aes(x="coarse_pct", xend="fine_pct", y="label", yend="label"),
            colour="#666666",
            size=0.7,
        )
        + geom_point(
            aes(x="pct", y="label", colour="res", shape="res"),
            data=res_long,
            size=2.3,
        )
        + geom_text(
            aes(x="fine_pct", y="label", label="shift_lbl"),
            nudge_x=4.0,
            ha="left",
            size=FONT_PT["small"],
            colour="#111111",
        )
        + scale_colour_manual(values={"Coarse (6–10)": "#E69F00", "Fine (12–28)": "#0072B2"})
        + scale_shape_manual(values={"Coarse (6–10)": "^", "Fine (12–28)": "o"})
        + scale_x_continuous(breaks=[0, 25, 50, 75, 100])
        + coord_cartesian(xlim=(0, 134))
        + labs(
            title="Coarse vs fine composition share",
            x="Composition share of shift (%)",
            y="",
        )
    )

    # Panels c & d: OneK1K n=981 mechanistic check — bulk Naive_T drops, intra-CD8 Naive stays flat
    traj = pd.read_csv(ROOT / "runs/onek1k_2022/donor_aging_trajectories.csv")
    dec = (
        traj.groupby("age_decile", observed=False)
        .agg(
            age_med=("age", "median"),
            bulk_med=("Naive_T", "median"),
            bulk_q25=("Naive_T", lambda s: s.quantile(0.25)),
            bulk_q75=("Naive_T", lambda s: s.quantile(0.75)),
            cd8_med=("Naive_T_in_CD8_Naive", "median"),
            cd8_q25=("Naive_T_in_CD8_Naive", lambda s: s.quantile(0.25)),
            cd8_q75=("Naive_T_in_CD8_Naive", lambda s: s.quantile(0.75)),
        )
        .reset_index()
    )
    rho_bulk, p_bulk = sps.spearmanr(traj["age"], traj["Naive_T"], nan_policy="omit")
    rho_cd8, p_cd8 = sps.spearmanr(traj["age"], traj["Naive_T_in_CD8_Naive"], nan_policy="omit")

    p_c = (
        ggplot(traj, aes("age", "Naive_T"))
        + geom_point(colour="#0072B2", alpha=0.22, size=0.9, raster=True)
        + geom_linerange(
            aes(x="age_med", ymin="bulk_q25", ymax="bulk_q75"),
            data=dec,
            inherit_aes=False,
            colour="#111111",
            size=0.6,
        )
        + geom_line(
            aes("age_med", "bulk_med"), data=dec, inherit_aes=False, colour="#111111", size=0.8
        )
        + geom_point(
            aes("age_med", "bulk_med"), data=dec, inherit_aes=False, colour="#111111", size=1.7
        )
        + coord_cartesian(ylim=(0.08, 0.48))
        + annotate(
            "text",
            x=96,
            y=0.47,
            label=f"Spearman r = {rho_bulk:.2f}, p = {_fmt_p(p_bulk)} (n = {len(traj)})",
            size=FONT_PT["small"],
            ha="right",
            va="top",
            colour="#111111",
        )
        + labs(
            title="OneK1K bulk Naive T vs age",
            x="Donor age (years)",
            y="Bulk Naive T (log-expr)",
        )
    )

    traj_cd8 = traj.dropna(subset=["Naive_T_in_CD8_Naive"]).copy()
    p_d = (
        ggplot(traj_cd8, aes("age", "Naive_T_in_CD8_Naive"))
        + geom_point(colour="#E69F00", alpha=0.22, size=0.9, raster=True)
        + geom_linerange(
            aes(x="age_med", ymin="cd8_q25", ymax="cd8_q75"),
            data=dec,
            inherit_aes=False,
            colour="#111111",
            size=0.6,
        )
        + geom_line(
            aes("age_med", "cd8_med"), data=dec, inherit_aes=False, colour="#111111", size=0.8
        )
        + geom_point(
            aes("age_med", "cd8_med"), data=dec, inherit_aes=False, colour="#111111", size=1.7
        )
        + coord_cartesian(ylim=(0.10, 0.68))
        + annotate(
            "text",
            x=96,
            y=0.66,
            label=f"Spearman r = {rho_cd8:.2f}, p = {_fmt_p(p_cd8)} (n = {len(traj_cd8)})",
            size=FONT_PT["small"],
            ha="right",
            va="top",
            colour="#111111",
        )
        + labs(
            title="CD8 Naive intrinsic expression vs age",
            x="Donor age (years)",
            y="CD8 Naive score (log-expr)",
        )
    )

    composed = Stack(
        [Beside([_tag(p_a, "a"), _tag(p_b, "b")]), Beside([_tag(p_c, "c"), _tag(p_d, "d")])]
    )
    source = pd.concat(
        [
            ret_df.assign(panel="a"),
            res_df.assign(panel="b"),
            traj[["donor_id", "age", "Naive_T", "Naive_T_in_CD8_Naive", "pct_CD8_Naive"]].assign(
                panel="c_d"
            ),
        ],
        ignore_index=True,
    )
    _save_composed(
        composed, source, out_dir, "figM1_retention_and_resolution", PAGE_MM["double"], 126
    )


# Figure M2: Cross-atlas Simpson's cancellation & donor coupling ---------------
def render_fig_m2(out_dir: Path) -> None:
    id_cur = pd.read_csv(ROOT / "runs/indonesia_2026/contrasts_curated_split.csv")
    pz_fl = pd.read_csv(ROOT / "runs/perez_sle_2022/flare_vs_managed_contrast_split.csv")
    pz_an = pd.read_csv(ROOT / "runs/perez_sle_2022/sle_ancestry_contrast_split.csv")
    ok_sx = pd.read_csv(ROOT / "runs/onek1k_2022/sex_contrast_split.csv")
    ok_ag = pd.read_csv(ROOT / "runs/onek1k_2022/aging_slopes_28_vs_6.csv")

    cases = [
        (
            "Indonesia Papuan vs Bali\nPlasmablast (n=199)",
            id_cur[
                (id_cur["contrast"] == "papuan_vs_balinese")
                & (id_cur["programme"] == "Plasmablast")
                & (id_cur["resolution"] == "identity")
            ].iloc[0],
            "binary",
        ),
        (
            "Indonesia High vs Low\nMyeloid alarmin (n=87)",
            id_cur[
                (id_cur["contrast"] == "papuan_highland_vs_lowland")
                & (id_cur["programme"] == "Myeloid_Alarmin")
                & (id_cur["resolution"] == "identity")
            ].iloc[0],
            "binary",
        ),
        (
            "Perez SLE Flare vs Mgd\nMyeloid alarmin (n=161)",
            pz_fl[
                (pz_fl["analysis"] == "flare_vs_managed_fine22_ctcov161")
                & (pz_fl["programme"] == "Myeloid_Alarmin")
                & (pz_fl["resolution"] == "identity")
            ].iloc[0],
            "binary",
        ),
        (
            "Perez Asian vs Eur SLE\nISG / IFN (n=158)",
            pz_an[
                (pz_an["feature_set"] == "curated")
                & (pz_an["programme"] == "ISG_IFN")
                & (pz_an["resolution"] == "identity")
            ].iloc[0],
            "binary",
        ),
        (
            "OneK1K Male vs Female\nP3 HLA-II (n=981)",
            ok_sx[(ok_sx["programme"] == "P3") & (ok_sx["resolution"] == "identity")].iloc[0],
            "binary",
        ),
        (
            "OneK1K Aging (28 types)\nP3 HLA-II (n=981)",
            ok_ag[
                (ok_ag["granularity"] == "28_fine_with_coarse_check")
                & (ok_ag["programme"] == "P3")
                & (ok_ag["resolution"] == "identity")
            ].iloc[0],
            "continuous",
        ),
    ]

    z_rows = []
    for label, row, kind in cases:
        specs = (
            [
                ("Total", "total"),
                ("Direct (ref. comp.)", "direct_ref"),
                ("Indirect (comp.)", "indirect_ref"),
            ]
            if kind == "binary"
            else [
                ("Total", "total"),
                ("Direct (ref. comp.)", "activity"),
                ("Indirect (comp.)", "composition"),
            ]
        )
        for mech, col in specs:
            est = float(row[col])
            se = float(row[f"{col}_se"])
            fdr = float(row[f"{col}_fdr"])
            z = est / se if se > 0 else np.nan
            z_rows.append(
                {
                    "case": label,
                    "term": mech,
                    "estimate": est,
                    "se": se,
                    "z": z,
                    "z_low": z - 1.96,
                    "z_high": z + 1.96,
                    "fdr": fdr,
                }
            )
    z_df = pd.DataFrame(z_rows)
    case_order = [c[0] for c in reversed(cases)]
    term_order = ["Total", "Direct (ref. comp.)", "Indirect (comp.)"]
    z_df["case"] = pd.Categorical(z_df["case"], categories=case_order, ordered=True)
    z_df["term"] = pd.Categorical(z_df["term"], categories=term_order, ordered=True)

    pdodge = position_dodge(0.65)
    p_a = (
        ggplot(z_df, aes(x="case", y="z", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="solid", colour="#444444", size=0.45)
        + geom_hline(yintercept=[-1.96, 1.96], linetype="dashed", colour="#AAAAAA", size=0.4)
        + geom_linerange(aes(ymin="z_low", ymax="z_high"), position=pdodge, size=0.55)
        + geom_point(position=pdodge, size=2.0)
        + coord_flip(ylim=(-10.0, 12.8))
        + scale_y_continuous(breaks=[-8, -4, 0, 4, 8, 12])
        + scale_colour_manual(values=PAL_MECH)
        + scale_shape_manual(values=SHAPE_MECH)
        + labs(
            title="Cross-atlas Simpson's cancellation",
            x="",
            y="Standardised effect (Estimate / SE, ±1.96)",
        )
        + guides(colour=guide_legend(nrow=1), shape=guide_legend(nrow=1))
    )

    # Panel b: Cross-atlas donor pairing (Delta) share forest plot
    ok_c = pd.read_csv(ROOT / "runs/onek1k_2022/components.csv")
    pz_c = pd.read_csv(ROOT / "runs/perez_sle_2022/components.csv")
    id_c4 = pd.read_csv(ROOT / "runs/indonesia_2026/components_curated_4strata.csv")
    id_u4 = pd.read_csv(ROOT / "runs/indonesia_2026/components_unsup_4strata.csv")

    picks = [
        (
            "Indonesia Papuan low.: Ag pres.",
            id_c4[
                (id_c4["stratum"] == "Papuan lowland")
                & (id_c4["programme"] == "Antigen_Presentation")
            ].iloc[0],
        ),
        (
            "Indonesia Papuan low.: Plasmablast",
            id_c4[
                (id_c4["stratum"] == "Papuan lowland") & (id_c4["programme"] == "Plasmablast")
            ].iloc[0],
        ),
        (
            "OneK1K male: P1 (n=416)",
            ok_c[(ok_c["stratum"] == "male") & (ok_c["programme"] == "P1")].iloc[0],
        ),
        (
            "Indonesia Papuan high.: P2",
            id_u4[(id_u4["stratum"] == "Papuan highland") & (id_u4["programme"] == "P2")].iloc[0],
        ),
        (
            "Indonesia Papuan high.: ISG/IFN",
            id_c4[(id_c4["stratum"] == "Papuan highland") & (id_c4["programme"] == "ISG_IFN")].iloc[
                0
            ],
        ),
        (
            "OneK1K female: P1 (n=565)",
            ok_c[(ok_c["stratum"] == "female") & (ok_c["programme"] == "P1")].iloc[0],
        ),
        (
            "Perez SLE: P2 ISG (n=175)",
            pz_c[
                (pz_c["stratum"] == "systemic lupus erythematosus") & (pz_c["programme"] == "P2")
            ].iloc[0],
        ),
        (
            "OneK1K female: P4 Cyto.",
            ok_c[(ok_c["stratum"] == "female") & (ok_c["programme"] == "P4")].iloc[0],
        ),
        (
            "Perez Normal: P2 ISG (n=99)",
            pz_c[(pz_c["stratum"] == "normal") & (pz_c["programme"] == "P2")].iloc[0],
        ),
        (
            "Indonesia Papuan low.: Alarmin",
            id_c4[
                (id_c4["stratum"] == "Papuan lowland") & (id_c4["programme"] == "Myeloid_Alarmin")
            ].iloc[0],
        ),
        (
            "OneK1K male: P3 HLA-II",
            ok_c[(ok_c["stratum"] == "male") & (ok_c["programme"] == "P3")].iloc[0],
        ),
        (
            "OneK1K female: P3 HLA-II",
            ok_c[(ok_c["stratum"] == "female") & (ok_c["programme"] == "P3")].iloc[0],
        ),
    ]

    d_rows = []
    for label, row in picks:
        ds = 100.0 * float(row["delta_share"])
        lo = 100.0 * float(row["delta_share_low"])
        hi = 100.0 * float(row["delta_share_high"])
        pv = float(row["delta_perm_p"])
        if pv < 0.05 and ds > 0:
            cat = "Δ > 0 (p < 0.05)"
        elif pv < 0.05 and ds < 0:
            cat = "Δ < 0 (p < 0.05)"
        else:
            cat = "p >= 0.05"
        d_rows.append(
            {
                "label": label,
                "delta_pct": ds,
                "ci_low": lo,
                "ci_high": hi,
                "perm_p": pv,
                "p_lbl": f"p={_fmt_p(pv)}",
                "cat": cat,
            }
        )
    d_df = pd.DataFrame(d_rows).sort_values("delta_pct", ascending=True).reset_index(drop=True)
    d_df["label"] = pd.Categorical(d_df["label"], categories=d_df["label"].tolist(), ordered=True)
    d_df["cat"] = pd.Categorical(d_df["cat"], categories=list(PAL_COUPLING), ordered=True)

    p_b = (
        ggplot(d_df, aes(x="label", y="delta_pct", colour="cat", shape="cat"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#555555", size=0.45)
        + geom_linerange(aes(ymin="ci_low", ymax="ci_high"), size=0.6)
        + geom_point(size=2.0)
        + geom_text(
            aes(y=50, label="p_lbl"),
            ha="left",
            size=FONT_PT["tiny"] + 0.5,
            colour="#222222",
            show_legend=False,
        )
        + coord_flip(ylim=(-64, 78))
        + scale_colour_manual(values=PAL_COUPLING)
        + scale_shape_manual(values=SHAPE_COUPLING)
        + scale_y_continuous(breaks=[-50, -25, 0, 25, 50])
        + labs(
            title="Cross-atlas donor pairing (Δ)",
            x="",
            y="Δ share of variance (%, 95% CI)",
        )
        + guides(colour=guide_legend(nrow=2, byrow=True), shape=guide_legend(nrow=2, byrow=True))
    )

    composed = Beside([_tag(p_a, "a"), _tag(p_b, "b")])
    source = pd.concat([z_df.assign(panel="a"), d_df.assign(panel="b")], ignore_index=True)
    _save_composed(
        composed,
        source,
        out_dir,
        "figM2_simpsons_cancellation_and_coupling",
        PAGE_MM["double"],
        114,
    )


# Figure M3: OneK1K aging slopes & P3 HLA-II homeostatic buffering -------------
def render_fig_m3(out_dir: Path) -> None:
    # Panel a: Curated aging slopes per decade (28 fine vs 6 coarse)
    ok_age = pd.read_csv(ROOT / "runs/onek1k_2022/aging_slopes_28_vs_6.csv")
    cur = ok_age[
        (ok_age["feature_set"] == "curated_signatures")
        & (ok_age["resolution"] == "identity")
        & (
            ok_age["programme"].isin(
                ["Cytotoxic_Senescent", "Naive_T", "Myeloid_Inflammaging", "ISG_IFN"]
            )
        )
    ].copy()

    sig_names = {
        "Cytotoxic_Senescent": "Cytotoxic senescent",
        "Naive_T": "Naive T",
        "Myeloid_Inflammaging": "Myeloid inflammaging",
        "ISG_IFN": "ISG / IFN",
    }
    gran_names = {
        "6_coarse_full": "Coarse (6 lineages)",
        "28_fine_with_coarse_check": "Fine (28 subtypes)",
    }

    slope_rows = []
    for _, r in cur.iterrows():
        for mech, col in [
            ("Total", "total"),
            ("Composition", "composition"),
            ("Activity", "activity"),
        ]:
            est = 10.0 * float(r[col])
            se = 10.0 * float(r[f"{col}_se"])
            slope_rows.append(
                {
                    "signature": sig_names[str(r["programme"])],
                    "granularity": gran_names[str(r["granularity"])],
                    "term": mech,
                    "slope_dec": est,
                    "ci_low": est - 1.96 * se,
                    "ci_high": est + 1.96 * se,
                    "fdr": float(r[f"{col}_fdr"]),
                }
            )
    s_df = pd.DataFrame(slope_rows)
    s_df["signature"] = pd.Categorical(
        s_df["signature"],
        categories=["ISG / IFN", "Myeloid inflammaging", "Naive T", "Cytotoxic senescent"],
        ordered=True,
    )
    s_df["granularity"] = pd.Categorical(
        s_df["granularity"],
        categories=["Coarse (6 lineages)", "Fine (28 subtypes)"],
        ordered=True,
    )
    s_df["term"] = pd.Categorical(
        s_df["term"], categories=["Total", "Composition", "Activity"], ordered=True
    )

    pdodge = position_dodge(0.65)
    p_a = (
        ggplot(s_df, aes(x="signature", y="slope_dec", colour="term", shape="term"))
        + geom_hline(yintercept=0, linetype="dashed", colour="#555555", size=0.4)
        + geom_linerange(aes(ymin="ci_low", ymax="ci_high"), position=pdodge, size=0.55)
        + geom_point(position=pdodge, size=1.9)
        + facet_wrap("~granularity", ncol=1)
        + coord_flip()
        + scale_colour_manual(values=PAL_MECH)
        + scale_shape_manual(values=SHAPE_MECH)
        + labs(
            title="OneK1K aging slopes (n=981)",
            x="",
            y="Adjusted score change / decade (95% CI)",
        )
        + guides(colour=guide_legend(nrow=1), shape=guide_legend(nrow=1))
    )

    # Panel b: Donor-level homeostatic negative buffering of P3 (HLA-II)
    dc = pd.read_csv(ROOT / "runs/onek1k_2022/donor_coupling_sex.csv")
    ok_c = pd.read_csv(ROOT / "runs/onek1k_2022/components.csv")
    delta_f = 100.0 * float(
        ok_c[(ok_c["stratum"] == "female") & (ok_c["programme"] == "P3")]["delta_share"].iloc[0]
    )
    delta_m = 100.0 * float(
        ok_c[(ok_c["stratum"] == "male") & (ok_c["programme"] == "P3")]["delta_share"].iloc[0]
    )
    p3 = dc[dc["programme"] == "P3"].copy()
    p3["sex_lbl"] = np.where(p3["sex"] == "female", "Female (n=565)", "Male (n=416)")
    p3["sex_lbl"] = pd.Categorical(
        p3["sex_lbl"], categories=["Female (n=565)", "Male (n=416)"], ordered=True
    )
    rho_f, pf = sps.spearmanr(
        p3[p3["sex"] == "female"]["comp_component"], p3[p3["sex"] == "female"]["act_component"]
    )
    rho_m, pm = sps.spearmanr(
        p3[p3["sex"] == "male"]["comp_component"], p3[p3["sex"] == "male"]["act_component"]
    )

    p_b = (
        ggplot(p3, aes("comp_component", "act_component", colour="sex_lbl", shape="sex_lbl"))
        + geom_hline(yintercept=0, linetype="dotted", colour="#AAAAAA", size=0.4)
        + geom_vline(xintercept=0, linetype="dotted", colour="#AAAAAA", size=0.4)
        + geom_point(alpha=0.28, size=1.05, raster=True)
        + geom_smooth(method="lm", se=True, size=0.8, alpha=0.18)
        + scale_colour_manual(values=PAL_SEX)
        + scale_shape_manual(values=SHAPE_SEX)
        + coord_cartesian(xlim=(-0.6, 3.1), ylim=(-0.85, 1.85))
        + annotate(
            "text",
            x=3.02,
            y=1.78,
            label=(
                f"Female: Δ = {delta_f:.1f}%\n"
                f"  r = {rho_f:.2f}, p = {_fmt_p(pf)}\n"
                f"Male: Δ = {delta_m:.1f}%\n"
                f"  r = {rho_m:.2f}, p = {_fmt_p(pm)}"
            ),
            ha="right",
            va="top",
            size=FONT_PT["small"],
            colour="#111111",
        )
        + labs(
            title="P3 (HLA-II) pairing (null)",
            x="Donor composition coordinate (score)",
            y="Donor activity coordinate (score)",
        )
    )

    composed = Beside([_tag(p_a, "a"), _tag(p_b, "b")])
    source = pd.concat(
        [
            s_df.assign(panel="a"),
            p3[["donor", "sex", "comp_component", "act_component"]].assign(panel="b"),
        ],
        ignore_index=True,
    )
    _save_composed(
        composed, source, out_dir, "figM3_onek1k_aging_and_buffering", PAGE_MM["double"], 104
    )


# Figure M4: Cross-atlas bilinear co-expression de-confounding -----------------
def render_fig_m4(out_dir: Path) -> None:
    # Panel a: Strong bulk edges (|r_obs| >= 0.45) classified across 4 cohorts
    grn_sources = [
        ("OneK1K all (n=981)", ROOT / "runs/onek1k_2022/grn_all981_pairs.csv", "all"),
        ("Perez Normal (n=99)", ROOT / "runs/perez_sle_2022/grn_pairs.csv", "normal"),
        (
            "Perez SLE (n=162)",
            ROOT / "runs/perez_sle_2022/grn_pairs.csv",
            "systemic lupus erythematosus",
        ),
        (
            "Indonesia Bali urban (n=60)",
            ROOT / "runs/indonesia_2026/grn_bali_env_block_pairs.csv",
            "Balinese urban",
        ),
        (
            "Indonesia Bali rural (n=52)",
            ROOT / "runs/indonesia_2026/grn_bali_env_block_pairs.csv",
            "Balinese rural",
        ),
        (
            "Indonesia Papuan (n=87)",
            ROOT / "runs/indonesia_2026/grn_ethnicity_block_pairs.csv",
            "Papuan",
        ),
    ]
    bar_rows = []
    reg_map = {
        "compositional": "Compositional",
        "coupled_mixed": "Coupled / mixed",
        "regulatory": "Intrinsic (r_A)",
    }
    for label, path, strat in grn_sources:
        g = pd.read_csv(path)
        sub = g[(g["stratum"] == strat) & (g["r_obs"].abs() >= STRONG_R)]
        tot = len(sub)
        counts = sub["regime"].value_counts().to_dict()
        for raw_r, disp_r in reg_map.items():
            cnt = int(counts.get(raw_r, 0))
            pct = 100.0 * cnt / tot if tot > 0 else 0.0
            bar_rows.append(
                {
                    "cohort": f"{label} [{tot}]",
                    "regime": disp_r,
                    "count": cnt,
                    "pct": pct,
                    "lbl": f"{pct:.0f}%" if pct >= 12.0 else "",
                    "txt_col": _text_colour(PAL_REGIME[disp_r]),
                }
            )
    bar_df = pd.DataFrame(bar_rows)
    cohort_order = list(dict.fromkeys(bar_df["cohort"].tolist()))[::-1]
    bar_df["cohort"] = pd.Categorical(bar_df["cohort"], categories=cohort_order, ordered=True)
    bar_df["regime"] = pd.Categorical(
        bar_df["regime"],
        categories=["Compositional", "Coupled / mixed", "Intrinsic (r_A)"],
        ordered=True,
    )

    p_a = (
        ggplot(bar_df, aes(x="cohort", y="pct", fill="regime", group="regime"))
        + geom_col(position=position_stack(reverse=True), width=0.68)
        + geom_text(
            aes(label="lbl", colour="txt_col"),
            position=position_stack(vjust=0.5, reverse=True),
            size=FONT_PT["small"],
            show_legend=False,
        )
        + coord_flip()
        + scale_fill_manual(values=PAL_REGIME)
        + scale_colour_manual(values={"#000000": "#000000", "#FFFFFF": "#FFFFFF"})
        + scale_y_continuous(breaks=[0, 25, 50, 75, 100], expand=(0, 0, 0.02, 0))
        + labs(
            title="Strong bulk pairs (|r_obs| >= 0.45) by regime",
            x="",
            y="Share of strong bulk pairs (%)",
        )
    )

    # Panel b: OneK1K aging rewiring illusion (diff_r_obs vs diff_r_A)
    og = pd.read_csv(ROOT / "runs/onek1k_2022/grn_aging_differential.csv")
    is_isg_pair = og["feature_a"].isin(ISG_GENES) | og["feature_b"].isin(ISG_GENES)
    og["cat"] = np.select(
        [
            og["diff_r_A_fdr"] < FDR_CUTOFF,
            (og["diff_r_obs_fdr"] < FDR_CUTOFF) & (~is_isg_pair),
        ],
        [
            "ISG (diff r_A < 0.05)",
            "Bulk-only non-ISG",
        ],
        default="NS",
    )
    og["cat"] = pd.Categorical(
        og["cat"],
        categories=["NS", "Bulk-only non-ISG", "ISG (diff r_A < 0.05)"],
        ordered=True,
    )
    og["pair_lbl"] = og["feature_a"] + "–" + og["feature_b"]
    og_bg = og[og["cat"] == "NS"]
    og_fg = og[og["cat"] != "NS"]

    og_labels = pd.DataFrame(
        [
            {"pair_lbl": "FGFBP2–MZB1", "lx": -0.54, "ly": -0.15},
            {"pair_lbl": "CCR7–MZB1", "lx": 0.48, "ly": 0.14},
            {"pair_lbl": "MS4A1–MZB1", "lx": 0.42, "ly": -0.16},
            {"pair_lbl": "IFIT1–IFIT3", "lx": -0.12, "ly": -0.63},
        ]
    ).merge(og[["pair_lbl", "diff_r_obs", "diff_r_A"]], on="pair_lbl", how="inner", validate="1:1")

    n_bulk_only = int((og["cat"] == "Bulk-only non-ISG").sum())
    n_isg_a = int((og["cat"] == "ISG (diff r_A < 0.05)").sum())

    p_b = (
        ggplot(og_bg, aes("diff_r_obs", "diff_r_A"))
        + geom_hline(yintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_vline(xintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_abline(intercept=0, slope=1, linetype="dashed", colour="#AAAAAA", size=0.4)
        + geom_point(colour="#CFCFCF", alpha=0.5, size=0.95, raster=True)
        + geom_point(aes(colour="cat", shape="cat"), data=og_fg, size=1.9)
        + geom_segment(
            aes(x="diff_r_obs", y="diff_r_A", xend="lx", yend="ly"),
            data=og_labels,
            inherit_aes=False,
            colour="#666666",
            size=0.35,
        )
        + geom_text(
            aes(x="lx", y="ly", label="pair_lbl"),
            data=og_labels,
            inherit_aes=False,
            size=FONT_PT["tiny"] + 0.5,
            colour="#111111",
        )
        + scale_colour_manual(values=PAL_GRN_AGE)
        + scale_shape_manual(values=SHAPE_GRN_AGE)
        + coord_cartesian(xlim=(-0.74, 0.72), ylim=(-0.72, 0.44))
        + annotate(
            "text",
            x=-0.71,
            y=0.41,
            label=(
                f"Non-ISG bulk hits: {n_bulk_only}\n"
                f"(all diff r_A FDR = 1.0)\n"
                f"ISG diff r_A hits: {n_isg_a}"
            ),
            ha="left",
            va="top",
            size=FONT_PT["small"],
            colour="#111111",
        )
        + labs(
            title="OneK1K aging (old − young)",
            x="Bulk shift (diff r_obs)",
            y="Intrinsic shift (diff r_A)",
        )
        + guides(colour=guide_legend(nrow=1), shape=guide_legend(nrow=1))
    )

    # Panel c: Perez SLE diff_r_A vs diff_r_Delta
    pg = pd.read_csv(ROOT / "runs/perez_sle_2022/grn_differential.csv")
    sig_a = pg["diff_r_A_fdr"] < FDR_CUTOFF
    sig_d = pg["diff_r_Delta_fdr"] < FDR_CUTOFF
    naive_t = frozenset({"CCR7", "SELL", "TCF7", "LEF1", "IL7R", "MAL", "CD3D", "CD3E", "CD4"})
    is_isg_naive = (pg["feature_a"].isin(ISG_GENES) & pg["feature_b"].isin(naive_t)) | (
        pg["feature_b"].isin(ISG_GENES) & pg["feature_a"].isin(naive_t)
    )
    pg["cat"] = np.select(
        [sig_a & sig_d, sig_d, sig_a],
        ["Both", "ISG↔T4 naive (r_Δ)", "Intrinsic (r_A)"],
        default="NS",
    )
    pg["cat"] = pd.Categorical(
        pg["cat"],
        categories=["NS", "Intrinsic (r_A)", "ISG↔T4 naive (r_Δ)", "Both"],
        ordered=True,
    )
    pg["pair_lbl"] = pg["feature_a"] + "–" + pg["feature_b"]
    pg_bg = pg[pg["cat"] == "NS"]
    pg_fg = pg[pg["cat"] != "NS"]
    n_sig_d = int(sig_d.sum())
    n_sig_d_in = int((sig_d & is_isg_naive).sum())
    n_sig_a = int(sig_a.sum())
    hit_word = "hit" if n_sig_a == 1 else "hits"

    pg_labels = pd.DataFrame(
        [
            {"pair_lbl": "IFI44L–LEF1", "lx": -0.23, "ly": -0.43},
            {"pair_lbl": "SELL–CD4", "lx": -0.32, "ly": 0.24},
            {"pair_lbl": "FOS–TNFAIP3", "lx": 0.24, "ly": 0.29},
        ]
    ).merge(
        pg[["pair_lbl", "diff_r_A", "diff_r_Delta"]], on="pair_lbl", how="inner", validate="1:1"
    )

    p_c = (
        ggplot(pg_bg, aes("diff_r_A", "diff_r_Delta"))
        + geom_hline(yintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_vline(xintercept=0, linetype="dotted", colour="#888888", size=0.4)
        + geom_point(colour="#CFCFCF", alpha=0.5, size=0.95, raster=True)
        + geom_point(aes(colour="cat", shape="cat"), data=pg_fg, size=1.9)
        + geom_segment(
            aes(x="diff_r_A", y="diff_r_Delta", xend="lx", yend="ly"),
            data=pg_labels,
            inherit_aes=False,
            colour="#666666",
            size=0.35,
        )
        + geom_text(
            aes(x="lx", y="ly", label="pair_lbl"),
            data=pg_labels,
            inherit_aes=False,
            size=FONT_PT["tiny"] + 0.5,
            colour="#111111",
        )
        + scale_colour_manual(values=PAL_GRN_SLE)
        + scale_shape_manual(values=SHAPE_GRN_SLE)
        + coord_cartesian(xlim=(-0.46, 0.52), ylim=(-0.49, 0.36))
        + annotate(
            "text",
            x=0.50,
            y=-0.46,
            label=(
                f"{n_sig_d_in}/{n_sig_d} diff r_Δ hits\n"
                f"are ISG ↔ T4 naive\n({n_sig_a} diff r_A {hit_word})"
            ),
            ha="right",
            va="bottom",
            size=FONT_PT["small"],
            colour="#111111",
        )
        + labs(
            title="Perez SLE vs Normal (n=261)",
            x="Intrinsic shift (diff r_A)",
            y="Coupling shift (diff r_Δ)",
        )
        + guides(colour=guide_legend(nrow=2, byrow=True), shape=guide_legend(nrow=2, byrow=True))
    )

    composed = Stack([_tag(p_a, "a"), Beside([_tag(p_b, "b"), _tag(p_c, "c")])])
    source = pd.concat(
        [
            bar_df.assign(panel="a"),
            og[
                [
                    "feature_a",
                    "feature_b",
                    "diff_r_obs",
                    "diff_r_obs_fdr",
                    "diff_r_C",
                    "diff_r_A",
                    "diff_r_A_fdr",
                    "diff_r_Delta",
                    "cat",
                ]
            ].assign(panel="b"),
            pg[
                [
                    "feature_a",
                    "feature_b",
                    "diff_r_obs",
                    "diff_r_A",
                    "diff_r_A_fdr",
                    "diff_r_Delta",
                    "diff_r_Delta_fdr",
                    "cat",
                ]
            ].assign(panel="c"),
        ],
        ignore_index=True,
    )
    _save_composed(
        composed, source, out_dir, "figM4_multi_atlas_grn_deconfounding", PAGE_MM["double"], 136
    )


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/multi_atlas_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    render_fig_m1(out_dir)
    render_fig_m2(out_dir)
    render_fig_m3(out_dir)
    render_fig_m4(out_dir)


if __name__ == "__main__":
    main()
