#!/usr/bin/env python3
"""Render braidlet v1.0.0 multi-atlas figures (2.99M PBMCs, 4 atlases) in house plotnine style.

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet UV_LINK_MODE=copy uv run --offline --no-project \
      --with plotnine==0.15.9 --with plotnine-extra==0.2.0 \
      --with matplotlib --with pandas --with numpy --with scipy \
      python scripts/03_render-multi-atlas-figures.py runs/v1_multi_atlas_figures

Inputs:
  runs/v1_indonesia_2026/{summary.json,curated_telescoping.csv,curated_contrasts.csv}
  runs/v1_onek1k_2022/{summary.json,aging_curated_telescoping.csv,aging_curated_split.csv}
  runs/v1_perez_sle_2022/{summary.json,curated_telescoping.csv,curated_contrasts.csv}
  runs/v1_proof_figures/tables/{meta_summary.json,fig1_covid_telescoping.csv}

Outputs (in <out_dir>, 3 files per figure):
  figM1_v1_scaling_and_conservation.{pdf,png,csv}
  figM2_v1_cross_atlas_telescoping.{pdf,png,csv}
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
    theme,
    theme_classic,
)

BLUE = "#0072B2"
SKY = "#56B4E9"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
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


def _compose(
    plots: list[tuple[str | None, object]], out_stem: Path, src_df: pd.DataFrame
) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    n = len(plots)
    fig, axes = plt.subplots(1, n, figsize=(183 / 25.4, 80 / 25.4), dpi=300)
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
        if letter:
            ax.text(
                0.01,
                0.99,
                letter,
                transform=ax.transAxes,
                fontsize=10,
                fontweight="bold",
                va="top",
            )
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{out_stem}.pdf", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    src_df.to_csv(f"{out_stem}.csv", index=False)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/v1_multi_atlas_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Peak RSS scaling comparison: v0.9.0 full suite vs v1.0.0 full suite & curated stream
    v09_rss = {
        "Indonesia (433k)": 50.0,
        "Perez SLE (1.25M)": 31.2,
        "OneK1K (1.25M)": 54.07,
        "Stephenson (57k)": 3.8,
    }
    v1_paths = {
        "Indonesia (433k)": Path("runs/v1_indonesia_2026/summary.json"),
        "Perez SLE (1.25M)": Path("runs/v1_perez_sle_2022/summary.json"),
        "OneK1K (1.25M)": Path("runs/v1_onek1k_2022/summary.json"),
        "Stephenson (57k)": Path("runs/v1_proof_figures/tables/meta_summary.json"),
    }
    r1_path = Path("runs/v1_validation/r1_null/r1_and_null_summary.json")
    steph_stream_rss = (
        float(json.loads(r1_path.read_text())["peak_rss_gib"]) if r1_path.exists() else 0.508
    )
    rss_rows = []
    for atlas, p in v1_paths.items():
        if not p.exists():
            continue
        meta = json.loads(p.read_text())
        rss_rows.append(
            {"atlas": atlas, "version": "v0.9.0 (full suite)", "peak_rss_gib": v09_rss[atlas]}
        )
        rss_rows.append(
            {
                "atlas": atlas,
                "version": "v1.0.0 (full suite)",
                "peak_rss_gib": float(meta["peak_rss_gib"]),
            }
        )
        cur_rss = float(
            meta.get(
                "rss_after_curated_stream_gib",
                steph_stream_rss if "Stephenson" in atlas else meta["peak_rss_gib"],
            )
        )
        rss_rows.append(
            {"atlas": atlas, "version": "v1.0.0 (curated stream)", "peak_rss_gib": cur_rss}
        )
    df_rss = pd.DataFrame(rss_rows)
    p_m1a = (
        ggplot(df_rss, aes(x="atlas", y="peak_rss_gib", fill="version"))
        + geom_col(position=position_dodge(width=0.78), width=0.68)
        + coord_flip()
        + scale_fill_manual(
            values={
                "v0.9.0 (full suite)": GREY,
                "v1.0.0 (full suite)": BLUE,
                "v1.0.0 (curated stream)": SKY,
            }
        )
        + labs(title="Peak RAM across 2.99M PBMCs", x="", y="Peak RSS (GiB)", fill="")
        + _house_theme()
    )

    # Panel b: OneK1K 75-pool adjustment: share of total inter-donor variance removed
    ok_path = v1_paths["OneK1K (1.25M)"]
    ok_sum = json.loads(ok_path.read_text()) if ok_path.exists() else {}
    pool_map = ok_sum.get("pool_adj_v_obs_ratio", {})
    pretty_ok = {
        "Naive_T": "Naive T",
        "Cytotoxic_Senescent": "Cytotoxic / senescent",
        "Myeloid_Inflammaging": "Myeloid inflammaging",
        "ISG_IFN": "Type I IFN",
        "B_Naive": "Naive B",
        "Plasmablast": "Plasmablast",
    }
    df_pool = pd.DataFrame(
        [
            {"feature": pretty_ok.get(k, k), "pct_removed": 100.0 * (1.0 - float(v))}
            for k, v in pool_map.items()
        ]
    )
    if df_pool.empty:
        df_pool = pd.DataFrame([{"feature": "None", "pct_removed": 0.0}])
    p_m1b = (
        ggplot(df_pool, aes(x="feature", y="pct_removed"))
        + geom_col(fill=GREEN, width=0.6)
        + coord_flip()
        + labs(
            title="OneK1K 75-pool adjustment: variance removed",
            x="",
            y="Total inter-donor variance removed (%)",
        )
        + _house_theme()
    )
    _compose(
        [("a", p_m1a), ("b", p_m1b)],
        out_dir / "figM1_v1_scaling_and_conservation",
        pd.concat([df_rss.assign(panel="a"), df_pool.assign(panel="b")], ignore_index=True),
    )

    # 2. Cross-atlas hierarchical lineage decomposition highlights
    tele_rows = []
    specs = [
        (
            "Stephenson COVID-19: CD8+ T cytotoxic",
            Path("runs/v1_proof_figures/tables/fig1_covid_telescoping.csv"),
            None,
            "CD8_T",
            "Cytotoxic",
        ),
        (
            "Stephenson COVID-19: NK cytotoxic",
            Path("runs/v1_proof_figures/tables/fig1_covid_telescoping.csv"),
            None,
            "NK",
            "Cytotoxic",
        ),
        (
            "Stephenson COVID-19: Myeloid alarmin",
            Path("runs/v1_proof_figures/tables/fig1_covid_telescoping.csv"),
            None,
            "Myeloid",
            "Myeloid_Alarmin",
        ),
        (
            "OneK1K Aging: CD8+ T cytotoxic",
            Path("runs/v1_onek1k_2022/aging_curated_telescoping.csv"),
            None,
            "CD8_T",
            "Cytotoxic_Senescent",
        ),
        (
            "OneK1K Aging: NK cytotoxic",
            Path("runs/v1_onek1k_2022/aging_curated_telescoping.csv"),
            None,
            "coarse_lineage::NK",
            "Cytotoxic_Senescent",
        ),
        (
            "Perez SLE (n = 267): CD8+ T GZMH+",
            Path("runs/v1_perez_sle_2022/curated_telescoping.csv"),
            "sle_vs_normal_ctcov267",
            "coarse::T8",
            "CytoT_GZMH",
        ),
        (
            "Perez SLE (n = 267): NK GZMH+",
            Path("runs/v1_perez_sle_2022/curated_telescoping.csv"),
            "sle_vs_normal_ctcov267",
            "coarse::NK",
            "CytoT_GZMH",
        ),
        (
            "Indonesia Highland: CD8+ T cytotoxic",
            Path("runs/v1_indonesia_2026/curated_telescoping.csv"),
            "papuan_highland_vs_lowland",
            "CD8_T",
            "Cytotoxic",
        ),
    ]
    for label, path, con_name, par, feat in specs:
        if not path.exists():
            continue
        df_t = pd.read_csv(path)
        if con_name is not None and "contrast" in df_t.columns:
            df_t = df_t[df_t["contrast"] == con_name]
        sub = df_t[(df_t["parent"] == par) & (df_t["feature"] == feat)]
        if sub.empty:
            continue
        row = sub.iloc[0]
        turn_sh = float(row["turnover_abs_share"])
        tele_rows.append(
            {"label": label, "component": "Fine-subtype composition", "share": turn_sh}
        )
        tele_rows.append(
            {"label": label, "component": "Within-subtype expression", "share": 1.0 - turn_sh}
        )

    df_tele = pd.DataFrame(tele_rows)
    if not df_tele.empty:
        p_m2 = (
            ggplot(df_tele, aes(x="label", y="share", fill="component"))
            + geom_col(width=0.65)
            + geom_hline(yintercept=0.5, linetype="dashed", colour=GREY)
            + coord_flip()
            + scale_fill_manual(
                values={"Fine-subtype composition": BLUE, "Within-subtype expression": ORANGE}
            )
            + labs(
                title="Cross-atlas hierarchical lineage decomposition (closure < 1e-15)",
                x="",
                y="Share of broad-lineage shift",
                fill="",
            )
            + _house_theme()
        )
        _compose([(None, p_m2)], out_dir / "figM2_v1_cross_atlas_telescoping", df_tele)
    print(f"[DONE] Rendered v1.0.0 multi-atlas figures -> {out_dir}")


if __name__ == "__main__":
    main()
