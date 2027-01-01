#!/usr/bin/env python3
"""Render publication-grade v1.0 model schematics for braidlet Sphinx documentation.

Generates four 300-DPI colour-blind-safe Okabe-Ito schematics mirroring scvi-tools'
annotated graphical-model documentation style:
  1. docs/_static/tasks.png
  2. docs/user_guide/models/figures/tree_bhdm_model.png
  3. docs/user_guide/models/figures/contrasts_telescoping_model.png
  4. docs/user_guide/models/figures/audit_and_bridges_model.png

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet .venv/bin/python \
      scripts/04_render-model-schematics.py docs/user_guide/models/figures docs/_static/tasks.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Locked Okabe-Ito colour grammar matching braidlet.pl -------------------------
COL_COMP = "#0072B2"  # Composition / TLN / turnover
COL_ACT = "#E69F00"  # Activity / Tree-BP / intrinsic
COL_INT = "#009E73"  # Level-1 streaming / interaction / clean audit
COL_DELTA = "#D55E00"  # Pairing Delta / bleed alert
COL_PURP = "#5E4FA2"  # Ontology tree / P::other / ecosystem bridges
COL_DARK = "#1A1A1A"
COL_MUTED = "#555555"
COL_BORDER = "#C8CDD3"

BG_BLUE = "#F2F7FC"
BG_AMBER = "#FFFBF0"
BG_GREEN = "#F2FAF6"
BG_ORANGE = "#FDF5F0"
BG_PURP = "#F6F4FB"
BG_GRAY = "#F7F8FA"

WIDTH_MM = 183.0


def _setup_rc() -> None:
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
        }
    )


def _new_canvas(height_mm: float) -> tuple[Figure, object]:
    fig = Figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    return fig, ax


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = COL_BORDER,
    lw: float = 0.9,
    rad: float = 0.012,
    ls: str = "-",
    zorder: int = 2,
):
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _pill(ax, cx: float, cy: float, w: float, h: float, text: str, *, fc: str, tc: str = "#FFFFFF"):
    _box(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=fc, lw=0.6, rad=h * 0.45, zorder=4)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color=tc,
        zorder=5,
    )


def _node(
    ax,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    label: str,
    *,
    fc: str = "#FFFFFF",
    ec: str = COL_DARK,
    lw: float = 1.0,
    fs: float = 6.5,
    tc: str = COL_DARK,
    ls: str = "-",
):
    ell = mpatches.Ellipse(
        (cx, cy), 2 * rx, 2 * ry, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(ell)
    ax.text(
        cx, cy, label, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold", zorder=6
    )


def _arrow(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = COL_DARK,
    lw: float = 1.0,
    ls: str = "-",
    rad: float = 0.0,
):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.35,head_width=0.20",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1.5,
            shrinkB=1.5,
        ),
        zorder=4,
    )


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")


# 1. Overview Architecture (docs/_static/tasks.png) ----------------------------
def render_tasks_overview(out_path: Path) -> None:
    fig, ax = _new_canvas(102.0)
    ax.text(
        0.5,
        0.955,
        "braidlet v1.0: One Cell-Level Tree-Structured Bilinear Hierarchical Mixed Model",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=COL_DARK,
    )
    ax.text(
        0.5,
        0.912,
        "Zero upstream pseudobulking  |  Extract-and-detach streaming "
        "(<1.5 GiB on 1.25M cells)  |  6 top-level exports",
        ha="center",
        va="center",
        fontsize=6.5,
        color=COL_MUTED,
    )

    # Column 1: Level 1 Streaming
    _box(ax, 0.02, 0.10, 0.25, 0.77, fc=BG_GREEN, ec=COL_INT, lw=1.1)
    _pill(ax, 0.145, 0.835, 0.21, 0.052, "LEVEL 1: STREAM & DETACH", fc=COL_INT)
    ax.text(
        0.145,
        0.75,
        "Raw AnnData / backed='r' HDF5\n"
        "+ CellTypeTree (1 to 5+ tiers)\n"
        "+ gene_sets / DonorProgrammes /\n"
        "   scores_obsm / scores_obs",
        ha="center",
        va="center",
        fontsize=6.2,
        color=COL_DARK,
        linespacing=1.35,
    )
    _box(ax, 0.04, 0.43, 0.21, 0.22, fc="#FFFFFF", ec=COL_INT, lw=0.8)
    ax.text(
        0.145,
        0.54,
        "Single-Pass Chan Merge\n"
        "(counts, sums, SSE, sum_inv_lib)\n\n"
        "Exact Parallel-Axis Roll-Up\n"
        "Leaves -> All Ancestors (<1 ms)",
        ha="center",
        va="center",
        fontsize=5.9,
        color=COL_DARK,
        linespacing=1.3,
    )
    _box(ax, 0.04, 0.14, 0.21, 0.23, fc="#FFFFFF", ec=COL_INT, lw=0.8)
    ax.text(
        0.145,
        0.255,
        "Exogenous Level-1 Variance\n"
        "$v_{sc} = (\\hat{a}_c \\overline{\\ell^{-1}}_{sc} + \\hat{b}_c) / n_{sc}$\n\n"
        "Retains $n_{sc}=1$ singletons\n"
        "Zero donor SSE endogeneity\n"
        "Immutable save() / load()",
        ha="center",
        va="center",
        fontsize=5.8,
        color=COL_DARK,
        linespacing=1.3,
    )

    # Column 2: Level 2 Unified Hierarchical Engine
    _box(ax, 0.32, 0.10, 0.34, 0.77, fc=BG_GRAY, ec=COL_DARK, lw=1.1)
    _pill(ax, 0.49, 0.835, 0.29, 0.052, "LEVEL 2: TREE-BHDM ENGINE", fc=COL_DARK)

    # Level 2A: TLN
    _box(ax, 0.335, 0.49, 0.31, 0.29, fc=BG_BLUE, ec=COL_COMP, lw=1.0)
    ax.text(
        0.49,
        0.745,
        "2A. Composition: Tree-Logistic-Normal (TLN)",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=COL_COMP,
    )
    ax.text(
        0.49,
        0.61,
        "Node-wise Multinomial on Helmert ILR $Q_P$\n"
        "$\\theta_{s,P} = B_P^\\top x_s + g_{g(s),P} + \\epsilon_{s,P}$\n"
        "Woodbury Laplace-EM: (1|donor) & (1|batch)\n"
        "Louis $H_{\\mathrm{obs}}$ SEs + eigenspace cubature\n"
        "$\\rightarrow$ Exact simplex $(\\hat\\pi_s, \\hat V_{\\pi,s})$, "
        "$\\sum \\pi_{sc} \\equiv 1$",
        ha="center",
        va="center",
        fontsize=5.6,
        color=COL_DARK,
        linespacing=1.42,
    )

    # Level 2B: Tree-BP Activity
    _box(ax, 0.335, 0.14, 0.31, 0.31, fc=BG_AMBER, ec=COL_ACT, lw=1.0)
    ax.text(
        0.49,
        0.415,
        "2B. Activity: Global + Branch + Leaf Tree-BP",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color="#A66D00",
    )
    ax.text(
        0.49,
        0.268,
        "$\\mu_{sc} = \\mu_{0,c} + \\gamma_c \\xi_s "
        "+ \\sum_{a\\in\\mathrm{anc}} \\eta_{s,a} + \\delta_{sc}$\n"
        "Exact $O(L)$ / $O(M m^3)$ Matrix Tree-BP + Woodbury\n"
        "Chung barrier ($\\tau_c^2>0$), co-obs & $N_{\\mathrm{eff}}^{\\mathrm{top}} \\geq 2.2$\n"
        "REML (1|batch) LTV BLUP (no small-batch deflation)\n"
        "$\\rightarrow$ Exact full $L \\times L$ posterior $(\\hat\\mu_s, \\hat V_{\\mu,s})$",
        ha="center",
        va="center",
        fontsize=5.55,
        color=COL_DARK,
        linespacing=1.45,
    )

    # Column 3: Unified Outputs from One Braidlet Object
    _box(ax, 0.71, 0.10, 0.27, 0.77, fc=BG_PURP, ec=COL_PURP, lw=1.1)
    _pill(ax, 0.845, 0.835, 0.23, 0.052, "ONE Braidlet OBJECT", fc=COL_PURP)

    cards = [
        (
            "m.variance(tier='all')",
            "Exact $V_{\\mathrm{obs}}=C+A+I+\\Delta$\nIdentical across tiers (<1e-12)",
            COL_COMP,
            0.675,
        ),
        (
            "m.contrast(exposure)",
            "Adaptive frontier F + P::other\nZero DE leakage; Louis wild boot",
            COL_ACT,
            0.535,
        ),
        (
            "m.telescoping()",
            "Parent shift = intrinsic + turnover\nExact bottom-up closure (<1e-12)",
            COL_DELTA,
            0.395,
        ),
        (
            "m.annotation_audit(adata)",
            "4-mode chunked QC (<29 MiB)\nBleed bounds + advisory F_qc",
            COL_INT,
            0.255,
        ),
        (
            "m.bridge(...) & bl.pl.*",
            "PyDESeq2, crumblr, Milo, LEMUR\n6 unified Okabe-Ito plots",
            COL_PURP,
            0.125,
        ),
    ]
    for title, desc, col, y0 in cards:
        _box(ax, 0.73, y0, 0.23, 0.115, fc="#FFFFFF", ec=col, lw=0.85, rad=0.008)
        ax.text(
            0.845,
            y0 + 0.085,
            title,
            ha="center",
            va="center",
            fontsize=6.1,
            fontweight="bold",
            color=col,
        )
        ax.text(
            0.845,
            y0 + 0.036,
            desc,
            ha="center",
            va="center",
            fontsize=5.5,
            color=COL_DARK,
            linespacing=1.22,
        )

    # Connecting arrows
    _arrow(ax, 0.27, 0.62, 0.34, 0.62, color=COL_COMP, lw=1.2)
    _arrow(ax, 0.27, 0.30, 0.34, 0.30, color=COL_ACT, lw=1.2)
    _arrow(ax, 0.66, 0.63, 0.71, 0.63, color=COL_PURP, lw=1.2)
    _arrow(ax, 0.66, 0.35, 0.71, 0.35, color=COL_PURP, lw=1.2)

    ax.text(
        0.5,
        0.04,
        "API: bl.fit()  |  Braidlet  |  DonorProgrammes  |  bl.simulate()  |  "
        "bl.pl  |  bl.tl    (0 new core dependencies)",
        ha="center",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color=COL_MUTED,
    )
    _save(fig, out_path)


# 2. Tree-BHDM Plate Graphical Model -------------------------------------------
def render_tree_bhdm_model(out_path: Path) -> None:
    fig, ax = _new_canvas(112.0)
    ax.text(
        0.5,
        0.955,
        "Tree-Structured Bilinear Hierarchical Mixed Model (Tree-BHDM)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=COL_DARK,
    )
    ax.text(
        0.5,
        0.916,
        "Jointly models compositional counts and cell-level scores across multi-tier cell "
        "ontologies with exact tier-invariant V_obs conservation",
        ha="center",
        va="center",
        fontsize=6.3,
        color=COL_MUTED,
    )

    # Left half: Level 2A Composition (TLN)
    _box(ax, 0.02, 0.32, 0.46, 0.56, fc=BG_BLUE, ec=COL_COMP, lw=1.1)
    _pill(ax, 0.25, 0.85, 0.36, 0.044, "COMPOSITION: TREE-LOGISTIC-NORMAL", fc=COL_COMP)
    _box(ax, 0.04, 0.35, 0.42, 0.45, fc="#FFFFFF", ec=COL_COMP, lw=0.75, ls="--")
    ax.text(
        0.445,
        0.37,
        "Samples s = 1..S",
        ha="right",
        va="bottom",
        fontsize=5.8,
        color=COL_COMP,
        style="italic",
    )

    _node(ax, 0.12, 0.72, 0.052, 0.045, "$x_s, g(s)$", fc="#E8EEF5", ec=COL_DARK, fs=6.2)
    _node(ax, 0.26, 0.72, 0.055, 0.045, "$\\theta_{s,P}$", fc="#FFFFFF", ec=COL_COMP, fs=7.0)
    _node(ax, 0.39, 0.72, 0.055, 0.045, "$w_{s,\\cdot|P}$", fc="#FFFFFF", ec=COL_COMP, fs=6.5)
    _node(
        ax, 0.26, 0.54, 0.058, 0.045, "$n_{s,\\mathcal{C}(P)}$", fc="#D6E8F8", ec=COL_COMP, fs=6.4
    )
    _node(
        ax,
        0.39,
        0.54,
        0.055,
        0.045,
        "$(\\hat\\pi_s, \\hat V_{\\pi,s})$",
        fc=BG_BLUE,
        ec=COL_COMP,
        fs=5.8,
    )

    _arrow(ax, 0.172, 0.72, 0.205, 0.72, color=COL_COMP)
    _arrow(ax, 0.315, 0.72, 0.335, 0.72, color=COL_COMP)
    _arrow(ax, 0.39, 0.675, 0.39, 0.585, color=COL_COMP)
    _arrow(ax, 0.34, 0.69, 0.295, 0.575, color=COL_COMP)
    ax.text(
        0.25,
        0.425,
        "Internal node $P$ ($b_P \\geq 2$ children, Helmert $Q_P$):\n"
        "$w_{s,\\cdot|P} = \\mathrm{softmax}(Q_P \\theta_{s,P}),\\;\\; "
        "\\theta_{s,P} \\sim \\mathcal{N}(B_P^\\top x_s + g_{g(s),P}, \\Sigma_P)$\n"
        "Leaf mixture along tree path: "
        "$\\pi_{sc} = \\prod_{P \\in \\mathrm{anc}} w_{s, \\mathrm{ch}(P,c)|P}$",
        ha="center",
        va="center",
        fontsize=5.55,
        color=COL_DARK,
        linespacing=1.55,
    )

    # Right half: Level 2B Activity (Tree-BP + Woodbury)
    _box(ax, 0.52, 0.32, 0.46, 0.56, fc=BG_AMBER, ec=COL_ACT, lw=1.1)
    _pill(ax, 0.75, 0.85, 0.38, 0.044, "ACTIVITY: GLOBAL + BRANCH + LEAF TREE-BP", fc="#C48200")
    _box(ax, 0.54, 0.35, 0.42, 0.45, fc="#FFFFFF", ec=COL_ACT, lw=0.75, ls="--")
    ax.text(
        0.945,
        0.37,
        "Samples s, Leaves c",
        ha="right",
        va="bottom",
        fontsize=5.8,
        color="#A66D00",
        style="italic",
    )

    _node(ax, 0.61, 0.73, 0.045, 0.042, "$\\gamma_c \\xi_s$", fc=BG_ORANGE, ec=COL_DELTA, fs=6.3)
    _node(ax, 0.75, 0.73, 0.048, 0.042, "$\\eta_{s,a}$", fc=BG_PURP, ec=COL_PURP, fs=6.5)
    _node(ax, 0.89, 0.73, 0.045, 0.042, "$\\delta_{sc}$", fc=BG_AMBER, ec=COL_ACT, fs=6.5)
    _node(ax, 0.75, 0.58, 0.052, 0.042, "$\\mu_{sc}$", fc="#FFFFFF", ec="#C48200", fs=7.0)
    _node(ax, 0.61, 0.58, 0.050, 0.042, "$v_{sc}$", fc=BG_GREEN, ec=COL_INT, fs=6.5)
    _node(ax, 0.89, 0.58, 0.054, 0.042, "$\\bar{y}_{sc}$", fc="#FBE4B4", ec="#C48200", fs=6.8)

    _arrow(ax, 0.648, 0.70, 0.715, 0.61, color=COL_DELTA)
    _arrow(ax, 0.75, 0.688, 0.75, 0.622, color=COL_PURP)
    _arrow(ax, 0.852, 0.70, 0.785, 0.61, color=COL_ACT)
    _arrow(ax, 0.802, 0.58, 0.836, 0.58, color="#C48200")
    _arrow(ax, 0.66, 0.58, 0.836, 0.58, color=COL_INT, rad=-0.22)
    ax.text(
        0.75,
        0.435,
        "$\\bar{y}_{sc} | \\mu_{sc} \\sim \\mathcal{N}(\\mu_{sc}, v_{sc}),\\;\\; "
        "\\mu_{sc} = \\mu_{0,c} + \\gamma_c \\xi_s "
        "+ \\sum_{a\\in\\mathrm{anc}} \\eta_{s,a} + \\delta_{sc}$\n"
        "Exchangeable $R_g(\\rho)$ for (1|donor) & (1|batch) via Matrix Tree-BP\n"
        "Guards: Chung barrier ($\\tau_c^2>0$), co-obs ($\\omega_a^2$), "
        "BIC + $N_{\\mathrm{eff}}^{\\mathrm{top}} \\geq 2.2$",
        ha="center",
        va="center",
        fontsize=5.5,
        color=COL_DARK,
        linespacing=1.58,
    )

    # Bottom banner: Exact Bilinear Posterior Variance Closure & Tier Conservation
    _box(ax, 0.02, 0.04, 0.96, 0.22, fc=BG_ORANGE, ec=COL_DELTA, lw=1.1)
    _pill(
        ax,
        0.50,
        0.235,
        0.56,
        0.042,
        "EXACT BILINEAR POSTERIOR CLOSURE & MULTI-TIER CONSERVATION",
        fc=COL_DELTA,
    )
    _arrow(ax, 0.25, 0.32, 0.25, 0.26, color=COL_COMP, lw=1.3)
    _arrow(ax, 0.75, 0.32, 0.75, 0.26, color=COL_ACT, lw=1.3)
    ax.text(
        0.50,
        0.145,
        "$\\mathbb{E}[\\mathrm{Var}_s(\\sum_c \\pi_{sc} \\mu_{sc}) \\mid \\mathcal{D}] = "
        "C_{\\mathrm{comp}} + A_{\\mathrm{act}} + I_{\\mathrm{int}} + \\Delta_{\\mathrm{pair}}$"
        "    (full $L \\times L$ posterior covariances $\\hat V_{\\pi,s}, \\hat V_{\\mu,s}$)\n"
        "Bottom-up antichain aggregation conserves $V_{\\mathrm{obs}}$ identically across all "
        "tiers ($< 10^{-12}$) with exact 4-term transfer: "
        "$\\Delta C + \\Delta A + \\Delta I + \\Delta\\Delta = 0$",
        ha="center",
        va="center",
        fontsize=6.3,
        color=COL_DARK,
        linespacing=1.45,
    )
    _save(fig, out_path)


# 3. Zero-Leakage Adaptive Frontier, P::other & Telescoping --------------------
def render_contrasts_telescoping(out_path: Path) -> None:
    fig, ax = _new_canvas(108.0)
    ax.text(
        0.5,
        0.955,
        "Zero-Leakage Contrasts, Residual Pooling, and Hierarchical Lineage Decomposition",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=COL_DARK,
    )
    ax.text(
        0.5,
        0.916,
        "100% tissue mass conservation without cross-lineage DE leakage; "
        "Louis EM wild-cluster bootstrap gives exact 5.0% null FPR on real counts",
        ha="center",
        va="center",
        fontsize=6.2,
        color=COL_MUTED,
    )

    # Left: Adaptive Frontier F + P::other
    _box(ax, 0.02, 0.12, 0.46, 0.76, fc=BG_PURP, ec=COL_PURP, lw=1.1)
    _pill(ax, 0.25, 0.85, 0.36, 0.045, "1. ADAPTIVE FRONTIER F + P::other", fc=COL_PURP)

    # Mini tree diagram inside left box
    _node(ax, 0.25, 0.74, 0.075, 0.038, "Myeloid (P)", fc="#FFFFFF", ec=COL_PURP, fs=6.3)
    _node(ax, 0.10, 0.58, 0.062, 0.035, "CD14_mono", fc=BG_GREEN, ec=COL_INT, fs=5.7)
    _node(ax, 0.24, 0.58, 0.062, 0.035, "CD16_mono", fc=BG_GREEN, ec=COL_INT, fs=5.7)
    _node(
        ax, 0.39, 0.58, 0.072, 0.038, "Myeloid::other", fc=BG_ORANGE, ec=COL_DELTA, fs=5.7, ls="--"
    )
    _node(ax, 0.35, 0.44, 0.040, 0.028, "ASDC", fc="#EFEFEF", ec=COL_MUTED, fs=5.4, tc=COL_MUTED)
    _node(ax, 0.43, 0.44, 0.042, 0.028, "pDC_r", fc="#EFEFEF", ec=COL_MUTED, fs=5.4, tc=COL_MUTED)

    _arrow(ax, 0.21, 0.705, 0.12, 0.615, color=COL_INT)
    _arrow(ax, 0.25, 0.702, 0.24, 0.615, color=COL_INT)
    _arrow(ax, 0.295, 0.705, 0.37, 0.618, color=COL_DELTA)
    _arrow(ax, 0.375, 0.542, 0.355, 0.468, color=COL_MUTED, ls="--")
    _arrow(ax, 0.405, 0.542, 0.425, 0.468, color=COL_MUTED, ls="--")

    ax.text(
        0.25,
        0.265,
        "Top-down support walk (unique biological donors/arm):\n"
        "- Estimable leaves $E_P$ stay at full fine resolution\n"
        "- If $|E_P| \\geq 2$ and $|U_P| \\geq 2$ rare leaves pass support\n"
        "  together, pool into explicit composite P::other\n"
        "  (parallel-axis $v_{sc}$, excluded from leaf BH-FDR)\n"
        "- Never merges rare leaves into named siblings;\n"
        "  root forbidden -> zero NaN wipeout, 0.000 lost mass",
        ha="center",
        va="center",
        fontsize=5.8,
        color=COL_DARK,
        linespacing=1.35,
    )

    # Right Top: Zero-Leakage Contrast + Louis Bootstrap
    _box(ax, 0.52, 0.53, 0.46, 0.35, fc=BG_BLUE, ec=COL_COMP, lw=1.1)
    _pill(ax, 0.75, 0.85, 0.38, 0.045, "2. ZERO-LEAKAGE SPLIT & LOUIS BOOTSTRAP", fc=COL_COMP)
    ax.text(
        0.75,
        0.675,
        "Activity shifts: strictly univariate $Z$-fitted WLS / 1-RE GLS\n"
        "  (zero cross-lineage DE leakage across sibling cell types)\n"
        "Composition: marginal TLN g-computation over covariates $Z_s$\n"
        "Inference: Louis observed-information $H_{\\mathrm{obs}}^{-1}$ EM score\n"
        "  wild-cluster bootstrap (Rademacher $U \\geq 12$, Webb-6 $U < 12$)\n"
        "Verified real Stephenson R-Null-1 (100 perms): FPR = 0.050-0.054",
        ha="center",
        va="center",
        fontsize=5.8,
        color=COL_DARK,
        linespacing=1.36,
    )

    # Right Bottom: Exact Bottom-Up Cascading Telescoping
    _box(ax, 0.52, 0.12, 0.46, 0.38, fc=BG_AMBER, ec=COL_ACT, lw=1.1)
    _pill(ax, 0.75, 0.47, 0.42, 0.045, "3. HIERARCHICAL LINEAGE DECOMPOSITION", fc="#C48200")
    ax.text(
        0.75,
        0.285,
        "Binary: $\\Delta\\mu_P = \\sum_{c} \\bar{w}_{c|P}\\Delta\\mu_c$ (within-subtype) $+ "
        "\\sum_{c} \\Delta w_{c|P}\\bar{\\mu}_c$ (fine-subtype)  [closure $< 10^{-15}$]\n"
        "Continuous: exact quotient rule $w'_{c|P} = (q'_c - w_{0,c} q'_P) / q_{0,P}$\n\n"
        "Stephenson 2021 COVID-19 (6 -> 42 subtypes, F=31):\n"
        "  CD8+ T Cytotoxic: 90.8% fine-subtype  |  NK Cytotoxic: 95.6% within-subtype\n"
        "  Myeloid Alarmin (residual pool): 65.7% within-subtype + 34.3% fine-subtype",
        ha="center",
        va="center",
        fontsize=5.55,
        color=COL_DARK,
        linespacing=1.55,
    )

    _arrow(ax, 0.48, 0.70, 0.52, 0.70, color=COL_COMP, lw=1.2)
    _arrow(ax, 0.48, 0.31, 0.52, 0.31, color=COL_ACT, lw=1.2)
    _arrow(ax, 0.75, 0.53, 0.75, 0.50, color=COL_DARK, lw=1.1)

    ax.text(
        0.5,
        0.055,
        "Parent reconciliation: direct_gls_parent_shift - parent_activity_shift = "
        "parent_pairing_gap (within-parent composition-activity coupling)",
        ha="center",
        va="center",
        fontsize=6.0,
        color=COL_MUTED,
    )
    _save(fig, out_path)


# 4. Chunked 4-Mode Annotation Audit & Ecosystem Bridges -----------------------
def render_audit_and_bridges(out_path: Path) -> None:
    fig, ax = _new_canvas(102.0)
    ax.text(
        0.5,
        0.955,
        "Non-Destructive 4-Mode Annotation Audit & Ecosystem DE / DA / Milo Bridges",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=COL_DARK,
    )
    ax.text(
        0.5,
        0.914,
        "Hard-tree estimators stay completely unperturbed; diagnostic audits stream at "
        "0.2 MiB RSS delta on 1.25M cells and link directly to external tools",
        ha="center",
        va="center",
        fontsize=6.2,
        color=COL_MUTED,
    )

    # Left: 4-Mode Chunked Annotation Audit
    _box(ax, 0.02, 0.10, 0.48, 0.77, fc=BG_GREEN, ec=COL_INT, lw=1.1)
    _pill(ax, 0.26, 0.84, 0.38, 0.048, "m.annotation_audit(adata, ...)", fc=COL_INT)

    _box(ax, 0.04, 0.56, 0.44, 0.23, fc="#FFFFFF", ec=COL_INT, lw=0.8)
    ax.text(
        0.26,
        0.675,
        "4 Supported Uncertainty Inputs (16k-row chunks)\n"
        "A. Leaf probs_obsm (DataFrame column-aligned)\n"
        "B. Per-tier scalar conf_obs (e.g. Azimuth scores)\n"
        "C. Per-tier tier_probs_obsm + coherence check\n"
        "D. Graph connectivities_obsp (zero-diag 1-step SpMM)",
        ha="center",
        va="center",
        fontsize=5.8,
        color=COL_DARK,
        linespacing=1.32,
    )

    _box(ax, 0.04, 0.14, 0.44, 0.38, fc="#FFFFFF", ec=COL_DELTA, lw=0.85)
    ax.text(
        0.26,
        0.485,
        "Threshold-Free Diagnostics (Zero Hard Cutoffs)",
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=COL_DELTA,
    )
    ax.text(
        0.26,
        0.305,
        "1. ESCHR top-2 margin $u_i = 1 - (q_{(1)} - q_{(2)})$\n"
        "2. D-tier chain-rule entropy $H(L|i) = H(P|i) + H(L|P,i)$\n"
        "3. Active-edge directed bleed $\\Delta M_{s,jk}$ (exposure + batch)\n"
        "   + worst-case leakage bound $M_{jk}|\\hat\\mu_k - \\hat\\mu_j|$\n"
        "4. Within-leaf margin-activity slope $\\mathrm{Cov}(y_{ir}, u_i)/\\mathrm{Var}(u_i)$\n"
        "-> Advisory frontier F_qc & telescoping_qc_status\n"
        "   (F2/F3 verified: 100% bleed sens., 0% discrete FPR, 11.5s / 0.2 MiB at 1.25M)",
        ha="center",
        va="center",
        fontsize=5.65,
        color=COL_DARK,
        linespacing=1.32,
    )

    # Right: Ecosystem Bridge
    _box(ax, 0.54, 0.10, 0.44, 0.77, fc=BG_PURP, ec=COL_PURP, lw=1.1)
    _pill(ax, 0.76, 0.84, 0.34, 0.048, "m.bridge(de=, da=, milo=)", fc=COL_PURP)

    tools = [
        (
            "External DE Adapters",
            "PyDESeq2 (dict / MultiIndex), DESeq2,\ndreamlet, edgeR, scanpy rank_genes_groups",
            COL_ACT,
            0.62,
        ),
        (
            "External DA Adapters",
            "crumblr (unnamed index), scCODA\n(Inclusion prob -> FDR), propeller",
            COL_COMP,
            0.44,
        ),
        (
            "Neighborhood Adapters",
            "Milo (nhood_adata.obs), miloDE,\nLEMUR (find_de_neighborhoods)",
            COL_INT,
            0.26,
        ),
    ]
    for title, desc, col, y0 in tools:
        _box(ax, 0.56, y0, 0.40, 0.145, fc="#FFFFFF", ec=col, lw=0.85, rad=0.008)
        ax.text(
            0.76,
            y0 + 0.105,
            title,
            ha="center",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=col,
        )
        ax.text(
            0.76,
            y0 + 0.045,
            desc,
            ha="center",
            va="center",
            fontsize=5.7,
            color=COL_DARK,
            linespacing=1.28,
        )

    _box(ax, 0.56, 0.12, 0.40, 0.11, fc="#FFFFFF", ec=COL_PURP, lw=0.85, rad=0.008)
    ax.text(
        0.76,
        0.175,
        "BridgeResult: programme_de, identity_de_coverage,\n"
        "identity_da, milo_activity, summary + bl.pl.bridge()",
        ha="center",
        va="center",
        fontsize=5.65,
        fontweight="bold",
        color=COL_PURP,
        linespacing=1.3,
    )

    ax.text(
        0.5,
        0.04,
        "Separation principle: never inject soft classifier weights or confidence censoring "
        "into hard-tree composition/activity estimators",
        ha="center",
        va="center",
        fontsize=6.0,
        color=COL_MUTED,
    )
    _save(fig, out_path)


def main() -> None:
    _setup_rc()
    fig_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("docs/user_guide/models/figures")
    tasks_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/_static/tasks.png")

    render_tasks_overview(tasks_path)
    render_tree_bhdm_model(fig_dir / "tree_bhdm_model.png")
    render_contrasts_telescoping(fig_dir / "contrasts_telescoping_model.png")
    render_audit_and_bridges(fig_dir / "audit_and_bridges_model.png")
    print(f"Rendered 4 v1.0 schematics to {fig_dir} and {tasks_path}")


if __name__ == "__main__":
    main()
