#!/usr/bin/env python3
"""Render a publication-grade schematic explaining how braidlet works.

Produces a double-column (183 x 148 mm) vector PDF + 300 DPI PNG visual overview
following house colour-blind-safe Okabe-Ito conventions and exact braidlet equations.

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet .venv/bin/python \
      scripts/00_render-schematic.py runs/proof_figures
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

# Locked Okabe-Ito colour grammar matching braidlet.pl & proof figures ---------
COL_COMP = "#0072B2"  # Composition / PIE / r_C
COL_ACT = "#E69F00"  # Activity / PNDE / r_A
COL_INT = "#009E73"  # Interaction / INT_med / buffered
COL_DELTA = "#D55E00"  # Pairing Delta / coupling
COL_DARK = "#1A1A1A"  # Total / primary text
COL_MUTED = "#555555"  # Secondary text
COL_BORDER = "#CCCCCC"

BG_STAGE1 = "#F5F8FB"
BG_STAGE2 = "#FFFBF2"
BG_STAGE3A = "#F4F9F7"
BG_STAGE3B = "#FDF6F2"
BG_STAGE3C = "#F6F6FA"

WIDTH_MM = 183.0
HEIGHT_MM = 148.0


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = COL_BORDER,
    lw: float = 0.85,
    rad: float = 0.012,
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
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _arrow(
    ax, x0: float, y0: float, x1: float, y1: float, *, color: str = "#444444", lw: float = 1.0
):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.45,head_width=0.25",
            "color": color,
            "lw": lw,
            "shrinkA": 0,
            "shrinkB": 0,
        },
        zorder=10,
    )


def _badge(ax, x: float, y: float, label: str, *, fc: str = COL_DARK, fontsize: float = 6.1):
    ax.text(
        x,
        y,
        label,
        fontsize=fontsize,
        fontweight="bold",
        color="#FFFFFF",
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.24,rounding_size=0.18", "fc": fc, "ec": "none"},
        zorder=12,
    )


def _mini_axes(fig: Figure, rect: list[float]):
    sub = fig.add_axes(rect)
    sub.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        sub.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        sub.spines[sp].set_color("#888888")
        sub.spines[sp].set_linewidth(0.55)
    sub.set_xticks([])
    sub.set_yticks([])
    return sub


def _clipped_text(fig: Figure) -> list[str]:
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw(renderer)
    canvas = fig.bbox.padded(1.5)
    clipped = []
    for text in fig.findobj(Text):
        shown = text.get_visible() and text.get_text().strip()
        if not shown:
            continue
        box = text.get_window_extent(renderer)
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            clipped.append(text.get_text().replace("\n", "\\n"))
    return clipped


def render_schematic(out_dir: Path) -> None:
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
        }
    )

    fig = Figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Header banner ------------------------------------------------------------
    ax.text(
        0.018,
        0.978,
        "How braidlet works: donor-level disentangling of composition, activity, pairing, and GRNs",
        fontsize=9.0,
        fontweight="bold",
        color=COL_DARK,
        ha="left",
        va="top",
    )
    ax.text(
        0.018,
        0.952,
        "One finite-sample noise-corrected algebraic identity across variance decomposition, "
        "causal/longitudinal contrasts, and co-expression",
        fontsize=6.3,
        color=COL_MUTED,
        ha="left",
        va="top",
    )

    # =========================================================================
    # STAGE 1 (top band: y = 0.708 .. 0.930)
    # =========================================================================
    _box(ax, 0.015, 0.710, 0.970, 0.220, fc=BG_STAGE1, ec="#B9CDE0", lw=0.9, rad=0.012)
    _badge(
        ax,
        0.024,
        0.912,
        "STAGE 1  Input, Programme Discovery & Donor Sufficient Statistics",
        fc=COL_COMP,
    )

    # 1a: Input scRNA-seq
    _box(ax, 0.025, 0.723, 0.285, 0.167, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(
        0.035,
        0.878,
        "1a. Single-Cell Count Matrix",
        fontsize=6.5,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    ax.text(
        0.035,
        0.850,
        "• Raw UMI counts (AnnData / backed='r')\n"
        "• Donor ID (+ optional visit sample_key)\n"
        "• Disjoint cell identities (lineages / subtypes)\n"
        "• Strata, batch & covariates (age, sex, site)",
        fontsize=5.55,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )
    ax.text(
        0.035,
        0.733,
        "Fail-fast raw-count & donor-constancy checks",
        fontsize=5.1,
        style="italic",
        color=COL_MUTED,
        va="bottom",
    )

    _arrow(ax, 0.313, 0.806, 0.338, 0.806, color=COL_COMP)

    # 1b: Programme Discovery / Scoring
    _box(ax, 0.341, 0.723, 0.302, 0.167, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(
        0.351,
        0.878,
        "1b. Cross-Fitted Programmes / Gene Sets",
        fontsize=6.5,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    ax.text(
        0.351,
        0.850,
        "• Leak-free donor-grouped K-fold screen\n"
        "• Pooled scran / library log-CPM scaling\n"
        "• Donor-weighted Varimax PCA (auto-rank)\n"
        "  or curated gene_sets / scores_obsm",
        fontsize=5.55,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )
    ax.text(
        0.351,
        0.733,
        "Auto-QC: split-half cosine · species tech flags",
        fontsize=5.1,
        style="italic",
        color=COL_MUTED,
        va="bottom",
    )

    _arrow(ax, 0.646, 0.806, 0.671, 0.806, color=COL_COMP)

    # 1c: Donor x Identity Moments + EB Shrinkage
    _box(ax, 0.674, 0.723, 0.300, 0.167, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(
        0.684,
        0.878,
        "1c. Donor Moments & EB Shrinkage",
        fontsize=6.5,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    ax.text(
        0.684,
        0.850,
        "For every donor $d$ and identity $k$:\n"
        "• Proportions $p_{dk}$ + multinomial noise $S_d$\n"
        "• Mean scores $m_{dkj}$ + cell-level noise $v_{dkj}$\n"
        "• Observed bulk mean: $Y_{dj} = \\sum_k p_{dk} m_{dkj}$",
        fontsize=5.55,
        color="#2A2A2A",
        va="top",
        linespacing=1.38,
    )
    ax.text(
        0.684,
        0.733,
        "shrink: within-stratum Dirichlet + Gaussian EB",
        fontsize=5.0,
        style="italic",
        color=COL_INT,
        fontweight="bold",
        va="bottom",
    )

    # Downward connector from Stage 1 to Stage 2
    _arrow(ax, 0.500, 0.710, 0.500, 0.684, color=COL_DARK, lw=1.15)

    # =========================================================================
    # STAGE 2 (middle band: y = 0.398 .. 0.682)
    # =========================================================================
    _box(ax, 0.015, 0.400, 0.970, 0.282, fc=BG_STAGE2, ec="#E8C98A", lw=0.9, rad=0.012)
    _badge(
        ax,
        0.024,
        0.664,
        "STAGE 2  Exact Noise-Corrected Four-Way Variance & Pairing Decomposition",
        fc="#B87600",
    )

    # Central master equation pill
    _box(ax, 0.025, 0.604, 0.950, 0.042, fc="#FFFFFF", ec="#E0C384", lw=0.75, rad=0.008)
    ax.text(
        0.500,
        0.625,
        r"$V_{\mathrm{obs}}(Y_d) \;=\; \mathrm{Composition}\;[\,\mathrm{Var}(p_d^\top \bar{m})\,]"
        r"\;+\;\mathrm{Activity}\;[\,\mathrm{Var}(\bar{p}^\top m_d)\,]"
        r"\;+\;\mathrm{Interaction}\;[\,\mathrm{indep.}\;p_d \times m_d\,]"
        r"\;+\;\Delta\;[\,\mathrm{donor\;pairing\;gap}\,]$",
        fontsize=6.2,
        color=COL_DARK,
        ha="center",
        va="center",
    )

    # Four mini visual intuition cards inside Stage 2 (y = 0.434 .. 0.594)
    card_w = 0.226
    card_gap = 0.015
    x_starts = [0.025 + i * (card_w + card_gap) for i in range(4)]
    card_specs = [
        ("Composition", COL_COMP, "Proportions vary, states fixed", "Bulk tracks cell abundance"),
        ("Activity", COL_ACT, "States vary, proportions fixed", "Bulk tracks per-cell state"),
        (
            "Amplified Pairing (Δ > 0)",
            COL_DELTA,
            "More cells + hotter per cell",
            "Coupling inflates variance",
        ),
        (
            "Buffered Pairing (Δ < 0)",
            COL_INT,
            "More cells + cooler per cell",
            "Opposing shifts cancel",
        ),
    ]
    for i, (title, col, sub1, sub2) in enumerate(card_specs):
        cx = x_starts[i]
        _box(ax, cx, 0.434, card_w, 0.160, fc="#FFFFFF", ec=col, lw=0.85, rad=0.008)
        ax.text(
            cx + card_w / 2,
            0.586,
            title,
            fontsize=6.1,
            fontweight="bold",
            color=col,
            ha="center",
            va="top",
        )
        ax.text(
            cx + card_w / 2,
            0.568,
            sub1,
            fontsize=5.1,
            color=COL_MUTED,
            ha="center",
            va="top",
        )
        ax.text(
            cx + card_w / 2,
            0.440,
            sub2,
            fontsize=5.1,
            style="italic",
            color="#333333",
            ha="center",
            va="bottom",
        )

    # Mini cartoon 1: Composition
    ax1 = _mini_axes(fig, [x_starts[0] + 0.030, 0.480, card_w - 0.046, 0.072])
    dx = np.arange(4)
    p_vals = np.array([0.18, 0.38, 0.62, 0.84])
    ax1.bar(dx, p_vals, width=0.58, color=COL_COMP, alpha=0.85, edgecolor="#FFFFFF", lw=0.4)
    ax1.bar(
        dx, 1.0 - p_vals, bottom=p_vals, width=0.58, color="#DCE7F2", edgecolor="#FFFFFF", lw=0.4
    )
    ax1.axhline(0.55, color=COL_ACT, lw=1.1, ls="--")
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Donors 1..D", fontsize=4.8, labelpad=1.5, color=COL_MUTED)
    ax1.set_ylabel("Mix $p_d$", fontsize=4.8, labelpad=1.5, color=COL_COMP)

    # Mini cartoon 2: Activity
    ax2 = _mini_axes(fig, [x_starts[1] + 0.030, 0.480, card_w - 0.046, 0.072])
    ax2.bar(dx, [0.50, 0.50, 0.50, 0.50], width=0.58, color="#DCE7F2", edgecolor="#FFFFFF", lw=0.4)
    m_vals = np.array([0.18, 0.42, 0.70, 0.92])
    ax2.plot(dx, m_vals, "-o", color=COL_ACT, ms=3.4, lw=1.25)
    ax2.set_ylim(0, 1.08)
    ax2.set_xlabel("Donors 1..D", fontsize=4.8, labelpad=1.5, color=COL_MUTED)
    ax2.set_ylabel("State $m_d$", fontsize=4.8, labelpad=1.5, color="#B87600")

    # Mini cartoon 3: Amplified pairing
    ax3 = _mini_axes(fig, [x_starts[2] + 0.030, 0.480, card_w - 0.046, 0.072])
    rng = np.random.default_rng(7)
    px = np.linspace(-1.4, 1.4, 18)
    py = 0.72 * px + rng.normal(0, 0.25, size=len(px))
    ax3.axhline(0, color="#CCCCCC", lw=0.5, ls="--")
    ax3.axvline(0, color="#CCCCCC", lw=0.5, ls="--")
    ax3.scatter(px, py, s=7, color=COL_DELTA, alpha=0.82, edgecolors="none")
    ax3.plot([-1.4, 1.4], [-1.0, 1.0], color=COL_DELTA, lw=1.15)
    ax3.set_xlabel("Comp $p_d$", fontsize=4.8, labelpad=1.5, color=COL_MUTED)
    ax3.set_ylabel("Act $m_d$", fontsize=4.8, labelpad=1.5, color=COL_MUTED)

    # Mini cartoon 4: Buffered pairing
    ax4 = _mini_axes(fig, [x_starts[3] + 0.030, 0.480, card_w - 0.046, 0.072])
    py_neg = -0.72 * px + rng.normal(0, 0.25, size=len(px))
    ax4.axhline(0, color="#CCCCCC", lw=0.5, ls="--")
    ax4.axvline(0, color="#CCCCCC", lw=0.5, ls="--")
    ax4.scatter(px, py_neg, s=7, color=COL_INT, alpha=0.82, edgecolors="none")
    ax4.plot([-1.4, 1.4], [1.0, -1.0], color=COL_INT, lw=1.15)
    ax4.set_xlabel("Comp $p_d$", fontsize=4.8, labelpad=1.5, color=COL_MUTED)
    ax4.set_ylabel("Act $m_d$", fontsize=4.8, labelpad=1.5, color=COL_MUTED)

    # Stage 2 bottom inference strip (fits cleanly inside box)
    ax.text(
        0.500,
        0.415,
        "Bias-corrected (or exact EB posterior expectation)  ·  "
        "Subject-clustered jackknife 95% $t_{U-1}$ CIs  ·  "
        "Batch/subject-blocked permutation $p$ (delta_perm_p)",
        fontsize=5.2,
        color="#4A3800",
        ha="center",
        va="center",
    )

    # Three downward arrows from Stage 2 to Stage 3
    mod_w = 0.312
    mod_gap = 0.017
    mx = [0.015 + i * (mod_w + mod_gap) for i in range(3)]
    for m_start in mx:
        _arrow(ax, m_start + mod_w / 2, 0.400, m_start + mod_w / 2, 0.372, color=COL_DARK, lw=1.05)

    # =========================================================================
    # STAGE 3 (bottom band: y = 0.018 .. 0.370, 3 equal modules)
    # =========================================================================

    # Module 3A: Causal, Continuous & Longitudinal Contrasts -------------------
    _box(ax, mx[0], 0.018, mod_w, 0.352, fc=BG_STAGE3A, ec="#9CCBBF", lw=0.9, rad=0.012)
    _badge(ax, mx[0] + 0.009, 0.352, "STAGE 3A  Contrasts (bl.contrast)", fc=COL_INT, fontsize=5.8)
    ax.text(
        mx[0] + 0.011,
        0.326,
        "Two-group · Continuous slope · LMM (1|donor)",
        fontsize=5.45,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    ax.text(
        mx[0] + 0.011,
        0.303,
        r"$\Delta\bar{Y} = \mathrm{PNDE}\;(\mathrm{direct}) + \mathrm{PIE}\;(\mathrm{comp.}) "
        r"+ \mathrm{INT}_{\mathrm{med}}$"
        "\n"
        r"$\mathrm{Slope}\;\partial_x \bar{Y} = \mathrm{Comp.\;slope} + \mathrm{Act.\;slope}$",
        fontsize=5.35,
        color="#222222",
        va="top",
        linespacing=1.42,
    )

    ax3a = _mini_axes(fig, [mx[0] + 0.068, 0.132, mod_w - 0.088, 0.112])
    terms_y = [2, 1, 0]
    vals_3a = [0.10, -0.58, 0.68]
    cols_3a = [COL_DARK, COL_COMP, COL_ACT]
    ax3a.axvline(0, color="#888888", lw=0.6, ls="--")
    for yy, vv, cc in zip(terms_y, vals_3a, cols_3a, strict=True):
        ax3a.plot([vv - 0.14, vv + 0.14], [yy, yy], color=cc, lw=1.2)
        ax3a.scatter([vv], [yy], color=cc, s=18, zorder=5)
    ax3a.set_yticks([0, 1, 2])
    ax3a.set_yticklabels(
        ["PNDE\n(Direct)", "PIE\n(Comp.)", "Total\n(Bulk)"], fontsize=5.0, color="#222222"
    )
    ax3a.set_xlim(-0.95, 1.02)
    ax3a.set_ylim(-0.55, 2.55)
    ax3a.set_xlabel("Masked Simpson's cancellation", fontsize=5.0, labelpad=1.5, color=COL_MUTED)
    ax3a.text(0.28, 2.0, "NS", fontsize=5.0, color=COL_MUTED, va="center")
    ax3a.text(0.84, 0.0, "*", fontsize=6.5, fontweight="bold", color="#B87600", va="center")

    ax.text(
        mx[0] + 0.011,
        0.095,
        "• Zero-fill-free DerSimonian–Laird WLS / Woodbury GLS\n"
        "• Closed-form Satterthwaite df for repeated measures\n"
        "• Single-GEMM Rademacher / Webb-6 wild-cluster FDR",
        fontsize=5.2,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )

    # Module 3B: Bilinear GRN Co-Expression De-Confounding ---------------------
    _box(ax, mx[1], 0.018, mod_w, 0.352, fc=BG_STAGE3B, ec="#E3B59B", lw=0.9, rad=0.012)
    _badge(ax, mx[1] + 0.009, 0.352, "STAGE 3B  GRNs (bl.coexpression)", fc=COL_DELTA, fontsize=5.8)
    ax.text(
        mx[1] + 0.011,
        0.326,
        "Polarized covariance for gene / TF–target pairs",
        fontsize=5.45,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    ax.text(
        mx[1] + 0.011,
        0.303,
        r"$r_{\mathrm{obs}}(g,h) = r_C + (r_{A,\mathrm{intra}} + r_{A,\mathrm{inter}})"
        r" + r_I + r_\Delta$",
        fontsize=5.45,
        color="#222222",
        va="top",
    )

    ax3b1 = fig.add_axes([mx[1] + 0.024, 0.140, 0.114, 0.110])
    m_c = np.array(
        [
            [np.nan, 0.90, -0.1, -0.1],
            [0.90, np.nan, -0.1, -0.1],
            [-0.1, -0.1, np.nan, 0.04],
            [-0.1, -0.1, 0.04, np.nan],
        ]
    )
    ax3b1.imshow(m_c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax3b1.set_title(
        r"$r_C$ (Lineage illusion)", fontsize=5.2, fontweight="bold", color=COL_COMP, pad=2.5
    )
    ax3b1.set_xticks([0.5, 2.5])
    ax3b1.set_xticklabels(["CD3D/E", "IFN"], fontsize=4.8)
    ax3b1.set_yticks([])
    for sp in ax3b1.spines.values():
        sp.set_linewidth(0.45)
        sp.set_color("#888888")

    ax3b2 = fig.add_axes([mx[1] + 0.172, 0.140, 0.114, 0.110])
    m_a = np.array(
        [
            [np.nan, 0.04, 0.0, 0.0],
            [0.04, np.nan, 0.0, 0.0],
            [0.0, 0.0, np.nan, 0.88],
            [0.0, 0.0, 0.88, np.nan],
        ]
    )
    ax3b2.imshow(m_a, cmap="RdBu_r", vmin=-1, vmax=1)
    ax3b2.set_title(r"$r_A$ (True GRN)", fontsize=5.2, fontweight="bold", color="#B87600", pad=2.5)
    ax3b2.set_xticks([0.5, 2.5])
    ax3b2.set_xticklabels(["CD3D/E", "IFN"], fontsize=4.8)
    ax3b2.set_yticks([])
    for sp in ax3b2.spines.values():
        sp.set_linewidth(0.45)
        sp.set_color("#888888")

    ax.text(
        mx[1] + 0.011,
        0.095,
        "• Separates Simpson's paradox ($r_C$) from GRNs ($r_A$)\n"
        "• Pinpoints exact top intra-lineage & inter-lineage pair\n"
        "• Pool/block batch modes · LOO differential rewiring FDR\n"
        "• Direct decoupler CollecTRI & LIANA DataFrame input",
        fontsize=5.15,
        color="#2A2A2A",
        va="top",
        linespacing=1.38,
    )

    # Module 3C: Granularity Guard, Bridging & Reports -------------------------
    _box(ax, mx[2], 0.018, mod_w, 0.352, fc=BG_STAGE3C, ec="#B9B9D4", lw=0.9, rad=0.012)
    _badge(
        ax,
        mx[2] + 0.009,
        0.352,
        "STAGE 3C  Diagnostics & Bridge (bl.bridge)",
        fc="#4A4A7A",
        fontsize=5.8,
    )
    ax.text(
        mx[2] + 0.011,
        0.326,
        "Resolution guard, DE/DA adapters & outputs",
        fontsize=5.45,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )

    sub_specs = [
        (
            0.242,
            0.068,
            "Annotation-Resolution Guard",
            "Compares fine vs coarse_identities;\nflags clustering-driven composition illusions",
            "#4A4A7A",
        ),
        (
            0.160,
            0.072,
            "Native + External DE/DA/Manifold Bridge",
            "Built-in moderated DE & CLR DA + adapters for\n"
            "dreamlet, PyDESeq2, crumblr, Milo, miloDE, LEMUR",
            COL_COMP,
        ),
        (
            0.078,
            0.072,
            "Reproducible Outputs",
            "Analysis.summary() · CSV/JSON/NPZ tables\n"
            "5 core PDF/PNG figures + source_data/*.csv · CLI",
            COL_INT,
        ),
    ]
    for sy, sh, stitle, sbody, scol in sub_specs:
        _box(ax, mx[2] + 0.012, sy, mod_w - 0.024, sh, fc="#FFFFFF", ec=scol, lw=0.7, rad=0.007)
        ax.text(
            mx[2] + 0.020,
            sy + sh - 0.007,
            stitle,
            fontsize=5.45,
            fontweight="bold",
            color=scol,
            va="top",
        )
        ax.text(
            mx[2] + 0.020,
            sy + sh - 0.025,
            sbody,
            fontsize=5.0,
            color="#2A2A2A",
            va="top",
            linespacing=1.35,
        )

    ax.text(
        mx[2] + 0.013,
        0.044,
        "bl.analyse() · bl.contrast() · bl.coexpression()\n"
        "CLI: braidlet analyse | coexpression | demo",
        fontsize=4.9,
        family="monospace",
        color="#333333",
        va="center",
        linespacing=1.45,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "fig0_braidlet_schematic"
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    clipped = _clipped_text(fig)
    status = "OK" if not clipped else f"CLIPPED({clipped[:5]})"
    print(f"Saved {stem.name} ({WIDTH_MM}x{HEIGHT_MM} mm): {status}")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: 00_render-schematic.py <out_dir>")
    render_schematic(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
