#!/usr/bin/env python3
"""Render publication-grade model schematics for braidlet User Guide documentation.

Generates five 300-DPI colour-blind-safe Okabe-Ito schematics mirroring scvi-tools'
annotated graphical-model documentation style:
  1. variance_decomposition_model.png
  2. eb_shrinkage_model.png
  3. contrasts_model.png
  4. coexpression_model.png
  5. bridges_model.png

Run:
  MPLCONFIGDIR=/tmp/mpl_braidlet .venv/bin/python \
      scripts/04_render-model-schematics.py docs/user_guide/models/figures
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

# Locked Okabe-Ito colour grammar matching braidlet.pl & tasks.png -------------
COL_COMP = "#0072B2"  # Composition / indirect_ref / r_C
COL_ACT = "#E69F00"  # Activity / direct_ref / r_A
COL_INT = "#009E73"  # Interaction / buffered / EB
COL_DELTA = "#D55E00"  # Pairing Delta / coupling
COL_PURP = "#5E4FA2"  # Bridging / metadata / manifold
COL_DARK = "#1A1A1A"
COL_MUTED = "#555555"
COL_BORDER = "#CCCCCC"

BG_BLUE = "#F4F8FC"
BG_AMBER = "#FFFBF2"
BG_GREEN = "#F3FAF7"
BG_ORANGE = "#FDF6F2"
BG_PURP = "#F6F5FB"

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
    lw: float = 0.85,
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


def _circle(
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
    fontsize: float = 6.5,
    text_color: str = COL_DARK,
):
    patch = mpatches.Ellipse(
        (cx, cy), 2 * rx, 2 * ry, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=5
    )
    ax.add_patch(patch)
    ax.text(
        cx,
        cy,
        label,
        fontsize=fontsize,
        fontweight="bold",
        color=text_color,
        ha="center",
        va="center",
        zorder=6,
    )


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


def _badge(ax, x: float, y: float, label: str, *, fc: str = COL_DARK, fontsize: float = 5.9):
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
    sub.tick_params(labelsize=5.0, length=2.0, pad=1.5)
    return sub


def _header(ax, title: str, subtitle: str) -> None:
    ax.text(
        0.018,
        0.975,
        title,
        fontsize=8.8,
        fontweight="bold",
        color=COL_DARK,
        ha="left",
        va="top",
    )
    ax.text(
        0.018,
        0.940,
        subtitle,
        fontsize=6.1,
        color=COL_MUTED,
        ha="left",
        va="top",
    )


def _save_and_check(fig: Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=300)
    renderer = FigureCanvasAgg(fig).get_renderer()
    fig.draw(renderer)
    canvas = fig.bbox.padded(1.5)
    clipped = []
    for text in fig.findobj(Text):
        if not (text.get_visible() and text.get_text().strip()):
            continue
        box = text.get_window_extent(renderer)
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            clipped.append(text.get_text().replace("\n", "\\n"))
    status = "OK" if not clipped else f"CLIPPED({clipped[:5]})"
    print(f"Saved {out_path.name}: {status}")


# -----------------------------------------------------------------------------
# 1. Variance Decomposition & Cross-Fitted Discovery
# -----------------------------------------------------------------------------
def render_variance_decomposition(out_dir: Path) -> None:
    fig, ax = _new_canvas(112.0)
    _header(
        ax,
        "Donor-level variance decomposition & fold-centered cross-fitting",
        "Exact noise-corrected identity V_obs = Composition (C) + Activity (A) + Interaction (I) + Pairing (Δ)",
    )

    # Top band: Cross-fitted discovery -> Donor moments
    _box(ax, 0.015, 0.560, 0.970, 0.345, fc=BG_BLUE, ec="#B9CDE0", lw=0.9)
    _badge(ax, 0.025, 0.883, "1. LEAK-FREE CROSS-FITTED DISCOVERY & SUFFICIENT MOMENTS", fc=COL_COMP)

    # Box A: Raw counts
    _box(ax, 0.025, 0.580, 0.210, 0.275, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(0.035, 0.842, "Raw UMI Matrix", fontsize=6.4, fontweight="bold", color=COL_DARK, va="top")
    ax.text(
        0.035,
        0.805,
        "• Cells × genes (in-RAM\n  or backed='r' HDF5)\n"
        "• Pooled scran / library\n  log1p(count / s)\n"
        "• Disjoint identity_key\n"
        "• donor_key, batch_key",
        fontsize=5.4,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )

    _arrow(ax, 0.238, 0.718, 0.262, 0.718, color=COL_COMP)

    # Box B: Split-half donor cross-fitting
    _box(ax, 0.265, 0.580, 0.410, 0.275, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(
        0.275,
        0.842,
        "Donor-Grouped Cross-Fitting (screen_in_folds=True)",
        fontsize=6.4,
        fontweight="bold",
        color=COL_DARK,
        va="top",
    )
    # Two half sub-boxes
    _box(ax, 0.278, 0.715, 0.175, 0.095, fc="#EEF5FB", ec=COL_COMP, lw=0.7, rad=0.008)
    ax.text(
        0.365,
        0.800,
        "Train Half A",
        fontsize=5.7,
        fontweight="bold",
        color=COL_COMP,
        ha="center",
        va="top",
    )
    ax.text(
        0.365,
        0.768,
        "Screen genes + Varimax PCA\nStore training center $c^{(A)}$",
        fontsize=5.0,
        color="#2A2A2A",
        ha="center",
        va="top",
        linespacing=1.32,
    )
    _box(ax, 0.278, 0.618, 0.175, 0.078, fc="#FFF8EA", ec=COL_ACT, lw=0.7, rad=0.008)
    ax.text(
        0.365,
        0.684,
        "Score Held-Out Half B",
        fontsize=5.5,
        fontweight="bold",
        color="#B87600",
        ha="center",
        va="top",
    )
    ax.text(
        0.365,
        0.650,
        r"$s_i = (h_i - c^{(A)}) W^{(A)\top}$",
        fontsize=5.2,
        color="#2A2A2A",
        ha="center",
        va="top",
    )

    _box(ax, 0.485, 0.715, 0.175, 0.095, fc="#EEF5FB", ec=COL_COMP, lw=0.7, rad=0.008)
    ax.text(
        0.572,
        0.800,
        "Train Half B",
        fontsize=5.7,
        fontweight="bold",
        color=COL_COMP,
        ha="center",
        va="top",
    )
    ax.text(
        0.572,
        0.768,
        "Screen genes + Varimax PCA\nStore training center $c^{(B)}$",
        fontsize=5.0,
        color="#2A2A2A",
        ha="center",
        va="top",
        linespacing=1.32,
    )
    _box(ax, 0.485, 0.618, 0.175, 0.078, fc="#FFF8EA", ec=COL_ACT, lw=0.7, rad=0.008)
    ax.text(
        0.572,
        0.684,
        "Score Held-Out Half A",
        fontsize=5.5,
        fontweight="bold",
        color="#B87600",
        ha="center",
        va="top",
    )
    ax.text(
        0.572,
        0.650,
        r"$s_i = (h_i - c^{(B)}) W^{(B)\top}$",
        fontsize=5.2,
        color="#2A2A2A",
        ha="center",
        va="top",
    )
    _arrow(ax, 0.365, 0.715, 0.365, 0.697, color=COL_COMP, lw=0.85)
    _arrow(ax, 0.572, 0.715, 0.572, 0.697, color=COL_COMP, lw=0.85)
    ax.text(
        0.470,
        0.590,
        "Alignment check: unit-normalized gene-intersection cosine >= 0.8",
        fontsize=4.9,
        style="italic",
        color=COL_MUTED,
        ha="center",
        va="bottom",
    )

    _arrow(ax, 0.678, 0.718, 0.702, 0.718, color=COL_COMP)

    # Box C: Sufficient moments & noise subtraction
    _box(ax, 0.705, 0.580, 0.270, 0.275, fc="#FFFFFF", ec="#9BB7D0", lw=0.8)
    ax.text(
        0.715, 0.842, "Donor × Identity Moments", fontsize=6.4, fontweight="bold", color=COL_DARK, va="top"
    )
    ax.text(
        0.715,
        0.804,
        "Per donor $d$, identity $k$:\n"
        "• Fraction $p_{dk}$ + multinomial $\\Sigma_d$\n"
        "• Mean score $\\hat{m}_{dk}$ + cell noise $T_d$\n"
        "• Bulk donor mean: $\\hat{Y}_d = p_d^\\top \\hat{m}_d$\n"
        "• Subtract exact finite-sample bias:\n"
        "  $V = V_{\\mathrm{raw}} - B(T_d, \\Sigma_d)$",
        fontsize=5.35,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )

    _arrow(ax, 0.500, 0.560, 0.500, 0.525, color=COL_DARK, lw=1.1)

    # Bottom band: Four-way variance geometry
    _box(ax, 0.015, 0.025, 0.970, 0.498, fc=BG_AMBER, ec="#E8C98A", lw=0.9)
    _badge(ax, 0.025, 0.500, "2. EXACT FOUR-WAY VARIANCE & PAIRING GEOMETRY", fc="#B87600")

    _box(ax, 0.025, 0.412, 0.950, 0.062, fc="#FFFFFF", ec="#E0C384", lw=0.75, rad=0.008)
    ax.text(
        0.500,
        0.453,
        r"$V_{\mathrm{obs}}(Y_d) \;=\; C + A + I + \Delta \;=\; "
        r"\mathrm{Var}\!\left((p_d - \bar{p})^\top \bar{m}\right) \;+\; "
        r"\mathrm{Var}\!\left(\bar{p}^\top (m_d - \bar{m})\right) \;+\; "
        r"\mathrm{tr}(S_p S_m) \;+\; (V_{\mathrm{obs}} - V_\times)$",
        fontsize=6.3,
        color=COL_DARK,
        ha="center",
        va="center",
    )
    ax.text(
        0.500,
        0.425,
        "C: Composition (abundance)    |    A: Activity (within-lineage state)    "
        "|    I: Independent interaction    |    Δ: Donor pairing gap",
        fontsize=5.2,
        color="#444444",
        ha="center",
        va="center",
    )

    cw = 0.226
    gap = 0.015
    xs = [0.025 + i * (cw + gap) for i in range(4)]
    specs = [
        ("Composition (C)", COL_COMP, "Abundance drives bulk"),
        ("Activity (A)", COL_ACT, "Within-lineage state drives bulk"),
        ("Amplified (Δ > 0)", COL_DELTA, "More cells + hotter per cell"),
        ("Buffered (Δ < 0)", COL_INT, "Opposing shifts dampen bulk"),
    ]
    for i, (t_str, col, foot) in enumerate(specs):
        cx = xs[i]
        _box(ax, cx, 0.105, cw, 0.295, fc="#FFFFFF", ec=col, lw=0.85, rad=0.008)
        ax.text(cx + cw / 2, 0.390, t_str, fontsize=6.1, fontweight="bold", color=col, ha="center", va="top")
        ax.text(cx + cw / 2, 0.115, foot, fontsize=5.1, style="italic", color="#333333", ha="center", va="bottom")

    dx = np.arange(5)
    # Mini 1: Composition
    a1 = _mini_axes(fig, [xs[0] + 0.032, 0.185, cw - 0.048, 0.165])
    pv = np.array([0.15, 0.32, 0.50, 0.72, 0.88])
    a1.bar(dx, pv, width=0.6, color=COL_COMP, alpha=0.88)
    a1.bar(dx, 1 - pv, bottom=pv, width=0.6, color="#DCE7F2")
    a1.axhline(0.55, color=COL_ACT, lw=1.1, ls="--")
    a1.set_xticks([])
    a1.set_yticks([])
    a1.set_xlabel("Donors", fontsize=5.0, labelpad=1.5)
    a1.set_ylabel("Mix $p_d$", fontsize=5.0, labelpad=1.5, color=COL_COMP)

    # Mini 2: Activity
    a2 = _mini_axes(fig, [xs[1] + 0.032, 0.185, cw - 0.048, 0.165])
    a2.bar(dx, np.full(5, 0.5), width=0.6, color="#DCE7F2")
    a2.plot(dx, [0.15, 0.35, 0.55, 0.78, 0.94], "-o", color=COL_ACT, ms=3.5, lw=1.3)
    a2.set_xticks([])
    a2.set_yticks([])
    a2.set_xlabel("Donors", fontsize=5.0, labelpad=1.5)
    a2.set_ylabel("State $m_d$", fontsize=5.0, labelpad=1.5, color="#B87600")

    # Mini 3: Amplification
    rng = np.random.default_rng(3)
    px = np.linspace(-1.4, 1.4, 18)
    a3 = _mini_axes(fig, [xs[2] + 0.032, 0.185, cw - 0.048, 0.165])
    a3.axhline(0, color="#CCCCCC", lw=0.5, ls="--")
    a3.axvline(0, color="#CCCCCC", lw=0.5, ls="--")
    a3.scatter(px, 0.75 * px + rng.normal(0, 0.22, len(px)), s=8, color=COL_DELTA, alpha=0.85, edgecolors="none")
    a3.plot([-1.4, 1.4], [-1.05, 1.05], color=COL_DELTA, lw=1.15)
    a3.set_xticks([])
    a3.set_yticks([])
    a3.set_xlabel("Comp coord", fontsize=5.0, labelpad=1.5)
    a3.set_ylabel("Act coord", fontsize=5.0, labelpad=1.5)

    # Mini 4: Buffering
    a4 = _mini_axes(fig, [xs[3] + 0.032, 0.185, cw - 0.048, 0.165])
    a4.axhline(0, color="#CCCCCC", lw=0.5, ls="--")
    a4.axvline(0, color="#CCCCCC", lw=0.5, ls="--")
    a4.scatter(px, -0.75 * px + rng.normal(0, 0.22, len(px)), s=8, color=COL_INT, alpha=0.85, edgecolors="none")
    a4.plot([-1.4, 1.4], [1.05, -1.05], color=COL_INT, lw=1.15)
    a4.set_xticks([])
    a4.set_yticks([])
    a4.set_xlabel("Comp coord", fontsize=5.0, labelpad=1.5)
    a4.set_ylabel("Act coord", fontsize=5.0, labelpad=1.5)

    ax.text(
        0.500,
        0.060,
        "Uncertainty: vectorized $O(DK^2J)$ leave-one-subject-out jackknife 95% $t_{U-1}$ CIs  ·  "
        "Batch/subject-blocked permutation test against $-I/(U-1)$ (delta_perm_p)",
        fontsize=5.3,
        color="#4A3800",
        ha="center",
        va="center",
    )
    _save_and_check(fig, out_dir / "variance_decomposition_model.png")


# -----------------------------------------------------------------------------
# 2. Within-Stratum Empirical-Bayes Shrinkage Graphical Model
# -----------------------------------------------------------------------------
def render_eb_shrinkage(out_dir: Path) -> None:
    fig, ax = _new_canvas(112.0)
    _header(
        ax,
        "Within-stratum Empirical-Bayes shrinkage & posterior=True variance expectation",
        "Zero cross-stratum leakage: Dirichlet–Multinomial proportions + Gaussian BLUP means retain 100% of donors",
    )

    # Left half: Hierarchical graphical model (scvi-tools plate notation)
    _box(ax, 0.015, 0.030, 0.525, 0.875, fc=BG_GREEN, ec="#9CCBBF", lw=0.9)
    _badge(ax, 0.025, 0.882, "1. HIERARCHICAL GRAPHICAL MODEL (PER STRATUM s)", fc=COL_INT)

    # Stratum plate
    _box(ax, 0.032, 0.140, 0.490, 0.705, fc="#FFFFFF", ec=COL_INT, lw=0.9, ls="--", rad=0.012)
    ax.text(
        0.510,
        0.155,
        "Stratum $s$ (fit independently; zero cross-stratum leakage)",
        fontsize=5.1,
        style="italic",
        color=COL_INT,
        ha="right",
        va="bottom",
    )

    # Top prior nodes
    _circle(ax, 0.150, 0.765, 0.042, 0.048, r"$\hat{\alpha}_s$", fc="#EEF5FB", ec=COL_COMP)
    ax.text(0.150, 0.822, "Dirichlet prior", fontsize=5.3, fontweight="bold", color=COL_COMP, ha="center")

    _circle(ax, 0.375, 0.765, 0.055, 0.048, r"$\hat{\mu}_{sk}, \hat{\tau}_{sk}^2$", fc="#FFF8EA", ec=COL_ACT, fontsize=5.8)
    ax.text(0.375, 0.822, "Gaussian prior", fontsize=5.3, fontweight="bold", color="#B87600", ha="center")

    # Donor plate
    _box(ax, 0.052, 0.220, 0.450, 0.455, fc="#FAFAFA", ec="#999999", lw=0.8, rad=0.010)
    ax.text(0.492, 0.232, "Donor $d \\in s$, identity $k$", fontsize=5.1, style="italic", color=COL_MUTED, ha="right", va="bottom")

    # Latent nodes
    _circle(ax, 0.150, 0.560, 0.042, 0.048, r"$\pi_{dk}$", fc="#FFFFFF", ec=COL_COMP)
    _circle(ax, 0.375, 0.560, 0.042, 0.048, r"$\mu_{dk}$", fc="#FFFFFF", ec=COL_ACT)

    # Observed shaded nodes
    _circle(ax, 0.150, 0.365, 0.042, 0.048, r"$n_{dk}$", fc="#DCE7F2", ec=COL_COMP)
    _circle(ax, 0.375, 0.365, 0.048, 0.048, r"$\hat{m}_{dk}, v_{dk}$", fc="#FDE8BE", ec=COL_ACT, fontsize=5.4)

    _arrow(ax, 0.150, 0.715, 0.150, 0.610, color=COL_COMP)
    _arrow(ax, 0.150, 0.510, 0.150, 0.415, color=COL_COMP)
    _arrow(ax, 0.375, 0.715, 0.375, 0.610, color=COL_ACT)
    _arrow(ax, 0.375, 0.510, 0.375, 0.415, color=COL_ACT)

    # Side posterior equations inside donor plate
    ax.text(
        0.150,
        0.278,
        r"$\hat{\pi}_{dk} = \frac{n_{dk}+\hat{\alpha}_{sk}}{N_d+\hat{\alpha}_{s0}}$",
        fontsize=5.7,
        color=COL_COMP,
        ha="center",
        va="center",
    )
    ax.text(
        0.375,
        0.278,
        r"$\hat{m}^{\mathrm{EB}}_{dk} = \hat{\mu}_{sk} + \gamma_{dk}(\hat{m}_{dk}-\hat{\mu}_{sk})$",
        fontsize=5.5,
        color="#8F6100",
        ha="center",
        va="center",
    )

    # Bottom expectation bar
    _box(ax, 0.032, 0.048, 0.490, 0.075, fc="#FFFFFF", ec=COL_INT, lw=0.8, rad=0.008)
    ax.text(
        0.277,
        0.086,
        r"$\mathrm{posterior=True:}\quad \mathbb{E}[V(\pi,\mu)\mid\mathrm{data}] = V_{\mathrm{raw}}(\hat{\pi}, \hat{m}^{\mathrm{EB}}) + B_{\mathrm{post}}(\Sigma^{\mathrm{post}}, \hat{v}^{\mathrm{post}}) \geq 0$",
        fontsize=5.4,
        fontweight="bold",
        color=COL_DARK,
        ha="center",
        va="center",
    )

    # Right half: Two concrete visual panels
    _box(ax, 0.558, 0.485, 0.427, 0.420, fc=BG_BLUE, ec="#B9CDE0", lw=0.9)
    _badge(ax, 0.568, 0.882, "2. DONOR RETENTION ON FINE SUBTYPES", fc=COL_COMP)
    ax_r1 = _mini_axes(fig, [0.625, 0.565, 0.340, 0.275])
    sp_x = np.array([1.2, 28.9, 47.6, 58.5])
    cc_y = np.array([87.6, 0.8, 0.0, 0.0])
    eb_y = np.array([100.0, 100.0, 100.0, 100.0])
    ax_r1.plot(sp_x, eb_y, "-o", color=COL_INT, lw=1.6, ms=4.0, label="shrink (EB)")
    ax_r1.plot(sp_x, cc_y, "--s", color=COL_DELTA, lw=1.4, ms=3.8, label="drop_donors (CC)")
    ax_r1.set_xlim(-3, 64)
    ax_r1.set_xticks([0, 20, 40, 60])
    ax_r1.set_ylim(-6, 112)
    ax_r1.set_xlabel("Sparse cells (<2 cells, %)", fontsize=5.3, labelpad=2)
    ax_r1.set_ylabel("Donors retained (%)", fontsize=5.3, labelpad=2)
    ax_r1.legend(frameon=False, fontsize=5.2, loc="center right")
    ax_r1.grid(color="#EAEAEA", lw=0.5)

    _box(ax, 0.558, 0.030, 0.427, 0.435, fc=BG_AMBER, ec="#E8C98A", lw=0.9)
    _badge(ax, 0.568, 0.442, "3. RELIABILITY WEIGHT γ & Δ ATTENUATION", fc="#B87600")
    ax_r2 = _mini_axes(fig, [0.625, 0.120, 0.340, 0.275])
    n_grid = np.array([0, 1, 2, 5, 10, 20, 50])
    # Illustration: gamma = tau2 / (tau2 + s2/n), tau2/s2 = 0.25
    gam = np.where(n_grid > 0, 0.25 / (0.25 + 1.0 / np.maximum(n_grid, 1)), 0.0)
    ax_r2.plot(n_grid, gam, "-o", color=COL_ACT, lw=1.6, ms=3.8, label=r"$\gamma_{dk} = \tau^2/(\tau^2 + v_{dk})$")
    ax_r2.axhline(1.0, color="#888888", lw=0.6, ls=":")
    ax_r2.annotate(
        "n=0 -> stratum prior",
        xy=(0, 0.02),
        xytext=(8, 0.18),
        fontsize=4.9,
        color=COL_MUTED,
        arrowprops={"arrowstyle": "->", "color": COL_MUTED, "lw": 0.7},
    )
    ax_r2.annotate(
        "Rich cells -> raw mean",
        xy=(48, 0.92),
        xytext=(22, 0.62),
        fontsize=4.9,
        color="#8F6100",
        arrowprops={"arrowstyle": "->", "color": "#8F6100", "lw": 0.7},
    )
    ax_r2.set_xlim(-2, 53)
    ax_r2.set_xticks([0, 10, 20, 30, 40, 50])
    ax_r2.set_ylim(-0.06, 1.08)
    ax_r2.set_xlabel("Cells in (donor d, subtype k)", fontsize=5.3, labelpad=2)
    ax_r2.set_ylabel("BLUP weight γ", fontsize=5.3, labelpad=2)
    ax_r2.grid(color="#EAEAEA", lw=0.5)
    ax.text(
        0.772,
        0.048,
        "LOO jackknife refits (α, μ, τ²) in every fold · Track Δ damping via eb_delta_attenuation",
        fontsize=4.8,
        style="italic",
        color="#4A3800",
        ha="center",
        va="bottom",
    )
    _save_and_check(fig, out_dir / "eb_shrinkage_model.png")


# -----------------------------------------------------------------------------
# 3. Kitagawa-Oaxaca, Shapley & Longitudinal Contrasts
# -----------------------------------------------------------------------------
def render_contrasts(out_dir: Path) -> None:
    fig, ax = _new_canvas(114.0)
    _header(
        ax,
        "Two-group, continuous & longitudinal contrasts (bl.contrast)",
        "Nuisance-pruned DL-WLS / (1|donor) Woodbury GLS with exact Kitagawa–Oaxaca 3-way & Shapley 2-way geometry",
    )

    # Left: Estimation pipeline
    _box(ax, 0.015, 0.030, 0.455, 0.875, fc=BG_BLUE, ec="#B9CDE0", lw=0.9)
    _badge(ax, 0.025, 0.882, "1. ZERO-FILL-FREE WLS / (1|donor) GLS ENGINE", fc=COL_COMP)

    steps = [
        (
            0.705,
            0.140,
            "1a. Per-Identity Nuisance Pruning",
            "Drops empty/redundant batch dummies per identity\n"
            "while rejecting true exposure-batch confounding;\n"
            "tracks dropped mass via excluded_fraction_mass.",
            COL_COMP,
        ),
        (
            0.525,
            0.145,
            "1b. Leak-Free Precision Weights & GLS",
            "• Null-model DerSimonian–Laird weights (no exposure peek)\n"
            "• Independent donors: weighted least squares (WLS)\n"
            "• Repeated visits: 1-RE Woodbury GLS + Satterthwaite df",
            COL_INT,
        ),
        (
            0.330,
            0.160,
            "1c. Single-GEMM Wild-Cluster Bootstrap",
            "• Rademacher (U >= 12) or Webb-6 (U < 12) subject weights\n"
            "• Joint null (total); marginal H0_p (composition/indirect)\n"
            "• Marginal H0_m (activity/direct); composite-null max p\n"
            "  for interaction_shift + subject-clustered jackknife SEs",
            "#B87600",
        ),
        (
            0.052,
            0.240,
            "1d. Exact Algebraic Closure & Continuous Mode",
            "Binary (descriptive Kitagawa–Oaxaca + Shapley):\n"
            "  total = direct_ref + indirect_ref + interaction_shift\n"
            "  bulk_shift = total + pairing_cov_shift  (matched WLS)\n"
            "Continuous exposure (product-rule slope at mean z):\n"
            "  ∂Y/∂z = Σ_k β_{q,k} m̄_k + Σ_k q_k β_{m,k}",
            COL_DARK,
        ),
    ]
    for sy, sh, st, sb, sc in steps:
        _box(ax, 0.028, sy, 0.430, sh, fc="#FFFFFF", ec=sc, lw=0.8, rad=0.008)
        ax.text(0.038, sy + sh - 0.014, st, fontsize=6.0, fontweight="bold", color=sc, va="top")
        ax.text(0.038, sy + sh - 0.044, sb, fontsize=5.15, color="#2A2A2A", va="top", linespacing=1.38)
    _arrow(ax, 0.243, 0.705, 0.243, 0.672, color=COL_DARK, lw=0.9)
    _arrow(ax, 0.243, 0.525, 0.243, 0.492, color=COL_DARK, lw=0.9)
    _arrow(ax, 0.243, 0.330, 0.243, 0.294, color=COL_DARK, lw=0.9)

    # Right top: Geometric area proof of Kitagawa-Oaxaca & Shapley
    _box(ax, 0.490, 0.460, 0.495, 0.445, fc=BG_AMBER, ec="#E8C98A", lw=0.9)
    _badge(ax, 0.500, 0.882, "2. GEOMETRIC AREA SPLIT: q₁m₁ − q₀m₀", fc="#B87600")

    ax_g = _mini_axes(fig, [0.555, 0.535, 0.405, 0.315])
    q0, q1, m0, m1 = 0.45, 0.85, 0.45, 0.88
    # Baseline rectangle q0 * m0
    ax_g.add_patch(mpatches.Rectangle((0, 0), q0, m0, fc="#EFEFEF", ec="#888888", lw=0.7))
    ax_g.text(q0 / 2, m0 / 2, r"Baseline $q_0 m_0$", fontsize=5.6, color="#444444", ha="center", va="center")
    # direct_ref = q0 * (m1 - m0)
    ax_g.add_patch(mpatches.Rectangle((0, m0), q0, m1 - m0, fc="#FBE4B4", ec=COL_ACT, lw=0.9))
    ax_g.text(q0 / 2, (m0 + m1) / 2, "direct_ref\n$q_0 \\Delta m$", fontsize=5.4, fontweight="bold", color="#8F6100", ha="center", va="center")
    # indirect_ref = (q1 - q0) * m0
    ax_g.add_patch(mpatches.Rectangle((q0, 0), q1 - q0, m0, fc="#CFE4F4", ec=COL_COMP, lw=0.9))
    ax_g.text((q0 + q1) / 2, m0 / 2, "indirect_ref\n$\\Delta q\\, m_0$", fontsize=5.4, fontweight="bold", color=COL_COMP, ha="center", va="center")
    # interaction_shift = (q1 - q0) * (m1 - m0)
    ax_g.add_patch(mpatches.Rectangle((q0, m0), q1 - q0, m1 - m0, fc="#CBECE1", ec=COL_INT, lw=0.9))
    ax_g.plot([q0, q1], [m0, m1], color=COL_INT, lw=0.9, ls="--")
    ax_g.text(
        q0 + 0.03,
        m1 - 0.04,
        "interaction\n$\\Delta q\\,\\Delta m$",
        fontsize=4.7,
        fontweight="bold",
        color="#006B4E",
        ha="left",
        va="top",
    )
    ax_g.text(
        q1 - 0.03,
        m0 + 0.04,
        "(½/½ Shapley)",
        fontsize=4.5,
        style="italic",
        color="#006B4E",
        ha="right",
        va="bottom",
    )
    ax_g.set_xlim(0, 0.96)
    ax_g.set_ylim(0, 0.98)
    ax_g.set_xticks([q0, q1])
    ax_g.set_xticklabels([r"$q_0$", r"$q_1$"], fontsize=5.8)
    ax_g.set_yticks([m0, m1])
    ax_g.set_yticklabels([r"$m_0$", r"$m_1$"], fontsize=5.8)
    ax_g.set_xlabel("Adjusted identity fraction $q_k$", fontsize=5.4, labelpad=1.5)
    ax_g.set_ylabel("Adjusted activity $m_k$", fontsize=5.4, labelpad=1.5)

    # Right bottom: Simpson's cancellation & bulk closure forest
    _box(ax, 0.490, 0.030, 0.495, 0.410, fc=BG_GREEN, ec="#9CCBBF", lw=0.9)
    _badge(ax, 0.500, 0.417, "3. SIMPSON'S CANCELLATION & BULK CLOSURE", fc=COL_INT)
    ax_f = _mini_axes(fig, [0.605, 0.115, 0.355, 0.265])
    labels_f = ["direct_ref (Act)", "indirect_ref (Comp)", "total (Plug-in)", "pairing_cov_shift", "bulk_shift"]
    vals_f = [0.62, -0.54, 0.08, 0.10, 0.18]
    ses_f = [0.11, 0.12, 0.14, 0.07, 0.15]
    cols_f = [COL_ACT, COL_COMP, COL_DARK, COL_DELTA, "#666666"]
    y_pos = np.arange(len(labels_f))
    ax_f.axvline(0, color="#888888", lw=0.7, ls="--")
    for yy, vv, ss, cc in zip(y_pos, vals_f, ses_f, cols_f, strict=True):
        ax_f.plot([vv - 1.96 * ss, vv + 1.96 * ss], [yy, yy], color=cc, lw=1.4)
        ax_f.scatter([vv], [yy], color=cc, s=22, zorder=5)
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels(labels_f, fontsize=5.2)
    ax_f.set_xlim(-0.95, 1.02)
    ax_f.set_xticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    ax_f.set_xlabel("Covariate-adjusted programme shift (± 95% CI)", fontsize=5.2, labelpad=2)
    ax_f.text(0.86, 0.0, "*", fontsize=8.0, fontweight="bold", color="#B87600", va="center")
    ax_f.text(-0.80, 1.0, "*", fontsize=8.0, fontweight="bold", color=COL_COMP, va="center")
    ax_f.text(0.38, 2.0, "NS", fontsize=5.2, color=COL_MUTED, va="center")
    ax.text(
        0.738,
        0.045,
        "Opposing composition & activity cancel in bulk total; coarse_identities flags ontology shifts",
        fontsize=4.9,
        style="italic",
        color="#00523B",
        ha="center",
        va="bottom",
    )
    _save_and_check(fig, out_dir / "contrasts_model.png")


# -----------------------------------------------------------------------------
# 4. Polarized Composition-Deconfounded Co-Variation
# -----------------------------------------------------------------------------
def render_coexpression(out_dir: Path) -> None:
    fig, ax = _new_canvas(112.0)
    _header(
        ax,
        "Polarized composition-deconfounded donor co-variation (bl.coexpression)",
        "Separates lineage-marker Simpson's paradox (r_C) from within-/cross-lineage donor co-variation (r_A) & coupling (r_Δ)",
    )

    # Top pipeline strip
    _box(ax, 0.015, 0.615, 0.970, 0.290, fc=BG_ORANGE, ec="#E3B59B", lw=0.9)
    _badge(ax, 0.025, 0.883, "1. DEPTH-ADJUSTED, BATCH-POOLED & EB-SAFE SUFFICIENT MOMENTS", fc=COL_DELTA)

    pipe_boxes = [
        (
            0.025,
            0.220,
            "1a. Feature Input",
            "• Gene panel, GMT sets,\n  scores_obsm, or edge CSV\n• Guard: max_features=250\n• Raw count & NaN checks",
            COL_DARK,
        ),
        (
            0.268,
            0.235,
            "1b. Depth & EB (In-Fold)",
            "• Quadratic log-depth resid.\n  within each identity\n• Optional EB: +v_post diag,\n  −γ_g γ_h V_gh off-diag",
            COL_INT,
        ),
        (
            0.526,
            0.225,
            "1c. Batch Pooling (Default)",
            "• batch_mode='pool' pools\n  covs & attributions within\n  each valid batch\n• Exact pooled r_Δ null",
            COL_COMP,
        ),
        (
            0.774,
            0.200,
            "1d. Inference & FDR",
            "• LOO refits depth + EB\n• SNR >= 5% & |r_obs| <= 1\n• Full-matrix BH FDR &\n  Welch/paired diff. tests",
            COL_DELTA,
        ),
    ]
    for bx, bw, bt, bb, bc in pipe_boxes:
        _box(ax, bx, 0.635, bw, 0.220, fc="#FFFFFF", ec=bc, lw=0.8, rad=0.008)
        ax.text(bx + 0.010, 0.842, bt, fontsize=5.9, fontweight="bold", color=bc, va="top")
        ax.text(bx + 0.010, 0.805, bb, fontsize=5.1, color="#2A2A2A", va="top", linespacing=1.38)
    _arrow(ax, 0.246, 0.745, 0.266, 0.745, color=COL_DELTA)
    _arrow(ax, 0.504, 0.745, 0.524, 0.745, color=COL_DELTA)
    _arrow(ax, 0.752, 0.745, 0.772, 0.745, color=COL_DELTA)

    _arrow(ax, 0.500, 0.615, 0.500, 0.580, color=COL_DARK, lw=1.1)

    # Bottom polarized matrix equation visual
    _box(ax, 0.015, 0.030, 0.970, 0.548, fc=BG_BLUE, ec="#B9CDE0", lw=0.9)
    _badge(
        ax,
        0.025,
        0.555,
        "2. EXACT ADDITIVE MATRIX POLARIZATION:  r_obs = r_C + r_A(intra) + r_A(inter) + r_I + r_Δ",
        fc=COL_COMP,
    )

    # 5 mini heatmaps across bottom with '=' and '+' signs between them
    m_obs = np.array(
        [
            [np.nan, 0.91, -0.10, -0.08],
            [0.91, np.nan, -0.10, -0.08],
            [-0.10, -0.10, np.nan, 0.86],
            [-0.08, -0.08, 0.86, np.nan],
        ]
    )
    m_c = np.array(
        [
            [np.nan, 0.89, -0.08, -0.08],
            [0.89, np.nan, -0.08, -0.08],
            [-0.08, -0.08, np.nan, 0.04],
            [-0.08, -0.08, 0.04, np.nan],
        ]
    )
    m_ai = np.array(
        [
            [np.nan, 0.02, 0.00, 0.00],
            [0.02, np.nan, 0.00, 0.00],
            [0.00, 0.00, np.nan, 0.68],
            [0.00, 0.00, 0.68, np.nan],
        ]
    )
    m_ax = np.array(
        [
            [np.nan, 0.00, 0.00, 0.00],
            [0.00, np.nan, 0.00, 0.00],
            [0.00, 0.00, np.nan, 0.12],
            [0.00, 0.00, 0.12, np.nan],
        ]
    )
    m_d = np.array(
        [
            [np.nan, 0.00, -0.02, 0.00],
            [0.00, np.nan, -0.02, 0.00],
            [-0.02, -0.02, np.nan, 0.02],
            [0.00, 0.00, 0.02, np.nan],
        ]
    )

    mats = [
        (m_obs, r"$r_{\mathrm{obs}}$ (Bulk)", COL_DARK, "Conflates lineage\n& intrinsic signals"),
        (m_c, r"$r_C$ (Compositional)", COL_COMP, "Simpson's paradox\n(CD3D–CD3E)"),
        (m_ai, r"$r_{A,\mathrm{intra}}$ (Within)", "#B87600", "top_intra_identity\n(same lineage)"),
        (m_ax, r"$r_{A,\mathrm{inter}}$ (Cross)", COL_ACT, "top_inter_pair\n(cross-lineage)"),
        (m_d, r"$r_I + r_\Delta$ (Coupling)", COL_DELTA, "Abundance–activity\npairing (ISG↔T4)"),
    ]
    ops_sym = ["=", "+", "+", "+"]
    mw = 0.145
    mgap = 0.048
    mx0 = 0.038
    cmap = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#F0F0F0")
    for idx, (mat, ttl, col, cap) in enumerate(mats):
        x_m = mx0 + idx * (mw + mgap)
        sub = fig.add_axes([x_m, 0.215, mw, 0.255])
        sub.imshow(mat, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        sub.set_title(ttl, fontsize=5.8, fontweight="bold", color=col, pad=4)
        sub.set_xticks([0.5, 2.5])
        sub.set_xticklabels(["CD3D/E", "ISG15/6"], fontsize=4.8)
        sub.set_yticks([])
        for sp in sub.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(0.8)
        ax.text(x_m + mw / 2, 0.118, cap, fontsize=5.0, color="#2A2A2A", ha="center", va="center", linespacing=1.35)
        if idx < len(ops_sym):
            ax.text(
                x_m + mw + mgap / 2,
                0.340,
                ops_sym[idx],
                fontsize=11.0,
                fontweight="bold",
                color=COL_DARK,
                ha="center",
                va="center",
            )

    ax.text(
        0.500,
        0.048,
        "Scope guard: undirected donor co-variation (r_A, regime='intrinsic') identifies co-varying donor states — not directed TF or paracrine causality.",
        fontsize=5.1,
        style="italic",
        color=COL_MUTED,
        ha="center",
        va="bottom",
    )
    _save_and_check(fig, out_dir / "coexpression_model.png")


# -----------------------------------------------------------------------------
# 5. Ecosystem Bridging (DE, DA, Milo, miloDE & LEMUR)
# -----------------------------------------------------------------------------
def render_bridges(out_dir: Path) -> None:
    fig, ax = _new_canvas(106.0)
    _header(
        ax,
        "Bridging braidlet to per-lineage DE, compositional DA, Milo & LEMUR (bl.bridge)",
        "Auto-adapts external tool schemas onto one donor-level regime map explaining bulk vs lineage discordance",
    )

    # Left: Input adapters -> bl.bridge()
    _box(ax, 0.015, 0.035, 0.445, 0.870, fc=BG_PURP, ec="#B9B9D4", lw=0.9)
    _badge(ax, 0.025, 0.882, "1. UNIFIED ONE-CALL ADAPTERS (bl.bridge)", fc=COL_PURP)

    in_specs = [
        (
            0.690,
            "Per-Lineage Differential Expression",
            "PyDESeq2 · DESeq2 · dreamlet · edgeR · scanpy\nor built-in bl.pseudobulk_de()",
            "adapt_de → res.bridge.programme_de",
            COL_ACT,
        ),
        (
            0.475,
            "Compositional Differential Abundance",
            "crumblr · scCODA · propeller\nor built-in bl.differential_abundance()",
            "adapt_da → res.bridge.identity_da_bridge",
            COL_COMP,
        ),
        (
            0.260,
            "Neighbourhood & Latent-Manifold Tools",
            "Milo / pertpy (mdata['milo'].obs)\nmiloDE · LEMUR (latent DiD DE)",
            "adapt_milo_da / milode / lemur → res.milo_bridge",
            COL_INT,
        ),
    ]
    for iy, it, ib, ia, ic in in_specs:
        _box(ax, 0.030, iy, 0.415, 0.165, fc="#FFFFFF", ec=ic, lw=0.85, rad=0.008)
        ax.text(0.042, iy + 0.150, it, fontsize=6.0, fontweight="bold", color=ic, va="top")
        ax.text(0.042, iy + 0.112, ib, fontsize=5.2, color="#2A2A2A", va="top", linespacing=1.38)
        ax.text(0.042, iy + 0.018, ia, fontsize=4.9, family="monospace", color=COL_MUTED, va="bottom")

    _box(ax, 0.030, 0.058, 0.415, 0.155, fc="#FFFFFF", ec=COL_PURP, lw=0.9, rad=0.008)
    ax.text(
        0.042, 0.198, "Attached Outputs on Analysis", fontsize=6.0, fontweight="bold", color=COL_PURP, va="top"
    )
    ax.text(
        0.042,
        0.160,
        "• res.bridge.summary: regime, max_identity_de_overlap, batch_flag\n"
        "• res.milo_bridge: milo_frac_nhoods_sig, milo_bidirectional\n"
        "• bl.pl.bridge(res): 2×2 synthesis PDF/PNG + source_data",
        fontsize=5.05,
        color="#2A2A2A",
        va="top",
        linespacing=1.42,
    )
    _arrow(ax, 0.238, 0.260, 0.238, 0.216, color=COL_PURP, lw=1.0)

    # Connector arrow to right panel
    _arrow(ax, 0.460, 0.470, 0.486, 0.470, color=COL_DARK, lw=1.1)

    # Right: 2x2 Discordance Diagnostic Map
    _box(ax, 0.488, 0.035, 0.497, 0.870, fc="#FAFAFA", ec=COL_BORDER, lw=0.9)
    _badge(ax, 0.498, 0.882, "2. RESOLVING BULK vs LINEAGE vs NEIGHBOURHOOD DISCORDANCE", fc=COL_DARK)

    ax_q = _mini_axes(fig, [0.565, 0.165, 0.395, 0.655])
    ax_q.axvline(0.5, color="#AAAAAA", lw=0.8, ls="--")
    ax_q.axhline(0.5, color="#AAAAAA", lw=0.8, ls="--")

    # Quadrant tinting
    ax_q.add_patch(mpatches.Rectangle((0.0, 0.5), 0.5, 0.5, fc="#FFF8EA", alpha=0.85, zorder=0))
    ax_q.add_patch(mpatches.Rectangle((0.5, 0.0), 0.5, 0.5, fc="#EEF5FB", alpha=0.85, zorder=0))
    ax_q.add_patch(mpatches.Rectangle((0.5, 0.5), 0.5, 0.5, fc="#F3FAF7", alpha=0.85, zorder=0))
    ax_q.add_patch(mpatches.Rectangle((0.0, 0.0), 0.5, 0.5, fc="#F6F5FB", alpha=0.85, zorder=0))

    # Quadrant annotations
    ax_q.text(
        0.25,
        0.78,
        "Concordant Intrinsic DE\n(e.g. ISG15, IFI27, MX1)\nBulk & lineage DE agree\n(low C, high A)",
        fontsize=5.3,
        fontweight="bold",
        color="#8F6100",
        ha="center",
        va="center",
        linespacing=1.35,
    )
    ax_q.text(
        0.75,
        0.25,
        "Bulk-Only Illusion\n(e.g. BLNK, PLPP5)\nDriven by lineage abundance\n(high C, 0 lineage DE)",
        fontsize=5.3,
        fontweight="bold",
        color=COL_COMP,
        ha="center",
        va="center",
        linespacing=1.35,
    )
    ax_q.text(
        0.75,
        0.78,
        "Coupled / Cancelled\n(e.g. Cytotoxic, Alarmin)\nOpposing C & A mask bulk;\nresolved by bl.contrast()",
        fontsize=5.3,
        fontweight="bold",
        color="#006B4E",
        ha="center",
        va="center",
        linespacing=1.35,
    )
    ax_q.text(
        0.25,
        0.25,
        "Sub-Lineage Heterogeneity\nCoarse CLR/PB averages out;\nflagged by Milo bidirectional\n& LEMUR localized DiD",
        fontsize=5.3,
        fontweight="bold",
        color=COL_PURP,
        ha="center",
        va="center",
        linespacing=1.35,
    )

    ax_q.set_xlim(0.0, 1.0)
    ax_q.set_ylim(0.0, 1.0)
    ax_q.set_xticks([0.25, 0.75])
    ax_q.set_xticklabels(["Low", "High"], fontsize=5.6)
    ax_q.set_yticks([0.25, 0.75])
    ax_q.set_yticklabels(["Low", "High"], fontsize=5.6)
    ax_q.set_xlabel("Compositional contribution (|C| / |indirect_ref|)", fontsize=5.6, labelpad=3)
    ax_q.set_ylabel("Within-lineage activity (|A| / |direct_ref|)", fontsize=5.6, labelpad=3)

    ax.text(
        0.736,
        0.055,
        "batch_flag stays strictly orthogonal to biological regime so technical site effects never overwrite biology.",
        fontsize=4.9,
        style="italic",
        color=COL_MUTED,
        ha="center",
        va="bottom",
    )
    _save_and_check(fig, out_dir / "bridges_model.png")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: 04_render-model-schematics.py <out_dir>")
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_rc()
    render_variance_decomposition(out_dir)
    render_eb_shrinkage(out_dir)
    render_contrasts(out_dir)
    render_coexpression(out_dir)
    render_bridges(out_dir)


if __name__ == "__main__":
    main()
