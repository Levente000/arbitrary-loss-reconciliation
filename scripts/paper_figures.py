"""Draws the paper's figures (vector PDF) into outputs/figures.

usage: python scripts/paper_figures.py [FIGURE ...] [--data outputs/figure_data] [--out outputs/figures] [--png]

FIGURE is any of the names in FIGURES (default: all). The data figures read the arrays written by
paper_data.py; the illustrations of the method (smoothing, early stopping, alpha selection, the
quadratic-loss check) refit the reconcilers of reconlab with the settings of run_experiment.py on the
Tourism data, so they show exactly what the experiments do.

Sizes are the final printed sizes of the Elsevier cas-dc layout (column 3.30 in, text width 6.84 in),
so fonts are never rescaled by LaTeX; text and math use STIX, the font of the typeset paper.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from scipy.linalg import null_space  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.getLogger("fontTools").setLevel(logging.WARNING)

# width of a full-width figure (inches)
FULL = 6.84

# validated categorical palette (fixed order; adjacent pairs colour-blind safe), ink and chrome
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
FILL_NEUTRAL = "#f0efec"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]

# every loss keeps its colour in every figure
LOSSES = ["mse", "pinball", "step", "nonconvex", "log_linex"]
LOSS_COLOR = dict(zip(LOSSES, C[:5]))
LOSS_LABEL = {
    "mse": "Squared error",
    "pinball": r"Pinball, $\tau = 2/3$",
    "step": "Step",
    "nonconvex": "Non-convex",
    "log_linex": r"Log-LINEX, $a = 1$",
}
MODELS = ["SeasonalNaive", "AutoARIMA", "AutoETS"]
MODEL_LABEL = {"SeasonalNaive": "Seasonal naive", "AutoARIMA": "AutoARIMA", "AutoETS": "AutoETS"}

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.titlelocation": "left",
    "axes.titlepad": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.3,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
})


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / "png" / f"{name}.png", dpi=200) if (out / "png").exists() else None
    plt.close(fig)
    print(f"  wrote {name}.pdf")


def load(data, key):
    return np.load(data / f"{key}.npz", allow_pickle=True)


# ---------------------------------------------------------------------------------------------
# Figure: hierarchies and the summing matrix
# ---------------------------------------------------------------------------------------------

def _box(ax, x, y, text, w=0.9, h=0.42, fc=FILL_NEUTRAL, ec=AXIS, fs=7.5, color=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.7, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=4)


def _tint(hex_color, t):
    """Mix a colour with white, t = 0 gives white and t = 1 the colour itself."""
    rgb = np.array(mpl.colors.to_rgb(hex_color))
    return tuple(1 - t * (1 - rgb))


# one hue per hierarchy level (top, middle, bottom), shared by the three panels of the figure
LEVEL_COLOR = C[:3]


def fig_hierarchies(data, out):
    fig = plt.figure(figsize=(FULL, 4.2))
    fig.get_layout_engine().set(hspace=0.07)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.3, 1.0])

    # (a) cross-sectional tree, every level in its own colour
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axis_off()
    ax.set_xlim(-0.45, 7.3)
    ax.set_ylim(-0.6, 2.5)
    pos = {"Tot": (2.25, 2.1), "A": (1.0, 1.05), "B": (3.5, 1.05),
           "AA": (0.0, 0.0), "AB": (1.0, 0.0), "AC": (2.0, 0.0), "BA": (3.0, 0.0), "BB": (4.0, 0.0)}
    level = {"Tot": 0, "A": 1, "B": 1, "AA": 2, "AB": 2, "AC": 2, "BA": 2, "BB": 2}
    edges = [("Tot", "A"), ("Tot", "B"), ("A", "AA"), ("A", "AB"), ("A", "AC"), ("B", "BA"), ("B", "BB")]
    for p, c in edges:
        (x0, y0), (x1, y1) = pos[p], pos[c]
        ax.plot([x0, x1], [y0 - 0.22, y1 + 0.22], color=AXIS, lw=0.8, zorder=1)
    for k, (x, y) in pos.items():
        col = LEVEL_COLOR[level[k]]
        _box(ax, x, y, r"$y_{\mathrm{%s}}$" % k, w=0.8, h=0.44, fc=_tint(col, 0.22), ec=col)
    for name, y in [("top level (1 node)", 2.1), ("middle level (2 nodes)", 1.05), ("bottom level (5 nodes)", 0.0)]:
        ax.text(4.75, y, name, ha="left", va="center", fontsize=7.6, color=INK2)
    ax.text(2.0, -0.48, r"$n=8$ nodes, $m=5$ bottom-level series", ha="center", va="center", fontsize=7, color=INK2)
    ax.set_title("(a) Cross-sectional hierarchy", loc="left")

    # (b) the summing matrix, every row coloured by the level of its node
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    rows = ["Tot", "A", "B", "AA", "AB", "AC", "BA", "BB"]
    cols = ["AA", "AB", "AC", "BA", "BB"]
    S = np.array([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [0, 0, 0, 1, 1]] + np.eye(5, dtype=int).tolist())
    cell, gap = 0.32, 0.03
    for i, r in enumerate(rows):
        col = LEVEL_COLOR[level[r]]
        for j in range(len(cols)):
            on = S[i, j] == 1
            ax.add_patch(Rectangle((j * cell, -i * cell), cell - gap, cell - gap,
                                   fc=_tint(col, 0.45) if on else "white", ec=col if on else GRID, lw=0.6))
            ax.text(j * cell + (cell - gap) / 2, -i * cell + (cell - gap) / 2, str(S[i, j]), ha="center",
                    va="center", fontsize=7.6, color=INK if on else MUTED)
        ax.text(-0.06, -i * cell + (cell - gap) / 2, r"$y_{\mathrm{%s}}$" % r, ha="right", va="center", fontsize=7.5)
    for j, c in enumerate(cols):
        ax.text(j * cell + (cell - gap) / 2, cell * 1.05, r"$b_{\mathrm{%s}}$" % c, ha="center", va="bottom",
                fontsize=7.5)
    # brackets that mark the aggregation block A (rows 0-2) and the identity block I_m (rows 3-7)
    x_br = len(cols) * cell + 0.04
    for first, last, lab in [(0, 2, r"$\mathbf{A}$"), (3, 7, r"$\mathbf{I}_m$")]:
        top, bot = -first * cell + cell - gap, -last * cell
        ax.plot([x_br, x_br + 0.06, x_br + 0.06, x_br], [top, top, bot, bot], color=INK2, lw=0.6)
        ax.text(x_br + 0.12, (top + bot) / 2, lab, ha="left", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(-0.5, len(cols) * cell + 0.5)
    ax.set_ylim(-8 * cell + 0.15, cell * 1.75)
    ax.set_aspect("equal")
    ax.set_title(r"(b) Summing matrix $\mathbf{S}\in\{0,1\}^{8\times 5}$", loc="left")

    # (c) temporal hierarchy of one 14-day block of the M4 daily series, coloured like (a)
    ax = fig.add_subplot(gs[1, :])
    ax.set_axis_off()
    days = 14
    w = 1.0 / days
    levels = [("top level (1 node)", 14, 2.0), ("middle level (2 nodes)", 7, 1.0), ("bottom level (14 nodes)", 1, 0.0)]
    for lev, (name, k, y) in enumerate(levels):
        col = LEVEL_COLOR[lev]
        for s in range(0, days, k):
            ax.add_patch(FancyBboxPatch((s * w + 0.003, y + 0.1), k * w - 0.006, 0.6,
                                        boxstyle="round,pad=0,rounding_size=0.01",
                                        fc=_tint(col, 0.22), ec=col, lw=0.7))
            lab = "fortnight" if k == 14 else f"week {s // 7 + 1}" if k == 7 else str(s + 1)
            ax.text((s + k / 2) * w, y + 0.4, lab, ha="center", va="center", fontsize=7.6, color=INK)
        ax.text(1.015, y + 0.4, name, ha="left", va="center", fontsize=7.6, color=INK2)
    for s in range(0, days, 7):
        ax.plot([(s + 3.5) * w, (s + 3.5) * w], [1.70, 2.10], color=AXIS, lw=0.7, zorder=0)
    for s in range(days):
        ax.plot([(s + 0.5) * w, ((s // 7) * 7 + 3.5) * w], [0.70, 1.10], color=AXIS, lw=0.5, zorder=0)
    ax.set_xlim(-0.01, 1.2)
    ax.set_ylim(-0.32, 2.75)
    ax.text(0.5, -0.17, r"$n=17$ nodes, $m=14$ days per block", ha="center", va="center", fontsize=7, color=INK2)
    ax.set_title("(c) Temporal hierarchy of a daily series (M4 Daily)", loc="left")
    save(fig, out, "fig_hierarchies")


# ---------------------------------------------------------------------------------------------
# Figure: geometry of the two reconciler families for a total with two children (n = 3, m = 2)
# ---------------------------------------------------------------------------------------------

def _arrow(ax, p, q, color, lw=1.0, ls="-", head=True, z=3):
    ax.annotate("", xy=q, xytext=p, zorder=z,
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=lw, ls=ls,
                                shrinkA=2.5, shrinkB=2.5, mutation_scale=7))


def fig_geometry(data, out):
    """Exact orthographic view of R^3 for Tot = A + B, with the coherent plane C as the floor.

    Vectors are ordered (y_Tot, y_A, y_B). The floor carries the grid of the bottom-level values, and the
    unit normal n of C appears vertical, so the height of a point above C is (y_Tot - y_A - y_B) / sqrt(3).
    Both panels show the same three cases, two incoherent base forecasts and a coherent one.
    """
    unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)  # noqa: E731
    S = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    coh = lambda a, b: S @ np.array([a, b], float)             # noqa: E731  coherent vector with y_A = a, y_B = b
    e_a, e_b, n = unit(S[:, 0]), unit(S[:, 1]), unit([1.0, -1.0, -1.0])

    def projection(u):
        """S G for the projection onto C whose null space is spanned by u."""
        return np.eye(3) - np.outer(u, n) / (n @ u)

    proj = {"OLS": projection(n),                              # null space perpendicular to C
            "other": projection(n - 0.6 * e_a)}                # an oblique one, standing for every other projection
    color = {"OLS": C[1], "other": C[2]}
    K_map = S @ (1.2 * np.eye(2)) @ np.linalg.pinv(S)          # S K S^+ with K = 1.2 I, a map inside C
    a_hi, b_hi = 10, 10                                        # the floor shows 0 <= y_A <= a_hi, 0 <= y_B <= b_hi

    # orthographic camera: the y_A grid lines run horizontally, the view is 40 degrees above the floor
    depth = unit(e_b - (e_b @ e_a) * e_a)
    eps = np.radians(40.0)
    P = np.vstack([e_a, np.sin(eps) * depth + np.cos(eps) * n])

    def cam(y, dx=0.0, dz=0.0):
        return P @ np.asarray(y, float) + [dx, dz]

    # base forecasts above their OLS feet with y_Tot - y_A - y_B = 4.5 and 3, and a coherent forecast,
    # side by side on the line y_B = 5, the middle of the plane
    yhats = [coh(2.0, 5.0) + [1.5, -1.5, -1.5], coh(5.0, 5.0) + [1.0, -1.0, -1.0]]
    y_coh = coh(8.0, 5.0)

    def dot(ax, y, col, s=15):
        ax.scatter(*cam(y), s=s, color=col, zorder=6, edgecolors="white", linewidths=0.6)

    def base(ax, y, i=None):
        dot(ax, y, INK, s=18)
        if i is not None:
            ax.text(*cam(y, 0.25, 0.05), r"$\hat{\mathbf{y}}_{%d}$" % (i + 1), ha="left", fontsize=7.5, va="bottom")

    def note(ax, y, dx, dz, text, ha, va="top", color=INK, fontsize=7):
        ax.text(*cam(y, dx, dz), text, ha=ha, va=va, fontsize=fontsize, color=color, linespacing=1.05)

    corners = [coh(0, 0), coh(a_hi, 0), coh(a_hi, b_hi), coh(0, b_hi)]
    pts = np.array([cam(c) for c in corners] + [cam(y) for y in yhats])
    xlim = (min(-0.5, cam(coh(0, b_hi / 2), -2.0)[0]), pts[:, 0].max() + 0.3)
    ylim = (-1.85, pts[:, 1].max() + 0.8)
    ratio = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])

    fig, axes = plt.subplots(1, 2, figsize=(FULL, (FULL / 2 - 0.08) * ratio + 0.25))
    for ax, title in zip(axes, [r"(a) Projections onto $\mathcal{C}$ ($\mathbf{GS}=\mathbf{I}_m$)",
                                r"(b) Unconstrained family ($\mathbf{GS}=\mathbf{K}$)"]):
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left")
        ax.add_patch(Polygon([cam(c) for c in corners], closed=True, fc=_tint(C[0], 0.12), ec=_tint(C[0], 0.8),
                             lw=0.8, zorder=1))
        for k in range(2, a_hi, 2):
            (x0, z0), (x1, z1) = cam(coh(k, 0)), cam(coh(k, b_hi))
            ax.plot([x0, x1], [z0, z1], color=_tint(C[0], 0.3), lw=0.45, zorder=1.5)
        for k in range(2, b_hi, 2):
            (x0, z0), (x1, z1) = cam(coh(0, k)), cam(coh(a_hi, k))
            ax.plot([x0, x1], [z0, z1], color=_tint(C[0], 0.3), lw=0.45, zorder=1.5)
        # tick labels and axis names keep a fixed distance from the edges of the floor
        for k in range(0, a_hi + 1, 2):
            note(ax, coh(k, 0), 0.0, -0.4, str(k), "center", color=INK2)
        for k in range(2, b_hi + 1, 2):
            note(ax, coh(0, k), -0.45, 0.0, str(k), "right", va="center", color=INK2)
        note(ax, coh(a_hi / 2, 0), 0.0, -1.1, r"$y_{\mathrm{A}}$", "center", color=INK2, fontsize=8)
        note(ax, coh(0, b_hi / 2), -1.25, 0.0, r"$y_{\mathrm{B}}$", "right", va="center", color=INK2, fontsize=8)
        note(ax, coh(a_hi - 1.0, b_hi - 1.2), 0.0, 0.0, r"$\mathcal{C}$", "center", va="center", color=INK2, fontsize=10)

    # (a) OLS and an oblique projection move both base forecasts along their own fixed directions
    ax = axes[0]
    for i, y in enumerate(yhats):
        for name, PS in proj.items():
            _arrow(ax, cam(y), cam(PS @ y), color[name], lw=1.1)
            dot(ax, PS @ y, color[name])
        base(ax, y, i)
    y = yhats[0]                                               # labels and right angle on the first case
    note(ax, proj["OLS"] @ y, -0.3, -0.1, "OLS", "right")
    foot, s = proj["OLS"] @ y, 0.42
    mark = np.array([cam(foot + s * e_a), cam(foot + s * (e_a + n)), cam(foot + s * n)])
    ax.plot(mark[:, 0], mark[:, 1], color=color["OLS"], lw=0.6, zorder=4)
    base(ax, y_coh)
    note(ax, y_coh, 0.0, -0.35, "coherent,\nunchanged", "center", color=INK2)

    # (b) the oblique projection (dotted) followed by K, which moves the forecasts inside C
    ax = axes[1]
    for i, y in enumerate(yhats):
        z = proj["other"] @ y
        _arrow(ax, cam(y), cam(z), color["other"], lw=0.8, ls=(0, (2, 1.6)))
        _arrow(ax, cam(z), cam(K_map @ z), C[4], lw=1.2)
        dot(ax, z, color["other"], s=11)
        dot(ax, K_map @ z, C[4])
        base(ax, y, i)
    y = yhats[0]
    z = proj["other"] @ y
    note(ax, (z + K_map @ z) / 2, 0.1, -0.3, r"$\mathbf{K}$", "left", fontsize=7.5)
    _arrow(ax, cam(y_coh), cam(K_map @ y_coh), C[4], lw=1.2)
    dot(ax, K_map @ y_coh, C[4])
    base(ax, y_coh)
    note(ax, y_coh, 0.0, -0.35, "coherent,\nmoved", "center", color=INK2)
    save(fig, out, "fig_geometry")


# ---------------------------------------------------------------------------------------------
# Figure: the five losses
# ---------------------------------------------------------------------------------------------

def loss_functions():
    import run_experiment as rx
    from reconlab.losses import (make_log_linex_loss, make_nonconvex_relative_loss, make_pinball_loss,
                                 make_quadratic_loss, make_step_relative_loss)
    # the relative losses with s_j = 1, i.e. as functions of the standardized arguments r / s_j, u / s_j
    return {
        "mse": make_quadratic_loss(),
        "pinball": make_pinball_loss(rx.PINBALL_ALPHA),
        "step": make_step_relative_loss(tau1=rx.STEP_BANDS[0], tau2=rx.STEP_BANDS[1], scale=1.0),
        "nonconvex": make_nonconvex_relative_loss(scale=1.0),
        "log_linex": make_log_linex_loss(a=rx.LOG_LINEX_A, scale=1.0),
    }


def fig_losses(data, out):
    fns = loss_functions()
    # what the optimal point forecast is, as a subtitle under each loss name
    notes = {
        "mse": "optimal forecast is the mean",
        "pinball": r"optimal forecast is the $\frac{2}{3}$-quantile",
        "step": r"zero loss within $s_j$ of the actual",
        "nonconvex": "non-convex, several local minima",
        "log_linex": "shortfalls cost more than surpluses",
    }
    # each loss is drawn against the argument it actually depends on: the error e = y - z (squared
    # error, pinball), the relative error r = (y - z) / |y| in units of the node scale s_j (step,
    # non-convex) or the log accuracy ratio u = log(y / z) in units of s_j (log-LINEX). The values come
    # from the loss functions of the experiments with s_j = 1, evaluated at y = 1 and the forecast z
    # that gives each argument value. Positive arguments are underforecasts in every panel.
    arg = {
        "mse": (r"error, $y - z$", (-1.5, 1.5), [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], lambda e: 1.0 - e),
        "pinball": (r"error, $y - z$", (-1.5, 1.5), [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], lambda e: 1.0 - e),
        "step": (r"standardized relative error, $r/s_j$", (-3, 3), [-3, -2, -1, 0, 1, 2, 3], lambda r: 1.0 - r),
        "nonconvex": (r"standardized relative error, $r/s_j$", (-2.5, 2.5), [-2, -1, 0, 1, 2], lambda r: 1.0 - r),
        "log_linex": (r"standardized log ratio, $u/s_j$", (-3, 2.2), [-3, -2, -1, 0, 1, 2], lambda u: np.exp(-u)),
    }
    ylims = {"mse": 2.3, "pinball": 1.2, "step": 1.2, "nonconvex": 1.6, "log_linex": 4.2}
    # three panels in the first row and two centered ones in the second
    fig = plt.figure(figsize=(FULL, 3.9))
    grid = fig.add_gridspec(2, 6, wspace=1.2, hspace=0.8)
    slots = [grid[0, 0:2], grid[0, 2:4], grid[0, 4:6], grid[1, 1:3], grid[1, 3:5]]
    axes = [fig.add_subplot(slot) for slot in slots]
    for ax, key in zip(axes, LOSSES):
        xlabel, (lo, hi), ticks, forecast = arg[key]
        x = np.linspace(lo, hi, 4001)
        v = np.asarray(fns[key](np.ones_like(x), forecast(x), reduce=False), dtype=float)
        ax.axvline(0.0, color=AXIS, lw=0.6, zorder=0)
        if key == "step":
            # a step function: horizontal pieces only, with thin dotted jumps
            jumps = np.flatnonzero(np.abs(np.diff(v)) > 1e-9)
            pieces = np.split(np.arange(x.size), jumps + 1)
            for k, idx in enumerate(pieces):
                ax.plot(x[idx], v[idx], color=LOSS_COLOR[key], lw=1.8, solid_capstyle="butt")
                if k > 0:
                    ax.plot([x[idx[0]]] * 2, [v[idx[0] - 1], v[idx[0]]], color=LOSS_COLOR[key], lw=0.7, ls=":")
            ax.set_yticks([0, 0.5, 1.0])
        else:
            ax.plot(x, v, color=LOSS_COLOR[key], lw=1.6)
        ax.set_xticks(ticks)
        ax.set_ylim(-0.06 if key == "step" else 0, ylims[key])
        ax.set_xlim(lo, hi)
        ax.set_title(LOSS_LABEL[key], loc="left", pad=13)
        ax.text(0.0, 1.03, notes[key], transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK2)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("loss")
    axes[3].set_ylabel("loss")
    save(fig, out, "fig_losses")


# ---------------------------------------------------------------------------------------------
# The Tourism training window of the first evaluation origin, as run_experiment.py fits it
# ---------------------------------------------------------------------------------------------

def tourism_setup(data, model="AutoETS"):
    import run_experiment as rx
    z = load(data, "tourism")
    w = int(z["warmup"])
    ids = list(z["unique_ids"])
    lv = list(z["node_level"])
    level_ids = {str(L): [u for u, l in zip(ids, lv) if l == L] for L in z["level_names"]}
    hierarchy = {"S": z["S"], "unique_ids": ids, "bottom_ids": level_ids["bottom"], "level_ids": level_ids,
                 "temporal": False}
    yh, yt = z[f"y_hat_{model}"], z["y_true"]
    return rx, hierarchy, yh[:w], yt[:w]


def mint_matrix(rx, hierarchy, yh, yt):
    return rx.extract_g_matrix(rx.fit_mint(hierarchy, yh, yt), hierarchy["S"])


def tourism_scale(data):
    """The node scales s_j of Tourism, as run_experiment.py computes them (seasonal naive, warmup)."""
    import run_experiment as rx
    z = load(data, "tourism")
    w = int(z["warmup"])
    return rx.relative_error_scale(z["y_true"][:w], z[f"y_hat_{rx.LOSS_SCALE_MODEL}"][:w])


def loss_config(rx, key, scale):
    names = {"mse": "mse", "pinball": f"pinball_{rx.PINBALL_ALPHA:.3f}", "step": "step_relative",
             "nonconvex": "nonconvex_relative", "log_linex": "log_linex"}
    return next(lc for lc in rx.make_loss_configs(scale) if lc["name"] == names[key])


# ---------------------------------------------------------------------------------------------
# Figure: Monte Carlo smoothing
# ---------------------------------------------------------------------------------------------

def fig_smoothing(data, out):
    from reconlab.losses import make_step_relative_loss

    # one element whose node scale is s = 0.1, so the bands are 0.1 and 0.2
    fn = make_step_relative_loss(tau1=1.0, tau2=2.0, scale=0.1)
    rng = np.random.default_rng(7)

    # y = 1, noise s.d. sigma, 16 fixed antithetic pairs, finite-difference step sigma / 4.
    # The reference is the closed form of the Gaussian smoothing of this loss at y = 1:
    # E loss(1, z + sigma e) = 1 - P(0.8 <= z' <= 1.2) / 2 - P(0.9 <= z' <= 1.1) / 2 with z' ~ N(z, sigma^2)
    sigma = 0.05
    zs = np.linspace(0.7, 1.3, 3001)
    raw = np.asarray(fn(np.ones_like(zs), zs, reduce=False))

    def band(lo, hi, z):
        return norm.cdf((hi - z) / sigma) - norm.cdf((lo - z) / sigma)

    def band_slope(lo, hi, z):
        return (norm.pdf((lo - z) / sigma) - norm.pdf((hi - z) / sigma)) / sigma

    exact = 1.0 - 0.5 * band(0.8, 1.2, zs) - 0.5 * band(0.9, 1.1, zs)
    exact_slope = -0.5 * band_slope(0.8, 1.2, zs) - 0.5 * band_slope(0.9, 1.1, zs)
    eps = rng.standard_normal(16)
    one = np.ones((1, 2 * eps.size))

    def mc(z):
        pts = np.concatenate([z + sigma * eps, z - sigma * eps])[None, :]
        return float(np.mean(fn(one, pts, reduce=False)))

    mc_vals = np.array([mc(z) for z in zs])
    h = 0.25 * sigma
    zd = np.linspace(0.72, 1.28, 500)
    fd = np.array([(mc(z + h) - mc(z - h)) / (2 * h) for z in zd])

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.15))
    ax = axes[0]
    ax.plot(zs, raw, color=INK2, lw=1.0, label="step loss")
    ax.plot(zs, mc_vals, color=C[1], lw=0.9, label="mean over 16 antithetic pairs")
    ax.plot(zs, exact, color=C[0], lw=1.4, label="Gaussian smoothing (exact)")
    ax.set_xlim(0.7, 1.3)
    ax.set_ylim(-0.03, 1.25)
    ax.set_xlabel(r"forecast $\tilde{y}$ (actual $y=1$)")
    ax.set_ylabel("loss")
    ax.legend(loc="upper center", fontsize=7.6, handlelength=1.2, borderaxespad=0.1, ncol=1)
    ax.set_title(r"(a) One element, $\sigma = 0.05$", loc="left")

    ax = axes[1]
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.plot(zs, exact_slope, color=C[0], lw=1.4, label="exact slope of the smoothed loss")
    ax.plot(zd, fd, color=C[1], lw=0.9, label=r"central difference, step $\sigma/4$")
    ax.set_xlim(0.7, 1.3)
    ax.set_ylim(-11, 11)
    ax.set_xlabel(r"forecast $\tilde{y}$")
    ax.set_ylabel("slope")
    ax.legend(loc="upper left", fontsize=7.6, handlelength=1.2, borderaxespad=0.1)
    ax.set_title("(b) Slope seen by the optimizer", loc="left")
    save(fig, out, "fig_smoothing")


# ---------------------------------------------------------------------------------------------
# Figure: identified input directions
# ---------------------------------------------------------------------------------------------

def generalized_spectrum(y_hat, Q):
    """mu_j / mu_1 of (Q^T C Q) v = mu (Q^T diag(C) Q) v, as input_coordinates computes them."""
    C_ = y_hat.T @ y_hat / len(y_hat)
    ms = np.maximum(np.diag(C_).copy(), 1e-12 * np.max(np.diag(C_)))
    A = Q.T @ C_ @ Q
    B = (Q.T * ms) @ Q
    L_inv = np.linalg.inv(np.linalg.cholesky((B + B.T) / 2))
    ev = np.sort(np.linalg.eigvalsh(L_inv @ ((A + A.T) / 2) @ L_inv.T))[::-1]
    return ev / ev[0]


def fig_spectra(data, out):
    import run_experiment as rx
    floor = 1e-17
    sets = []
    for key, label in [("tourism", "Tourism"), ("favorita", "Favorita"), ("m5", "M5")]:
        z = load(data, key)
        sets.append((label, z["S"], [z["y_hat_AutoETS"][:int(z["warmup"])]]))
    z = load(data, "m4")
    sets.append(("M4 (150 series)", z["S"],
                 [z[f"{sid}__y_hat_AutoETS"][:int(z[f"{sid}__warmup"])] for sid in z["series_ids"]]))

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6), sharey=True)
    for ax, (family, title) in zip(axes, [("ALR", r"(a) ALR inputs $\mathbf{N}^{\top}\hat{\mathbf{y}}$ (dimension $n-m$)"),
                                          ("UALR", r"(b) UALR inputs $\hat{\mathbf{y}}$ (dimension $n$)")]):
        ax.axhspan(floor, rx.RECONCILER_SETTINGS["input_rtol"], color=FILL_NEUTRAL, lw=0, zorder=0)
        ax.axhline(rx.RECONCILER_SETTINGS["input_rtol"], color=INK2, lw=0.8, zorder=1)
        for i, (label, S, mats) in enumerate(sets):
            Q = null_space(S.T) if family == "ALR" else np.eye(S.shape[0])
            specs = np.array([np.maximum(generalized_spectrum(m, Q), floor) for m in mats])
            j = np.arange(1, specs.shape[1] + 1)
            if len(mats) > 1:
                lo, mid, hi = np.quantile(specs, [0.1, 0.5, 0.9], axis=0)
                ax.fill_between(j, lo, hi, color=C[i], alpha=0.15, lw=0)
                spec = mid
            else:
                spec = specs[0]
            kept = int(np.sum(spec >= rx.RECONCILER_SETTINGS["input_rtol"]))
            ax.plot(j, spec, color=C[i], lw=1.2, marker="o", ms=2.6, mec="white", mew=0.4,
                    label=f"{label}, {kept} of {len(spec)} kept")
        ax.set_yscale("log")
        ax.set_ylim(floor / 3, 3)
        ax.set_xlabel(r"input direction $j$ (by decreasing $\mu_j$)")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower left" if family == "ALR" else "lower right", fontsize=7.6, handlelength=1.4,
                  borderaxespad=0.3)
        ax.text(ax.get_xlim()[1] - 0.3, rx.RECONCILER_SETTINGS["input_rtol"] * 2.2, r"cut-off $\mu_j/\mu_1 = 10^{-4}$", ha="right",
                va="bottom", fontsize=7.6, color=INK2)
    axes[0].set_ylabel(r"$\mu_j / \mu_1$")
    axes[0].set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    save(fig, out, "fig_spectra")


# ---------------------------------------------------------------------------------------------
# Figure: shrinkage intensities and the quadratic-loss check
# ---------------------------------------------------------------------------------------------

def mint_closed_form(S, W):
    Wi = np.linalg.inv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def shrinkage_check(data, more_draws=(128, 512)):
    """The check of Section 5.5 (Figure fig_shrinkage b), also quoted by paper_numbers.py.

    Unanchored ALR fitted to the squared error on Tourism (AutoETS, training window of the first evaluation
    origin), without early stopping and from the MinT start only, with and without shrinkage noise, against
    the closed-form MinT matrix for the uncentered error matrix and for its shrinkage (Proposition 3).
    Returns the closed-form matrices and the fitted ones (keyed by shrinkage noise on / off) and the relative
    Frobenius distances keyed by (shrinkage noise, J), J being the number of antithetic pairs; the fits with
    shrinkage noise are repeated with mc_samples in more_draws (J = mc_samples / 2).
    """
    from reconlab.reconciliation.arbitrary_loss import ArbitraryLossReconciler, shrinkage_intensity

    rx, hier, yh, yt = tourism_setup(data)
    S = hier["S"]
    G_mint = mint_matrix(rx, hier, yh, yt)
    E = yh - yt
    W_raw = E.T @ E / len(E)
    lam = min(shrinkage_intensity(E), 0.99)
    W_shr = (1 - lam) * W_raw + lam * np.diag(np.diag(W_raw))
    targets = {True: mint_closed_form(S, W_shr), False: mint_closed_form(S, W_raw)}

    def fit(**kw):
        rec = ArbitraryLossReconciler(S, make_quadratic(),
                                      **dict(rx.reconciler_kwargs(True), early_stopping=False, n_starts=1, **kw))
        rec.fit(yh, yt, params0=rec.map_g_to_params(G_mint))
        return rec.G_

    def rel(G, target):
        return float(np.linalg.norm(G - target) / np.linalg.norm(target))

    J = rx.RECONCILER_SETTINGS["mc_samples"] // 2
    fits = {shrink: fit(shrinkage_noise=shrink) for shrink in (True, False)}
    dist = {(shrink, J): rel(fits[shrink], targets[shrink]) for shrink in (True, False)}
    for mc in more_draws:
        dist[(True, mc // 2)] = rel(fit(mc_samples=mc), targets[True])
    return targets, fits, dist


def fig_shrinkage(data, out):
    from reconlab.reconciliation.arbitrary_loss import shrinkage_intensity

    # (a) the Schafer-Strimmer intensity of the training errors at the first evaluation origin
    rows = []
    for key, label in [("tourism", "Tourism"), ("favorita", "Favorita"), ("m5", "M5")]:
        z = load(data, key)
        w = int(z["warmup"])
        rows.append((label, {m: [shrinkage_intensity(z[f"y_hat_{m}"][:w] - z["y_true"][:w])] for m in MODELS}))
    z = load(data, "m4")
    rows.append(("M4", {m: [shrinkage_intensity(z[f"{s}__y_hat_{m}"][:int(z[f"{s}__warmup"])]
                                                - z[f"{s}__y_true"][:int(z[f"{s}__warmup"])]) for s in z["series_ids"]]
                        for m in MODELS}))

    # (b) unanchored ALR fitted to the squared error without early stopping, with and without shrinkage noise
    targets, fits, dist = shrinkage_check(data)
    for (shrink, J), d in dist.items():
        print(f"  shrinkage_noise={shrink}, J={J}: rel. Frobenius distance to the closed form {d:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.7), width_ratios=[1.0, 1.15])
    ax = axes[0]
    markers = {"SeasonalNaive": "s", "AutoARIMA": "o", "AutoETS": "^"}
    for r, (label, vals) in enumerate(rows):
        for k, m in enumerate(MODELS):
            v = np.asarray(vals[m])
            yv = r + (k - 1) * 0.22
            if v.size > 1:
                lo, mid, hi = np.quantile(v, [0.1, 0.5, 0.9])
                ax.plot([lo, hi], [yv, yv], color=INK2, lw=0.8)
                v = np.array([mid])
            ax.scatter(v, [yv], s=16, marker=markers[m], color=INK2, edgecolors="white", linewidths=0.4,
                       label=MODEL_LABEL[m] if r == 0 else None, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.004, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"shrinkage intensity $\lambda$ (log scale)")
    ax.legend(loc="upper left", fontsize=7.6, handletextpad=0.2, borderaxespad=0.3)
    ax.set_title(r"(a) Sch$\mathrm{\ddot{a}}$fer-Strimmer intensity of the base errors", loc="left")

    ax = axes[1]
    lim = max(np.abs(targets[True]).max(), np.abs(targets[False]).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.6, zorder=0)
    ax.scatter(targets[False].ravel(), fits[False].ravel(), s=7, color=C[1], alpha=0.75, lw=0,
               label="no noise:\nMinT, unshrunk")
    ax.scatter(targets[True].ravel(), fits[True].ravel(), s=7, color=C[0], alpha=0.75, lw=0,
               label="shrinkage noise:\nMinT, shrunk")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"entry of the closed-form MinT matrix $\mathbf{G}$")
    ax.set_ylabel(r"entry of the fitted ALR matrix")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.6, handletextpad=0.3,
              markerscale=1.6, labelspacing=1.0)
    ax.set_title("(b) ALR fitted to the squared error (Tourism)", loc="left")
    save(fig, out, "fig_shrinkage")


def make_quadratic():
    from reconlab.losses import make_quadratic_loss
    return make_quadratic_loss()


# ---------------------------------------------------------------------------------------------
# Figure: early stopping of the optimizer runs
# ---------------------------------------------------------------------------------------------

def early_stopping_traces(rx, hier, yh, yt, cls, loss_key, scale):
    import reconlab.reconciliation.arbitrary_loss as al
    records = []
    base_es = al._EarlyStopping

    class Recording(base_es):
        def __init__(self, objective, y_hat, y_true, theta0, patience, rtol):
            super().__init__(objective, y_hat, y_true, theta0, patience, rtol)
            self.obj = objective
            self.trace = [(0, objective.value(np.asarray(theta0)), self.best_value)]
            records.append(self)

        def __call__(self, theta):
            self.trace.append((self.iteration + 1, self.obj.value(np.asarray(theta)), self.value(theta)))
            return super().__call__(theta)

    lc = loss_config(rx, loss_key, scale)
    G_mint = mint_matrix(rx, hier, yh, yt)
    al._EarlyStopping = Recording
    try:
        rec = cls(hier["S"], lc["objective_fn"], **rx.reconciler_kwargs(lc["separable"]))
        rec.fit(yh, yt, params0=rec.map_g_to_params(G_mint))
    finally:
        al._EarlyStopping = base_es
    n_val = int(np.floor(rx.RECONCILER_SETTINGS["early_stopping_fraction"] * len(yh)))
    held_base = lc["objective_fn"](yt[-n_val:], yh[-n_val:])
    chosen = rec.fit_result_.start_index
    return records, held_base, chosen, rec.fit_result_


def fig_early_stopping(data, out):
    from reconlab.reconciliation.unconstrained_arbitrary_loss import UnconstrainedArbitraryLossReconciler
    rx, hier, yh, yt = tourism_setup(data)
    keys = ["mse", "log_linex"]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 3.4), sharex="col", height_ratios=[1, 1])
    for col, key in enumerate(keys):
        records, held_base, chosen, res = early_stopping_traces(rx, hier, yh, yt, UnconstrainedArbitraryLossReconciler, key,
                                                                tourism_scale(data))
        print(f"  UALR {key}: best iteration {res.best_iteration}, starts {[len(r.trace) - 1 for r in records]}, "
              f"chosen start {chosen}; {res.message}")
        for k, r in enumerate(records):
            it, train, held = (np.array(v) for v in zip(*r.trace))
            emphasis = k == chosen
            color = C[1] if emphasis else MUTED
            kw = dict(color=color, lw=1.3 if emphasis else 0.7, alpha=1.0 if emphasis else 0.7, zorder=3 if emphasis else 2)
            axes[0, col].plot(it, train, **kw)
            axes[1, col].plot(it, held / held_base, **kw)
            if emphasis:
                b = r.best_iteration
                axes[1, col].scatter([b], [r.best_value / held_base], s=22, color=C[1], edgecolors="white",
                                     linewidths=0.7, zorder=5)
                axes[1, col].annotate(f"kept iteration {b}", (b, r.best_value / held_base), xytext=(5, 6),
                                      textcoords="offset points", fontsize=7.6, color=INK2)
                axes[1, col].axvspan(b, it[-1], color=FILL_NEUTRAL, lw=0, zorder=0)
        if key == "log_linex":
            # random starts can push small nodes far below their actuals, where the loss is exponential
            for row in (0, 1):
                axes[row, col].set_yscale("log")
        axes[0, col].set_title(f"({'ab'[col]}) UALR, {LOSS_LABEL[key].lower() if key == 'mse' else LOSS_LABEL[key]}"
                               + (" (log scale)" if key == "log_linex" else ""), loc="left")
        axes[1, col].set_xlabel("L-BFGS-B iteration")
    axes[0, 0].set_ylabel("training objective")
    axes[1, 0].set_ylabel("held-out loss / base")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C[1], lw=1.3, label="selected start"),
               Line2D([], [], color=MUTED, lw=0.7, label="other starts")]
    axes[0, 1].legend(handles=handles, loc="upper right", fontsize=7.6)
    save(fig, out, "fig_early_stopping")


# ---------------------------------------------------------------------------------------------
# Figure: validation loss along the alpha grid
# ---------------------------------------------------------------------------------------------

def fig_alpha(data, out):
    from joblib import Parallel, delayed
    from reconlab.reconciliation.arbitrary_loss import ArbitraryLossReconciler
    from reconlab.reconciliation.unconstrained_arbitrary_loss import UnconstrainedArbitraryLossReconciler
    rx, hier, yh, yt = tourism_setup(data)
    S = hier["S"]
    T = len(yh)
    val = max(1, T // 4)
    fit_hat, fit_true, val_hat, val_true = yh[:-val], yt[:-val], yh[-val:], yt[-val:]
    g_anchor = mint_matrix(rx, hier, fit_hat, fit_true)
    classes = {"ALR anchored": ArbitraryLossReconciler, "UALR anchored": UnconstrainedArbitraryLossReconciler}
    tasks, keys = [], []
    for key in LOSSES:
        lc = loss_config(rx, key, tourism_scale(data))
        for name, cls in classes.items():
            for a in rx.ALPHA_GRID:
                keys.append((key, name, a))
                tasks.append({"reconciler_cls": cls, "S": S, "objective_fn": lc["objective_fn"],
                              "reconciler_kwargs": rx.reconciler_kwargs(lc["separable"]), "G_anchor": g_anchor,
                              "alpha": a, "fit_hat": fit_hat, "fit_true": fit_true, "val_hat": val_hat,
                              "val_true": val_true})
    vals = Parallel(n_jobs=-1, prefer="processes")(delayed(rx.alpha_validation_task)(t) for t in tasks)
    res = dict(zip(keys, vals))

    grid = rx.ALPHA_GRID
    x = np.arange(len(grid))
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9))
    axes = axes.ravel()
    for ax, key in zip(axes, LOSSES):
        ax.axhline(1.0, color=AXIS, lw=0.6, zorder=0)
        for i, name in enumerate(classes):
            v = np.array([res[(key, name, a)] for a in grid])
            rel = v / v[0]
            sel = int(np.argmin(v))  # first minimum, as select_alphas
            color = C[0] if i == 0 else C[1]
            ax.plot(x, rel, color=color, lw=1.2, marker="o", ms=2.6, mec="white", mew=0.4, label=name)
            ax.scatter([x[sel]], [rel[sel]], s=34, facecolors="none", edgecolors=color, linewidths=1.0, zorder=5)
            print(f"  {key:9s} {name:13s} selected alpha={grid[sel]} rel={rel[sel]:.3f} unanchored={rel[-1]:.3f}")
        ax.set_title(LOSS_LABEL[key], loc="left")
        ax.set_xticks([0, 2, 4, 6, 9])
        ax.set_xticklabels(["0", "0.1", "0.5", "0.9", "1"])
        ax.set_xlabel(r"weight $\alpha$ (grid position)")
    axes[0].set_ylabel("validation loss / MinT")
    axes[3].set_ylabel("validation loss / MinT")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(mpl.lines.Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=INK2))
    labels.append("selected weight")
    axes[5].set_axis_off()
    axes[5].legend(handles, labels, loc="center", fontsize=8.5, handlelength=1.8, frameon=False)
    save(fig, out, "fig_alpha")


# ---------------------------------------------------------------------------------------------
# Figure: the shift that UALR learns (Tourism, evaluation origins)
# ---------------------------------------------------------------------------------------------

BIAS_METHODS = ["arbitrary_loss", "unconstrained_arbitrary_loss", "unconstrained_arbitrary_loss_anchor_mint"]


def tourism_rolling_fits(data, models=("AutoARIMA", "AutoETS")):
    """Every refit of the Tourism evaluation period, as run_experiment.py makes them.

    Returns per model the MinT forecasts and, per loss and method, the reconciled forecasts of every
    evaluation origin and the fitted matrices G of every refit. The weights alpha are selected with
    run_experiment.select_alphas on the training window of the first evaluation origin.
    """
    from joblib import Parallel, delayed
    import run_experiment as rx
    z = load(data, "tourism")
    w = int(z["warmup"])
    ids, lv = list(z["unique_ids"]), list(z["node_level"])
    level_ids = {str(L): [u for u, l in zip(ids, lv) if l == L] for L in z["level_names"]}
    S = z["S"]
    hier = {"S": S, "unique_ids": ids, "bottom_ids": level_ids["bottom"], "level_ids": level_ids, "temporal": False}
    yt = z["y_true"]
    N = len(yt)
    loss_configs = rx.make_loss_configs(tourism_scale(data))
    refits = list(range(w, N, rx.RECONCILE_EVERY))
    out = {}
    for model in models:
        yh = z[f"y_hat_{model}"]
        alphas = rx.select_alphas(hier, yh[:w], yt[:w], loss_configs)
        mint, tasks, keys = {}, [], []
        for i in refits:
            rec = rx.fit_mint(hier, yh[:i], yt[:i])
            g_anchor = rx.extract_g_matrix(rec, S)
            test = list(range(i, min(i + rx.RECONCILE_EVERY, N)))
            for t in test:
                mint[t] = np.asarray(rec.reconcile(yh[t][None, :])).ravel()
            for lc in loss_configs:
                for method in BIAS_METHODS:
                    anchored = method in rx.ANCHORED_METHOD_CLASSES
                    tasks.append({"S": S, "objective_fn": lc["objective_fn"],
                                  "reconciler_kwargs": rx.reconciler_kwargs(lc["separable"]),
                                  "alpha": alphas.get((lc["name"], method), 1.0) if anchored else 1.0,
                                  "G_anchor": g_anchor, "y_hat_train": yh[:i], "y_true_train": yt[:i],
                                  "test_hats": [yh[t][None, :] for t in test], "loss_name": lc["name"],
                                  "method": method, "use_anchor": anchored})
                    keys.append((lc["name"], method, test))
        print(f"  {model}: {len(tasks)} fits, alphas " + ", ".join(f"{k[0]}/{k[1][:5]}={v}" for k, v in alphas.items()))
        res = Parallel(n_jobs=-1, prefer="processes")(delayed(rx.fit_arbitrary_task)(t) for t in tasks)
        fits = {}
        for (loss, method, test), r in zip(keys, res):
            f = fits.setdefault((loss, method), {"pred": {}, "G": []})
            f["G"].append((test, r["fit_result"].G))
            for t, p in zip(test, r["preds"]):
                f["pred"][t] = np.asarray(p).ravel()
        out[model] = {"mint": mint, "fits": fits, "y_hat": yh}
    return S, np.array(lv), yt, list(range(w, N)), out


BIAS_LEVELS = [("total", "Total"), ("state", "States"), ("bottom", "Zones")]


def bias_shifts(S, lv, fits):
    """Median log ratio (in %) of the forecasts of UALR to those of MinT, and of the projection K^{-1} G of
    Proposition 2 to those of MinT, per loss and level, over the refits of tourism_rolling_fits (panel c of
    Figure fig_bias, also quoted by paper_numbers.py). Returns {(loss key, level): (UALR, projection)}."""
    out = {}
    for loss in LOSSES:
        name = loss_name(loss)
        full = {L: [] for L, _ in BIAS_LEVELS}
        proj = {L: [] for L, _ in BIAS_LEVELS}
        for model, f in fits.items():
            for test, G in f["fits"][(name, "unconstrained_arbitrary_loss")]["G"]:
                GP = np.linalg.solve(G @ S, G)  # the projection of Proposition 2, K^{-1} G
                for t in test:
                    yh, mi = f["y_hat"][t], f["mint"][t]
                    for L, _ in BIAS_LEVELS:
                        k = lv == L
                        full[L].append(np.log(np.maximum(S @ G @ yh, 1e-8)[k] / mi[k]))
                        proj[L].append(np.log(np.maximum(S @ GP @ yh, 1e-8)[k] / mi[k]))
        for L, _ in BIAS_LEVELS:
            out[(loss, L)] = (100 * float(np.median(np.concatenate(full[L]))),
                              100 * float(np.median(np.concatenate(proj[L]))))
    return out


def fig_bias(data, out):
    S, lv, yt, evals, fits = tourism_rolling_fits(data)
    levels = [("total", "Total"), ("state", "States"), ("bottom", "Zones")]
    keys = {"pinball": "pinball_0.667", "log_linex": "log_linex"}
    Y = np.array([yt[t] for t in evals])

    def stack(model, loss, method):
        f = fits[model]
        if method == "mint":
            return np.array([f["mint"][t] for t in evals])
        return np.array([f["fits"][(loss, method)]["pred"][t] for t in evals])

    def coverage(loss, method):
        P = np.vstack([stack(m, loss, method) for m in fits])
        Yy = np.vstack([Y for _ in fits])
        return [float((Yy[:, lv == L] <= P[:, lv == L]).mean()) for L, _ in levels]

    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35), width_ratios=[1, 1, 1.45])
    styles = [("mint", "MinT", INK2, "o", "-"), ("arbitrary_loss", "ALR", C[0], "s", "-"),
              ("unconstrained_arbitrary_loss", "UALR", C[1], "D", "-"),
              ("unconstrained_arbitrary_loss_anchor_mint", "UALR anchored", C[1], "D", "--")]
    x = np.arange(len(levels))
    for ax, (key, title) in zip(axes[:2], [("pinball", "(a) Pinball, coverage"), ("log_linex", "(b) Log-LINEX, coverage")]):
        if key == "pinball":
            ax.axhline(2 / 3, color=AXIS, lw=0.8, ls=":", zorder=0)
            ax.text(2.18, 2 / 3 + 0.012, r"$\tau=2/3$", ha="right", va="bottom", fontsize=7.6, color=INK2)
        for method, label, color, marker, ls in styles:
            cov = coverage(keys[key], method)
            hollow = ls == "--"
            ax.plot(x, cov, color=color, ls=ls, lw=1.1, marker=marker, ms=4.2, mec=color,
                    mfc="white" if hollow else color, mew=0.9, label=label)
            print(f"  coverage {key:9s} {label:13s} " + " ".join(f"{c:.3f}" for c in cov))
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in levels])
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(0.0, 0.85)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(r"share of actual values $y\leq\tilde y$")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncol=2, fontsize=7.4, handlelength=1.8,
                   columnspacing=0.8, borderaxespad=0.2)

    # (c) shift of UALR against MinT, and the part of it that is not due to the bottom-level map K
    ax = axes[2]
    ax.axhline(0.0, color=AXIS, lw=0.6, zorder=0)
    markers = {"total": "o", "state": "s", "bottom": "^"}
    offsets = {"total": -0.2, "state": 0.0, "bottom": 0.2}
    shifts = bias_shifts(S, lv, fits)
    for xi, loss in enumerate(LOSSES):
        for L, lname in levels:
            a, b = shifts[(loss, L)]
            ax.scatter([xi + offsets[L]], [a], marker=markers[L], s=20, color=C[1], zorder=4)
            ax.scatter([xi + offsets[L]], [b], marker=markers[L], s=20, facecolors="white", edgecolors=MUTED,
                       linewidths=0.8, zorder=3)
            print(f"  shift {loss:9s} {lname:6s} UALR {a:6.2f}%  projection {b:6.2f}%")
    ax.set_xticks(range(len(LOSSES)))
    ax.set_xticklabels(["Squared\nerror", "Pinball", "Step", "Non-\nconvex", "Log-\nLINEX"])
    ax.set_ylabel(r"median of $\log(\tilde y/\tilde y_{\mathrm{MinT}})$ (%)")
    ax.set_title("(c) Shift of UALR against MinT", loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker=markers[L], ms=4.5, color=C[1], label=f"UALR, {n.lower()}")
               for L, n in levels]
    handles.append(Line2D([], [], ls="none", marker="s", ms=4.5, mfc="white", mec=MUTED, mew=0.8,
                          label=r"projection $\mathbf{K}^{-1}\mathbf{G}$"))
    ax.legend(handles=handles, loc="upper left", fontsize=7.2, handletextpad=0.3, borderaxespad=0.2)
    save(fig, out, "fig_bias")


def loss_name(key):
    return {"mse": "mse", "pinball": "pinball_0.667", "step": "step_relative", "nonconvex": "nonconvex_relative",
            "log_linex": "log_linex"}[key]


# ---------------------------------------------------------------------------------------------
# Figure: the rolling-origin protocol
# ---------------------------------------------------------------------------------------------

def fig_protocol(data, out):
    # read from the top down: every row splits a set of the row above, on one common time axis; boxes are drawn
    # like those of fig_hierarchies, and warm-up and evaluation origins are coloured as in fig_datasets
    fig, ax = plt.subplots(figsize=(FULL, 3.25))
    ax.set_axis_off()
    init, warm, n_eval, every = 22, 80, 20, 5
    n = init + warm + n_eval
    first = init + warm          # the first evaluation origin
    w = 1.0 / n
    h = 0.4
    held_col, val_col, rec_col = C[2], C[6], C[1]
    styles = {"neutral": (FILL_NEUTRAL, AXIS), "eval": (BLUE_RAMP[0], C[0]), "held": (_tint(held_col, 0.22), held_col),
              "val": (_tint(val_col, 0.22), val_col), "rec": (_tint(rec_col, 0.45), rec_col)}

    def bar(y, lo, hi, style, text=None):
        fc, ec = styles[style]
        ax.add_patch(FancyBboxPatch((lo * w + 0.002, y), (hi - lo) * w - 0.004, h,
                                    boxstyle="round,pad=0,rounding_size=0.006", fc=fc, ec=ec, lw=0.7, zorder=3))
        if text:
            ax.text((lo + hi) * w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=INK, zorder=4)

    def cells(y, lo, hi, color):
        # thin lines between single origins, thicker ones between the blocks of one fit each
        for k in range(lo + 1, hi):
            thick = (k - first) % every == 0
            ax.plot([k * w, k * w], [y, y + h], color=color, lw=0.8 if thick else 0.3, zorder=4)

    def note(y, text):
        ax.text(n * w + 0.012, y + h / 2, text, ha="left", va="center", fontsize=7.6, color=INK2, linespacing=1.1)

    def held_out(lo, hi):
        # the first of the most recent quarter of the origins lo to hi
        return hi - (hi - lo) // 4

    ys = {"series": 5.05, "origins": 4.25, "sel": 3.35, "fit1": 2.7, "fit2": 2.05, "last": 0.85}
    # a series: the initial history and the forecast origins
    bar(ys["series"], 0, init, "neutral", "initial history")
    bar(ys["series"], init, n, "neutral", "forecast origins")
    note(ys["series"], "the base models use all\nobservations before each origin")
    # the forecast origins: warm-up and evaluation, the evaluation origins in blocks of one fit each
    bar(ys["origins"], init, first, "neutral", "warm-up origins (first 80%)")
    bar(ys["origins"], first, n, "eval")
    ax.text((first + n) * w / 2, ys["origins"] + h + 0.05, "evaluation origins (last 20%)", ha="center", va="bottom",
            fontsize=7.6, color=INK)
    cells(ys["origins"], first, n, C[0])
    note(ys["origins"], f"one fit for every block\nof {every} evaluation origins")
    # once: the warm-up origins split into fit rows and validation rows
    cut = held_out(init, first)
    bar(ys["sel"], init, cut, "neutral", "fit rows")
    bar(ys["sel"], cut, first, "val", "validation rows")
    note(ys["sel"], r"selects $\alpha$ and the settings of QOpt" + "\nfor all evaluation origins")
    # the fits: an expanding training window of all earlier origins, then the block that the fit reconciles
    for key, t in [("fit1", first), ("fit2", first + every), ("last", n - every)]:
        cut = held_out(init, t)
        bar(ys[key], init, cut, "neutral", "fit rows")
        bar(ys[key], cut, t, "held", "held-out rows")
        bar(ys[key], t, t + every, "rec")
        cells(ys[key], t, t + every, rec_col)
        ax.plot([t * w, t * w], [ys[key] + h, ys["origins"]], color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
    note(ys["fit1"], "training window: the warm-up origins")
    note(ys["fit2"], "training window: all earlier origins")
    note(ys["last"], "reconciles the last block")
    labels = {"series": "Series", "origins": "Forecast origins", "sel": "Selection (once)",
              "fit1": "First fit", "fit2": "Second fit", "last": "Last fit"}
    for k, y in ys.items():
        ax.text(-0.012, y + h / 2, labels[k], ha="right", va="center", fontsize=8, color=INK)
    # the fits between the second and the last one
    y_dots = (ys["fit2"] + ys["last"] + h) / 2
    for x in (-0.06, (init + first) * w / 2, n * w + 0.05):
        ax.plot([x] * 3, y_dots + np.array([-0.15, 0.0, 0.15]), ls="none", marker="o", ms=1.6, color=INK2)
    # key of the colours of the fits
    keys = [("neutral", "fit rows"), ("held", "held-out rows (early stopping)"),
            ("val", r"validation rows (selection of $\alpha$)"), ("rec", "origins reconciled by the fit")]
    x = 0.0
    for style, text in keys:
        fc, ec = styles[style]
        ax.add_patch(FancyBboxPatch((x, 0.12), 0.022, 0.2, boxstyle="round,pad=0,rounding_size=0.004",
                                    fc=fc, ec=ec, lw=0.7))
        label = ax.text(x + 0.03, 0.22, text, ha="left", va="center", fontsize=7.6, color=INK2)
        fig.canvas.draw()
        bb = label.get_window_extent().transformed(ax.transData.inverted())
        x = bb.x1 + 0.035
    ax.set_xlim(-0.13, 1.255)
    ax.set_ylim(0.05, 5.55)
    save(fig, out, "fig_protocol")


# ---------------------------------------------------------------------------------------------
# Figure: the datasets
# ---------------------------------------------------------------------------------------------

def fig_datasets(data, out):
    import pandas as pd
    specs = [("tourism", "(a) Tourism, monthly visitor nights, $1+7+27$ nodes"),
             ("favorita", "(b) Favorita, daily unit sales, $1+4+22$ nodes"),
             ("m5", "(c) M5, daily unit sales, $1+3+10+30$ nodes")]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 3.5))
    for ax, (key, title) in zip(axes.ravel(), specs):
        z = load(data, key)
        dates = pd.to_datetime(z["series_dates"])
        total = z["series"][:, 0]
        od = pd.to_datetime(z["origin_dates"])
        w = int(z["warmup"])
        ax.axvspan(od[0], od[w - 1], color=FILL_NEUTRAL, lw=0, zorder=0)
        ax.axvspan(od[w], od[-1], color=BLUE_RAMP[0], lw=0, zorder=0)
        ax.plot(dates, total / 1e3, color=INK, lw=0.6 if key != "tourism" else 1.0)
        ax.set_title(title, loc="left")
        ax.set_ylabel(r"total ($\times 10^3$)")
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y" if key != "favorita" else "%b %Y"))
        if key == "favorita":
            ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[1, 7]))
    z = load(data, "m4")
    rng = np.random.default_rng(1)
    sid = sorted(z["series_ids"])[int(rng.integers(len(z["series_ids"])))]
    dom = dict(zip(z["series_ids"], z["domains"]))[sid]
    ax = axes[1, 1]
    y = z[f"{sid}__series"]
    n_or = z[f"{sid}__y_true"].shape[0]
    w = int(z[f"{sid}__warmup"])
    origins = 140 + 14 * np.arange(n_or)
    ax.axvspan(origins[0], origins[w - 1], color=FILL_NEUTRAL, lw=0, zorder=0)
    ax.axvspan(origins[w], origins[-1] + 14, color=BLUE_RAMP[0], lw=0, zorder=0)
    ax.plot(np.arange(len(y)), y / 1e3, color=INK, lw=0.6)
    ax.set_title(f"(d) M4 Daily, series {sid} ({dom}), $1+2+14$ nodes", loc="left")
    ax.set_xlabel("day")
    ax.set_ylabel(r"value ($\times 10^3$)")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    # upper right, where this series stays far below the top of the axis (upper left crosses its peak)
    # on a white box with edged swatches, since it sits on the shaded periods
    axes[1, 1].legend(handles=[Patch(facecolor=FILL_NEUTRAL, edgecolor=AXIS, lw=0.5, label="warm-up origins"),
                               Patch(facecolor=BLUE_RAMP[0], edgecolor=AXIS, lw=0.5, label="evaluation origins")],
                      loc="upper right", fontsize=7.6, borderaxespad=0.3, frameon=True, facecolor="white",
                      edgecolor="none", framealpha=1.0)
    save(fig, out, "fig_datasets")


FIGURES = {
    "hierarchies": fig_hierarchies,
    "geometry": fig_geometry,
    "losses": fig_losses,
    "smoothing": fig_smoothing,
    "spectra": fig_spectra,
    "shrinkage": fig_shrinkage,
    "early_stopping": fig_early_stopping,
    "alpha": fig_alpha,
    "bias": fig_bias,
    "protocol": fig_protocol,
    "datasets": fig_datasets,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", default=list(FIGURES))
    ap.add_argument("--data", type=Path, default=ROOT / "outputs" / "figure_data")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures")
    ap.add_argument("--png", action="store_true", help="also write PNG previews to OUT/png")
    a = ap.parse_args()
    if a.png:
        (a.out / "png").mkdir(parents=True, exist_ok=True)
    for name in a.figures:
        print(f"figure {name}")
        FIGURES[name](a.data, a.out)


if __name__ == "__main__":
    main()
