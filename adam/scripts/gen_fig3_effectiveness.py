"""Paired policy comparisons, question-level transitions and break-even rates."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

VIVID_ROOT = Path(__file__).resolve().parent
SUB_ROOT = Path(__file__).resolve().parents[1]
os.chdir(VIVID_ROOT)
sys.path.insert(0, str(VIVID_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

from _utils.plot_utils import PALETTE, COLORS, _lighten
from _utils.result_colors import ROSE, finish_result_labels, setup_result_colors
from figures.adma_data import (
    ADMA,
    DOMAINS,
    PRINT_WIDTH_IN,
    RULE,
    SINGLE,
    apply_large_typography,
    count_pairs,
    exact_mcnemar_p,
    fmt_signed,
    load_all_data,
    outcomes,
    panel_title,
    question_rates,
    sig_stars,
    verify_font_and_layout,
)

DISPLAY_TASKS = ("CaseHOLD", "FinQA", "MMBench", "MMStar")


def _fmt_half_up(val: float, decimals: int = 1) -> str:
    scale = 10 ** decimals
    r = math.copysign(math.floor(abs(val) * scale + 0.5 + 1e-12) / scale, val)
    if abs(r) < 1e-12:
        r = 0.0
    return f"{r:.{decimals}f}"


def _draw_domain_bars(ax, primary, tag, adma_color, letter, title):
    x = np.array([0.0, 1.14, 2.28, 3.42, 4.68])
    width = 0.30
    methods = (SINGLE, RULE, ADMA)
    colors = (_lighten(PALETTE[5], 0.14), _lighten(PALETTE[3], 0.16), adma_color)
    edges = (PALETTE[5], PALETTE[3], COLORS["dark"])
    groups = {arm: [outcomes(primary, tag, dom, arm) for dom in DOMAINS] for arm in methods}
    for values in groups.values():
        values.append(np.concatenate(values))

    ax.axvspan(x[-1] - 0.51, x[-1] + 0.51, color=_lighten(adma_color, 0.88), zorder=0)
    for arm, offset, fill, edge in zip(methods, (-width, 0, width), colors, edges):
        rates = [100 * values.mean() for values in groups[arm]]
        ax.bar(x + offset, rates, width=width * 0.92, color=fill, edgecolor=edge,
               linewidth=0.75, zorder=3)
        for xpos, rate in zip(x + offset, rates):
            ax.text(xpos, rate - 3, _fmt_half_up(rate), ha="center", va="top",
                    fontsize=8.5, color=COLORS["dark"], zorder=4)

    # Put all contrasts on their own row, clear of the bars and grid.
    for xpos, full, fixed in zip(x, groups[ADMA], groups[RULE]):
        wins, losses = count_pairs(full, fixed)
        stars = sig_stars(exact_mcnemar_p(wins, losses))
        difference = fmt_signed(100 * (full - fixed).mean(), 1)
        ax.text(xpos, 1.02, f"{difference}{stars}  ({wins}/{losses})",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=COLORS["dark"], fontsize=8.5)

    ax.set_xticks(x, [*DISPLAY_TASKS, "Overall"])
    ax.set_xlim(-0.56, 5.24)
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.55, zorder=0)
    panel_title(ax, letter, title, fontsize=10, pad=17)


def _bezier_ribbon(ax, x0: float, x1: float, y0_b: float, y0_t: float, y1_b: float, y1_t: float,
                   color: str, alpha: float = 0.45, zorder: int = 2) -> None:
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_b), (xm, y0_b), (xm, y1_b), (x1, y1_b),
        (x1, y1_t), (xm, y1_t), (xm, y0_t), (x0, y0_t), (x0, y0_b),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def _draw_sankey(ax, primary: dict) -> None:
    rows35 = primary["35"]
    p1 = np.array([int(row["initial_correct"]) for row in rows35])
    r = np.array([int(row["arms"][RULE]["correct"]) for row in rows35])
    a = np.array([int(row["arms"][ADMA]["correct"]) for row in rows35])
    n = len(p1)

    p1_c = int(p1.sum())
    cw_r = int(((p1 == 1) & (r == 0)).sum())
    wc_r = int(((p1 == 0) & (r == 1)).sum())
    cc_r = int(((p1 == 1) & (r == 1)).sum())
    ww_r = int(((p1 == 0) & (r == 0)).sum())
    ra_cc = int(((r == 1) & (a == 1)).sum())
    ra_cw = int(((r == 1) & (a == 0)).sum())
    ra_wc = int(((r == 0) & (a == 1)).sum())
    ra_ww = int(((r == 0) & (a == 0)).sum())

    c_tot = [p1_c, int(r.sum()), int(a.sum())]
    w_tot = [n - c for c in c_tot]

    gap = 90.0
    xs = [0.0, 2.75, 5.50]
    bw = 1.18

    w_bot = [0.0, 0.0, 0.0]
    w_top = [float(w) for w in w_tot]
    c_bot = [float(w) + gap for w in w_tot]
    c_top = [float(n) + gap for _ in range(3)]

    col_keep = _lighten(PALETTE[5], 0.48)
    col_gain = PALETTE[1]
    col_loss = ROSE
    col_fail = COLORS["grid"]

    _bezier_ribbon(ax, xs[0] + bw / 2, xs[1] - bw / 2,
                   c_top[0] - cc_r, c_top[0], c_top[1] - cc_r, c_top[1], col_keep, alpha=0.50, zorder=2)
    _bezier_ribbon(ax, xs[0] + bw / 2, xs[1] - bw / 2,
                   c_bot[0], c_bot[0] + cw_r, w_top[1] - cw_r, w_top[1], col_loss, alpha=0.56, zorder=3)
    _bezier_ribbon(ax, xs[0] + bw / 2, xs[1] - bw / 2,
                   w_top[0] - wc_r, w_top[0], c_bot[1], c_bot[1] + wc_r, col_gain, alpha=0.50, zorder=3)
    _bezier_ribbon(ax, xs[0] + bw / 2, xs[1] - bw / 2,
                   w_bot[0], w_bot[0] + ww_r, w_bot[1], w_bot[1] + ww_r, col_fail, alpha=0.55, zorder=1)

    _bezier_ribbon(ax, xs[1] + bw / 2, xs[2] - bw / 2,
                   c_top[1] - ra_cc, c_top[1], c_top[2] - ra_cc, c_top[2], col_keep, alpha=0.50, zorder=2)
    _bezier_ribbon(ax, xs[1] + bw / 2, xs[2] - bw / 2,
                   c_bot[1], c_bot[1] + ra_cw, w_top[2] - ra_cw, w_top[2], col_loss, alpha=0.54, zorder=3)
    _bezier_ribbon(ax, xs[1] + bw / 2, xs[2] - bw / 2,
                   w_top[1] - ra_wc, w_top[1], c_bot[2], c_bot[2] + ra_wc, col_gain, alpha=0.60, zorder=4)
    _bezier_ribbon(ax, xs[1] + bw / 2, xs[2] - bw / 2,
                   w_bot[1], w_bot[1] + ra_ww, w_bot[2], w_bot[2] + ra_ww, col_fail, alpha=0.55, zorder=1)

    stage_names = ["Shared draft", "Fixed debate", "ADMA"]
    stage_c_cols = [PALETTE[5], PALETTE[3], PALETTE[1]]
    for i in range(3):
        ax.add_patch(FancyBboxPatch(
            (xs[i] - bw / 2, c_bot[i]), bw, c_tot[i],
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=stage_c_cols[i], edgecolor=COLORS["dark"], linewidth=0.95, zorder=5,
        ))
        ax.add_patch(FancyBboxPatch(
            (xs[i] - bw / 2, w_bot[i]), bw, w_tot[i],
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=_lighten(PALETTE[5], 0.72), edgecolor=PALETTE[5], linewidth=0.85, zorder=5,
        ))
        ax.text(xs[i], c_top[i] + 32, stage_names[i], ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color=stage_c_cols[i])
        ax.text(xs[i], 0.5 * (c_bot[i] + c_top[i]),
                f"Correct {c_tot[i]}\n({_fmt_half_up(100.0 * c_tot[i] / n, 1)}%)",
                ha="center", va="center", fontsize=8.6, linespacing=1.12,
                fontweight="bold", color="white", zorder=6)
        ax.text(xs[i], 0.5 * (w_bot[i] + w_top[i]),
                f"No credit {w_tot[i]}",
                ha="center", va="center", fontsize=8.5, linespacing=1.10,
                fontweight="bold", color=COLORS["dark"], zorder=6)

    for left, gained, lost in ((0, wc_r, cw_r), (1, ra_wc, ra_cw)):
        mid = (xs[left] + xs[left + 1]) / 2
        ax.text(mid, -60, f"{gained} gained, {lost} lost", ha="center", va="top",
                color=COLORS["dark"], fontsize=8.8)
        ax.text(mid, -163, f"Net {gained - lost:+d}".replace("-", "−"),
                ha="center", va="top", color=col_gain if gained >= lost else col_loss,
                fontweight="bold", fontsize=8.8)

    ax.set_xlim(-0.72, 6.22)
    ax.set_ylim(-275, n + gap + 145)
    ax.axis("off")
    panel_title(ax, "c", "Paired outcomes on Qwen3.5", fontsize=10, pad=6)


def _draw_threshold_subpanel(ax, primary: dict) -> None:
    """Panel (d-left): Break-even threshold alpha/(alpha+beta) vs initial error rate eta_bar."""
    x_lo, x_hi = 0.19, 0.49
    y_lo, y_hi = 0.20, 0.76
    xs = np.linspace(x_lo, x_hi, 120)
    ax.fill_between(xs, xs, y_hi, color=_lighten(ROSE, 0.90), zorder=0)
    ax.fill_between(xs, y_lo, np.minimum(xs, y_hi), color=_lighten(PALETTE[1], 0.90), zorder=0)
    ax.plot([x_lo, x_hi], [x_lo, x_hi], linestyle="--", color=COLORS["dark"], linewidth=1.0, alpha=0.75, zorder=1)

    # Connect the two observations for each domain. Write the domain name
    # beside the pair, with enough clearance for the markers and diagonal.
    positions = [(0.247, 0.673), (0.350, 0.247), (0.372, 0.579), (0.447, 0.260)]
    for dom, name, (label_x, label_y) in zip(DOMAINS, DISPLAY_TASKS, positions):
        pair = []
        for tag, marker, col in (("35", "o", PALETTE[1]), ("36", "s", PALETTE[0])):
            rows = [row for row in primary[tag] if row["domain"] == dom]
            draft = np.array([bool(row["initial_correct"]) for row in rows])
            fixed = np.array([bool(row["arms"][RULE]["correct"]) for row in rows])
            eta = (~draft).mean()
            alpha = (~fixed[draft]).mean()
            beta = fixed[~draft].mean()
            threshold = alpha / (alpha + beta)
            pair.append((eta, threshold))
            ax.scatter(eta, threshold, s=27, marker=marker, color=col,
                       edgecolor=COLORS["dark"], linewidth=0.55, zorder=4)
        ax.plot(*zip(*pair), color=COLORS["text"], linewidth=0.65, alpha=0.75, zorder=2)
        ax.text(label_x, label_y, name, ha="center", va="center", fontsize=8.5,
                color=COLORS["dark"], zorder=5)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks([0.20, 0.30, 0.40, 0.48])
    ax.set_yticks([0.30, 0.50, 0.70])
    ax.set_xlabel("Initial draft error rate", fontsize=9)
    ax.set_ylabel("Break-even threshold", fontsize=9)
    ax.set_title("Fixed debate versus draft", fontsize=9.2, loc="center", pad=5)


def _draw_two_levers_subpanel(ax, primary, trajectories) -> None:
    cats = ["Preserve\n(3.5)", "Preserve\n(3.6)", "Repair\n(3.5)", "Repair\n(3.6)"]
    rates = {arm: [question_rates(primary[t], trajectories[t], arm) for t in ("35", "36")]
             for arm in (RULE, ADMA)}
    rule_v = np.array(rates[RULE]).T.flatten()
    adma_v = np.array(rates[ADMA]).T.flatten()
    adma_cols = [PALETTE[1], PALETTE[0], PALETTE[1], PALETTE[0]]

    x = np.array([0.0, 1.16, 2.58, 3.74], dtype=float)
    w = 0.44

    ax.axvline(1.87, color=COLORS["grid"], linestyle="--", linewidth=0.85, zorder=1)

    for i in range(4):
        ax.bar(x[i] - w / 2, rule_v[i], width=w * 0.90, color=_lighten(PALETTE[3], 0.22),
               edgecolor=PALETTE[3], linewidth=0.8, zorder=3)
        ax.bar(x[i] + w / 2, adma_v[i], width=w * 0.90, color=adma_cols[i],
               edgecolor=COLORS["dark"], linewidth=0.85, zorder=3)

        ax.text(x[i] - w / 2, rule_v[i] + 1.0, f"{rule_v[i]:.1f}", ha="center", va="bottom",
                fontsize=8.5, color=COLORS["dark"], zorder=4)
        ax.text(x[i] + w / 2, adma_v[i] + 1.0, f"{adma_v[i]:.1f}", ha="center", va="bottom",
                fontsize=8.5, color=COLORS["dark"], zorder=4)

        delta = adma_v[i] - rule_v[i]
        ax.text(x[i], 111, f"+{delta:.1f}", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=adma_cols[i])

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5, fontweight="bold", linespacing=0.98)
    ax.set_xlim(-0.58, 4.32)
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=8.5)
    ax.set_ylabel("Rate (%)", fontsize=8.6, fontweight="bold", labelpad=3.0)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.48, zorder=0)
    ax.set_title("Observed preservation and repair", fontsize=8.8, fontweight="bold", loc="center", pad=4.0)


def main() -> None:
    setup_result_colors()
    apply_large_typography(min_size=8.5)
    data = load_all_data()

    fig = plt.figure(figsize=(PRINT_WIDTH_IN, 7.90))

    ax_leg = fig.add_axes([0.02, 0.962, 0.96, 0.032], label="legend")
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=_lighten(PALETTE[5], 0.14), edgecolor=PALETTE[5], linewidth=0.8, label="Single model"),
        Patch(facecolor=_lighten(PALETTE[3], 0.16), edgecolor=PALETTE[3], linewidth=0.8, label="Fixed debate"),
        Patch(facecolor=PALETTE[1], edgecolor=COLORS["dark"], linewidth=0.75, label="ADMA (Qwen3.5)"),
        Patch(facecolor=PALETTE[0], edgecolor=COLORS["dark"], linewidth=0.75, label="ADMA (Qwen3.6)"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=4, frameon=False,
                  fontsize=8.5, handlelength=1.15, columnspacing=0.85, handletextpad=0.35)

    panel_left, panel_width = 0.112, 0.873
    ax_a = fig.add_axes([panel_left, 0.790, panel_width, 0.112])
    ax_b = fig.add_axes([panel_left, 0.583, panel_width, 0.112])
    ax_c = fig.add_axes([panel_left, 0.325, panel_width, 0.190])
    ax_d1 = fig.add_axes([panel_left, 0.060, 0.392, 0.195])
    ax_d2 = fig.add_axes([panel_left + 0.488, 0.060, 0.385, 0.195])

    _draw_domain_bars(ax_a, data["primary"], "35", PALETTE[1], "a",
                      "Qwen3.5 accuracy")
    _draw_domain_bars(ax_b, data["primary"], "36", PALETTE[0], "b",
                      "Qwen3.6 accuracy with the transferred controller")
    _draw_sankey(ax_c, data["primary"])
    _draw_threshold_subpanel(ax_d1, data["primary"])
    _draw_two_levers_subpanel(ax_d2, data["primary"], data["traj_steps"])

    fig.text(panel_left, 0.286, "(d) Break-even rates and outcomes of verification",
             fontsize=9.8, fontweight="bold", color=COLORS["dark"], ha="left", va="bottom")

    finish_result_labels(fig)
    verify_font_and_layout(fig, "fig3_effectiveness_multipanel", min_pt=8.5)

    (SUB_ROOT / "Figures").mkdir(exist_ok=True)
    (SUB_ROOT / "source").mkdir(exist_ok=True)
    for out in [
        SUB_ROOT / "source/fig3_effectiveness_multipanel.pdf",
        SUB_ROOT / "Figures/Figure_3.pdf",
    ]:
        fig.savefig(out, format="pdf", dpi=350)
    fig.savefig(SUB_ROOT / "Figures/Figure_3.png", format="png", dpi=350)
    print("Saved Figure 3 successfully.")


if __name__ == "__main__":
    main()
