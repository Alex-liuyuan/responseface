"""Factorial policy comparisons, first-challenge effects and controller training."""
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Rectangle

from _utils.plot_utils import PALETTE, COLORS, _lighten
from _utils.result_colors import ROSE, finish_result_labels, setup_result_colors
from figures.adma_data import (
    DOMAINS,
    PRINT_WIDTH_IN,
    apply_large_typography,
    count_pairs,
    exact_mcnemar_p,
    fmt_signed,
    load_all_data,
    panel_title,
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


def _strat_boot_ci(rows: list[dict], arm_a: str, arm_b: str, seed: int = 20261127, reps: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    boot = np.zeros(reps)
    for d in sorted(DOMAINS):
        arr = np.array([int(r["arms"][arm_a]["correct"]) - int(r["arms"][arm_b]["correct"])
                        for r in rows if r["domain"] == d])
        idx = rng.integers(0, len(arr), size=(reps, len(arr)))
        boot += arr[idx].sum(axis=1)
    boot = 100.0 * boot / len(rows)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _draw_factorial_bars(ax, factorial: dict, trace_counts: dict) -> None:
    cells = [
        ("rule_fixed", "Rule + fixed"),
        ("learned_fixed", "Learned + fixed"),
        ("rule_generated", "Rule + generated"),
        ("learned_generated", "Learned + generated"),
    ]
    x = np.arange(len(cells))
    width = 0.32
    for tag, offset, color in (("35", -width/2, PALETTE[1]), ("36", width/2, PALETTE[0])):
        totals = factorial[tag]["totals"]
        n = len(factorial[tag]["rows"])
        rates = [100 * totals[arm]["correct"] / n for arm, _ in cells]
        ax.bar(x + offset, rates, width=0.92*width, color=color, edgecolor=COLORS["dark"],
               linewidth=0.6, zorder=3)
        for xpos, rate, (arm, _) in zip(x + offset, rates, cells):
            ax.text(xpos, rate + 2, _fmt_half_up(rate), ha="center", va="bottom",
                    fontsize=8.5, color=COLORS["dark"])
            failures = trace_counts[tag][arm].get("terminal_step_limit", 0)
            ax.text(xpos, 12, str(failures), ha="center", va="center",
                    fontsize=8.5, color=COLORS["dark"])
    ax.set_xticks(x, [label for _, label in cells])
    ax.set_xlim(-0.50, 3.50)
    ax.set_ylim(0, 93)
    ax.set_yticks([0, 40, 80])
    ax.set_ylabel("Accuracy (%)", fontsize=9)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.5)
    panel_title(ax, "a", "Accuracy by scheduler and verification instruction", fontsize=10, pad=4)


def _draw_simple_effects(ax, factorial: dict) -> None:
    """Panel (b): Paired simple effects vs. Rule+Fixed (all 6 strongly positive, p < 1e-5)."""
    specs = [
        ("learned_generated", "Both"),
        ("rule_generated", "Directives\nand tools"),
        ("learned_fixed", "Scheduler"),
    ]
    rows_plot = []
    for arm, _ in specs:
        for tag, bb_lbl, col in (("35", "Q3.5", PALETTE[1]), ("36", "Q3.6", PALETTE[0])):
            f_rows = factorial[tag]["rows"]
            a_arr = np.array([int(r["arms"][arm]["correct"]) for r in f_rows])
            b_arr = np.array([int(r["arms"]["rule_fixed"]["correct"]) for r in f_rows])
            est = 100.0 * (a_arr - b_arr).mean()
            lo, hi = _strat_boot_ci(f_rows, arm, "rule_fixed")
            rows_plot.append((bb_lbl, est, lo, hi, col, arm == "learned_generated"))

    ys = np.array([6.15, 4.92, 3.50, 2.27, 0.85, -0.38])

    ax.axvspan(0.0, 19.2, color=_lighten(PALETTE[1], 0.93), zorder=0)
    ax.axhline(4.21, color=COLORS["grid"], linestyle=":", linewidth=0.75, alpha=0.75, zorder=1)
    ax.axhline(1.56, color=COLORS["grid"], linestyle=":", linewidth=0.75, alpha=0.75, zorder=1)
    ax.axvline(0.0, color=COLORS["dark"], linestyle="-", linewidth=1.05, zorder=2)

    for y, (bb_lbl, est, lo, hi, col, is_full) in zip(ys, rows_plot):
        bar_col = col if is_full else _lighten(col, 0.24)
        ec = COLORS["dark"] if is_full else col
        ax.barh(y, est, height=0.64, color=bar_col, edgecolor=ec, linewidth=1.05 if is_full else 0.9, zorder=3)
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", markersize=3.5,
                    color=col, markeredgecolor="white", markeredgewidth=0.7,
                    ecolor=COLORS["dark"], elinewidth=1.1, capsize=2.2, capthick=1.0, zorder=4)

        txt = f"{fmt_signed(est, 1)}   [{fmt_signed(lo, 1)}, {fmt_signed(hi, 1)}]"
        ax.text(20.4, y, bb_lbl, ha="left", va="center", fontsize=8.5,
                color=col)
        ax.text(32.5, y, txt, ha="right", va="center", fontsize=8.6,
                color=col)

    ax.set_yticks([5.535, 2.885, 0.235])
    ax.set_yticklabels([s[1] for s in specs], fontsize=8.6, fontweight="bold", linespacing=0.96)
    ax.tick_params(axis="y", length=0, pad=5.0)
    ax.set_xlim(-0.8, 32.8)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["0", "+5", "+10", "+15"], fontsize=8.6)
    ax.spines["bottom"].set_bounds(0.0, 19.2)
    ax.set_ylim(-1.05, 6.85)
    ax.set_xlabel("Accuracy gain (percentage points)", fontsize=9, labelpad=3)
    ax.xaxis.set_label_coords(0.33, -0.20)
    ax.grid(axis="x", color=COLORS["grid"], linestyle="--", alpha=0.45, zorder=0)
    panel_title(ax, "b", "Paired gains over rule-based scheduling with fixed instructions", fontsize=10, pad=6)


def _draw_challenge_heatmap(fig, ax, cax, challenge: dict) -> None:
    col_specs = [
        ("35", True, "3.5 (n = 120)"),
        ("36", True, "3.6 (n = 120)"),
        ("35", False, "3.5 (n = 210)"),
        ("36", False, "3.6 (n = 199)"),
    ]
    row_specs = [(d, t) for d, t in zip(DOMAINS, DISPLAY_TASKS)] + [("overall", "Overall")]

    n_rows, n_cols = len(row_specs), len(col_specs)
    mat = np.zeros((n_rows, n_cols), dtype=float)
    wl_mat = [[(0, 0) for _ in range(n_cols)] for _ in range(n_rows)]
    p_mat = np.ones((n_rows, n_cols), dtype=float)

    for c_idx, (tag, init_flag, _) in enumerate(col_specs):
        stratum = [r for r in challenge[tag] if bool(r["initial_correct"]) is init_flag]
        for r_idx, (dom, _) in enumerate(row_specs):
            sub = stratum if dom == "overall" else [r for r in stratum if r["domain"] == dom]
            fix = np.array([int(r["arms"]["fixed_challenge"]["correct"]) for r in sub])
            gen = np.array([int(r["arms"]["generated_challenge"]["correct"]) for r in sub])
            w, l = count_pairs(gen, fix)
            mat[r_idx, c_idx] = 100.0 * (gen - fix).mean()
            wl_mat[r_idx][c_idx] = (w, l)
            p_mat[r_idx, c_idx] = exact_mcnemar_p(w, l)

    cmap = LinearSegmentedColormap.from_list(
        "adma_div",
        [ROSE, "#F0DCE1", "#FBFBFA", "#CBD9E7", PALETTE[1]],
        N=256,
    )
    norm = TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=35.0)
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", zorder=1)

    for r in range(n_rows + 1):
        ax.axhline(r - 0.5, color="white", linewidth=1.8, zorder=2)
    for c in range(n_cols + 1):
        ax.axvline(c - 0.5, color="white", linewidth=1.8, zorder=2)

    ax.axvline(1.5, color=COLORS["dark"], linewidth=1.3, linestyle="--", alpha=0.65, zorder=3)
    ax.axhline(3.5, color=COLORS["dark"], linewidth=1.3, linestyle="-", alpha=0.80, zorder=3)
    ax.add_patch(Rectangle((-0.49, 3.51), n_cols - 0.02, 0.98,
                           fill=False, edgecolor=COLORS["dark"], linewidth=1.1, zorder=4))

    for r in range(n_rows):
        is_ov = (r == n_rows - 1)
        for c in range(n_cols):
            val = mat[r, c]
            w, l = wl_mat[r][c]
            stars = sig_stars(p_mat[r, c]) if is_ov else ""
            txt_col = COLORS["dark"]
            cell_txt = f"{fmt_signed(val, 1)}{stars}  ({w}/{l})"
            ax.text(c, r, cell_txt, ha="center", va="center",
                    fontsize=8.5, linespacing=1.12,
                    fontweight="bold" if is_ov else "normal",
                    color=txt_col, zorder=5)

    ax.text(0.5, -0.60, "Initially correct", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=PALETTE[1])
    ax.text(2.5, -0.60, "Initially incorrect", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color=PALETTE[2])

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([c[2] for c in col_specs], fontsize=8.5, fontweight="bold")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([r[1] for r in row_specs], fontsize=8.8, fontweight="bold")
    ax.tick_params(axis="both", length=0, pad=4.0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Gain (pp)", fontsize=8.6, fontweight="bold", color=COLORS["dark"], labelpad=3)
    cbar.set_ticks([-10, 0, 10, 20, 30])
    cbar.set_ticklabels(["−10", "0", "+10", "+20", "+30"])
    cbar.ax.tick_params(labelsize=8.5, length=2.2, pad=2.0)
    cbar.outline.set_linewidth(0.75)
    cbar.outline.set_edgecolor(COLORS["grid"])

    panel_title(ax, "c", "Generated versus fixed instructions on matched first challenges", fontsize=10, pad=18)


def _draw_offline_ablation(ax, training_v10: dict) -> None:
    stages = ["Base model", "Phase 1\nepoch 1", "Phase 1\nepoch 2", "Phase 2\nepoch 1", "Phase 2\nepoch 2", "Risk head"]
    x = np.arange(len(stages), dtype=float)

    hist = training_v10["history"]
    cal_comb = [
        training_v10["base_cal"]["comb_auc"],
        *[h["cal"]["comb_auc"] for h in hist],
        training_v10["cal_oof_auc"],
    ]
    cal_ver = [
        training_v10["base_cal"]["ver_auc"],
        *[h["cal"]["ver_auc"] for h in hist],
    ]
    held_diag = [
        training_v10["base_held_diag"]["comb_auc"],
        *[h["held_diag"]["comb_auc"] for h in hist],
        training_v10["held_diag_auc"],
    ]

    ax.axvspan(0.55, 2.45, color=_lighten(PALETTE[1], 0.91), zorder=0)
    ax.axvspan(2.55, 4.45, color=_lighten(PALETTE[0], 0.91), zorder=0)
    ax.axvspan(4.55, 5.45, color=_lighten(PALETTE[4], 0.91), zorder=0)

    # Approximate Hanley–McNeil interval for the combined validation score.
    def _hm_half_ci(auc_val: float, n1: int = 47, n2: int = 72) -> float:
        q1 = auc_val / (2.0 - auc_val)
        q2 = 2.0 * auc_val * auc_val / (1.0 + auc_val)
        se = math.sqrt((auc_val * (1.0 - auc_val) + (n1 - 1) * (q1 - auc_val * auc_val) + (n2 - 1) * (q2 - auc_val * auc_val)) / (n1 * n2))
        return 1.96 * se

    ci_half = np.array([_hm_half_ci(v) for v in cal_comb])
    ax.fill_between(x, np.array(cal_comb) - ci_half, np.minimum(1, np.array(cal_comb) + ci_half),
                    color=_lighten(PALETTE[0], 0.78), edgecolor="none", alpha=0.55, zorder=2)

    ax.plot(x, cal_comb, "-o", color=PALETTE[0], linewidth=2.0, markersize=5.2,
            markeredgecolor="white", markeredgewidth=0.9, label="Validation, combined", zorder=4)
    ax.plot(x[:5], cal_ver, "--s", color=PALETTE[1], linewidth=1.6, markersize=4.6,
            markeredgecolor="white", markeredgewidth=0.8, label="Validation, verifier", zorder=3)
    ax.plot(x, held_diag, "-D", color=PALETTE[4], linewidth=1.75, markersize=4.6,
            markeredgecolor="white", markeredgewidth=0.8, label="Passive probe", zorder=3)

    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False,
              borderaxespad=0, fontsize=8.5, handlelength=1.8, columnspacing=1.8)
    ax.set_xticks(x, stages)
    ax.set_xlim(-0.35, 5.35)
    ax.set_ylim(0.53, 0.92)
    ax.set_yticks([0.55, 0.65, 0.75, 0.85])
    ax.set_ylabel("ROC-AUC", fontsize=9)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.50)
    panel_title(ax, "d", "Controller discrimination over training", fontsize=10, pad=20)


def main() -> None:
    setup_result_colors()
    apply_large_typography(min_size=8.5)
    data = load_all_data()

    fig = plt.figure(figsize=(PRINT_WIDTH_IN, 7.90))

    ax_leg = fig.add_axes([0.02, 0.971, 0.96, 0.022], label="legend")
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=PALETTE[1], edgecolor=COLORS["dark"], linewidth=0.8, label="Qwen3.5-35B-A3B"),
        Patch(facecolor=PALETTE[0], edgecolor=COLORS["dark"], linewidth=0.8, label="Qwen3.6-35B-A3B"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=2, frameon=False,
                  fontsize=8.6, handlelength=1.25, columnspacing=1.5, handletextpad=0.45)

    panel_left, panel_width = 0.112, 0.873
    ax_a = fig.add_axes([panel_left, 0.833, panel_width, 0.103])
    ax_b = fig.add_axes([panel_left, 0.606, panel_width, 0.148])
    ax_c = fig.add_axes([panel_left, 0.323, 0.770, 0.168])
    cax_c = fig.add_axes([0.904, 0.323, 0.014, 0.168])
    ax_d = fig.add_axes([panel_left, 0.052, panel_width, 0.172])

    _draw_factorial_bars(ax_a, data["factorial"], data["trace_counts"])
    _draw_simple_effects(ax_b, data["factorial"])
    _draw_challenge_heatmap(fig, ax_c, cax_c, data["challenge"])
    _draw_offline_ablation(ax_d, data["training_v10"])

    finish_result_labels(fig)
    verify_font_and_layout(fig, "fig4_ablation_multipanel", min_pt=8.5)

    (SUB_ROOT / "Figures").mkdir(exist_ok=True)
    (SUB_ROOT / "source").mkdir(exist_ok=True)
    for out in [
        SUB_ROOT / "source/fig4_ablation_multipanel.pdf",
        SUB_ROOT / "Figures/Figure_4.pdf",
    ]:
        fig.savefig(out, format="pdf", dpi=350)
    fig.savefig(SUB_ROOT / "Figures/Figure_4.png", format="png", dpi=350)
    print("Saved Figure 4 successfully.")


if __name__ == "__main__":
    main()
