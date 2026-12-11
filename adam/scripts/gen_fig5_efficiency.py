"""Figure 5 (4-panel, 1:1 print-scale 500.25pt wide):
(a) Risk-Selective Challenge Trigger Rate & Question-Level Conditional Repair P(fix|ch,W)
(b) Per-Question Token Cost Distribution by Draft Risk + Tok/Correct Savings
(c) Adaptive Deliberation Depth & Domain Compute Reallocation (CaseHOLD label)
(d) Dual-Backbone 2x2 Four-Role Accuracy-Token Frontier (with Single cost reference)
"""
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
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde, wilcoxon

from _utils.plot_utils import setup_style, PALETTE, COLORS, _lighten
from figures.adma_data import (
    ADMA,
    PRINT_WIDTH_IN,
    RULE,
    SINGLE,
    apply_large_typography,
    load_all_data,
    panel_title,
    question_rates,
    verify_font_and_layout,
)


def _fmt_half_up(val: float, decimals: int = 1) -> str:
    scale = 10 ** decimals
    r = math.copysign(math.floor(abs(val) * scale + 0.5 + 1e-12) / scale, val)
    if abs(r) < 1e-12:
        r = 0.0
    return f"{r:.{decimals}f}"


def _group_metrics(primary: dict, factorial: dict, traj_steps: dict, tag: str, arm: str, ic_filter=None):
    rows = factorial[tag]["rows"]
    if ic_filter is not None:
        rows = [r for r in rows if bool(r["initial_correct"]) == ic_filter]
    toks = np.array([r["arms"][arm]["tokens"] / 1000.0 for r in rows], dtype=float)
    acc = 100.0 * np.mean([int(r["arms"][arm]["correct"]) for r in rows])

    by_idx = {r["index"]: bool(r["initial_correct"]) for r in primary[tag]}
    ts = [t for t in traj_steps[tag] if t["arm"] == arm]
    if ic_filter is not None:
        ts = [t for t in ts if by_idx[t["index"]] == ic_filter]
    chal_pct = 100.0 * sum(1 for t in ts if t["steps"] >= 3) / len(ts)
    return toks, acc, chal_pct


def _draw_challenge_selectivity(ax, primary: dict, factorial: dict, traj_steps: dict) -> None:
    c_ic = PALETTE[1]
    c_iw = PALETTE[2]
    c_ru = PALETTE[3]

    rates = {arm: {tag: question_rates(primary[tag], traj_steps[tag], arm)
                   for tag in ("35", "36")} for arm in (RULE, ADMA)}

    x = np.array([0.0, 1.44])
    w = 0.31

    for idx, tag in enumerate(["35", "36"]):
        _, _, ch_ic = _group_metrics(primary, factorial, traj_steps, tag, ADMA, True)
        _, _, ch_iw = _group_metrics(primary, factorial, traj_steps, tag, ADMA, False)
        _, _, ch_ru = _group_metrics(primary, factorial, traj_steps, tag, RULE, None)

        ax.bar(x[idx] - w, ch_ic, width=w * 0.86, color=_lighten(c_ic, 0.24),
               edgecolor=c_ic, linewidth=0.95, zorder=3)
        ax.bar(x[idx], ch_iw, width=w * 0.86, color=_lighten(c_iw, 0.18),
               edgecolor=c_iw, linewidth=0.95, zorder=3)
        ax.bar(x[idx] + w, ch_ru, width=w * 0.86, color=_lighten(c_ru, 0.20),
               edgecolor=c_ru, linewidth=0.95, zorder=3)

        ax.text(x[idx] - w, ch_ic + 3.5, f"{ch_ic:.1f}%", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=c_ic)
        ax.text(x[idx], ch_iw + 3.5, f"{ch_iw:.1f}%", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=c_iw)
        ax.text(x[idx] + w, ch_ru + 3.5, f"{ch_ru:.1f}%", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=c_ru)

        ratio = ch_iw / ch_ic
        by = ch_iw + 44.0
        x0, x1 = x[idx] - w, x[idx]
        ax.plot([x0, x0, x1, x1], [by - 7.0, by, by, by - 7.0], color=COLORS["dark"], linewidth=1.0, zorder=4)
        ax.text(0.5 * (x0 + x1), by + 5.0, f"{ratio:.1f}× selective", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color=COLORS["dark"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor=_lighten(c_iw, 0.88),
                          edgecolor=c_iw, linewidth=0.75, alpha=0.95))

        ax.text(x[idx], 6.0, f"Cond. Fix\n{rates[ADMA][tag][1]:.1f}%", ha="center", va="bottom",
                fontsize=8.5, linespacing=1.05, fontweight="bold", color="white")
        ax.text(x[idx] + w, 6.0, f"Cond. Fix\n{rates[RULE][tag][1]:.1f}%", ha="center", va="bottom",
                fontsize=8.5, linespacing=1.05, fontweight="bold", color="white")

    repair_gains = [rates[ADMA][t][1] - rates[RULE][t][1] for t in ("35", "36")]
    p1_pill = (
        "vs. P₁: CW 120→33 / 120→46  |  "
        f"Pres.: 91.9% / 89.1%  |  Q-level Cond. Fix: +{repair_gains[0]:.1f} / +{repair_gains[1]:.1f} pp"
    )
    ax.text(0.50, 0.968, p1_pill, transform=ax.transAxes, ha="center", va="top",
            fontsize=8.5, fontweight="bold", color=COLORS["dark"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor=_lighten(c_ic, 0.88),
                      edgecolor=c_ic, linewidth=0.8, alpha=0.96))

    ax.set_xticks(x)
    ax.set_xticklabels(["Qwen3.5-35B-A3B (1,081 traj.)", "Qwen3.6-35B-A3B (Untuned, 1,081 traj.)"],
                       fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.58, 2.04)
    ax.set_ylim(0, 212)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"], fontsize=8.6)
    ax.set_ylabel("Traj. Chal. (%)", fontsize=9.0, fontweight="bold", labelpad=4)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.5, zorder=0)
    panel_title(ax, "a", "Risk-Selective Challenge Trigger Rate & Conditional Repair", fontsize=9.8, pad=6.5)


def _draw_token_violins(ax, primary: dict, factorial: dict, traj_steps: dict) -> None:
    c_ic = PALETTE[1]
    c_iw = PALETTE[2]
    c_ru = PALETTE[3]

    centers = [0.0, 2.15]
    offsets = [-0.60, 0.0, 0.60]
    cols = [c_ic, c_iw, c_ru]

    for g_idx, tag in enumerate(["35", "36"]):
        a_all = np.array([r["arms"][ADMA]["tokens"] / 1000.0 for r in factorial[tag]["rows"]])
        r_all = np.array([r["arms"][RULE]["tokens"] / 1000.0 for r in factorial[tag]["rows"]])
        _, _ = wilcoxon(a_all, r_all)
        sav = 100.0 * (1.0 - a_all.mean() / r_all.mean())

        a_calls = float(np.mean([r["arms"][ADMA]["calls"] for r in factorial[tag]["rows"]]))
        r_calls = float(np.mean([r["arms"][RULE]["calls"] for r in factorial[tag]["rows"]]))
        call_sav = 100.0 * (1.0 - a_calls / r_calls)

        a_corr = factorial[tag]["totals"][ADMA]["correct"]
        r_corr = factorial[tag]["totals"][RULE]["correct"]
        tpc_a = (a_all.sum()) / a_corr
        tpc_r = (r_all.sum()) / r_corr
        tpc_sav = 100.0 * (1.0 - tpc_a / tpc_r)

        groups = [
            _group_metrics(primary, factorial, traj_steps, tag, ADMA, True)[0],
            _group_metrics(primary, factorial, traj_steps, tag, ADMA, False)[0],
            _group_metrics(primary, factorial, traj_steps, tag, RULE, None)[0],
        ]

        for arr, dx, col in zip(groups, offsets, cols):
            xc = centers[g_idx] + dx
            hi_cut = float(np.percentile(arr, 97.5))
            lo_cut = max(0.4, float(arr.min()))
            y_grid = np.linspace(lo_cut, hi_cut, 180)
            kde = gaussian_kde(arr)
            dens = kde(y_grid)
            dens = dens / dens.max() * 0.14

            ax.fill_betweenx(y_grid, xc - dens, xc + dens,
                             facecolor=_lighten(col, 0.42), edgecolor=col, linewidth=1.0, alpha=0.92, zorder=3)

            q1, med, q3 = np.percentile(arr, [25, 50, 75])
            ax.plot([xc, xc], [q1, q3], color=col, linewidth=3.2, solid_capstyle="round", zorder=4)
            ax.scatter([xc], [med], s=30, facecolor="white", edgecolor=col, linewidth=1.4, zorder=5)

            ax.text(xc + 0.16, med, f"{med:.1f}k", ha="left", va="center",
                    fontsize=8.6, fontweight="bold", color=col)

        box_txt = f"−{sav:.1f}% tok*** | −{call_sav:.1f}% calls | −{tpc_sav:.1f}% Tok/Corr"
        pill_x = centers[g_idx] + (0.11 if g_idx == 0 else 0.02)
        ax.text(pill_x, 61.5, box_txt,
                ha="center", va="top", fontsize=8.5,
                fontweight="bold", color=COLORS["dark"],
                bbox=dict(boxstyle="round,pad=0.16", facecolor=_lighten(c_ic, 0.88),
                          edgecolor=c_ic, linewidth=0.75, alpha=0.96))

    ax.axvline(1.10, color=COLORS["grid"], linestyle="--", linewidth=0.9, zorder=1)
    ax.set_xticks(centers)
    ax.set_xticklabels(["Qwen3.5-35B-A3B (Matched)", "Qwen3.6-35B-A3B (Untuned)"],
                       fontsize=8.8, fontweight="bold")
    ax.set_xlim(-0.84, 3.22)
    ax.set_ylim(0, 64.5)
    ax.set_yticks([0, 20, 40])
    ax.set_yticklabels(["0k", "20k", "40k"], fontsize=8.6)
    ax.set_ylabel("Service Tok / Q", fontsize=9.0, fontweight="bold", labelpad=4)
    ax.grid(axis="y", color=COLORS["grid"], linestyle="--", alpha=0.5, zorder=0)
    panel_title(ax, "b", "Service tokens per question by initial draft correctness", fontsize=9.8, pad=6.0)


def _draw_depth_panel(ax, traj_steps: dict, factorial: dict) -> None:
    groups = [
        ("Overall\n(Q3.5)", "35", "overall"),
        ("Overall\n(Q3.6)", "36", "overall"),
        ("CaseHOLD\n(Q3.5)", "35", "lawqa"),
        ("FinQA\n(Q3.5)", "35", "finqa"),
        ("MMBench\n(Q3.5)", "35", "mmbench"),
        ("MMStar\n(Q3.5)", "35", "mmstar"),
    ]

    c12 = PALETTE[1]
    c34 = PALETTE[0]
    c5p = PALETTE[6]

    pair_centers, pair_labels = [], []
    y_cursor = 0.0
    for idx_rev, (glabel, tag, dom) in enumerate(reversed(groups)):
        if idx_rev % 2 == 1:
            ax.axhspan(y_cursor - 0.32, y_cursor + 1.00, color=COLORS["bg_box"], zorder=0)

        f_rows = factorial[tag]["rows"]
        f_sub = f_rows if dom == "overall" else [r for r in f_rows if r["domain"] == dom]
        rtok = float(np.mean([r["arms"][RULE]["tokens"] for r in f_sub]))
        atok = float(np.mean([r["arms"][ADMA]["tokens"] for r in f_sub]))
        dtok_pct = 100.0 * (atok - rtok) / rtok

        mean_pair = {}
        for arm_key in (RULE, ADMA):
            y = y_cursor + (0.0 if arm_key == RULE else 0.60)
            rows = [t for t in traj_steps[tag] if t["arm"] == arm_key]
            sub = rows if dom == "overall" else [t for t in rows if t["domain"] == dom]
            n = len(sub)
            p12 = 100.0 * sum(1 for t in sub if t["steps"] <= 2) / n
            p34 = 100.0 * sum(1 for t in sub if 3 <= t["steps"] <= 4) / n
            p5p = 100.0 - p12 - p34
            mean_pair[arm_key] = float(np.mean([t["steps"] for t in sub]))

            bh = 0.56 if arm_key == ADMA else 0.28
            ec = COLORS["dark"] if arm_key == ADMA else COLORS["text"]
            lw = 0.75 if arm_key == ADMA else 0.45
            alpha_bar = 0.96 if arm_key == ADMA else 0.72

            ax.barh(y, p12, height=bh, left=0.0, color=c12, edgecolor=ec, linewidth=lw, alpha=alpha_bar, zorder=3)
            ax.barh(y, p34, height=bh, left=p12, color=c34, edgecolor=ec, linewidth=lw, alpha=alpha_bar, zorder=3)
            ax.barh(y, p5p, height=bh, left=p12 + p34, color=c5p, edgecolor=ec, linewidth=lw, alpha=alpha_bar, zorder=3)

            if arm_key == ADMA:
                if p12 >= 20:
                    ax.text(p12 * 0.5, y, f"{p12:.0f}%", ha="center", va="center",
                            fontsize=8.6, fontweight="bold", color="white", zorder=4)
                if p34 >= 20:
                    ax.text(p12 + p34 * 0.5, y, f"{p34:.0f}%", ha="center", va="center",
                            fontsize=8.6, fontweight="bold", color="white", zorder=4)
                if p5p >= 20:
                    ax.text(p12 + p34 + p5p * 0.5, y, f"{p5p:.0f}%", ha="center", va="center",
                            fontsize=8.6, fontweight="bold", color="white", zorder=4)

        ymid = y_cursor + 0.32
        adma_step_fmt = f"{mean_pair[ADMA]:.3f}" if "Overall" in glabel else f"{mean_pair[ADMA]:.2f}"
        ax.text(103.5, ymid, f"{adma_step_fmt} / {mean_pair[RULE]:.2f}", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=COLORS["dark"])
        dt_str = f"{dtok_pct:+.0f}%".replace("-", "−")
        dt_col = c12 if dtok_pct < 0 else PALETTE[2]
        ax.text(139.0, ymid, dt_str, ha="right", va="center",
                fontsize=8.6, fontweight="bold", color=dt_col)

        pair_centers.append(ymid)
        pair_labels.append(glabel)

        if idx_rev == 3:
            ax.axhline(y_cursor + 1.12, color=COLORS["text"], linestyle="--", linewidth=0.85, alpha=0.6, zorder=2)
            y_cursor += 1.56
        else:
            y_cursor += 1.40

    ax.text(103.5, y_cursor + 0.08, "Steps (A/R)", ha="left", va="bottom",
            fontsize=8.5, fontweight="bold", color=COLORS["dark"])
    ax.text(139.0, y_cursor + 0.08, "Δ Tok", ha="right", va="bottom",
            fontsize=8.5, fontweight="bold", color=COLORS["dark"])

    handles = [
        Patch(facecolor=c12, edgecolor=COLORS["dark"], linewidth=0.65, label="1–2 steps (Fast)"),
        Patch(facecolor=c34, edgecolor=COLORS["dark"], linewidth=0.65, label="3–4 steps (Audit)"),
        Patch(facecolor=c5p, edgecolor=COLORS["dark"], linewidth=0.65, label="≥5 steps (Deep)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.012, 1.14), ncol=3,
              frameon=False, fontsize=8.5, handlelength=1.05, columnspacing=0.75, handletextpad=0.32)

    ax.set_yticks(pair_centers)
    ax.set_yticklabels(pair_labels, fontsize=8.5, fontweight="bold", linespacing=0.95)
    ax.set_xlim(0.0, 140.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.6)
    ax.spines["bottom"].set_bounds(0, 100.0)
    ax.set_ylim(-0.48, y_cursor + 0.35)
    ax.set_xlabel("Share of trajectories in each row (upper bar = ADMA, lower bar = fixed debate)",
                  fontsize=8.6, fontweight="bold", labelpad=4.0)
    ax.xaxis.set_label_coords(0.44, -0.15)
    ax.grid(axis="x", color=COLORS["grid"], linestyle="--", alpha=0.45, zorder=0)
    ax.set_title("(c) Adaptive Depth & Domain Compute Reallocation",
                 fontweight="bold", loc="left", x=0.0, fontsize=9.8, pad=18)


def _draw_pareto_subpanel(ax, factorial: dict, primary: dict, tag: str, col: str,
                          subtitle: str, show_ylabel: bool) -> None:
    pts = {}
    for arm in ("rule_fixed", "learned_fixed", "rule_generated", "learned_generated"):
        rows = factorial[tag]["rows"]
        tok = float(np.mean([r["arms"][arm]["tokens"] / 1000.0 for r in rows]))
        acc = 100.0 * factorial[tag]["totals"][arm]["correct"] / 640.0
        pts[arm] = (tok, acc)

    single_acc = 100.0 * np.mean([int(r["arms"][SINGLE]["correct"]) for r in primary[tag]])
    single_tok = float(np.mean([r["arms"][SINGLE]["tokens"] / 1000.0 for r in primary[tag]]))

    tx, ty = pts["learned_generated"]
    lx, ly = pts["learned_fixed"]
    rx, ry = pts["rule_fixed"]
    gx, gy = pts["rule_generated"]

    d_acc = ty - ry
    sav_tok = 100.0 * (1.0 - tx / rx)
    sav_rg = 100.0 * (1.0 - tx / gx)

    ax.fill_between([tx, 19.0], 47.0, [ty, ty], color=_lighten(PALETTE[3], 0.90), zorder=0)
    ax.text(18.75, 48.0, "4-role dom.\nby ADMA", ha="right", va="bottom",
            fontsize=8.5, linespacing=1.02, style="italic", color=PALETTE[3], fontweight="medium")

    ax.axhline(single_acc, color=PALETTE[5], linestyle="--", linewidth=1.05, zorder=1)
    ax.text(7.05, single_acc - 0.85, f"Single: {single_acc:.1f}% ({single_tok:.1f}k)", ha="left", va="top",
            fontsize=8.5, color=PALETTE[5], fontweight="medium")

    ax.plot([lx, tx], [ly, ty], "-", color=col, linewidth=2.0, zorder=3)
    ax.annotate("", xy=(tx + 0.45, ty - 0.65), xytext=(rx - 0.15, ry + 0.65),
                arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38",
                                color=col, lw=1.25, ls="--", alpha=0.72,
                                connectionstyle="arc3,rad=0.20"),
                zorder=2)

    ax.scatter([rx], [ry], s=46, facecolor="white", edgecolor=PALETTE[3], linewidth=1.6, zorder=4)
    ax.scatter([lx], [ly], s=50, facecolor=_lighten(col, 0.45), edgecolor=col, linewidth=1.5, zorder=4)
    ax.scatter([gx], [gy], s=46, facecolor="white", edgecolor=PALETTE[5], linewidth=1.5, zorder=4)
    ax.scatter([tx], [ty], s=115, marker="*", facecolor=col, edgecolor=COLORS["dark"], linewidth=0.85, zorder=5)

    ax.text(tx + 0.55, ty + 1.2, f"ADMA ({_fmt_half_up(ty, 1)}%, {tx:.1f}k)", ha="left", va="bottom",
            fontsize=8.5, fontweight="bold", color=col)
    if tag == "35":
        ax.text(lx + 0.55, ly - 1.0, f"L+F ({_fmt_half_up(ly, 1)}%, {lx:.1f}k)", ha="left", va="top",
                fontsize=8.5, color=COLORS["dark"])
        ax.text(rx - 0.35, ry - 1.8, f"R+F ({_fmt_half_up(ry, 1)}%, {rx:.1f}k)", ha="right", va="top",
                fontsize=8.5, color=PALETTE[3])
    else:
        ax.text(lx - 0.25, ly - 2.4, f"L+F ({_fmt_half_up(ly, 1)}%, {lx:.1f}k)", ha="left", va="top",
                fontsize=8.5, color=COLORS["dark"])
        ax.text(rx - 0.20, ry - 3.6, f"R+F ({_fmt_half_up(ry, 1)}%, {rx:.1f}k)", ha="center", va="top",
                fontsize=8.5, color=PALETTE[3])
    ax.text(gx - 0.25, gy - 1.9, f"R+G ({_fmt_half_up(gy, 1)}%, {gx:.1f}k)", ha="center", va="top",
            fontsize=8.5, color=COLORS["text"])

    ax.text(7.05, 83.2, f"↖ +{_fmt_half_up(d_acc, 1)} pp, −{sav_tok:.1f}% tok (vs R+G: −{sav_rg:.0f}%)",
            ha="left", va="top", fontsize=8.5, fontweight="bold", color=col)

    ax.set_title(subtitle, fontsize=9.0, fontweight="bold", color=col, loc="center", pad=5.0)
    ax.set_xlim(6.8, 19.0)
    ax.set_xticks([8, 10, 12, 14, 16, 18])
    ax.set_xticklabels(["8k", "10k", "12k", "14k", "16k", "18k"], fontsize=8.5)
    ax.set_ylim(47.0, 85.5)
    ax.set_yticks([55, 65, 75])
    if show_ylabel:
        ax.set_yticklabels(["55%", "65%", "75%"], fontsize=8.6)
        ax.set_ylabel("Accuracy (%)", fontsize=8.8, fontweight="bold", labelpad=3)
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("Service Tokens / Q (k tok / Q)", fontsize=8.6, fontweight="bold", labelpad=4.0)
    ax.grid(True, color=COLORS["grid"], linestyle="--", alpha=0.45, zorder=0)


def main() -> None:
    setup_style()
    apply_large_typography(min_size=8.5)
    data = load_all_data()

    fig = plt.figure(figsize=(PRINT_WIDTH_IN, 7.75))

    ax_leg = fig.add_axes([0.02, 0.969, 0.96, 0.025], label="legend")
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=_lighten(PALETTE[1], 0.24), edgecolor=PALETTE[1], linewidth=0.9, label="ADMA · Initially correct"),
        Patch(facecolor=_lighten(PALETTE[2], 0.18), edgecolor=PALETTE[2], linewidth=0.9, label="ADMA · Initially uncredited"),
        Patch(facecolor=_lighten(PALETTE[3], 0.20), edgecolor=PALETTE[3], linewidth=0.9, label="Fixed debate · All questions"),
    ]
    ax_leg.legend(handles=handles, loc="center", ncol=3, frameon=False,
                  fontsize=8.5, handlelength=1.2, columnspacing=0.9, handletextpad=0.38)

    panel_left, panel_width = 0.112, 0.873
    ax_a = fig.add_axes([panel_left, 0.810, panel_width, 0.134])
    ax_b = fig.add_axes([panel_left, 0.618, panel_width, 0.132])
    ax_c = fig.add_axes([panel_left, 0.318, panel_width, 0.212])
    ax_d1 = fig.add_axes([panel_left, 0.046, 0.415, 0.168])
    ax_d2 = fig.add_axes([panel_left + 0.458, 0.046, 0.415, 0.168])

    _draw_challenge_selectivity(ax_a, data["primary"], data["factorial"], data["traj_steps"])
    _draw_token_violins(ax_b, data["primary"], data["factorial"], data["traj_steps"])
    _draw_depth_panel(ax_c, data["traj_steps"], data["factorial"])
    _draw_pareto_subpanel(ax_d1, data["factorial"], data["primary"], "35", PALETTE[1],
                          "Qwen3.5-35B-A3B (Matched)", show_ylabel=True)
    _draw_pareto_subpanel(ax_d2, data["factorial"], data["primary"], "36", PALETTE[0],
                          "Qwen3.6-35B-A3B (Untuned)", show_ylabel=False)

    fig.text(panel_left, 0.242, "(d) 2×2 Four-Role Accuracy–Token Frontier (Split by Backbone)",
             fontsize=9.8, fontweight="bold", color=COLORS["dark"], ha="left", va="bottom")

    verify_font_and_layout(fig, "fig5_efficiency_multipanel", min_pt=8.5)

    (SUB_ROOT / "Figures").mkdir(exist_ok=True)
    (SUB_ROOT / "source").mkdir(exist_ok=True)
    for out in [
        SUB_ROOT / "source/fig5_efficiency_multipanel.pdf",
        SUB_ROOT / "Figures/Figure_5.pdf",
    ]:
        fig.savefig(out, format="pdf", dpi=350)
    fig.savefig(SUB_ROOT / "Figures/Figure_5.png", format="png", dpi=350)
    print("Saved Figure 5 successfully.")


if __name__ == "__main__":
    main()
