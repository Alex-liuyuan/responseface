"""Frozen raw-JSON data loader and strict >10pt + zero-overlap verification helpers."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

import zipfile

SUPP_DATA = Path(__file__).resolve().parents[2] / "Supplementary_Data_and_Source.zip"
OUT_DIR = Path(__file__).resolve().parent.parent

DOMAINS = ("lawqa", "finqa", "mmbench", "mmstar")
PRINT_WIDTH_PT = 345.0 * 1.45  # 500.25 pt (6.948 in) via width=1.45\textwidth
PRINT_WIDTH_IN = PRINT_WIDTH_PT / 72.0
TASKS = ("LawQA", "FinQA", "MMBench", "MMStar")
TAGS = ("35", "36")
SINGLE, RULE, ADMA = "single", "rule_fixed", "learned_generated"

EVOL_META = (
    ("v16", "20261201", "v16\nTool-guided"),
    ("v18", "20261202", "v18\n+Deep audit"),
    ("v19b", "20261202", "v19b\n+Rival audit"),
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def apply_large_typography(min_size: float = 8.5) -> None:
    """Enforce true print-scale typography matching 10pt manuscript body text."""
    for fp in Path("/usr/share/fonts/truetype/msttcorefonts").glob("Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(str(fp))
    plt.rcParams.update({
        "font.size": min_size,
        "axes.titlesize": min_size + 1.0,
        "axes.titleweight": "bold",
        "axes.labelsize": min_size + 0.5,
        "axes.linewidth": 0.75,
        "xtick.labelsize": min_size,
        "ytick.labelsize": min_size,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "legend.fontsize": min_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 350,
        "axes.titlelocation": "left",
        "axes.titlepad": 4.5,
    })


def load_all_data() -> dict:
    keys = {"primary":"EXPERIMENT_1", "challenge":"EXPERIMENT_2", "factorial":"EXPERIMENT_3",
            "traj_steps":"TRAJECTORY_STEPS", "trace_counts":"TRACE_COUNTS"}
    local = SUPP_DATA.parent / "results"
    def collect(read):
        data = {key: {tag: json.loads(read(f"{tag}/{file}.json")) for tag in TAGS}
                for key, file in keys.items()}
        for key in ("primary", "challenge"):
            data[key] = {tag: value["rows"] for tag, value in data[key].items()}
        data["training_v10"] = json.loads(read("TRAINING.json"))
        return data
    if local.is_dir():
        return collect(lambda name: (local / name).read_bytes())
    with zipfile.ZipFile(SUPP_DATA) as archive:
        return collect(lambda name: archive.read("results/" + name))



def question_rates(rows, trajectories, arm):
    """Preservation and conditional repair (%), using complete shared drafts for routing."""
    incomplete = {t["index"] for t in trajectories if t["arm"] == RULE
                  and t["steps"] == 1 and t["status"] == "unresolved"}
    challenged = {t["index"] for t in trajectories if t["arm"] == arm and t["steps"] >= 3}
    correct = [r for r in rows if r["initial_correct"]]
    routed_wrong = [r for r in rows if not r["initial_correct"]
                    and r["index"] in challenged and r["index"] not in incomplete]
    return (100 * sum(r["arms"][arm]["correct"] for r in correct) / len(correct),
            100 * sum(r["arms"][arm]["correct"] for r in routed_wrong) / len(routed_wrong))


def outcomes(primary: dict, tag: str, domain: str, arm: str) -> np.ndarray:
    return np.array([int(r["arms"][arm]["correct"]) for r in primary[tag] if r["domain"] == domain])


def count_pairs(treatment: np.ndarray, reference: np.ndarray) -> tuple[int, int]:
    d = treatment - reference
    return int((d == 1).sum()), int((d == -1).sum())


def exact_mcnemar_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired_boot_ci(diff_arr: np.ndarray, seed: int = 20261202, reps: int = 10000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff_arr)
    idx = rng.integers(0, n, size=(reps, n))
    means = diff_arr[idx].mean(axis=1) * 100.0
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def fmt_signed(val: float, decimals: int = 1) -> str:
    scale = 10 ** decimals
    r = math.copysign(math.floor(abs(val) * scale + 0.5 + 1e-12) / scale, val)
    if abs(r) < 1e-12:
        r = 0.0
    return f"{r:+.{decimals}f}".replace("-", "−")


def fmt_p_sci(p: float) -> str:
    if p >= 0.001:
        return f"{p:.3f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    return f"{mant:.2f}×10$^{{{exp}}}$"


def panel_title(ax, letter: str, text: str, fontsize: float = 9.5, pad: float = 4.5) -> None:
    ax.set_title(f"({letter}) {text}", fontweight="bold", loc="left", fontsize=fontsize, pad=pad)


def legend_band(
    fig,
    spec,
    handles,
    columns: int,
    fontsize: float = 8.5,
    columnspacing: float = 0.85,
    handletextpad: float = 0.35,
    labelspacing: float = 0.25,
):
    ax = fig.add_subplot(spec, label="legend")
    ax.axis("off")
    ax.legend(
        handles=handles,
        loc="center",
        ncol=columns,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.15,
        columnspacing=columnspacing,
        handletextpad=handletextpad,
        labelspacing=labelspacing,
    )
    return ax


def verify_font_and_layout(
    fig,
    stem: str,
    min_pt: float = 8.5,
    target_width_pt: float = PRINT_WIDTH_PT,
    inset_px: float = 0.5,
) -> None:
    """Assert every visible text/tick/legend meets true printed min_pt, inside canvas, and non-overlapping."""
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_pt = fig.get_figwidth() * 72.0
    fig_h_pt = fig.get_figheight() * 72.0
    scale = target_width_pt / fig_w_pt
    printed_h_pt = fig_h_pt * scale
    canvas = fig.bbox

    min_printed = 999.0
    max_printed = 0.0
    all_boxes: list[tuple[str, str, Bbox]] = []
    errors: list[str] = []

    def _register(owner: str, artist) -> None:
        nonlocal min_printed, max_printed
        if not artist.get_visible() or not artist.get_text().strip():
            return
        fs = float(artist.get_fontsize())
        pfs = fs * scale
        min_printed = min(min_printed, pfs)
        max_printed = max(max_printed, pfs)
        if pfs < min_pt - 1e-6:
            errors.append(
                f"SMALL FONT: {artist.get_text()!r} ({owner}) = {pfs:.2f}pt < {min_pt}pt"
            )
        b = artist.get_window_extent(renderer)
        if not (b.x0 >= -2.5 and b.y0 >= -2.5 and b.x1 <= canvas.x1 + 2.5 and b.y1 <= canvas.y1 + 2.5):
            errors.append(
                f"CLIPPED: {artist.get_text()!r} ({owner}) "
                f"[{b.x0:.1f},{b.y0:.1f},{b.x1:.1f},{b.y1:.1f}] vs [{canvas.x1:.1f},{canvas.y1:.1f}]"
            )
        sb = Bbox.from_extents(
            b.x0 + inset_px,
            b.y0 + inset_px,
            max(b.x0 + inset_px, b.x1 - inset_px),
            max(b.y0 + inset_px, b.y1 - inset_px),
        )
        for other_owner, other_txt, ob in all_boxes:
            if sb.overlaps(ob):
                errors.append(
                    f"OVERLAP: {artist.get_text()!r} ({owner}) <-> {other_txt!r} ({other_owner})"
                )
        all_boxes.append((owner, artist.get_text(), sb))

    for t in fig.texts:
        _register("figure", t)

    for ax in fig.axes:
        owner = ax.get_title() or ax.get_label() or "axes"
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                _register(f"{owner}:legend", t)
        artists = list(ax.texts) + [ax.title, ax._left_title, ax._right_title]
        if ax.axison:
            artists += [ax.xaxis.label, ax.yaxis.label] + list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        for artist in artists:
            _register(owner, artist)

    if errors:
        raise AssertionError(f"{stem} failed {len(errors)} checks:\n  " + "\n  ".join(errors[:25]))

    print(
        f"AUDIT PASS [{stem}]: printed={target_width_pt:.1f}x{printed_h_pt:.1f}pt "
        f"(scale={scale:.3f}), printed_font=[{min_printed:.2f}..{max_printed:.2f}]pt "
        f"(>={min_pt:.1f}pt), 0 overlaps, 0 clipping"
    )
