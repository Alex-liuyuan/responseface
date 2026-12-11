"""Render manuscript tables and plot data from the paired question records."""
from collections import Counter
from json import loads
from math import comb
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
MODELS = ("35", "36")
DOMAINS = {"lawqa": "LawQA", "finqa": "FinQA", "mmbench": "MMBench", "mmstar": "MMStar"}
PRIMARY = {"single": "Single model", "rule_fixed": "Rule-based", "learned_generated": "ADMA"}
CELLS = {
    "rule_fixed": "Rule / fixed",
    "rule_generated": "Rule / generated",
    "learned_fixed": "Learned / fixed",
    "learned_generated": "Learned / generated",
}
CHALLENGE = {"fixed_challenge": "Fixed first challenge", "generated_challenge": "Generated first challenge"}


def table(file, caption, label, spec, header, rows):
    (ROOT / file).write_text("\n".join([
        r"\begin{table}[!htbp]", r"\centering\small\setlength{\tabcolsep}{3pt}",
        fr"\caption{{{caption}}}", fr"\label{{{label}}}",
        fr"\begin{{tabular}}{{{spec}}}", r"\toprule",
        " & ".join(header) + r" \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]))


def row(*cells):
    return " & ".join(map(str, cells)) + r" \\"


def sci(p):
    mantissa, exponent = f"{p:.2e}".split("e")
    return fr"$ {mantissa}\times10^{{{int(exponent)}}} $"


def label(tag):
    return f"Qwen3.{tag[-1]}"


def compact(label_text):
    return fr"\makecell{{{label_text}}}"


def sign_flip(values):
    frequencies = Counter({0: 1})
    count = 0
    for value in values:
        if value == 0:
            continue
        updated = Counter()
        for total, frequency in frequencies.items():
            updated[total - value] += frequency
            updated[total + value] += frequency
        frequencies = updated
        count += 1
    observed = abs(sum(values))
    return sum(freq for value, freq in frequencies.items() if abs(value) >= observed) / 2**count


def paired_counts(rows, treatment, control):
    differences = [
        int(item["arms"][treatment]["correct"]) - int(item["arms"][control]["correct"])
        for item in rows
    ]
    wins, losses = differences.count(1), differences.count(-1)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return wins, losses, p


def effect_interval(effect, interval):
    return f"${100 * effect:+.2f}$ [${100 * interval[0]:+.2f}$, ${100 * interval[1]:+.2f}$]"


def load_trials(tag):
    folder = ROOT / "results" / tag
    return [loads((folder / f"EXPERIMENT_{number}.json").read_text()) for number in (1, 2, 3)]


def cost_line(name, values, traces):
    count = len(values)
    return [
        name, f'{sum(item["submitted"] for item in values)}/{count}',
        f'{sum(item["tokens"] for item in values) / count:,.0f}',
        f'{sum(item["calls"] for item in values) / count:.2f}',
        f'{median(item["elapsed_ms"] for item in values) / 1000:.2f}',
        "--" if traces is None else f'{traces["decisions"] / traces["trajectories"]:.2f}',
        sum(item["strict_correct"] for item in values),
    ]


def render():
    primary, challenge, factorial, supplement, strata, effects = [], [], [], [], [], []
    for tag in MODELS:
        e1, e2, e3 = load_trials(tag)
        stage_info = loads((ROOT / "results" / tag / "TRACE_COUNTS.json").read_text())
        for method, name in PRIMARY.items():
            values = [item["arms"][method] for item in e1["rows"]]
            correct = sum(item["correct"] for item in values)
            acc = f"{correct / len(values):.2%}".replace("%", r"\%")
            primary.append(row(
                label(tag), name,
                *(sum(item["correct"] for item, result in zip(values, e1["rows"])
                      if result["domain"] == domain) for domain in DOMAINS),
                f"{correct}/640 ({acc})",
                f'{sum(item["tokens"] for item in values) / len(values):,.0f}',
            ))
        if tag == "35":
            primary.append(r"\addlinespace")

        for code, initial in (("initial_correct", "Correct"), ("initial_wrong", "Incorrect")):
            stratum = e2["strata"][code]
            value = stratum["effect"]
            counts = [stratum["totals"][a]["correct"] for a in CHALLENGE]
            challenge.append(row(
                label(tag), initial, stratum["n"], *counts,
                effect_interval(value["difference"], value["interval"]),
                f'{value["wins"]}/{value["losses"]}', sci(value["p_exact"]),
            ))
        for domain, name in DOMAINS.items():
            selected = Counter(item["initial_correct"] for item in e2["rows"] if item["domain"] == domain)
            strata.append(row(label(tag), name, selected[True], selected[False]))
        if tag == "35":
            challenge.append(r"\addlinespace")
            strata.append(r"\addlinespace")

        for arm, name in (*CELLS.items(), *CHALLENGE.items(), ("single", "Single model")):
            stage = e2 if arm in CHALLENGE else e1 if arm == "single" else e3
            values = [item["arms"][arm] for item in stage["rows"]]
            supplement.append(row(label(tag), *cost_line(name, values, stage_info.get(arm) if arm != "single" else None)))
        if tag == "35":
            supplement.append(r"\addlinespace")
        factorial.append(row(label(tag), *(e3["totals"][arm]["correct"] for arm in CELLS)))

        counts = [tuple(int(item["arms"][arm]["correct"]) for arm in CELLS) for item in e3["rows"]]
        raw = {
            "routing": sign_flip([c + d - a - b for a, b, c, d in counts]),
            "guidance": sign_flip([b + d - a - c for a, b, c, d in counts]),
        }
        first, second = sorted(raw, key=raw.get)
        adjusted = {first: min(1, 2 * raw[first])}
        adjusted[second] = max(raw[second], adjusted[first])
        for key, name in (("routing", "Learned scheduling"), ("guidance", "Generated instructions"),
                          ("interaction", "Interaction")):
            value = e3["effects"][key]
            effects.append(row(label(tag), name, effect_interval(value["effect"], value["interval"]),
                               sci(adjusted[key]) if key in adjusted else "--"))
        wins, losses, p = paired_counts(e1["rows"], "learned_generated", "single")
        print(f"{label(tag)} ADMA vs. single: {wins} wins, {losses} losses, p={p:.8g}")
        print(f"{label(tag)} Holm adjusted: {adjusted}")

        main = e1["learning_vs_rule"]
        wrong = e2["strata"]["initial_wrong"]["effect"]
        series = [(main["difference"], main["interval"]), (wrong["difference"], wrong["interval"])]
        series.extend((e3["effects"][key]["effect"], e3["effects"][key]["interval"])
                      for key in ("routing", "guidance", "interaction"))
        offset = 0.115 if tag == "35" else -0.115
        points = [f"{value * 100:.6f} {index + offset:.3f} {(value-low)*100:.6f} {(high-value)*100:.6f}"
                  for index, (value, (low, high)) in zip(reversed(range(1, 6)), series)]
        (ROOT / "results" / f"effects{tag}.dat").write_text(
            "effect row lower upper\n" + "\n".join(points) + "\n")

    table("table_primary.tex",
          r"Matched-budget comparison. Each dataset column gives correct submissions out of 160. Tokens are mean task-service tokens per base question.", "tab:primary",
          "@{}llrrrrrr@{}", ["Backbone", "Method", *DOMAINS.values(), "Overall", "Tokens"], primary)
    table("table_challenge.tex",
          r"Matched first-challenge intervention. Fixed and generated columns count correct final submissions. Differences and their 95\% CIs are in percentage points. W/L gives paired wins and losses of generated over fixed instructions.",
          "tab:challenge", "@{}llrrrlrr@{}",
          ["Backbone", "Initial draft", "$n$", "Fixed", "Generated", "Difference [95\\% CI]", "W/L", "$p$"],
          challenge)
    table("table_factorial.tex",
          r"Factorial ablation. Cells count correct submissions out of 640 for each combination of scheduler and instruction policy.",
          "tab:factorial", "@{}lrrrr@{}", [
              "Backbone", compact(r"Rule\\fixed"), compact(r"Rule\\generated"),
              compact(r"Learned\\fixed"), compact(r"Learned\\generated"),
          ], factorial)
    table("table_supp_costs.tex",
          r"Submission coverage and resource measurements. Tokens and calls are means per base question, time is the median branch duration in seconds, and steps are means per four-role trajectory. Strict gives the count under stricter answer matching.",
          "tab:cost", "@{}llrrrrrr@{}",
          ["Backbone", "Configuration", "Submitted", "Tokens", "Calls", "Time (s)", "Steps", "Strict"], supplement)
    table("table_supp_strata.tex",
          r"First-challenge panel composition by initial proposal correctness.",
          "tab:strata", "@{}llrr@{}", ["Backbone", "Dataset", "Correct", "Incorrect"], strata)
    table("table_supp_effects.tex",
          r"Factorial effects on correct submissions in percentage points. Tests for the two average main effects are adjusted within each backbone.",
          "tab:supp_effects", "@{}lllr@{}",
          ["Backbone", "Contrast", "Effect [95\\% CI]", "Holm $p$"], effects)


if __name__ == "__main__":
    render()
