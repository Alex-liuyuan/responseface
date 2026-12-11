"""Recompute base-question transitions, draft fallback and first-challenge projections."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
for version in ("35", "36"):
    def read(name):
        return json.loads((ROOT / version / (name + ".json")).read_text())
    rows = read("EXPERIMENT_3")["rows"]
    print("Backbone", version)
    for arm in ("rule_fixed", "learned_fixed", "rule_generated", "learned_generated"):
        pairs = [(row["initial_correct"], row["arms"][arm]) for row in rows]
        wrong = sum(c and a["submitted"] and not a["correct"] for c, a in pairs)
        incomplete = sum(c and not a["submitted"] for c, a in pairs)
        repairs = sum(not c and a["correct"] for c, a in pairs)
        correct = sum(a["correct"] for _, a in pairs)
        print(arm, dict(correct=correct, wrong_from_correct=wrong,
                        incomplete_from_correct=incomplete, repairs=repairs,
                        fallback_score=correct+incomplete,
                        tokens_per_correct=round(sum(a["tokens"] for _, a in pairs)/correct)))
    blocked = {t["index"] for t in read("TRAJECTORY_STEPS")
               if t["arm"] == "rule_fixed" and t["steps"] == 1 and t["status"] == "unresolved"}
    sample = read("EXPERIMENT_2")["rows"]
    assert len(blocked) == (16 if version == "35" else 14)
    assert not blocked.intersection(r["index"] for r in sample)
    for eligible_only in (True, False):
        panel = [r for r in rows if not eligible_only or r["index"] not in blocked]
        weighted = 0.0
        for domain, initial in {(r["domain"], r["initial_correct"]) for r in panel}:
            def match(r):
                return r["domain"] == domain and r["initial_correct"] == initial
            group = [r for r in sample if match(r)]
            gain = sum(int(r["arms"]["generated_challenge"]["correct"]) -
                       int(r["arms"]["fixed_challenge"]["correct"]) for r in group)
            weighted += sum(match(r) for r in panel) * gain / len(group)
        print("Standardized difference (pp)", len(panel), round(100 * weighted / len(panel), 2))
