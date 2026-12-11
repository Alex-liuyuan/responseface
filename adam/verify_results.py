"""Compare original per-question run outputs with every archived analysis row."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(tag):
    primary = {}
    counts = []
    for number in (1, 2, 3):
        raw = ROOT / "raw" / tag / f"experiment_{number}.jsonl"
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        reference = json.loads((ROOT / "results" / tag / f"EXPERIMENT_{number}.json").read_text())["rows"]
        if number == 1:
            primary = {r["index"]: r for r in rows}
        if number == 3:
            for r in rows:
                baseline = primary[r["index"]]
                if baseline["base_id"] != r["base_id"]:
                    raise ValueError("Mismatched shared base question")
                r["arms"] = {**baseline["arms"], **r["arms"]}
        if sorted(rows, key=lambda r: r["index"]) != sorted(reference, key=lambda r: r["index"]):
            raise ValueError(f"Archived rows differ for {tag}/experiment_{number}")
        counts.append(len(rows))
    totals = {arm: sum(r["arms"][arm]["correct"] for r in primary.values())
              for arm in ("rule_fixed", "learned_generated")}
    print(tag, "questions per experiment", counts, "correct submissions", totals)


if __name__ == "__main__":
    for backbone in ("35", "36"):
        verify(backbone)
