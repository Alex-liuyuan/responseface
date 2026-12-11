"""Re-score every archived answer and reassemble its question-level outcome."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "implementation"))
from scripts.data import GoldRecord, score, score_training


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify(tag):
    panel = json.loads((ROOT / "results/PANEL.json").read_text())["panel"]
    folder = ROOT / "raw" / tag
    gold = {}
    for row in read_rows(ROOT / "raw/frozen/scoring_keys.jsonl"):
        i, j = row["index"], row["variant"]
        assert (row["domain"], row["base_id"], row["input_hash"]) == (
            panel[i]["domain"], panel[i]["base_id"], panel[i]["input"][j])
        gold[i, j] = GoldRecord(row["domain"], SimpleNamespace(dataset_id=row["domain"],
            answer=row["answer"], options=row["labels"], base_id=row["base_id"]))
    initial = {}
    for row in read_rows(folder / "first.jsonl.gz"):
        state = row["files"]["FIRST.json"]["state"]
        proposed = state["proposals"].get(state["current"])
        key = row["index"], row["variant"]
        assert state["input_sha256"] == panel[key[0]]["input"][key[1]]
        assert key not in initial
        initial[key] = bool(proposed and score(gold[key], proposed["candidate"]["answer"]))
    assert gold.keys() == initial.keys()
    for exp in (1, 2, 3):
        by_arm = defaultdict(dict)
        count = 0
        for row in read_rows(folder / f"trajectories_{exp}.jsonl.gz"):
            i, j, arm = row["index"], row["variant"], row["arm"]
            trace = row["trace"]
            accepted = trace["status"] == "accept"
            answer = trace["answer"]
            correct = accepted and score(gold[i, j], answer)
            challenge = next((e for e in trace["events"] if e["operation"] == "challenge"), None)
            values = {k: trace[k] for k in ("calls", "tokens", "charged", "elapsed_ms", "shared_tokens")}
            values.update(correct=correct, submitted=accepted,
                          strict_correct=correct and score_training(gold[i, j], answer),
                          findings=int(bool(challenge and challenge["outcome"].get("issues"))))
            if arm != "single":
                assert trace["final"]["input_sha256"] == panel[i]["input"][j]
            assert j not in by_arm[i, arm]
            by_arm[i, arm][j] = values
            count += 1
        for record in read_rows(folder / f"experiment_{exp}.jsonl"):
            i = record["index"]
            variants = range(len(panel[i]["input"]))
            assert record["initial_correct"] == all(initial[i, j] for j in variants)
            for arm, expected in record["arms"].items():
                group = by_arm.pop((i, arm))
                assert set(variants) == group.keys()
                values = [group[j] for j in variants]
                actual = {k: sum(r[k] for r in values) for k in
                          ("calls", "tokens", "charged", "elapsed_ms", "shared_tokens", "findings")}
                actual.update({k: all(r[k] for r in values) for k in ("correct", "strict_correct", "submitted")})
                actual["permutations"] = len(values)
                if actual != expected:
                    raise ValueError(f"Trace mismatch for {tag}/{exp}/{i}/{arm}")
        assert not by_arm
        print(f"{tag} experiment {exp}: {count} trajectories match every archived outcome")


if __name__ == "__main__":
    for tag in ("35", "36"):
        verify(tag)
