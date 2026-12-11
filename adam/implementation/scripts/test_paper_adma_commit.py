"""Exercise legal, answer-free submission on the eight ADMA development questions."""
import argparse
from collections import Counter
from pathlib import Path

from central.protocol import Directive, legal
from core.ledger import exclusive_lock, file_hash, immutable, load
from scripts import run_paper_adma as paper
from scripts.report_paper_adma import render


class CommitExperiment(paper.Experiment):
    def step(self, kernel, board, move, actor, directory, index, *, generated):
        prior = board.last_result or {}
        review_completed = (prior.get("operation") == "review_revision"
                            and prior.get("disposition") == "withdraw"
                            and prior.get("version") == board.current
                            and not board.open_issues())
        if getattr(self, "arbitrate_after_review", False) and review_completed and move.operation == "challenge":
            arbitration = Directive("arbitrate", board.current)
            if arbitration in legal(board):
                move = arbitration
        event = super().step(kernel, board, move, actor, directory, index, generated=generated)
        outcome = event["outcome"]
        ruling = outcome.get("ruling", {})
        finish = Directive("finish", board.current)
        if (move.operation == "arbitrate" and outcome.get("registered")
                and ruling.get("label") == "accept" and ruling.get("version") == board.current
                and finish in legal(board)):
            event["protocol_submission"] = super().step(
                kernel, board, finish, actor, directory, index, generated=False)
        return event


def execute_trials(exp, items, workers):
    out = exp.out
    primary = paper.parallel(exp, items, paper.PRIMARY, "experiment_1", workers)
    immutable(out / "EXPERIMENT_1.json", {
        "n": len(primary), "rows": primary, "totals": paper.totals(primary, paper.PRIMARY),
        "learning_vs_rule": paper.contrast(primary, "learned_generated", "rule_fixed"),
        "rule_vs_single": paper.contrast(primary, "rule_fixed", "single"),
    })
    selected = []
    counts = Counter()
    for i, pairs in items:
        key = primary[i]["domain"], primary[i]["initial_correct"]
        if counts[key] >= (30 if key[1] else 60):
            continue
        if all(load(out / "first" / f"{i:04}" / f"row_{j:02}" / "FIRST.json")["state"]["current"]
               for j in range(len(pairs))):
            selected.append((i, pairs))
            counts[key] += 1
    immutable(out / "CHALLENGE_PANEL.json", {
        "indices": [i for i, _ in selected],
        "by_domain": {domain: {"correct": counts[domain, True], "incorrect": counts[domain, False]}
                      for domain in paper.DOMAINS},
    })
    challenge = paper.parallel(exp, selected, paper.CHALLENGE, "experiment_2", workers)
    strata = {}
    for correct in (False, True):
        rows = [row for row in challenge if row["initial_correct"] == correct]
        if rows:
            strata["initial_correct" if correct else "initial_wrong"] = {
                "n": len(rows), "totals": paper.totals(rows, paper.CHALLENGE),
                "effect": paper.contrast(rows, "generated_challenge", "fixed_challenge"),
            }
    immutable(out / "EXPERIMENT_2.json", {"strata": strata, "rows": challenge})
    cross = paper.parallel(exp, items, paper.CROSS, "experiment_3", workers)
    merged = [left | {"arms": left["arms"] | right["arms"]}
              for left, right in zip(primary, cross, strict=True)]
    immutable(out / "EXPERIMENT_3.json", {
        "n": len(merged), "rows": merged, "effects": paper.factorial(merged),
        "totals": paper.totals(merged, ("rule_fixed", *paper.CROSS, "learned_generated")),
    })
    render(out)
    paper.publish_status(out, "done", len(items), len(items))

