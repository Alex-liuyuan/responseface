"""Run the frozen ADMA paper comparisons with a gold-free execution path."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from math import comb
from pathlib import Path
from random import Random
from threading import local
from time import perf_counter

import numpy as np
import torch

from budgeted.client import BudgetedClient
from central.guidance_grounding import evidence_anchors, holding_facts, terms
from central.protocol import Directive, ROLES, legal, repair_route
from central.roles import RoleGateway
from central.runtime import Kernel, generated_strategies
from core.contracts import AttemptFailed, BudgetExceeded, FatalRunError, digest
from core.ledger import atomic, exclusive_lock, file_hash, immutable, load
from experiments.evaluation_repair_20261112.answer_adapter import option_answer
from experiments.multiround_advantage_20261111.counter import create_counter
from five_layer.api import load_gateway
from scripts.data import score, score_training
DOMAINS = ("lawqa", "finqa", "mmbench", "mmstar")
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261127
ENV = Path(".env")


LIMIT = 48000
STEPS = 12
CALLS = 64
PRIMARY = ("single", "rule_fixed", "learned_generated")
CROSS = ("rule_generated", "learned_fixed")
CHALLENGE = ("fixed_challenge", "generated_challenge")


def stable_seed(*parts):
    return int(digest([SEED, *parts])[:15], 16)


def fixed_instruction(board, move):
    anchor = move.target or "E0"
    question = " ".join(board.view.question.split())
    features = evidence_anchors(board.view, detailed=True)
    domain = board.view.domain
    if features.get("citation_excerpt"):
        relevant = set(features.get("option_distinctions", ()))
        facts = holding_facts(features["citation_excerpt"])
        focus = sorted(relevant & terms(facts)) or sorted(relevant)
        cues = ", ".join(focus[:6])
        return (f"{anchor}: Compare each condition in the cited holding with the preceding facts "
                f"and distinguish the strongest alternative. Check the distinct conditions around {cues}.")
    if features.get("spatial_referent"):
        return (f"{anchor}: Compare the subjects' positions to locate the {features['spatial_referent']} subject, "
                f"then inspect its requested attribute. Check the task: {question[:200]}")
    if features.get("ratio_rows"):
        first, second = features["ratio_rows"]
        return f"{anchor}: Divide {first} by {second} using the corresponding totals and verify the units."
    operation = {
        "propose": "Calculate or determine the answer using the original evidence.",
        "revise": "Verify the material objections and revise the candidate from source evidence.",
        "challenge": "Compare the active claim to the original evidence and identify the most material discrepancy.",
        "review_revision": "Check whether the cited discrepancy still applies to the current version.",
        "arbitrate": "Verify the current proposal and independently consider each outstanding issue.",
    }.get(move.operation, "Identify the material disagreement and the evidence that would resolve it.")
    if domain == "finqa":
        operation += " Check operand order, units and sign."
    return f"{anchor}: {operation} Task: {question[:240]}"


def select_rule(board, choices):
    by_operation = {move.operation: move for move in reversed(choices)}
    if not board.current:
        order = ("propose", "interpret_round", "abstain")
    elif board.open_issues():
        current = board.proposals[board.current]
        review = ("review_revision",) if current.responses else ()
        order = ("finish", *review, "revise", "arbitrate", "verify", "interpret_round",
                 "review_revision", "challenge", "abstain")
    else:
        order = ("finish", "challenge", "arbitrate", "verify", "revise",
                 "interpret_round", "prepare_arbitration", "abstain")
    return next((by_operation[op] for op in order if op in by_operation), choices[0])


class Experiment:
    def step(self, kernel, board, move, actor, directory, index, *, generated):
        profiles = generated_strategies(board, move)
        profile = max(profiles, key=lambda value: (
            value.name == "independent_recalculation" if move.operation == "verify" else value.name == "focused",
            value.tokens,
        ))
        path = f"step/{index:02}/{move.operation}/{move.target or 'E0'}"
        if move.role not in ROLES:
            result = kernel.execute(board, move, profile, path)
            return {"operation": move.operation, "target": move.target, **result}
        record = directory / f"step_{index:02}_instruction.json"
        if record.exists():
            generation = load(record)
        elif generated:
            rng = torch.Generator().manual_seed(stable_seed(board.view.row_id, index, move.operation))
            generation = actor.instruct_for_supervision(board, move, profile, rng)
            # The status and issued text suffice to replay execution, without saving decoder buffers.
            generation = {key: generation[key] for key in ("instruction", "valid", "decoder_attempts")
                          if key in generation}
            immutable(record, generation)
        else:
            generation = {"instruction": fixed_instruction(board, move), "valid": True}
            immutable(record, generation)
        result = kernel.execute_generated(board, move, profile, path, generation)
        return {"operation": move.operation, "target": move.target, "generation": generation, **result}

    def first(self, view, directory, limit):
        kernel = self.kernel(directory, limit)
        board = kernel.new_board(view)
        board.allow_first_revision = True
        board.allow_recovery = True
        board.rehearing_revision_limit = 8
        trace = self.step(kernel, board, Directive("propose"), None, directory, 0, generated=False)
        immutable(directory / "FIRST.json", {"event": trace, "state": board.snapshot()})
        return board

    def four_roles(self, initial, directory, actor, arm):
        result_path = directory / "TRACE.json"
        if result_path.is_file():
            return load(result_path)
        board = deepcopy(initial)
        kernel = self.kernel(directory, board.budget.token_limit)
        events = []
        intervention = arm in CHALLENGE
        flags = (arm.startswith("learned"), arm.endswith("_generated"))
        started = perf_counter()
        if board.current:
            for index in range(1, STEPS):
                if board.status != "running":
                    break
                choices = legal(board)
                if intervention and index == 1:
                    move = Directive("challenge", board.current)
                    if move not in choices:
                        break
                    generated = arm == "generated_challenge"
                else:
                    choices = repair_route(board, choices) or choices
                    move = actor.select("schedule", board, choices)[0] if flags[0] else select_rule(board, choices)
                    generated = flags[1]
                events.append(self.step(kernel, board, move, actor, directory, index, generated=generated))
        if board.status == "running":
            board.status = "unresolved"
            board.reason = "step_limit" if initial.current else "shared_proposal_failed"
        candidate = board.proposals.get(board.current)
        trace = dict(status=board.status, reason=board.reason,
                     answer=candidate.candidate.answer if board.status == "accept" else "",
                     last_candidate=candidate.candidate.answer if candidate else "",
                     issues=len(board.issues), calls=board.budget.used, tokens=board.budget.actual_tokens,
                     charged=board.budget.committed_tokens, elapsed_ms=(perf_counter() - started) * 1000,
                     input_tokens=board.budget.input_tokens, output_tokens=board.budget.output_tokens,
                     shared_calls=initial.budget.used, shared_tokens=initial.budget.actual_tokens,
                     events=events, final=board.snapshot())
        if trace["charged"] > initial.budget.token_limit:
            raise FatalRunError("Branch exceeded its allocation")
        immutable(result_path, trace)
        return trace

    def single(self, view, directory, limit):
        result_path = directory / "TRACE.json"
        if result_path.is_file():
            return load(result_path)
        kernel = self.kernel(directory, limit)
        board = kernel.new_board(view)
        client = kernel.gateway.clients["proposer"]
        messages = kernel.gateway.messages.messages(view, "propose", None, candidate_output=False)
        messages[0]["content"] = (
            "Solve the original problem independently. Work through the relevant evidence and "
            "double-check your answer, including units, sign and correct option key. Return one JSON "
            'object with fields answer, reasoning and confidence from 0 to 1. Put the final answer alone in answer.'
        )
        context = {"domain": view.domain, "base_id": view.base_id, "row_id": view.row_id,
                   "operation": "independent_reasoning", "minimum_output": 192}

        def validate(raw, _):
            answer = option_answer(raw.get("answer"), view.options)
            if answer is None or not str(answer).strip() or (view.options and answer not in dict(view.options)):
                raise ValueError("Missing or invalid answer")
            return str(answer), str(raw.get("reasoning", "")), raw.get("confidence", 0)

        answer = ""
        started = perf_counter()
        try:
            answer, reasoning, confidence = client.ask("direct", messages, board.budget, context, validate,
                                                       compact_retry=messages)
            if isinstance(confidence, (float, int)) and confidence < 0.85:
                review = messages + [
                    {"role": "assistant", "content": str({"answer": answer, "reasoning": reasoning})},
                    {"role": "user", "content": "Recheck the evidence and give the final answer in the same JSON format."},
                ]
                try:
                    answer, _, _ = client.ask("recheck", review, board.budget, context, validate,
                                               compact_retry=review)
                except (AttemptFailed, BudgetExceeded):
                    pass
        except (AttemptFailed, BudgetExceeded):
            pass
        trace = dict(status="accept" if answer else "unresolved", reason="" if answer else "missing_submission",
                     answer=answer, last_candidate=answer, issues=0, calls=board.budget.used,
                     tokens=board.budget.actual_tokens, charged=board.budget.committed_tokens,
                     input_tokens=board.budget.input_tokens, output_tokens=board.budget.output_tokens,
                     elapsed_ms=(perf_counter() - started) * 1000, events=[], shared_tokens=0, shared_calls=0)
        immutable(result_path, trace)
        return trace

    def run_group(self, item, arms, stage):
        index, pairs = item
        actor = self.actors[index % len(self.actors)]
        base = self.out / stage / f"{index:04}"
        output = base / "RESULT.json"
        if output.is_file():
            return load(output)
        scores = {arm: [] for arm in arms}
        initial = []
        order = list(arms)
        view0 = pairs[0][0]
        Random(stable_seed(view0.domain, view0.base_id, stage)).shuffle(order)
        for j, (view, gold) in enumerate(pairs):
            limit = LIMIT // len(pairs) + int(j < LIMIT % len(pairs))
            directory = base / f"row_{j:02}"
            board = self.first(view, self.out / "first" / f"{index:04}" / f"row_{j:02}", limit)
            candidate = board.proposals.get(board.current)
            initial.append(bool(candidate and score(gold, candidate.candidate.answer)))
            for arm in order:
                sub = directory / arm
                trace = (self.single(view, sub, limit) if arm == "single"
                         else self.four_roles(board, sub, actor, arm))
                checked = bool(trace["status"] == "accept" and score(gold, trace["answer"]))
                challenge = next((event for event in trace["events"] if event["operation"] == "challenge"), None)
                finding = bool(challenge and challenge["outcome"].get("issues"))
                scores[arm].append({
                    "correct": checked, "strict_correct": bool(checked and score_training(gold, trace["answer"])),
                    "submitted": trace["status"] == "accept", "calls": trace["calls"],
                    "tokens": trace["tokens"], "charged": trace["charged"], "finding": finding,
                    "elapsed_ms": trace["elapsed_ms"], "shared_tokens": trace["shared_tokens"],
                })
        summary = {}
        for arm, rows in scores.items():
            summary[arm] = {key: sum(row[key] for row in rows) for key in ("calls", "tokens", "charged", "elapsed_ms", "shared_tokens")}
            summary[arm].update(correct=all(row["correct"] for row in rows),
                                strict_correct=all(row["strict_correct"] for row in rows),
                                submitted=all(row["submitted"] for row in rows),
                                findings=sum(row["finding"] for row in rows), permutations=len(rows))
            if summary[arm]["charged"] > LIMIT:
                raise FatalRunError("Base-question budget exceeded")
        result = dict(index=index, domain=view0.domain, base_id=view0.base_id,
                      initial_correct=all(initial), arms=summary)
        immutable(output, result)
        return result


def interval(differences, domains):
    rng = np.random.default_rng(SEED)
    blocks = [np.asarray(differences)[np.asarray(domains) == domain] for domain in sorted(set(domains))]
    replay = np.zeros(10000)
    for block in blocks:
        for start in range(0, len(replay), 200):
            replay[start:start + 200] += rng.choice(block, size=(200, len(block))).sum(axis=1)
    return [float(x) for x in np.quantile(replay / len(differences), [.025, .975])]


def contrast(rows, left, right):
    values = [int(row["arms"][left]["correct"]) - int(row["arms"][right]["correct"]) for row in rows]
    wins, losses = values.count(1), values.count(-1)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    return dict(n=len(rows), wins=wins, losses=losses, difference=sum(values) / len(values),
                interval=interval(values, [row["domain"] for row in rows]), p_exact=p)


def totals(rows, arms):
    return {arm: {key: sum(row["arms"][arm][key] for row in rows)
                  for key in ("correct", "strict_correct", "submitted", "calls", "tokens", "charged",
                              "findings", "permutations", "shared_tokens", "elapsed_ms")} for arm in arms}


def factorial(rows):
    domains = [row["domain"] for row in rows]
    routing, guidance, interaction = [], [], []
    for row in rows:
        a, b, c, d = (int(row["arms"][arm]["correct"])
                      for arm in ("rule_fixed", "rule_generated", "learned_fixed", "learned_generated"))
        routing.append(((c - a) + (d - b)) / 2)
        guidance.append(((b - a) + (d - c)) / 2)
        interaction.append((d - b) - (c - a))
    return {name: {"effect": sum(values) / len(values), "interval": interval(values, domains)}
            for name, values in (("routing", routing), ("guidance", guidance), ("interaction", interaction))}


def publish_status(out, stage, done, target):
    document = dict(stage=stage, completed=done, expected=target)
    atomic(out / "STATE.json", document)
    print(document, flush=True)


def parallel(experiment, items, arms, stage, workers):
    def work(item):
        return experiment.run_group(item, arms, stage)

    rows = []
    publish_status(experiment.out, stage, 0, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(work, items):
            rows.append(row)
            if len(rows) % 8 == 0 or len(rows) == len(items):
                publish_status(experiment.out, stage, len(rows), len(items))
    return rows

