"""One trainable controller with masked scheduling and role strategy heads."""
from dataclasses import asdict
from hashlib import blake2b
import re

import torch
from torch import nn

from central.protocol import BY_OPERATION, ROLES
from core.contracts import digest


STAGES = ("schedule", "strategy")
OPERATIONS = tuple(BY_OPERATION)
PROFILES = ("protocol", "exact_quote", "independent_recalculation", "focused", "independent_first",
            "source_only", "cached_packet")
DOMAINS = ("lawqa", "finqa", "mmbench", "mmstar")
TEXT_SIZE = 64
FEATURES = 11 + len(OPERATIONS) + len(PROFILES) + len(DOMAINS) + len(ROLES) + TEXT_SIZE
SCHEMA = "adma-central-v1"


def _text_features(summary, target_text):
    values = [0.] * TEXT_SIZE
    for word in re.findall(r"\w+", (summary[:1500] + " " + target_text[:700]).casefold())[:200]:
        key = blake2b(word.encode(), digest_size=2).digest()
        values[key[0] % TEXT_SIZE] += 1. if key[1] % 2 else -1.
    norm = max(1., sum(n * n for n in values) ** 0.5)
    return [n / norm for n in values]


def features(stage, board, choices, directive):
    report = board.report if board.report and board.report["basis"] == board.facts("context") else None
    current = board.proposals.get(board.current)
    result = []
    for option in choices:
        move = option if stage == "schedule" else directive
        kind = "" if stage == "schedule" else option.name
        cost = 0 if stage == "schedule" else option.tokens
        target = board.issues.get(move.target)
        packet = board.packet_for(move.role)
        text = target.reason if target else ""
        if stage == "strategy" and packet and kind != "independent_first":
            text += " " + packet["summary"]
        summary = report["summary"] if report else ""
        if stage == "strategy" and kind == "independent_first":
            summary, text = "", ""
        if kind in {"alternative", "defend"}:
            text = kind + " " + text
        common = [board.budget.remaining_tokens / board.budget.token_limit,
                  min(1., board.budget.used / board.budget.limit), min(1., len(board.proposals) / 8),
                  min(1., len(board.open_issues()) / 8), min(1., len(board.evidence) / 8),
                  float(bool(board.view.image_base64)), float(report is not None), float(packet is not None),
                  float(bool(current and current.candidate.claims)), float(target is not None),
                  min(cost / board.budget.token_limit, 1.)]
        result.append(common + [float(move.operation == op) for op in OPERATIONS]
                      + [float(kind == name) for name in PROFILES]
                      + [float(board.view.domain == domain) for domain in DOMAINS]
                      + [float(move.role == role) for role in ROLES] + _text_features(summary, text))
    return result


def _record(stage, choices, index, rows, probabilities, learned):
    return dict(stage=stage, choices=[asdict(choice) for choice in choices],
                selected=index, rows=rows, probabilities=probabilities, learned=learned)


class Rule:
    """A fixed priority over the same legal action and strategy sets."""
    operations = ("finish", "propose", "challenge", "review_revision", "interpret_round", "verify",
                  "update_context", "prepare_arbitration", "arbitrate", "revise", "abstain",
                  "prepare_proposer", "prepare_challenger")
    methods = ("protocol", "independent_recalculation", "exact_quote", "cached_packet",
               "source_only", "focused", "independent_first", "alternative", "defend")

    def fingerprint(self):
        return digest([SCHEMA, "rule", self.operations, self.methods])

    def select(self, stage, board, choices, rng=None, directive=None):
        if stage == "schedule":
            index = min(range(len(choices)), key=lambda i: self.operations.index(choices[i].operation))
        else:
            index = min(range(len(choices)), key=lambda i: (self.methods.index(choices[i].name), -choices[i].tokens))
        rows = features(stage, board, choices, directive)
        return choices[index], _record(stage, choices, index, rows,
                                       [float(i == index) for i in range(len(choices))], False)


class Controller(nn.Module):
    def __init__(self, seed=20261119, *, active=STAGES):
        super().__init__()
        self.active = tuple(active)
        if not self.active or len(set(self.active)) != len(self.active) or not set(self.active) <= set(STAGES):
            raise ValueError("Invalid controller training stages")
        self.reference = Rule()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = nn.Sequential(nn.Linear(FEATURES, 64), nn.Tanh())
            self.heads = nn.ModuleDict({stage: nn.Linear(64, 1) for stage in STAGES})
            self.values = nn.ModuleDict({stage: nn.Linear(64, 1) for stage in STAGES})

    def compute(self, stage, rows, context=None):
        if context is not None:
            raise ValueError("MLP controller does not accept Qwen context")
        encoded = self.encoder(torch.as_tensor(rows, dtype=torch.float32))
        return self.heads[stage](encoded).flatten(), self.values[stage](encoded.mean(dim=0)).squeeze()

    @torch.no_grad()
    def select(self, stage, board, choices, rng=None, directive=None):
        if stage not in self.active:
            return self.reference.select(stage, board, choices, directive=directive)
        rows = features(stage, board, choices, directive)
        logits, _ = self.compute(stage, rows)
        probs = logits.softmax(dim=0)
        index = int(logits.argmax() if rng is None else torch.multinomial(probs, 1, generator=rng))
        return choices[index], _record(stage, choices, index, rows, probs.tolist(), len(choices) > 1)

    def fingerprint(self):
        return digest([SCHEMA, self.active, {key: value.tolist() for key, value in self.state_dict().items()}])

    def reference_policy(self):
        return self.reference

    def save(self, path):
        torch.save({"schema": SCHEMA, "active": list(self.active), "weights": self.state_dict()}, path)

    @classmethod
    def load(cls, path):
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["schema"] != SCHEMA:
            raise ValueError("Incompatible central ADMA controller checkpoint")
        model = cls(active=record["active"])
        model.load_state_dict(record["weights"])
        return model
