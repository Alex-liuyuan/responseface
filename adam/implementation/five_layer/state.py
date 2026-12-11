"""Layers 1 and 4: semantic sensing and source-aware decision state."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from math import exp, log

from budgeted.budget import TokenBudget
from core.contracts import Candidate, InputView, digest


ROLES = ("proposer", "challenger", "verifier", "arbiter")


def answer_key(answer):
    value = " ".join(answer.casefold().split())
    try:
        number = Decimal(value.replace(",", ""))
        if number.is_finite() and abs(number) <= Decimal("1e15"):
            return "0" if not number else str(number.normalize())
    except InvalidOperation:
        pass
    return value


@dataclass(frozen=True)
class Move:
    action: str
    target: str = ""


@dataclass(frozen=True)
class Draft:
    candidate: Candidate
    role: str
    parent: str = ""


@dataclass(frozen=True)
class Check:
    target: str
    kind: str
    passed: bool
    source: str
    request: str
    detail: dict


@dataclass
class Board:
    view: InputView
    budget: TokenBudget
    role: str = "proposer"
    drafts: dict[str, Draft] = field(default_factory=dict)
    active: list[str] = field(default_factory=list)
    disputes: dict[str, list[dict]] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    memory: dict[str, list[dict]] = field(default_factory=lambda: {role: [] for role in ROLES})
    accepted: str = ""
    reviewed: str = ""
    pending_target: str = ""
    status: str = "running"
    stop_reason: str = ""
    events: list[dict] = field(default_factory=list)

    def publish(self, role, candidate, parent=""):
        key = f"d{len(self.drafts)}"
        self.drafts[key] = Draft(candidate, role, parent)
        self.active.append(key)
        return key

    @property
    def answer(self):
        return self.drafts[self.accepted].candidate.answer if self.status == "ok" and self.accepted else ""

    def observed(self):
        return {"input": self.view.fingerprint(), "role": self.role, "tokens": self.budget.committed_tokens,
                "requests": self.budget.used, "drafts": {k: asdict(v) for k, v in self.drafts.items()},
                "active": self.active[:], "disputes": self.disputes, "checks": [asdict(c) for c in self.checks],
                "memory": self.memory, "accepted": self.accepted, "reviewed": self.reviewed,
                "pending_target": self.pending_target, "status": self.status}


@dataclass(frozen=True)
class SemanticState:
    posterior: dict[str, float]
    agreement: float
    independence: float
    entropy: float
    contradictions: float
    drift: float
    overlap: float
    remaining: float
    verified: float
    verification_count: int
    previous_action: str
    input_domain: str

    def risk_features(self):
        return [self.agreement, self.independence, self.entropy, self.contradictions,
                self.drift, self.overlap, self.remaining, self.verified]

    @property
    def heuristic_risk(self):
        narrow = 1 - self.verified
        return min(1.0, self.agreement * narrow * (1 - self.independence) + 0.25 * self.contradictions)


def sense(board):
    """Cluster normalized answers; repeated generations share one model evidence family."""
    counts = Counter(answer_key(board.drafts[k].candidate.answer) for k in board.active)
    passed = [c for c in board.checks if c.target in board.active and c.passed]
    sources = defaultdict(set)
    strongest = defaultdict(float)
    for check in passed:
        answer = answer_key(board.drafts[check.target].candidate.answer)
        if check.kind in {"quote", "arithmetic"}:
            sources[answer].add(check.source)
        # Visual reinspection is trace evidence, not independent source support.
        strongest[answer] = max(strongest[answer], {"quote": 0.55, "arithmetic": 0.85, "image": 0.45}[check.kind])
    weights = {key: exp(0.5 + len(sources[key]) + strongest[key]) for key in counts}
    denominator = sum(weights.values())
    posterior = {key: value / denominator for key, value in weights.items()}
    top = (answer_key(board.drafts[board.accepted].candidate.answer)
           if board.accepted else max(posterior, key=posterior.get, default=""))
    total = sum(counts.values())
    agreement = max(counts.values(), default=0) / max(1, total)
    entropy = min(1., -sum(p * log(p) for p in posterior.values()) / log(len(posterior))) if len(posterior) > 1 else 0.
    by_role = defaultdict(list)
    for draft in board.drafts.values():
        by_role[draft.role].append(answer_key(draft.candidate.answer))
    drift = sum(len(set(values)) > 1 for values in by_role.values()) / max(1, len(by_role))
    role_answers = [values[-1] for values in by_role.values()]
    overlap = 1 - len(set(role_answers)) / len(role_answers) if role_answers else 0.
    return SemanticState(posterior, agreement, min(1., max(0, len(sources[top]) - 1) / 2), entropy,
                         (len(counts) - 1) / len(counts) if counts else 0., drift, overlap,
                         board.budget.remaining_tokens / board.budget.token_limit, strongest[top], len(passed),
                         board.events[-1]["move"]["action"] if board.events else "", board.view.domain)


def state_hash(board):
    return digest(board.observed())
