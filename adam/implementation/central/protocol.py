"""Typed, versioned deliberation state and the legal action contract."""
from dataclasses import asdict, dataclass, field

from budgeted.budget import TokenBudget
from core.contracts import Candidate, InputView, digest


ROLES = ("proposer", "challenger", "coordinator", "arbiter")
BY_OPERATION = {
    "propose": "proposer", "revise": "proposer",
    "challenge": "challenger", "review_revision": "challenger",
    "interpret_round": "coordinator", "update_context": "coordinator",
    "prepare_proposer": "coordinator", "prepare_challenger": "coordinator",
    "prepare_arbitration": "coordinator", "arbitrate": "arbiter",
    "verify": "kernel", "finish": "kernel", "abstain": "kernel",
}


class ActionBudget(TokenBudget):
    """The existing request counter also respects the selected per-action ceiling."""
    ceiling = None

    @property
    def remaining_tokens(self):
        remaining = super().remaining_tokens
        if self.ceiling is None:
            return remaining
        reserved = sum(r["input_upper_bound"] + r["output_limit"] for r in self.pending.values())
        return min(remaining, max(0, self.ceiling - self.committed_tokens - reserved))


@dataclass(frozen=True)
class Directive:
    operation: str
    target: str = ""

    @property
    def role(self):
        return BY_OPERATION[self.operation]


@dataclass(frozen=True)
class Strategy:
    name: str
    tokens: int = 0


@dataclass(frozen=True)
class Proposal:
    candidate: Candidate
    parent: str = ""
    responses: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Issue:
    origin: str
    claim: str
    reason: str
    source_request: str
    failure_condition: str = ""
    check_method: str = ""
    evidence_refs: tuple[str, ...] = ()
    observation: str = ""


@dataclass(frozen=True)
class Evidence:
    version: str
    kind: str
    source: str
    finding: dict


@dataclass(frozen=True)
class Verdict:
    version: str
    label: str
    reason: str
    refs: tuple[str, ...]
    source_request: str
    confidence: float | None = None


@dataclass
class Board:
    view: InputView
    budget: ActionBudget
    proposals: dict[str, Proposal] = field(default_factory=dict)
    issues: dict[str, Issue] = field(default_factory=dict)
    closed: dict[tuple[str, str], str] = field(default_factory=dict)
    evidence: dict[str, Evidence] = field(default_factory=dict)
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    packets: dict[str, dict] = field(default_factory=dict)
    report: dict | None = None
    attempted: set[tuple[str, str, str]] = field(default_factory=set)
    current: str = ""
    status: str = "running"
    reason: str = ""
    allow_first_revision: bool = False
    independent_repair: dict | None = None
    allow_recovery: bool = False
    arbiter_feedback: dict | None = None
    rehearing_revision_limit: int = 0
    coordinator_assist: bool = False
    adaptive_arbitration: bool = False
    last_result: dict | None = None
    feedback_repair: bool = False
    feedback_history: list[dict] = field(default_factory=list)

    def open_issues(self):
        return {key: issue for key, issue in self.issues.items() if (self.current, key) not in self.closed}

    def challenge_checks(self):
        checks = {}
        for key, evidence in self.evidence.items():
            finding = evidence.finding
            if (evidence.version == self.current and evidence.kind in {"arithmetic", "candidate_calculation"}
                    and finding.get("available") and finding.get("agrees_with_candidate") is False):
                checks[key] = {field: finding[field] for field in ("expression", "result") if field in finding}
        return checks

    def repeated_candidate(self):
        latest = self.proposals.get(self.current)
        parent = self.proposals.get(latest.parent) if latest else None
        if self.feedback_repair and parent:
            answer = " ".join(latest.candidate.answer.casefold().split())
            recent = (parent, self.proposals.get(parent.parent))
            return any(previous and " ".join(previous.candidate.answer.casefold().split()) == answer
                       for previous in recent)
        return bool(parent and latest.candidate.answer.strip().casefold()
                    == parent.candidate.answer.strip().casefold()
                    and not any(item.version == self.current for item in self.evidence.values()))

    def revision_ready(self):
        if not self.repeated_candidate():
            return True
        seen = set()
        for event in self.feedback_history:
            check = event.get("new_check")
            if not check or check in seen:
                continue
            if event["version"] == self.current:
                return True
            seen.add(check)
        return False

    def facts(self, operation):
        if self.feedback_repair and operation == "propose":
            return digest([self.current, (self.report or {}).get("next_check")])
        if operation == "challenge":
            return digest([self.current, self.challenge_checks()]) if self.feedback_repair else digest([self.current])
        if operation == "review_revision":
            if self.arbiter_feedback and self.arbiter_feedback.get("rejection") == "open_objections":
                return digest([self.current, list(self.evidence), "arbiter_requested_review"])
            return digest([self.current, list(self.evidence)])
        return digest([self.current, list(self.open_issues()), list(self.evidence)])

    def packet_for(self, role):
        packet = self.packets.get(role)
        if packet and packet["basis"] == self.facts("context"):
            return packet
        return None

    def snapshot(self):
        return dict(input_sha256=self.view.fingerprint(), current=self.current, status=self.status, reason=self.reason,
                    proposals={k: asdict(v) for k, v in self.proposals.items()},
                    issues={k: issue_record(v) for k, v in self.issues.items()},
                    closed=[dict(version=v, issue=i, source=s) for (v, i), s in self.closed.items()],
                    evidence={k: asdict(v) for k, v in self.evidence.items()},
                    verdicts={k: asdict(v) | {"refs": list(v.refs)} for k, v in self.verdicts.items()},
                    packets=self.packets, report=self.report, attempted=[list(item) for item in sorted(self.attempted)],
                    tokens=self.budget.committed_tokens, requests=self.budget.used) | (
                        {"arbiter_feedback": self.arbiter_feedback}
                        if self.allow_recovery or self.adaptive_arbitration else {}) | (
                        {"adaptive_arbitration": True} if self.adaptive_arbitration else {}) | (
                        {"last_result": self.last_result} if self.last_result else {}) | (
                        {"feedback_repair": True, "feedback_history": list(self.feedback_history)}
                        if self.feedback_repair else {})


def issue_record(issue):
    record = asdict(issue)
    if issue.evidence_refs:
        record["evidence_refs"] = list(issue.evidence_refs)
    else:
        record.pop("evidence_refs")
        record.pop("observation")
    return record


def repair_route(board, choices, *, candidate_failed=False):
    """Hand actionable evidence to the role that can use it."""
    if not board.feedback_repair or not board.current:
        return ()
    challenge = Directive("challenge", board.current)
    revise = Directive("revise", board.current)
    if board.challenge_checks() and challenge in choices:
        return (challenge,)
    if revise in choices and any(issue.origin == board.current and issue.evidence_refs
                                 for issue in board.open_issues().values()):
        return (revise,)
    if board.challenge_checks() and revise in choices:
        return (revise,)
    if candidate_failed and challenge in choices:
        return (challenge,)
    verify = Directive("verify", board.current)
    if (candidate_failed and board.view.domain == "finqa" and verify in choices
            and any(profile.name == "independent_recalculation" for profile in strategies(board, verify))):
        return (verify,)
    return ()


def legal(board):
    if board.status != "running":
        return ()
    if not board.current:
        choices = [Directive("abstain")]
        if not board.feedback_repair or (
                board.budget.remaining and board.budget.remaining_tokens
                and ("propose", "", board.facts("propose")) not in board.attempted):
            choices.insert(0, Directive("propose"))
        if (board.coordinator_assist and board.budget.remaining and board.budget.remaining_tokens
                and ("interpret_round", "", board.facts("interpret_round")) not in board.attempted):
            choices.insert(1, Directive("interpret_round"))
        return tuple(choices)
    current = board.current
    last = board.verdicts.get(current)
    if last and last.label in {"accept", "reject"} and not board.adaptive_arbitration:
        if (last.label == "reject" and board.allow_recovery
                and (len(board.proposals) == 2 or len(board.proposals) < board.rehearing_revision_limit)
                and board.budget.remaining and board.budget.remaining_tokens > 0
                and ("revise", current, board.facts("revise")) not in board.attempted):
            return Directive("revise", current), Directive("finish", current)
        return (Directive("finish", current),)
    choices = []
    if board.adaptive_arbitration and last and last.label == "accept" and not board.open_issues():
        choices.append(Directive("finish", current))

    def add(operation, target=current):
        if (operation, target, board.facts(operation)) not in board.attempted:
            choices.append(Directive(operation, target))

    if board.budget.remaining and board.budget.remaining_tokens > 0:
        if board.proposals[current].candidate.claims:
            add("challenge")
        for issue_id in board.open_issues():
            if (board.feedback_repair or board.issues[issue_id].origin != current or board.rehearing_revision_limit
                    or any(e.version == current for e in board.evidence.values())):
                add("review_revision", issue_id)
        revision_available = (
            bool(last and (board.adaptive_arbitration or last.label == "defer"))
            or bool(board.open_issues())
            or (board.allow_first_revision and len(board.proposals) == 1)
            or (board.allow_recovery and len(board.proposals) == 2)
            or len(board.proposals) < board.rehearing_revision_limit
            or (board.feedback_repair and bool(board.challenge_checks()))
        )
        if board.adaptive_arbitration and board.rehearing_revision_limit:
            revision_available = revision_available and len(board.proposals) < board.rehearing_revision_limit
        if revision_available and (not board.feedback_repair or board.revision_ready()):
            add("revise")
        add("interpret_round")
        if board.report is not None and board.report["basis"] != board.facts("context"):
            add("update_context")
        for op, role in (("prepare_proposer", "proposer"), ("prepare_challenger", "challenger"),
                         ("prepare_arbitration", "arbiter")):
            if not board.packet_for(role):
                add(op)
        add("arbitrate")
        if (board.view.domain == "finqa" and not any(
                e.kind == "arithmetic" and e.version == current for e in board.evidence.values())):
            add("verify")
        if board.adaptive_arbitration and not board.feedback_repair and board.repeated_candidate() and not any(
                (op, current, board.facts(op)) in board.attempted
                for op in ("challenge", "interpret_round")):
            # Get another role's evidence or interpretation before asking for another rewrite.
            if any(move.operation in {"challenge", "interpret_round", "verify"} for move in choices):
                choices = [move for move in choices if move.operation != "revise"]
    # Local quote inspection is available even after the API call budget is exhausted.
    if quote_available(board):
        move = Directive("verify", current)
        if move not in choices:
            choices.append(move)
    choices.append(Directive("abstain"))
    return tuple(choices)


def quote_available(board):
    return bool(board.view.context.strip()) and not any(
        e.kind == "quote_presence" and e.version == board.current for e in board.evidence.values())


def strategies(board, directive):
    op = directive.operation
    if op in {"finish", "abstain"}:
        return (Strategy("protocol"),)
    if op == "verify":
        options = []
        if quote_available(board):
            options.append(Strategy("exact_quote"))
        if (board.view.domain == "finqa" and board.budget.remaining and board.budget.remaining_tokens
                and (op, directive.target, board.facts(op)) not in board.attempted
                and not any(e.kind == "arithmetic" and e.version == board.current for e in board.evidence.values())):
            options.append(Strategy("independent_recalculation", 6000))
        return tuple(options)
    if op in {"challenge", "review_revision"}:
        options = [Strategy("focused", 4500), Strategy("independent_first", 7500)]
        if op == "review_revision" and board.allow_recovery:
            options.append(Strategy("focused", 8000))
    elif op == "propose":
        options = [Strategy("source_only", 3500), Strategy("source_only", 6500),
                   Strategy("alternative", 6500)]
    elif op == "revise":
        options = [Strategy("focused", 5000), Strategy("focused", 8000), Strategy("defend", 5000)]
        if (board.adaptive_arbitration and not board.feedback_repair and board.view.domain == "lawqa"
                and board.repeated_candidate()):
            options.append(Strategy("source_only", 6500))
    else:
        options = [Strategy("focused", 5000), Strategy("focused", 8000)]
    if directive.role in {"proposer", "challenger", "arbiter"} and board.packet_for(directive.role):
        options.append(Strategy("cached_packet", 5500))
    return tuple(options)
