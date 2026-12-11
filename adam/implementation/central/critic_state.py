"""Training-only projection of the whole protocol state. No answer keys."""
from math import log1p

from central.protocol import BY_OPERATION, ROLES
from core.contracts import digest


CRITIC_SCHEMA = "adma-central-global-v1"
PLAYERS = (*ROLES, "kernel")
CRITIC_SIZE = 17 + 12 * len(PLAYERS) + 8 * len(ROLES)


def _scale(n):
    return log1p(n) / 4


def global_features(board, events, role_versions, horizon):
    current = board.proposals.get(board.current)
    evidence = [entry for entry in board.evidence.values() if entry.version == board.current]
    last_verdict = board.verdicts.get(board.current)
    rows = [
        len(events) / horizon, board.budget.committed_tokens / board.budget.token_limit,
        board.budget.used / board.budget.limit, _scale(len(board.proposals)), _scale(len(board.issues)),
        _scale(len(board.open_issues())), _scale(len(board.closed)), _scale(len(evidence)),
        _scale(sum(e.kind == "arithmetic" and e.finding.get("available", False) for e in evidence)),
        _scale(sum(e.finding.get("agrees_with_candidate", False) for e in evidence)),
        float(bool(current)), float(bool(current and current.parent)),
        float(board.report is not None and board.report["basis"] == board.facts("context")),
        _scale(sum(board.packet_for(role) is not None for role in ROLES)), float(bool(board.view.image_base64)),
        float(last_verdict is not None and last_verdict.label == "defer"),
        float(last_verdict is not None and last_verdict.label in ("accept", "reject")),
    ]
    for role in PLAYERS:
        history = [event for event in events if event["role"] == role]
        event = history[-1] if history else None
        result = event["outcome"] if event else {}
        operation = event["directive"]["operation"] if event else ""
        rows.extend([
            _scale(len(history)), _scale(sum(bool(r["failure"]) for r in history)),
            sum(r["charged_tokens"] for r in history) / board.budget.token_limit,
            float(bool(event)), (len(events) - event["step"]) / horizon if event else 0.0,
            (1 + tuple(BY_OPERATION).index(operation)) / len(BY_OPERATION) if event else 0.0,
            float(bool(result.get("proposal_version"))), _scale(len(result.get("issues", []))),
            float(bool(result.get("summary"))), float(bool(result.get("evidence_id"))),
            float(bool(result.get("registered"))), float(result.get("disposition") == "withdraw"),
        ])
    for role in ROLES:
        version = bytes.fromhex(digest([role, role_versions[role]])[:16])
        rows.extend((n - 127.5) / 127.5 for n in version)
    return rows
