"""Layer 3: agents exchange typed drafts, disputes, checks, and rulings."""
from dataclasses import asdict
from decimal import Decimal, InvalidOperation

from five_layer.state import Check, Move, answer_key


ACTIONS = (
    "propose", "correct", "challenge", "diversify", "verify_quote", "verify_arithmetic",
    "verify_image", "arbitrate", "accept", "reopen", "stop",
)


def packet(board, role, target):
    return {"target": target, "draft": asdict(board.drafts[target].candidate),
            "disputes": board.disputes.get(target, []),
            "checks": [asdict(c) for c in board.checks[-12:] if c.target == target],
            "role_memory": board.memory[role][-3:]}


class Proposer:
    role = "proposer"

    def legal(self, board, risk, stop_threshold):
        if board.pending_target:
            return (Move("correct", board.pending_target), Move("propose"))
        return (Move("propose"),)

    def act(self, backend, board, move, prefix):
        extra = packet(board, self.role, move.target) if move.target else None
        candidate = backend.invoke(board, self.role, move.action, prefix, extra)
        key = board.publish(self.role, candidate, move.target)
        board.role = "challenger"
        return {"draft": key, "request": candidate.source_request}


class Challenger:
    role = "challenger"

    def legal(self, board, risk, stop_threshold):
        return tuple([Move("diversify")] + [Move("challenge", key) for key in board.active
                                            if board.drafts[key].candidate.claims])

    def act(self, backend, board, move, prefix):
        if move.action == "diversify":
            candidate = backend.invoke(board, self.role, move.action, prefix)
            result = {"draft": board.publish(self.role, candidate), "request": candidate.source_request}
        else:
            draft = board.drafts[move.target].candidate
            objections = backend.invoke(board, self.role, move.action, prefix,
                                        packet(board, self.role, move.target), draft=draft)
            board.disputes[move.target] = objections
            result = {"target": move.target, "claim_ids": [d["claim_id"] for d in objections]}
        board.role = "verifier"
        return result


def _number(value):
    number = Decimal(value.strip().replace(",", "").removeprefix("$").removesuffix("%"))
    if not number.is_finite():
        raise InvalidOperation
    return number


class Verifier:
    role = "verifier"

    def legal(self, board, risk, stop_threshold):
        moves = []
        for key in board.active:
            modes = ["verify_quote"]
            if board.view.domain == "finqa":
                modes.append("verify_arithmetic")
            if board.view.image_base64:
                modes.append("verify_image")
            moves.extend(Move(mode, key) for mode in modes)
        return tuple(moves)

    def act(self, backend, board, move, prefix):
        draft = board.drafts[move.target].candidate
        source = "original:" + board.view.fingerprint()
        request = ""
        if move.action == "verify_quote":
            text = board.view.context
            quotes = sorted({e["quote"] for e in draft.evidence if e["location"] == "input_text"
                             and len(e["quote"].strip()) >= 3 and e["quote"] in text})
            kind, passed = "quote", bool(quotes)
            detail = {"quotes": quotes, "semantic_entailment_verified": False}
        elif move.action == "verify_arithmetic":
            extracted, detail = backend.invoke(board, self.role, "recalculate", prefix)
            kind, request, passed = "arithmetic", extracted.source_request, False
            if detail["available"]:
                try:
                    answer = dict(board.view.options).get(draft.answer, draft.answer)
                    passed = (_number(detail["result"]) == _number(answer)
                              and (not answer.strip().endswith("%") or detail["percent_conversion"]))
                except InvalidOperation:
                    pass
        else:
            observed = backend.invoke(board, self.role, "verify_image", prefix)
            kind, request = "image", observed.source_request
            passed = answer_key(observed.answer) == answer_key(draft.answer)
            detail = {"observed": observed.answer, "evidence": observed.evidence,
                      "independent_source": False}
        check = Check(move.target, kind, passed, source, request, detail)
        board.checks.append(check)
        board.role = "arbiter"
        return {"check": asdict(check)}


class Arbiter:
    role = "arbiter"

    def legal(self, board, risk, stop_threshold):
        if board.accepted and board.accepted == board.reviewed and risk <= stop_threshold:
            return (Move("stop", board.accepted), Move("reopen", board.accepted))
        if board.accepted:
            return (Move("reopen", board.accepted),)
        moves = [Move("reopen", key) for key in board.active]
        verified = {check.target for check in board.checks if check.passed}
        for key in board.active:
            if key in verified and board.reviewed == key and board.accepted != key:
                moves.append(Move("accept", key))
            elif key in verified and not board.reviewed:
                moves.append(Move("arbitrate", key))
        return tuple(moves)

    def act(self, backend, board, move, prefix):
        if move.action == "stop":
            board.status, board.stop_reason = "ok", "risk_gate_passed"
            return {"committed": move.target}
        if move.action == "accept":
            board.accepted = move.target
            board.active = [move.target]
            return {"accepted": move.target}
        if move.action == "reopen":
            board.pending_target, board.reviewed, board.accepted = move.target, "", ""
            board.role = "proposer"
            return {"repair_target": move.target}
        extra = packet(board, self.role, move.target)
        extra["alternatives"] = [{"id": k, "answer": board.drafts[k].candidate.answer}
                                 for k in board.active if k != move.target]
        review = backend.invoke(board, self.role, "arbitrate", prefix, extra)
        board.reviewed = (move.target if answer_key(review.answer)
                          == answer_key(board.drafts[move.target].candidate.answer) else "rejected")
        return {"review_target": move.target, "review_answer": review.answer,
                "request": review.source_request, "approved": board.reviewed == move.target}


def agents():
    return {agent.role: agent for agent in (Proposer(), Challenger(), Verifier(), Arbiter())}
