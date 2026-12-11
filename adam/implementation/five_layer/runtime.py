"""Layer 4: budgeted execution, fail-closed stop gate, and auditable transitions."""
from dataclasses import asdict
from hashlib import sha256

import torch

from core.contracts import AttemptFailed, BudgetExceeded, FatalRunError, digest
from core.ledger import immutable
from five_layer.agents import agents
from five_layer.state import Board, sense, state_hash


class Runtime:
    def __init__(self, backend, *, max_steps=20):
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("Invalid deliberation horizon")
        self.backend = backend
        self.max_steps = max_steps
        self.actors = agents()

    def run(self, view, policy, prefix, *, exploration_seed=None, trace_path=None):
        board = Board(view, self.backend.new_budget())
        policy_sha = policy.fingerprint()
        rng = (torch.Generator().manual_seed(exploration_seed) if exploration_seed is not None else None)
        while board.status == "running" and len(board.events) < self.max_steps:
            semantic = sense(board)
            risk = policy.risk(semantic)
            actor = self.actors[board.role]
            legal = actor.legal(board, risk, policy.stop_threshold)
            if not legal:
                board.status, board.stop_reason = "abstained", "no_legal_action"
                break
            before, offset = state_hash(board), board.budget.committed_tokens
            try:
                index, rows, probabilities = policy.choose(board, semantic, legal, rng)
            except (BudgetExceeded, AttemptFailed) as exc:
                if board.budget.pending or board.budget.violations:
                    raise FatalRunError("Unsettled controller request") from exc
                board.status = "abstained" if isinstance(exc, BudgetExceeded) else "failed"
                board.stop_reason = "controller_" + type(exc).__name__
                break
            if type(index) is not int or not 0 <= index < len(legal):
                raise FatalRunError("Actor selected an illegal move")
            move = legal[index]
            failure = None
            result = {}
            request_prefix = f"{prefix}/{len(board.events):02}/{actor.role}/{move.action}"
            try:
                result = actor.act(self.backend, board, move, request_prefix)
            except BudgetExceeded:
                failure = "budget_exhausted"
                board.status, board.stop_reason = "abstained", failure
            except AttemptFailed as exc:
                failure = type(exc).__name__
                board.status, board.stop_reason = "failed", failure
            if (board.budget.pending or board.budget.violations
                    or board.budget.committed_tokens > board.budget.token_limit):
                raise FatalRunError("Unsettled or invalid five-layer budget")
            committed = board.budget.committed_tokens - offset
            board.memory[actor.role].append(dict(action=move.action, target=move.target,
                                                 tokens=committed, failure=failure, outcome=result))
            board.events.append(dict(role=actor.role, move=asdict(move), legal=[asdict(m) for m in legal],
                                     selected=index, probabilities=probabilities, features=rows,
                                     state=asdict(semantic), risk=risk, outcome=result, failure=failure,
                                     charged_tokens=committed, before_sha256=before, after_sha256=state_hash(board)))
        if board.status == "running":
            board.status, board.stop_reason = "abstained", "step_limit"
        if policy.fingerprint() != policy_sha:
            raise FatalRunError("Policy changed during rollout")
        final = sense(board)
        content = [" ".join(value.casefold().split()) for value in (view.question, view.context, view.hint)]
        content.extend((sorted(" ".join(value.casefold().split()) for _, value in view.options),
                        sha256(view.image_base64.encode()).hexdigest()))
        trace = dict(domain=view.domain, base_id=view.base_id, row_id=view.row_id, request_prefix=prefix,
                     input_sha256=view.fingerprint(), content_sha256=digest(content),
                     policy_sha256=policy_sha, seed=exploration_seed,
                     protocol_sha256=digest([self.backend.prompt_sha256, board.budget.token_limit,
                                               board.budget.limit, self.max_steps, asdict(self.backend.client.config)
                                               | {"api_key": "", "endpoint": ""}]),
                     status=board.status, reason=board.stop_reason, answer=board.answer,
                     risk=policy.risk(final), risk_features=final.risk_features(),
                     token_limit=board.budget.token_limit, charged_tokens=board.budget.committed_tokens,
                     actual_tokens=board.budget.actual_tokens, requests=board.budget.used,
                     receipt_sha256=digest(board.budget.receipts), final_board=board.observed(), events=board.events)
        if trace_path is not None:
            immutable(trace_path, trace)
        return trace
