"""Shared-budget multi-round execution, with atomic answer commits."""
from dataclasses import asdict
from core.actions import SPECS
from core.contracts import Action, AttemptFailed, BudgetExceeded, DecisionState, FatalRunError
from core.engine import Engine
from core.feedback import arithmetic_check, checks, parse_candidate, parse_disputes
from .budget import TokenBudget


def available(state, min_verifications=1):
    if state.stopped or state.status != 'ok':
        return []
    actions = []
    if state.candidate.answer and len(state.history) >= min_verifications:
        actions.append(Action.STOP)
    # At least worker, arbiter and coordinator requests. Each exact prompt is checked
    # by BudgetedClient before sending; impossible partial rounds preserve the last answer.
    if state.budget.remaining < 3 or state.budget.remaining_tokens < 3*65:
        return actions
    actions.append(Action.INDEPENDENT)
    if state.disputes and state.feedback.get('disputes_assessed', False):
        actions.append(Action.DISPUTE)
    if state.input.domain == 'finqa':
        actions.append(Action.CALCULATE)
    if state.input.image_base64:
        actions.append(Action.IMAGE)
    return actions


class MultiRoundEngine(Engine):
    def __init__(self, client, token_limit, call_cap=64, max_verifications=6, min_verifications=1):
        if type(token_limit) is not int or token_limit < 1:
            raise ValueError('Positive cumulative token ceiling required')
        super().__init__(client, call_cap, max_verifications, min_verifications)
        self.token_limit = token_limit

    def new_budget(self):
        return TokenBudget(limit=self.call_cap, token_limit=self.token_limit)

    def initialize(self, view, prefix):
        budget = self.new_budget()
        candidate = self.ask(view, 'initialize', budget, prefix+'/proposer', 'proposer')
        state = DecisionState(view, candidate, budget, feedback={**checks(view, candidate), 'disputes_assessed': False})
        try:
            state.disputes = self.ask(view, 'coordinate', budget, prefix+'/coordinator', 'coordinator',
                extra=asdict(candidate), validator=lambda obj, rid: parse_disputes(obj, rid, candidate))
            state.feedback['disputes_assessed'] = True
        except BudgetExceeded:
            state.stopped, state.stop_reason, state.status = True, 'token_budget_during_initialization', 'error'
        return state

    def direct(self, view, prefix):
        budget = self.new_budget()
        candidate = self.ask(view, 'initialize', budget, prefix+'/proposer', 'proposer')
        return DecisionState(view, candidate, budget, feedback=checks(view, candidate),
                             stopped=True, stop_reason='single_response')

    def execute(self, original, action, prefix):
        action = Action(action)
        if original.budget.token_limit != self.token_limit:
            raise FatalRunError('Trajectory token ceiling differs from frozen engine protocol')
        if action not in available(original, self.min_verifications):
            raise ValueError('Action is not available under the real state/budget')
        state = original.snapshot()
        if action == Action.STOP:
            state.stopped, state.stop_reason = True, 'policy_stop'
            return state
        snapshot = state.fingerprint()
        previous = state.candidate
        extra = None if action == Action.INDEPENDENT else dict(candidate=asdict(previous), disputes=state.disputes)
        before_tokens = state.budget.committed_tokens
        arithmetic = None
        try:
            if action == Action.CALCULATE:
                validator = lambda obj, rid: (parse_candidate(obj, rid, state.input), arithmetic_check(obj, state.input, rid))
                verification, arithmetic = self.ask(state.input, action.value, state.budget,
                    prefix+'/worker', 'challenger', extra=extra, validator=validator)
            else:
                verification = self.ask(state.input, action.value, state.budget, prefix+'/worker',
                    'proposer' if action == Action.INDEPENDENT else 'challenger', extra=extra)
            candidate = self.ask(state.input, 'arbitrate', state.budget, prefix+'/arbiter', 'arbiter',
                extra=dict(previous=asdict(previous), verification=asdict(verification),
                           arithmetic_check=arithmetic, requested_operation=action.value))
            disputes = self.ask(state.input, 'coordinate', state.budget, prefix+'/coordinator', 'coordinator',
                extra=asdict(candidate), validator=lambda obj, rid: parse_disputes(obj, rid, candidate))
        except (BudgetExceeded, AttemptFailed) as exc:
            # No partially checked revision becomes the delivered answer. Token accounting
            # includes every request already made, even though the round does not commit.
            state.stopped = True
            state.stop_reason = 'token_budget_before_round_commit' if isinstance(exc, BudgetExceeded) else type(exc).__name__
            state.feedback['partial_round'] = dict(action=action.value, reason=state.stop_reason,
                charged_tokens=state.budget.committed_tokens-before_tokens)
            if not isinstance(exc, BudgetExceeded) or len(state.history) < self.min_verifications:
                state.status = 'error'
            return state
        state.candidate, state.disputes = candidate, disputes
        state.feedback = {**checks(state.input, candidate), 'disputes_assessed': True,
            'answer_changed': candidate.answer != previous.answer,
            'independent_disagrees': verification.answer != previous.answer,
            'arithmetic_available': bool(arithmetic and arithmetic['available']),
            'arithmetic_quotes_verified': bool(arithmetic and arithmetic['source_quotes_verified']),
            'image_reinspected': action == Action.IMAGE,
            'last_round_tokens': state.budget.committed_tokens-before_tokens,
            'verification_source_request': verification.source_request}
        state.history.append(dict(action=action.value, before_snapshot=snapshot,
            previous_answer=previous.answer, verification=asdict(verification), arithmetic_check=arithmetic,
            final_answer=candidate.answer, remaining_disputes=disputes,
            round_tokens=state.budget.committed_tokens-before_tokens,
            cumulative_tokens=state.budget.committed_tokens))
        return state

    def run(self, initial, selector, prefix):
        state = initial.snapshot()
        while not state.stopped:
            if len(state.history) >= self.max_verifications:
                state.stopped, state.stop_reason = True, 'safety_round_limit'
                break
            choices = available(state, self.min_verifications)
            if not choices:
                state.stopped, state.stop_reason = True, 'token_or_call_budget'
                if len(state.history) < self.min_verifications:
                    state.status = 'error'
                break
            action = selector.choose(state, choices)
            state = self.execute(state, action, f'{prefix}/round_{len(state.history)+1}/{action.value}')
        if state.budget.pending or state.budget.violations or state.budget.committed_tokens > state.budget.token_limit:
            raise FatalRunError('Unsettled or violated token budget cannot produce a compliant result')
        return state
