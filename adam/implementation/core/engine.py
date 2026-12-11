"""Explicit operation state machine. All input to LLMs is gold-free."""
from dataclasses import asdict
from pathlib import Path
import base64
import json
from .actions import available
from .contracts import Action, AttemptFailed, BudgetExceeded, BudgetState, Candidate, DecisionState
from .feedback import arithmetic_check, checks, parse_candidate, parse_disputes
from .features import encode
from .ledger import file_hash, load


PROMPT_PATH = Path(__file__).resolve().parents[1]/'prompts/operations.json'


class Engine:
    def __init__(self, client, call_cap=16, max_verifications=1, min_verifications=1):
        if not 0 <= min_verifications <= max_verifications or call_cap < 12:
            raise ValueError('Invalid verification/call budget')
        self.client = client
        self.call_cap = call_cap
        self.max_verifications = max_verifications
        self.min_verifications = min_verifications
        self.prompts = load(PROMPT_PATH)
        self.prompt_sha256 = file_hash(PROMPT_PATH)

    def messages(self, view, operation, extra=None, candidate_output=True):
        system = self.prompts['common']+'\n'+self.prompts[operation]
        if candidate_output:
            system += '\n'+self.prompts['candidate_schema']
        text = 'ORIGINAL INPUT\n'+view.visible_text()
        if extra is not None:
            text += '\nVERIFICATION CONTEXT\n'+json.dumps(extra, ensure_ascii=False, sort_keys=True)
        content = text
        if view.image_base64:
            encoded = view.image_base64
            if encoded.startswith('data:image/'):
                url = encoded
            else:
                prefix = base64.b64decode(encoded[:64] + '='*((-len(encoded[:64])) % 4))
                mime = 'image/png' if prefix.startswith(b'\x89PNG') else 'image/jpeg'
                url = f'data:{mime};base64,{encoded}'
            content = [{'type': 'text', 'text': text},
                       {'type': 'image_url', 'image_url': {'url': url, 'detail': 'auto'}}]
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]

    def ask(self, view, operation, budget, prefix, role, extra=None, validator=None):
        return self.client.ask(prefix, self.messages(view, operation, extra,
            candidate_output=operation != 'coordinate'), budget,
            dict(domain=view.domain, base_id=view.base_id, row_id=view.row_id,
                 role=role, operation=operation, prompt_sha256=self.prompt_sha256),
            validator or (lambda obj, rid: parse_candidate(obj, rid, view)))

    def initialize(self, view, prefix):
        budget = BudgetState(self.call_cap)
        candidate = self.ask(view, 'initialize', budget, prefix+'/proposer', 'proposer')
        disputes = self.ask(view, 'coordinate', budget, prefix+'/coordinator', 'coordinator',
            extra=asdict(candidate), validator=lambda obj, rid: parse_disputes(obj, rid, candidate))
        return DecisionState(view, candidate, budget, disputes, checks(view, candidate))

    def direct(self, view, prefix):
        # Same proposer instructions and per-call protocol; no coordination/verification.
        budget = BudgetState(self.call_cap)
        candidate = self.ask(view, 'initialize', budget, prefix+'/proposer', 'proposer')
        return DecisionState(view, candidate, budget, feedback=checks(view, candidate),
                             stopped=True, stop_reason='single_response')

    def execute(self, original, action, prefix):
        action = Action(action)
        state = original.snapshot()
        if action not in available(state, self.min_verifications):
            raise ValueError('Action unavailable for this state/budget')
        if action == Action.STOP:
            state.stopped, state.stop_reason = True, 'policy_stop'
            return state
        before = state.fingerprint()
        initial_answer = state.candidate.answer
        extra = None if action == Action.INDEPENDENT else {
            'candidate': asdict(state.candidate), 'disputes': state.disputes}
        arithmetic = None
        worker_role = 'proposer' if action == Action.INDEPENDENT else 'challenger'
        if action == Action.CALCULATE:
            def parse_calculation(obj, rid):
                return parse_candidate(obj, rid, state.input), arithmetic_check(obj, state.input, rid)
            challenger, arithmetic = self.ask(state.input, action.value, state.budget,
                prefix+'/worker', worker_role, extra=extra, validator=parse_calculation)
        else:
            challenger = self.ask(state.input, action.value, state.budget,
                                 prefix+'/worker', worker_role, extra=extra)
        candidate = self.ask(state.input, 'arbitrate', state.budget, prefix+'/arbiter', 'arbiter',
            extra=dict(previous=asdict(state.candidate), verification=asdict(challenger),
                       arithmetic_check=arithmetic, requested_operation=action.value))
        state.candidate = candidate
        state.feedback = {**checks(state.input, candidate),
            'answer_changed': candidate.answer != initial_answer,
            'independent_disagrees': challenger.answer != initial_answer,
            'arithmetic_available': bool(arithmetic and arithmetic['available']),
            'arithmetic_quotes_verified': bool(arithmetic and arithmetic['source_quotes_verified']),
            'image_reinspected': action == Action.IMAGE,
            'verification_source_request': challenger.source_request}
        # Old disputes refer to old claim IDs; do not silently relabel them as resolved.
        state.disputes = []
        state.history.append(dict(action=action.value, before_snapshot=before,
            previous_answer=initial_answer, verification=asdict(challenger),
            arithmetic_check=arithmetic, final_answer=candidate.answer,
            candidate_source_request=candidate.source_request))
        return state

    def run(self, initial, selector, prefix):
        state = initial.snapshot()
        while not state.stopped:
            if len(state.history) >= self.max_verifications:
                state.stopped, state.stop_reason = True, 'verification_horizon'
                break
            choices = available(state, self.min_verifications)
            if not choices:
                state.stopped, state.stop_reason = True, 'call_budget'
                if len(state.history) < self.min_verifications:
                    state.status = 'error'
                break
            action = selector.choose(state, choices)
            # Let the outer recorder persist a failed trajectory with actual ledger cost.
            # A copied pre-action state must not pretend to contain post-failure budget usage.
            state = self.execute(state, action, f'{prefix}/decision_{len(state.history)}/{action.value}')
        return state
