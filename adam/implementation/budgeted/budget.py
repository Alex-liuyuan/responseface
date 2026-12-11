"""Before-call reservation and after-call reconciliation, including failure cost."""
from dataclasses import dataclass, field
from core.contracts import BudgetExceeded, BudgetState, FatalRunError, digest


def prompt_identity(payload):
    # max_tokens controls the output allowance, not the serialized input prompt.
    return digest({k: v for k, v in payload.items() if k != 'max_tokens'})


@dataclass(frozen=True)
class PromptQuote:
    prompt_sha256: str
    model: str
    input_upper_bound: int
    counter_id: str
    includes_images_and_template: bool
    counter_contract_verified: bool

    def validate(self, payload):
        if self.prompt_sha256 != prompt_identity(payload) or self.model != payload['model']:
            raise FatalRunError('Token quote does not match exact request/model')
        if type(self.input_upper_bound) is not int or self.input_upper_bound < 1:
            raise FatalRunError('Invalid input token quote')
        if not self.counter_id or not self.includes_images_and_template or not self.counter_contract_verified:
            raise FatalRunError('Strict budget requires a verified full-prompt/image counting contract')


@dataclass
class TokenBudget(BudgetState):
    token_limit: int = 20000
    input_tokens: int = 0
    output_tokens: int = 0
    # Unknown-billing requests conservatively consume their entire reservation.
    unknown_reservation: int = 0
    pending: dict = field(default_factory=dict)
    receipts: dict = field(default_factory=dict)
    violations: list = field(default_factory=list)

    @property
    def actual_tokens(self):
        return self.input_tokens + self.output_tokens

    @property
    def committed_tokens(self):
        return self.actual_tokens + self.unknown_reservation

    @property
    def remaining_tokens(self):
        reserved = sum(v['input_upper_bound']+v['output_limit'] for v in self.pending.values())
        return max(0, self.token_limit-self.committed_tokens-reserved)

    def reserve_tokens(self, request_id, quote, desired_output, minimum_output=64):
        if self.violations:
            raise FatalRunError('Token budget already violated')
        if request_id in self.pending or request_id in self.receipts:
            raise FatalRunError('Duplicate charge within one trajectory')
        if self.remaining < 1:
            raise BudgetExceeded('HTTP safety limit reached')
        output = min(desired_output, self.remaining_tokens-quote.input_upper_bound)
        if output < minimum_output:
            raise BudgetExceeded('Insufficient cumulative input+output token budget')
        self.pending[request_id] = dict(input_upper_bound=quote.input_upper_bound,
            output_limit=output, counter_id=quote.counter_id, prompt_sha256=quote.prompt_sha256)
        return output

    def reconcile(self, request_id, result):
        if request_id not in self.pending:
            raise FatalRunError('Token reconciliation without reservation')
        reservation = self.pending.pop(request_id)
        usage = result.get('usage')
        if not isinstance(usage, dict) or not all(type(usage.get(k)) is int and usage[k] >= 0
                for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']) or usage['total_tokens'] != usage['prompt_tokens']+usage['completion_tokens']:
            self.unknown_reservation += reservation['input_upper_bound']+reservation['output_limit']
            self.receipts[request_id] = dict(**reservation, status='usage_unknown', actual_usage=None)
            return
        self.input_tokens += usage['prompt_tokens']
        self.output_tokens += usage['completion_tokens']
        self.receipts[request_id] = dict(**reservation, status='reconciled', actual_usage=usage)
        if usage['prompt_tokens'] > reservation['input_upper_bound']:
            self.violations.append('provider_input_exceeded_verified_quote')
        if usage['completion_tokens'] > reservation['output_limit']:
            self.violations.append('provider_output_exceeded_requested_cap')
        if self.committed_tokens > self.token_limit:
            self.violations.append('cumulative_token_limit_exceeded')
        if self.violations:
            raise FatalRunError('Provider violated token reservation; response cannot count as budget-compliant')


class UnavailableCounter:
    """Fail closed, rather than advertise a heuristic as a strict token limit."""
    def quote(self, payload):
        raise FatalRunError('No verified preflight input-token counter configured; no model request sent')
