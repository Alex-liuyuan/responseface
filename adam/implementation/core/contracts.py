"""Gold-free inference types. Dataset labels live outside this package."""
from dataclasses import asdict, dataclass, field
from copy import deepcopy
from enum import Enum
import hashlib
import json


class Action(str, Enum):
    STOP = 'stop'
    INDEPENDENT = 'resolve_independently'
    DISPUTE = 'check_dispute'
    CALCULATE = 'recalculate'
    IMAGE = 'reinspect_image'


ACTIONS = tuple(Action)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class InputView:
    domain: str
    base_id: str
    row_id: str
    question: str
    context: str = ''
    hint: str = ''
    options: tuple[tuple[str, str], ...] = ()
    image_base64: str = field(default='', repr=False)

    def visible_text(self):
        return '\n'.join([self.question, self.context, self.hint] + [f'{k}. {v}' for k, v in self.options])

    def fingerprint(self):
        obj = asdict(self)
        obj['image_base64'] = hashlib.sha256(self.image_base64.encode()).hexdigest()
        return digest(obj)


@dataclass
class BudgetState:
    limit: int = 16
    used: int = 0

    @property
    def remaining(self):
        return max(0, self.limit - self.used)

    def reserve(self):
        if self.remaining < 1:
            raise BudgetExceeded('HTTP attempt limit reached')
        self.used += 1


@dataclass
class Candidate:
    answer: str
    reasoning: str
    confidence: float | None = None
    evidence: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    source_request: str = ''


@dataclass
class DecisionState:
    input: InputView
    candidate: Candidate
    budget: BudgetState
    disputes: list[dict] = field(default_factory=list)
    feedback: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    stopped: bool = False
    stop_reason: str = ''
    status: str = 'ok'

    def snapshot(self):
        return deepcopy(self)

    def fingerprint(self):
        obj = asdict(self)
        obj['input'] = self.input.fingerprint()
        return digest(obj)


class BudgetExceeded(RuntimeError):
    pass


class FatalRunError(RuntimeError):
    """Batch must stop: unknown usage, changed protocol, quota, or pending request."""


class AttemptFailed(RuntimeError):
    """A durable unsuccessful attempt. Never silently regenerated."""


class ParseFailed(AttemptFailed):
    pass
