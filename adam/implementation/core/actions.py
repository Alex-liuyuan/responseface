from dataclasses import dataclass
from .contracts import Action


@dataclass(frozen=True)
class ActionSpec:
    action: Action
    max_http_attempts: int
    worker_role: str


SPECS = {
    Action.STOP: ActionSpec(Action.STOP, 0, 'coordinator'),
    Action.INDEPENDENT: ActionSpec(Action.INDEPENDENT, 6, 'proposer'),
    Action.DISPUTE: ActionSpec(Action.DISPUTE, 6, 'challenger'),
    Action.CALCULATE: ActionSpec(Action.CALCULATE, 6, 'challenger'),
    Action.IMAGE: ActionSpec(Action.IMAGE, 6, 'challenger'),
}


def available(state, minimum_verifications=1):
    if state.stopped or state.status != 'ok':
        return []
    choices = []
    if len(state.history) >= minimum_verifications and state.candidate.answer:
        choices.append(Action.STOP)
    if state.budget.remaining < 6:
        return choices
    choices.append(Action.INDEPENDENT)
    if state.disputes:
        choices.append(Action.DISPUTE)
    if state.input.domain == 'finqa':
        choices.append(Action.CALCULATE)
    if state.input.image_base64:
        choices.append(Action.IMAGE)
    return choices
