"""Reuse the V3 request stack, hard budget, and gold-free answer extraction."""
from budgeted.engine import MultiRoundEngine
from core.contracts import digest
from experiments.evaluation_repair_20261112.answer_adapter import option_answer


OPERATIONS = {
    "revise_answer": "You are the proposer. Revise the current candidate using the specified dispute "
        "and the original evidence. Explain the decisive change. Keep the answer when a change is unsupported.",
    "ground_answer": "You are the proposer. Find a specific source passage, table cell, or visible "
        "detail that supports or contradicts the disputed claim. Report a supported candidate.",
}
COMPACT = (
    " Return a single JSON object with answer first when applicable. Keep reasoning under 100 words "
    "and use at most three claims and three evidence items."
)
CLAIM_LINK = ' For each evidence item, include "claim_id" if it supports a specific claim.'


class StepwiseBackend(MultiRoundEngine):
    def __init__(self, client, token_limit=20_000, max_verifications=3, min_verifications=1):
        super().__init__(client, token_limit, max_verifications=max_verifications,
                         min_verifications=min_verifications)
        self.prompts.update(OPERATIONS)
        self.prompt_sha256 = digest({"prompts": self.prompts, "compact": COMPACT, "claim_link": CLAIM_LINK})

    def messages(self, view, operation, extra=None, candidate_output=True):
        messages = super().messages(view, operation, extra, candidate_output)
        messages[0]["content"] += COMPACT
        if candidate_output:
            messages[0]["content"] += CLAIM_LINK
        return messages

    def ask(self, view, operation, budget, prefix, role, extra=None, validator=None):
        from core.feedback import parse_candidate

        parse = validator or (lambda raw, request_id: parse_candidate(raw, request_id, view))

        def normalize(raw, request_id):
            if operation != "coordinate":
                raw = dict(raw)
                raw["answer"] = option_answer(raw.get("answer"), view.options)
            return parse(raw, request_id)

        return super().ask(view, operation, budget, prefix, role, extra, normalize)
