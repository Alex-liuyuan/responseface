"""Frozen Qwen calls, all reconciled by the V3 budgeted client."""
from dataclasses import replace

from core.contracts import digest
from core.feedback import arithmetic_check, parse_candidate, parse_disputes
from experiments.evaluation_repair_20261112.answer_adapter import option_answer
from stepwise.backend import StepwiseBackend


PROMPTS = {
    "propose": "You are the proposer. Solve the task and present testable claims and evidence.",
    "correct": "You are the proposer. Repair the targeted draft using the supplied objections and checks.",
    "diversify": "You are the challenger. Solve independently using only the original input.",
    "challenge": "You are the challenger. Inspect the targeted draft. Return only a JSON object "
                 'with "disputes", an array of {claim_id, reason} for disputed claims in that draft.',
    "verify_image": "You are the verifier. Inspect the original image and solve the task independently.",
    "recalculate": "You are the verifier. Recompute from original material. Alongside the candidate schema, "
                   "report expression (numeric +, -, *, / and parentheses only), number_sources "
                   "(array of {value, quote} with exact original quotations), and percent_conversion (boolean).",
    "arbitrate": "You are the arbiter. Compare only the supplied candidates and verification records. "
                 "Select the answer of a supported candidate. Do not treat agreement as new evidence.",
}


class FrozenBackend(StepwiseBackend):
    def __init__(self, client, token_limit=20_000):
        super().__init__(client, token_limit=token_limit)
        self.prompts.update(PROMPTS)
        self.prompt_sha256 = digest([self.prompt_sha256, PROMPTS, "five-layer-parser-v1"])

    def invoke(self, board, role, operation, prefix, extra=None, *, draft=None):
        view = board.view
        disputes_only = operation == "challenge"

        def parse(raw, request_id):
            if disputes_only:
                return parse_disputes(raw, request_id, draft)
            normalized = dict(raw, answer=option_answer(raw.get("answer"), view.options))
            candidate = parse_candidate(normalized, request_id, view)
            if operation == "recalculate":
                evidence_view = replace(view, hint="", options=())
                detail = arithmetic_check(raw, evidence_view, request_id)
                return candidate, {**detail, "percent_conversion": raw.get("percent_conversion") is True}
            return candidate

        return self.client.ask(prefix, self.messages(view, operation, extra, candidate_output=not disputes_only),
                               board.budget, dict(domain=view.domain, base_id=view.base_id, row_id=view.row_id,
                                                  role=role, operation=operation,
                                                  prompt_sha256=self.prompt_sha256), parse)
