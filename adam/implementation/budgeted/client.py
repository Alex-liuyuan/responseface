"""Reuse durable V3 HTTP logging; add per-trajectory token reservations."""
from dataclasses import replace
import threading
from core.client import Client
from core.contracts import FatalRunError
from core.ledger import immutable, load
from .budget import TokenBudget, UnavailableCounter


class BudgetedClient(Client):
    def __init__(self, *args, prompt_counter=None, minimum_output=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_counter = prompt_counter or UnavailableCounter()
        self.minimum_output = minimum_output
        self.request_lock = threading.RLock()

    def quote_messages(self, messages):
        cfg = self.config
        payload = dict(model=cfg.model, messages=messages, temperature=cfg.temperature,
                       max_tokens=cfg.max_tokens, enable_thinking=False,
                       response_format={'type': 'json_object'})
        quote = self.prompt_counter.quote(payload)
        quote.validate(payload)
        return quote

    def once(self, request_id, messages, budget, metadata):
        if not isinstance(budget, TokenBudget):
            raise FatalRunError('Multi-round client requires a cumulative TokenBudget')
        with self.request_lock:
            cfg = self.config
            quote = self.quote_messages(messages)
            floor = max(self.minimum_output, min(cfg.max_tokens, metadata.get("minimum_output", 0)))
            allowance = budget.reserve_tokens(request_id, quote, cfg.max_tokens, floor)
            before_calls = budget.used
            # The existing transport takes the already serialized payload; only the cap changes.
            self.config = replace(cfg, max_tokens=allowance)
            error = None
            try:
                result = super().once(request_id, messages, budget,
                    {**metadata, 'budget_kind': 'cumulative_input_plus_output',
                     'trajectory_token_limit': budget.token_limit,
                     'prompt_upper_bound': quote.input_upper_bound,
                     'counter_id': quote.counter_id,
                     'output_allowance': allowance})
            except Exception as exc:
                error = exc
            finally:
                self.config = cfg
            intent_path, result_path = self.ledger.paths(request_id)
            if result_path.exists():
                result = load(result_path)
                budget.reconcile(request_id, result)
                receipt_path = result_path.with_name(result_path.name.replace('.result.', '.token_receipt.'))
                immutable(receipt_path, budget.receipts[request_id])
            elif intent_path.exists():
                # We cannot know whether the server executed this request. Charge its allowance.
                budget.reconcile(request_id, {'usage': None})
            else:
                # Guard rejected before durable intent/network dispatch: no request was made.
                budget.pending.pop(request_id, None)
                budget.used = before_calls
            if error is not None:
                raise error
            return result
