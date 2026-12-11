"""One HTTP attempt per durable request ID. Never log credentials."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from .contracts import AttemptFailed, BudgetExceeded, FatalRunError, ParseFailed, digest
from .ledger import RequestLedger


@dataclass(frozen=True)
class ModelConfig:
    endpoint: str
    api_key: str = field(repr=False)
    model: str = 'qwen3.5-35b-a3b'
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: int = 120


def redact_images(messages):
    clean = []
    for msg in messages:
        value = dict(msg)
        if isinstance(value['content'], list):
            value['content'] = [({'type': 'image_digest', 'sha256': digest(c['image_url'])}
                                 if c['type'] == 'image_url' else c) for c in value['content']]
        clean.append(value)
    return clean


class HTTPTransport:
    def __init__(self, config):
        self.config = config

    def __call__(self, payload):
        req = urllib.request.Request(self.config.endpoint.rstrip('/')+'/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json',
                'Authorization': 'Bearer '+self.config.api_key})
        with urllib.request.urlopen(req, timeout=self.config.timeout) as response:
            return json.load(response)


def valid_usage(usage):
    keys = ['prompt_tokens', 'completion_tokens', 'total_tokens']
    return (isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys)
            and usage['total_tokens'] > 0
            and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'])


class Client:
    def __init__(self, config, folder, token_guard, transport=None):
        self.config = config
        self.ledger = RequestLedger(folder)
        self.transport = transport or HTTPTransport(config)
        self.token_guard = token_guard
        self.tokens = 0
        self.failures_in_a_row = 0
        for result in self.ledger.results():
            if result.get('fatal'):
                raise FatalRunError('Previous request has unresolved fatal service/usage error')
            if result['status'] == 'ok':
                if not valid_usage(result.get('usage')):
                    raise FatalRunError('Previous successful response lacks complete usage')
                self.tokens += result['usage']['total_tokens']
        if self.ledger.unresolved():
            raise FatalRunError('Unresolved prior request intent; no automatic resubmission')

    def once(self, request_id, messages, budget, metadata):
        cfg = self.config
        payload = dict(model=cfg.model, messages=messages, temperature=cfg.temperature,
                       max_tokens=cfg.max_tokens, enable_thinking=False,
                       response_format={'type': 'json_object'})
        payload_hash = digest(payload)
        old = self.ledger.known(request_id, payload_hash)
        # Reconstructed trajectories pay the same logical attempt count for cached calls.
        budget.reserve()
        if old is not None:
            if old.get('fatal'):
                raise FatalRunError('Cached fatal response')
            if old['status'] != 'ok':
                raise AttemptFailed('Previously failed HTTP attempt; not resent')
            return old
        if self.tokens >= self.token_guard:
            raise FatalRunError('Aggregate token guard reached; no automatic increase')
        self.ledger.begin(request_id, payload_hash, dict(
            timestamp=datetime.now(timezone.utc).isoformat(), metadata=metadata,
            request={**payload, 'messages': redact_images(messages)},
            budget_after_reservation=budget.used))
        started = time.perf_counter()
        try:
            response = self.transport(payload)
        except Exception as exc:
            code = getattr(exc, 'code', None)
            self.failures_in_a_row += 1
            fatal = code in {401, 402, 403} or self.failures_in_a_row >= 5
            self.ledger.finish(request_id, dict(status='error', fatal=fatal,
                error_type=type(exc).__name__, http_status=code, usage=None,
                elapsed_ms=(time.perf_counter()-started)*1000, provider_cost_unknown=True))
            if fatal:
                raise FatalRunError('Service authorization/quota or repeated transport failure') from None
            raise AttemptFailed(f'HTTP attempt failed ({type(exc).__name__}); no network retry') from None
        elapsed = (time.perf_counter()-started)*1000
        usage = response.get('usage') if isinstance(response, dict) else None
        if not valid_usage(usage):
            self.ledger.finish(request_id, dict(status='error', fatal=True,
                error_type='InvalidUsage', usage=usage, elapsed_ms=elapsed, provider_cost_unknown=True))
            raise FatalRunError('Successful provider response lacks valid usage')
        self.tokens += usage['total_tokens']
        self.failures_in_a_row = 0
        returned_model = response.get('model')
        if not isinstance(returned_model, str) or returned_model.lower() != cfg.model.lower():
            self.ledger.finish(request_id, dict(status='error', fatal=True, usage=usage,
                requested_model=cfg.model, returned_model=returned_model,
                error_type='UnexpectedModelIdentity', elapsed_ms=elapsed))
            raise FatalRunError('Provider returned a different/unknown model identity')
        try:
            choice = response['choices'][0]
            content = choice['message']['content']
            if not isinstance(content, str):
                raise ValueError('Response content is not text')
        except (KeyError, IndexError, TypeError, ValueError):
            # Usage is known even when the response envelope cannot be consumed.
            record = dict(status='ok', fatal=False, content='', usage=usage,
                returned_model=response.get('model'), elapsed_ms=elapsed,
                finish_reason='invalid_envelope', envelope_invalid=True)
        else:
            record = dict(status='ok', fatal=False, content=content, usage=usage,
                returned_model=response.get('model'), elapsed_ms=elapsed,
                finish_reason=choice.get('finish_reason'))
        self.ledger.finish(request_id, record)
        return record

    def ask(self, request_prefix, messages, budget, metadata, validate, *, compact_retry=None):
        attempts = 2 if compact_retry is not None else 3
        truncated = False
        for attempt in range(attempts):
            request_id = f'{request_prefix}/parse_{attempt}'
            retry_messages = list(messages)
            if attempt and compact_retry is not None:
                retry_messages = compact_retry
            elif attempt:
                retry_messages.append({'role': 'user', 'content':
                    'Your previous response did not satisfy the requested JSON schema. '
                    'Return one valid JSON object with all required fields. Do not invent missing evidence.'})
            try:
                result = self.once(request_id, retry_messages, budget, {**metadata, 'parse_attempt': attempt})
            except BudgetExceeded:
                if truncated and compact_retry is not None:
                    raise TruncatedResponse("Output truncated and the compact request exceeds the remaining budget") from None
                raise
            try:
                obj = json.loads(result['content'])
                if not isinstance(obj, dict):
                    raise ValueError('Object required')
                return validate(obj, request_id)
            except (ValueError, TypeError, KeyError, OverflowError):
                truncated |= result.get("finish_reason") == "length"
                if attempt == attempts - 1:
                    if truncated and compact_retry is not None:
                        raise TruncatedResponse("Incomplete structured output after compact retry") from None
                    raise ParseFailed("Structured response validation failed after the allowed attempts") from None


class TruncatedResponse(ParseFailed):
    """A provider hit its output limit before returning a usable response."""
