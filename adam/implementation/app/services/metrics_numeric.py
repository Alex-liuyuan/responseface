from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re


_PERCENT_TOKEN = r"(?:%|percent|percentage(?:\s+points?)?|pct)"
_BPS_TOKEN = r"(?:basis\s+points?|bps?|bp)"
_NUMBER_TOKEN = r"[-+]?(?:\$)?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"

_PERCENT_RE = re.compile(
    rf"(?P<number>{_NUMBER_TOKEN})\s*(?P<unit>{_PERCENT_TOKEN})",
    re.IGNORECASE,
)
_BPS_RE = re.compile(
    rf"(?P<number>{_NUMBER_TOKEN})\s*(?P<unit>{_BPS_TOKEN})",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    rf"(?P<number>{_NUMBER_TOKEN})",
    re.IGNORECASE,
)
_BOOLEAN_VALUE_RE = re.compile(r"\b(?P<value>yes|no|true|false)\b", re.IGNORECASE)
_BOOLEAN_FINAL_RE = re.compile(
    r"(?:final\s*answer|answer|result|verdict|最终答案|答案|结论|裁定|FINAL_ANSWER)"
    r"\s*[:：=\- ]{0,12}"
    r"(?P<value>yes|no|true|false|是|否|对|错|正确|错误)",
    re.IGNORECASE,
)
_BOOLEAN_EXACT_ALIASES = {
    "yes": True,
    "y": True,
    "true": True,
    "是": True,
    "对": True,
    "正确": True,
    "是的": True,
    "no": False,
    "n": False,
    "false": False,
    "否": False,
    "错": False,
    "错误": False,
    "不是": False,
    "否定": False,
}


@dataclass(frozen=True, slots=True)
class ParsedNumericValue:
    raw_text: str
    numeric_text: str
    unit: str
    value: Decimal
    canonical_value: Decimal
    tolerance: Decimal


@dataclass(frozen=True, slots=True)
class ParsedBooleanValue:
    raw_text: str
    value: bool
    canonical_text: str


def parse_numeric_answer(text: str) -> ParsedNumericValue | None:
    raw = str(text or "").strip()
    if not raw:
        return None

    percent_match = re.fullmatch(
        rf"\s*(?P<number>{_NUMBER_TOKEN})\s*(?P<unit>{_PERCENT_TOKEN})\s*",
        raw,
        re.IGNORECASE,
    )
    if percent_match:
        return _build_parsed_value(percent_match, unit="percent")

    bps_match = re.fullmatch(
        rf"\s*(?P<number>{_NUMBER_TOKEN})\s*(?P<unit>{_BPS_TOKEN})\s*",
        raw,
        re.IGNORECASE,
    )
    if bps_match:
        return _build_parsed_value(bps_match, unit="bps")

    number_match = re.fullmatch(rf"\s*(?P<number>{_NUMBER_TOKEN})\s*", raw, re.IGNORECASE)
    if number_match:
        return _build_parsed_value(number_match, unit="number")

    candidates = extract_numeric_candidates(raw)
    if len(candidates) == 1:
        return candidates[0]
    return None


def parse_boolean_answer(text: str) -> ParsedBooleanValue | None:
    raw = str(text or "").strip()
    if not raw:
        return None

    normalized = _normalize_boolean_text(raw)
    if normalized in _BOOLEAN_EXACT_ALIASES:
        value = _BOOLEAN_EXACT_ALIASES[normalized]
        return ParsedBooleanValue(
            raw_text=raw,
            value=value,
            canonical_text="yes" if value else "no",
        )
    return None


def extract_boolean_candidates(text: str) -> list[ParsedBooleanValue]:
    source = str(text or "")
    if not source.strip():
        return []

    candidates: list[ParsedBooleanValue] = []
    occupied: list[tuple[int, int]] = []
    for pattern in (_BOOLEAN_FINAL_RE, _BOOLEAN_VALUE_RE):
        for match in pattern.finditer(source):
            span = match.span("value")
            if _span_overlaps(span, occupied):
                continue
            raw_value = match.group("value")
            parsed = parse_boolean_answer(raw_value)
            if parsed is None:
                continue
            candidates.append(
                ParsedBooleanValue(
                    raw_text=raw_value,
                    value=parsed.value,
                    canonical_text=parsed.canonical_text,
                )
            )
            occupied.append(span)
    return candidates


def boolean_candidates_match(
    target: ParsedBooleanValue,
    candidates: list[ParsedBooleanValue],
) -> bool:
    if not candidates:
        return False
    # Final-answer/verdict prose may mention both alternatives before the conclusion;
    # the last explicit boolean is treated as the operative answer.
    return candidates[-1].value is target.value


def extract_numeric_candidates(text: str) -> list[ParsedNumericValue]:
    source = str(text or "")
    if not source.strip():
        return []

    candidates: list[ParsedNumericValue] = []
    occupied: list[tuple[int, int]] = []

    for pattern, unit in ((_PERCENT_RE, "percent"), (_BPS_RE, "bps")):
        for match in pattern.finditer(source):
            candidates.append(_build_parsed_value(match, unit=unit))
            occupied.append(match.span())

    for match in _NUMBER_RE.finditer(source):
        span = match.span()
        if _span_overlaps(span, occupied):
            continue
        candidates.append(_build_parsed_value(match, unit="number"))

    return candidates


def numeric_candidates_match(
    target: ParsedNumericValue,
    candidates: list[ParsedNumericValue],
) -> bool:
    for candidate in candidates:
        for candidate_value, candidate_tolerance in _candidate_views(candidate, target):
            tolerance = max(target.tolerance, candidate_tolerance)
            if abs(candidate_value - target.canonical_value) <= tolerance:
                return True
    return False


def _normalize_boolean_text(text: str) -> str:
    normalized = str(text or "").strip().lower()
    normalized = normalized.strip("`'\"“”‘’()[]{}<>.,;:：。；，!！?？ \t\r\n")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _candidate_views(
    candidate: ParsedNumericValue,
    target: ParsedNumericValue,
) -> list[tuple[Decimal, Decimal]]:
    views = [(candidate.canonical_value, candidate.tolerance)]
    if target.unit in {"percent", "bps"} and candidate.unit == "number":
        if Decimal("0") <= candidate.value <= Decimal("1"):
            views.append((candidate.value * Decimal("100"), candidate.tolerance * Decimal("100")))
    return views


def _build_parsed_value(match: re.Match[str], *, unit: str) -> ParsedNumericValue:
    raw_text = match.group(0).strip()
    numeric_text = (match.group("number") or "").strip()
    value = _parse_decimal_token(numeric_text)
    if value is None:
        raise ValueError(f"Unable to parse numeric token: {numeric_text}")
    if unit == "percent":
        canonical = value
        tolerance = _precision_tolerance(numeric_text)
    elif unit == "bps":
        canonical = value / Decimal("100")
        tolerance = _precision_tolerance(numeric_text) / Decimal("100")
    else:
        canonical = value
        tolerance = _precision_tolerance(numeric_text)
    return ParsedNumericValue(
        raw_text=raw_text,
        numeric_text=numeric_text,
        unit=unit,
        value=value,
        canonical_value=canonical,
        tolerance=tolerance,
    )


def _parse_decimal_token(text: str) -> Decimal | None:
    cleaned = text.replace(",", "").replace("$", "").strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _precision_tolerance(text: str) -> Decimal:
    cleaned = text.replace(",", "").replace("$", "").strip()
    decimals = 0
    if "." in cleaned:
        decimals = len(cleaned.rsplit(".", 1)[-1])
    return Decimal("0.5").scaleb(-decimals)


def _span_overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    start, end = span
    for occupied_start, occupied_end in occupied:
        if start < occupied_end and occupied_start < end:
            return True
    return False
