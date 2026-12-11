"""Original answer normalizer and text scorer used by the released evaluation."""
import re
from typing import Any, Iterable
from app.experiment.g7.fig4a import text_data

_ANSWER_PATTERN = re.compile(
    r"(?:ANSWER|OPTION|CHOICE)?\s*[:：]?\s*[\[(]?([A-D])[\])]?(?:\b|$)", re.I
)

def normalize_answer_label(value: Any, *, allowed_labels: Iterable[str]) -> str:
    allowed = {str(label).upper() for label in allowed_labels}
    text = str(value or "").strip().upper()
    if text in allowed:
        return text
    match = _ANSWER_PATTERN.search(text)
    if match and match.group(1).upper() in allowed:
        return match.group(1).upper()
    return ""

def modules():
    return None, None, text_data, normalize_answer_label
