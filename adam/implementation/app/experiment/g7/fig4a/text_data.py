from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

from app.services.metrics_numeric import (
    boolean_candidates_match,
    extract_boolean_candidates,
    extract_numeric_candidates,
    numeric_candidates_match,
    parse_boolean_answer,
    parse_numeric_answer,
)


FIG4A_TEXT_DATASETS = ("finqa", "lawqa")
FIG4A_TEXT_DATASET_LABELS = {
    "finqa": "FinQA",
    "lawqa": "lawQA",
}
FIG4A_TEXT_ACCURACY_PROTOCOLS = {
    "finqa": "finqa_answer_accuracy",
    "lawqa": "standard_item_accuracy",
}
FIG4A_TEXT_DATASET_SCHEMA_VERSION = "g7-fig4a-text-datasets-v1"


@dataclass(frozen=True, slots=True)
class Fig4aTextSample:
    row_id: str
    base_id: str
    dataset_id: str
    dataset_label: str
    accuracy_protocol: str
    split: str
    question: str
    context: str
    options: dict[str, str]
    answer: str = field(repr=False)
    source_path: Path = field(repr=False)
    source_sha256: str = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def option_count(self) -> int:
        return len(self.options)

    @property
    def expected_option_text(self) -> str:
        return self.options.get(self.answer, "")


def load_text_samples(
    *,
    dataset_id: str,
    dataset_path: Path,
    split: str,
    limit: int | None,
    offset: int,
    selection: str,
    sample_seed: int,
) -> list[Fig4aTextSample]:
    normalized_id = dataset_id.strip().lower()
    if normalized_id not in FIG4A_TEXT_DATASETS:
        raise ValueError(
            f"Unsupported Figure 4a text dataset {dataset_id!r}; "
            f"expected one of {FIG4A_TEXT_DATASETS!r}."
        )
    path = Path(dataset_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Figure 4a text dataset path must be a file: {path}")
    if offset < 0:
        raise ValueError("Figure 4a text dataset offset must be non-negative.")
    if limit is not None and limit <= 0:
        raise ValueError("Figure 4a text dataset limit must be positive or None.")
    if selection not in {"sequential", "random"}:
        raise ValueError("Figure 4a text selection must be 'sequential' or 'random'.")

    source_sha256 = _file_sha256(path)
    if normalized_id == "finqa":
        samples = _load_finqa(path, split=split, source_sha256=source_sha256)
    else:
        samples = _load_lawqa(path, split=split, source_sha256=source_sha256)
    if not samples:
        raise ValueError(f"No valid {FIG4A_TEXT_DATASET_LABELS[normalized_id]} samples in {path}.")
    samples.sort(key=lambda sample: sample.base_id)

    if selection == "random":
        rng = random.Random(f"fig4a:{sample_seed}:{normalized_id}:{split}")
        order = list(range(len(samples)))
        rng.shuffle(order)
        samples = [samples[index] for index in order]
    selected = samples[offset:] if limit is None else samples[offset : offset + limit]
    if not selected:
        raise ValueError(
            f"Figure 4a selection is empty: dataset={normalized_id} "
            f"offset={offset} limit={limit}."
        )
    return selected


def evaluate_text_answer(sample: Fig4aTextSample, predicted_answer: str) -> bool:
    prediction = str(predicted_answer or "").strip()
    if not prediction:
        return False
    if sample.dataset_id == "lawqa":
        return _lawqa_label(prediction) == sample.answer
    if sample.dataset_id == "finqa":
        return _finqa_answer_matches(sample.answer, prediction)
    raise ValueError(f"Unsupported Figure 4a text dataset: {sample.dataset_id!r}.")


def normalize_text_prediction(sample: Fig4aTextSample, value: Any) -> str:
    text = str(value or "").strip()
    if sample.dataset_id == "lawqa":
        return _lawqa_label(text)
    return text


def _load_finqa(
    path: Path,
    *,
    split: str,
    source_sha256: str,
) -> list[Fig4aTextSample]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid FinQA JSON file {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(f"FinQA dataset must be a JSON array: {path}")

    samples: list[Fig4aTextSample] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        qa = item.get("qa")
        if not isinstance(qa, dict):
            continue
        question = _text(qa.get("question"))
        answer = _text(qa.get("answer")) or _text(qa.get("exe_ans"))
        if not question or not answer:
            continue
        raw_id = _text(item.get("id")) or f"{split}-{index}"
        base_id = f"FinQA/{split}/{raw_id}"
        context = _finqa_context(item)
        if not context:
            continue
        samples.append(
            Fig4aTextSample(
                row_id=base_id,
                base_id=base_id,
                dataset_id="finqa",
                dataset_label=FIG4A_TEXT_DATASET_LABELS["finqa"],
                accuracy_protocol=FIG4A_TEXT_ACCURACY_PROTOCOLS["finqa"],
                split=split,
                question=question,
                context=context,
                options={},
                answer=answer,
                source_path=path,
                source_sha256=source_sha256,
                metadata={
                    "raw_id": raw_id,
                    "filename": item.get("filename"),
                    "program": qa.get("program"),
                    "program_re": qa.get("program_re"),
                },
            )
        )
    return samples


def _load_lawqa(
    path: Path,
    *,
    split: str,
    source_sha256: str,
) -> list[Fig4aTextSample]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"lawQA input must be JSONL: {path}")
    samples: list[Fig4aTextSample] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid lawQA JSONL at {path}:{index + 1}: {exc}") from exc
            if not isinstance(item, dict):
                continue
            question = _first_text(
                item,
                ("citing_prompt", "question", "prompt", "context"),
            )
            options = _lawqa_options(item)
            answer = _lawqa_gold_label(item.get("label"), options=options)
            if not question or not options or not answer:
                continue
            raw_id = _text(item.get("example_id")) or _text(item.get("id")) or str(index)
            base_id = f"lawQA/{split}/{raw_id}"
            samples.append(
                Fig4aTextSample(
                    row_id=base_id,
                    base_id=base_id,
                    dataset_id="lawqa",
                    dataset_label=FIG4A_TEXT_DATASET_LABELS["lawqa"],
                    accuracy_protocol=FIG4A_TEXT_ACCURACY_PROTOCOLS["lawqa"],
                    split=split,
                    question=question,
                    context=question,
                    options=options,
                    answer=answer,
                    source_path=path,
                    source_sha256=source_sha256,
                    metadata={"raw_id": raw_id},
                )
            )
    return samples


def _finqa_context(item: Mapping[str, Any]) -> str:
    pre_text = _join_text(item.get("pre_text"))
    post_text = _join_text(item.get("post_text"))
    table = _format_table(item.get("table") or item.get("table_ori"))
    return "\n\n".join(value for value in (pre_text, table, post_text) if value).strip()


def _lawqa_options(item: Mapping[str, Any]) -> dict[str, str]:
    keys = sorted(
        (key for key in item if re.fullmatch(r"holding_\d+", str(key))),
        key=lambda key: int(str(key).split("_")[-1]),
    )
    options: dict[str, str] = {}
    for index, key in enumerate(keys):
        value = _text(item.get(key))
        if value:
            options[chr(ord("A") + index)] = value
    return options


def _lawqa_gold_label(value: Any, *, options: Mapping[str, str]) -> str:
    text = _text(value).upper()
    if text in options:
        return text
    if text.isdigit():
        label = chr(ord("A") + int(text))
        return label if label in options else ""
    return ""


def _lawqa_label(value: str) -> str:
    text = value.strip().upper()
    if re.fullmatch(r"[A-E]", text):
        return text
    match = re.search(
        r"(?:ANSWER|FINAL(?:_ANSWER|_LABEL)?|OPTION|LABEL)\s*[:=]?\s*\(?([A-E])\)?",
        text,
    )
    if match:
        return match.group(1)
    match = re.search(r"(?<![A-Z])([A-E])(?![A-Z])", text)
    return match.group(1) if match else ""


def _finqa_answer_matches(expected: str, predicted: str) -> bool:
    boolean_target = parse_boolean_answer(expected)
    if boolean_target is not None:
        candidates = extract_boolean_candidates(predicted)
        return bool(candidates and boolean_candidates_match(boolean_target, candidates))
    numeric_target = parse_numeric_answer(expected)
    if numeric_target is not None:
        candidates = extract_numeric_candidates(predicted)
        return bool(candidates and numeric_candidates_match(numeric_target, candidates))
    return _normalized_text(expected) == _normalized_text(predicted)


def _first_text(item: Mapping[str, Any], fields: Sequence[str]) -> str:
    for field_name in fields:
        value = _text(item.get(field_name))
        if value:
            return value
    return ""


def _join_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(_text(item) for item in value if _text(item)).strip()
    return _text(value)


def _format_table(value: Any) -> str:
    if not isinstance(value, list):
        return _text(value)
    rows: list[str] = []
    for row in value:
        if isinstance(row, list):
            rows.append(" | ".join(_text(cell) for cell in row))
        else:
            rows.append(_text(row))
    return "\n".join(row for row in rows if row).strip()


def _text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selection_ids_sha256(samples: Iterable[Fig4aTextSample]) -> str:
    content = "\n".join(sorted(sample.base_id for sample in samples)) + "\n"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()
