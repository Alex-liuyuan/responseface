from __future__ import annotations

import base64
import csv
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
import random
import re
import sys
from typing import Any

from app.experiment.g7.types import (
    G7_DATASET_ACCURACY_PROTOCOLS,
    G7_DATASET_LABELS,
    G7RunConfig,
    G7Sample,
)


_OPTION_LABELS = ("A", "B", "C", "D")
_MMBENCH_REQUIRED_COLUMNS = {
    "index",
    "question",
    "hint",
    *_OPTION_LABELS,
    "answer",
    "category",
    "image",
    "source",
    "l2-category",
    "split",
}
_MMSTAR_COLUMNS = (
    "index",
    "question",
    "answer",
    "category",
    "l2_category",
    "image",
    "meta_info",
)
_MMSTAR_REQUIRED_COLUMNS = set(_MMSTAR_COLUMNS)
_CIRCULAR_INDEX_STRIDE = 1_000_000
_MMSTAR_OPTIONS_MARKER = re.compile(r"(?im)^[ \t]*Options:[ \t]*")
_MMSTAR_CHOICES_MARKER = re.compile(r"(?im)^[ \t]*Choices:[ \t]*$")
_MMSTAR_INLINE_OPTION = re.compile(r"(?:^|,\s*)([A-D]):\s*")
_MMSTAR_PAREN_OPTION = re.compile(r"(?m)^[ \t]*\(([A-D])\)[ \t]*")
_MMSTAR_QUESTION_MARKER = re.compile(r"(?im)^[ \t]*Question:[ \t]*")


def load_samples(config: G7RunConfig) -> list[G7Sample]:
    _validate_config(config)
    dataset_id = _dataset_id_from_path(config.dataset_path)
    _validate_dataset_protocol(config, dataset_id)
    selected_base_ids = _select_base_ids(config, dataset_id)
    selected_order = {base_id: index for index, base_id in enumerate(selected_base_ids)}

    samples: list[G7Sample] = []
    for row in _iter_rows(config.dataset_path, dataset_id, include_image=True):
        row_id, base_id, circular_pass = _parse_row_index(row["index"], dataset_id)
        if base_id not in selected_order:
            continue
        if dataset_id == "mmbench" and config.evaluation_mode == "vanilla" and circular_pass != 0:
            continue
        samples.append(
            _build_sample(
                row,
                row_id,
                base_id,
                circular_pass,
                dataset_id=dataset_id,
            )
        )

    samples.sort(key=lambda item: (selected_order[item.base_id], item.circular_pass))
    if not samples:
        raise ValueError(f"No {G7_DATASET_LABELS[dataset_id]} rows matched the G7 selection.")
    if dataset_id == "mmbench":
        _validate_circular_groups(samples, config.evaluation_mode)
    else:
        _validate_standard_items(samples)
    return samples


def _select_base_ids(config: G7RunConfig, dataset_id: str) -> list[str]:
    requested_base_id = ""
    if config.sample_id:
        _, requested_base_id, _ = _parse_row_index(config.sample_id, dataset_id)
    candidates: list[tuple[str, str]] = []
    for row in _iter_rows(config.dataset_path, dataset_id, include_image=False):
        _, base_id, circular_pass = _parse_row_index(row["index"], dataset_id)
        if circular_pass != 0:
            continue
        if requested_base_id and base_id != requested_base_id:
            continue
        category = _as_text(row.get("category"))
        l2_category = _row_l2_category(row, dataset_id)
        if config.category and category.casefold() != config.category.casefold():
            continue
        if config.l2_category and l2_category.casefold() != config.l2_category.casefold():
            continue
        candidates.append((base_id, l2_category))

    if config.sample_id:
        ordered = candidates
    elif config.sample_selection == "random":
        ordered = list(candidates)
        random.Random(config.sample_seed).shuffle(ordered)
    elif config.sample_selection == "stratified":
        ordered = _stratified_order(candidates, seed=config.sample_seed)
    else:
        ordered = candidates

    start = config.offset
    stop = None if config.limit is None else start + config.limit
    return [base_id for base_id, _ in ordered[start:stop]]


def _stratified_order(
    candidates: list[tuple[str, str]],
    *,
    seed: int,
) -> list[tuple[str, str]]:
    """Build a deterministic prefix-balanced order over dataset L2 categories."""
    grouped: dict[str, list[tuple[str, str]]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate[1] or "unknown", []).append(candidate)

    rng = random.Random(seed)
    for values in grouped.values():
        rng.shuffle(values)

    categories = list(grouped)
    rng.shuffle(categories)
    selected: dict[str, int] = {category: 0 for category in categories}
    output: list[tuple[str, str]] = []

    # Cover each broad capability once before allocating the remaining prefix
    # proportionally. This avoids the strong category bias of TSV-order slices.
    for category in categories:
        values = grouped[category]
        if values:
            output.append(values[0])
            selected[category] = 1

    while len(output) < len(candidates):
        available = [
            category
            for category in categories
            if selected[category] < len(grouped[category])
        ]
        category = min(
            available,
            key=lambda item: (
                selected[item] / len(grouped[item]),
                categories.index(item),
            ),
        )
        index = selected[category]
        output.append(grouped[category][index])
        selected[category] += 1
    return output


def _dataset_id_from_path(path: Path) -> str:
    suffix = path.suffix.casefold()
    if suffix == ".tsv":
        return "mmbench"
    if suffix == ".parquet":
        return "mmstar"
    raise ValueError(
        f"Unsupported G7 dataset format {path.suffix!r}; expected MMBench TSV or MMStar Parquet."
    )


def _iter_rows(
    path: Path,
    dataset_id: str,
    *,
    include_image: bool,
) -> Iterator[dict[str, Any]]:
    if dataset_id == "mmbench":
        yield from _iter_mmbench_rows(path)
        return
    if dataset_id == "mmstar":
        yield from _iter_mmstar_rows(path, include_image=include_image)
        return
    raise ValueError(f"Unsupported G7 dataset: {dataset_id}")


def _iter_mmbench_rows(path: Path) -> Iterator[dict[str, Any]]:
    csv.field_size_limit(sys.maxsize)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = set(reader.fieldnames or [])
        missing = sorted(_MMBENCH_REQUIRED_COLUMNS - fieldnames)
        if missing:
            raise ValueError(f"MMBench TSV is missing required columns: {', '.join(missing)}")
        for row in reader:
            yield {key: str(value or "") for key, value in row.items()}


def _iter_mmstar_rows(
    path: Path,
    *,
    include_image: bool,
) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - dependency is part of the project lock
        raise RuntimeError("MMStar loading requires the existing pyarrow dependency.") from exc

    parquet_file = parquet.ParquetFile(path)
    fieldnames = set(parquet_file.schema_arrow.names)
    missing = sorted(_MMSTAR_REQUIRED_COLUMNS - fieldnames)
    if missing:
        raise ValueError(f"MMStar Parquet is missing required columns: {', '.join(missing)}")
    columns = [column for column in _MMSTAR_COLUMNS if include_image or column != "image"]
    for batch in parquet_file.iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def _parse_row_index(value: object, dataset_id: str) -> tuple[str, str, int]:
    if dataset_id == "mmbench":
        return _parse_index(value)
    if dataset_id == "mmstar":
        return _parse_mmstar_index(value)
    raise ValueError(f"Unsupported G7 dataset: {dataset_id}")


def _parse_index(value: object) -> tuple[str, str, int]:
    row_id = _as_text(value)
    try:
        numeric_id = int(row_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MMBench index must be an integer, got {value!r}.") from exc
    return row_id, str(numeric_id % _CIRCULAR_INDEX_STRIDE), numeric_id // _CIRCULAR_INDEX_STRIDE


def _parse_mmstar_index(value: object) -> tuple[str, str, int]:
    row_id = _as_text(value)
    try:
        numeric_id = int(row_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MMStar index must be an integer, got {value!r}.") from exc
    if numeric_id < 0 or row_id != str(numeric_id):
        raise ValueError(f"MMStar index must be a canonical non-negative integer, got {value!r}.")
    return row_id, row_id, 0


def _build_sample(
    row: dict[str, Any],
    row_id: str,
    base_id: str,
    circular_pass: int,
    *,
    dataset_id: str,
) -> G7Sample:
    if dataset_id == "mmbench":
        return _build_mmbench_sample(row, row_id, base_id, circular_pass)
    if dataset_id == "mmstar":
        return _build_mmstar_sample(row, row_id, base_id, circular_pass)
    raise ValueError(f"Unsupported G7 dataset: {dataset_id}")


def _build_mmbench_sample(
    row: dict[str, Any],
    row_id: str,
    base_id: str,
    circular_pass: int,
) -> G7Sample:
    options = {
        label: _as_text(row.get(label)) for label in _OPTION_LABELS if _as_text(row.get(label))
    }
    answer = _as_text(row.get("answer")).upper()
    if answer not in options:
        raise ValueError(f"MMBench row {row_id} has invalid answer label {answer!r}.")
    image_base64 = _as_text(row.get("image"))
    if not image_base64:
        raise ValueError(f"MMBench row {row_id} has no image payload.")
    return G7Sample(
        row_id=row_id,
        base_id=base_id,
        circular_pass=circular_pass,
        question=_as_text(row.get("question")),
        hint=_as_text(row.get("hint")),
        options=options,
        answer=answer,
        category=_as_text(row.get("category")),
        l2_category=_row_l2_category(row, "mmbench"),
        source=_as_text(row.get("source")),
        split=_as_text(row.get("split")),
        image_base64=image_base64,
        dataset_id="mmbench",
        dataset_label=G7_DATASET_LABELS["mmbench"],
        accuracy_protocol=G7_DATASET_ACCURACY_PROTOCOLS["mmbench"],
    )


def _build_mmstar_sample(
    row: dict[str, Any],
    row_id: str,
    base_id: str,
    circular_pass: int,
) -> G7Sample:
    question, hint, options = _parse_mmstar_question(
        _as_text(row.get("question")),
        row_id=row_id,
    )
    answer = _as_text(row.get("answer")).upper()
    if answer not in options:
        raise ValueError(f"MMStar row {row_id} has invalid answer label {answer!r}.")
    image_base64 = _encode_mmstar_image(row.get("image"), row_id=row_id)
    metadata = row.get("meta_info")
    if not isinstance(metadata, Mapping):
        metadata = {}
    return G7Sample(
        row_id=row_id,
        base_id=base_id,
        circular_pass=circular_pass,
        question=question,
        hint=hint,
        options=options,
        answer=answer,
        category=_as_text(row.get("category")),
        l2_category=_row_l2_category(row, "mmstar"),
        source=_as_text(metadata.get("source")),
        split=_as_text(metadata.get("split")),
        image_base64=image_base64,
        dataset_id="mmstar",
        dataset_label=G7_DATASET_LABELS["mmstar"],
        accuracy_protocol=G7_DATASET_ACCURACY_PROTOCOLS["mmstar"],
    )


def _parse_mmstar_question(
    raw_question: str,
    *,
    row_id: str,
) -> tuple[str, str, dict[str, str]]:
    options_marker = _MMSTAR_OPTIONS_MARKER.search(raw_question)
    if options_marker is not None:
        stem = raw_question[: options_marker.start()]
        options = _parse_mmstar_options(
            raw_question[options_marker.end() :],
            pattern=_MMSTAR_INLINE_OPTION,
        )
    else:
        choices_marker = _MMSTAR_CHOICES_MARKER.search(raw_question)
        if choices_marker is not None:
            stem = raw_question[: choices_marker.start()]
            option_payload = raw_question[choices_marker.end() :]
        else:
            first_option = _MMSTAR_PAREN_OPTION.search(raw_question)
            if first_option is None:
                raise ValueError(f"MMStar row {row_id} has no recognized option block.")
            stem = raw_question[: first_option.start()]
            option_payload = raw_question[first_option.start() :]
        options = _parse_mmstar_options(
            option_payload,
            pattern=_MMSTAR_PAREN_OPTION,
        )

    if len(options) < 2 or any(not value for value in options.values()):
        raise ValueError(f"MMStar row {row_id} has an invalid option block.")
    question, hint = _parse_mmstar_stem(stem)
    if not question:
        raise ValueError(f"MMStar row {row_id} has an empty question.")
    return question, hint, options


def _parse_mmstar_options(
    payload: str,
    *,
    pattern: re.Pattern[str],
) -> dict[str, str]:
    matches = list(pattern.finditer(payload))
    options: dict[str, str] = {}
    for index, match in enumerate(matches):
        label = match.group(1)
        if label in options:
            return {}
        end = matches[index + 1].start() if index + 1 < len(matches) else len(payload)
        options[label] = payload[match.end() : end].strip(" \t\r\n,")
    return options


def _parse_mmstar_stem(stem: str) -> tuple[str, str]:
    value = stem.strip()
    question_marker = _MMSTAR_QUESTION_MARKER.search(value)
    if question_marker is None:
        return value, ""
    prefix = value[: question_marker.start()].strip()
    hint = prefix[5:].strip() if prefix.casefold().startswith("hint:") else ""
    question = value[question_marker.end() :].strip()
    return question, hint


def _encode_mmstar_image(payload: object, *, row_id: str) -> str:
    if isinstance(payload, Mapping):
        payload = payload.get("bytes")
    if isinstance(payload, memoryview):
        payload = payload.tobytes()
    elif isinstance(payload, bytearray):
        payload = bytes(payload)
    if isinstance(payload, bytes):
        if not payload:
            raise ValueError(f"MMStar row {row_id} has no image payload.")
        return base64.b64encode(payload).decode("ascii")
    if isinstance(payload, str):
        value = "".join(payload.split())
        if value:
            return value
    raise ValueError(f"MMStar row {row_id} has no binary image payload.")


def _row_l2_category(row: Mapping[str, Any], dataset_id: str) -> str:
    key = "l2-category" if dataset_id == "mmbench" else "l2_category"
    return _as_text(row.get(key))


def _as_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _validate_config(config: G7RunConfig) -> None:
    if not config.dataset_path.is_file():
        raise FileNotFoundError(f"G7 dataset not found: {config.dataset_path}")
    if config.evaluation_mode not in {"standard", "vanilla", "circular"}:
        raise ValueError(f"Unsupported G7 evaluation mode: {config.evaluation_mode}")
    if config.method not in {
        "direct",
        "autogen",
        "metagpt",
        "fixed_adma",
        "adma_full",
        "all",
    }:
        raise ValueError(f"Unsupported G7 method: {config.method}")
    if config.sample_selection not in {"sequential", "random", "stratified"}:
        raise ValueError(f"Unsupported G7 sample selection: {config.sample_selection}")
    if config.offset < 0:
        raise ValueError("G7 offset must be >= 0.")
    if config.replicate_id < 0:
        raise ValueError("G7 replicate_id must be >= 0.")
    if config.limit is not None and config.limit <= 0:
        raise ValueError("G7 limit must be positive or None.")
    if config.image_detail not in {"auto", "low", "high"}:
        raise ValueError(f"Unsupported G7 image detail: {config.image_detail}")
    if config.workers <= 0:
        raise ValueError("G7 workers must be >= 1.")
    if config.max_rounds <= 0:
        raise ValueError("G7 max_rounds must be >= 1.")
    if config.controller_training_horizon <= 0:
        raise ValueError("G7 controller_training_horizon must be >= 1.")
    if config.adma_min_revision_rounds <= 0:
        raise ValueError("G7 adma_min_revision_rounds must be >= 1.")
    if (
        config.method in {"adma_full", "all"}
        and config.adma_min_revision_rounds > config.max_rounds
    ):
        raise ValueError("G7 adma_min_revision_rounds cannot exceed max_rounds.")
    if config.adma_gold_teacher and config.method != "adma_full":
        raise ValueError("G7 adma_gold_teacher is diagnostic-only and requires method='adma_full'.")
    if config.max_tokens <= 0:
        raise ValueError("G7 max_tokens must be >= 1.")
    if config.llm_parse_max_retries <= 0:
        raise ValueError("G7 llm_parse_max_retries must be >= 1.")
    if not 0.0 < config.confidence_level < 1.0:
        raise ValueError("G7 confidence_level must be between 0 and 1.")
    if config.bootstrap_resamples < 100:
        raise ValueError("G7 bootstrap_resamples must be >= 100.")
    if config.statistics_seed < 0:
        raise ValueError("G7 statistics_seed must be >= 0.")
    if config.framework_timeout <= 0:
        raise ValueError("G7 framework_timeout must be > 0.")


def _validate_dataset_protocol(config: G7RunConfig, dataset_id: str) -> None:
    if dataset_id == "mmbench" and config.evaluation_mode not in {"circular", "vanilla"}:
        raise ValueError(
            "MMBench requires evaluation_mode='circular' for formal evaluation; "
            "'vanilla' is available only for diagnostics."
        )
    if dataset_id == "mmstar" and config.evaluation_mode != "standard":
        raise ValueError("MMStar requires evaluation_mode='standard'.")


def _validate_standard_items(samples: list[G7Sample]) -> None:
    row_ids: set[str] = set()
    base_ids: set[str] = set()
    for sample in samples:
        if sample.circular_pass != 0 or sample.row_id != sample.base_id:
            raise ValueError(
                f"MMStar item {sample.row_id} must use base_id=index and circular_pass=0."
            )
        if sample.row_id in row_ids or sample.base_id in base_ids:
            raise ValueError(f"MMStar item {sample.row_id} is duplicated.")
        row_ids.add(sample.row_id)
        base_ids.add(sample.base_id)


def _validate_circular_groups(samples: list[G7Sample], evaluation_mode: str) -> None:
    if evaluation_mode != "circular":
        return
    grouped: dict[str, list[G7Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.base_id, []).append(sample)
    for base_id, group in grouped.items():
        passes = {sample.circular_pass for sample in group}
        expected_passes = set(range(max(passes) + 1))
        if (
            len(group) < 2
            or len(group) != len(passes)
            or passes != expected_passes
            or 0 not in passes
        ):
            raise ValueError(
                f"MMBench circular group {base_id} is incomplete: "
                f"rows={len(group)} option_count={group[0].option_count} "
                f"passes={sorted(passes)}."
            )
        canonical = next(sample for sample in group if sample.circular_pass == 0)
        canonical_options = Counter(canonical.options.values())
        canonical_answer_text = canonical.options[canonical.answer]
        option_permutations: set[tuple[tuple[str, str], ...]] = set()
        for sample in group:
            if sample.question != canonical.question or sample.hint != canonical.hint:
                raise ValueError(
                    f"MMBench circular group {base_id} changes question or hint at "
                    f"pass={sample.circular_pass}."
                )
            if sample.image_base64 != canonical.image_base64:
                raise ValueError(
                    f"MMBench circular group {base_id} changes image at pass={sample.circular_pass}."
                )
            if Counter(sample.options.values()) != canonical_options:
                raise ValueError(
                    f"MMBench circular group {base_id} changes option texts at "
                    f"pass={sample.circular_pass}."
                )
            permutation = tuple(sample.options.items())
            if permutation in option_permutations:
                raise ValueError(
                    f"MMBench circular group {base_id} repeats an option permutation at "
                    f"pass={sample.circular_pass}."
                )
            option_permutations.add(permutation)
            if sample.options[sample.answer] != canonical_answer_text:
                raise ValueError(
                    f"MMBench circular group {base_id} changes the correct option text at "
                    f"pass={sample.circular_pass}."
                )
            if (sample.category, sample.l2_category) != (
                canonical.category,
                canonical.l2_category,
            ):
                raise ValueError(
                    f"MMBench circular group {base_id} changes category metadata at "
                    f"pass={sample.circular_pass}."
                )
