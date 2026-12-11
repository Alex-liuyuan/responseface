from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.experiment.g7.statistical_config import (
    G7_DEFAULT_BOOTSTRAP_RESAMPLES,
    G7_DEFAULT_CONFIDENCE_LEVEL,
    G7_DEFAULT_STATISTICS_SEED,
)


G7_EVALUATION_MODES = ("standard", "circular", "vanilla")
G7_IMAGE_DETAILS = ("auto", "low", "high")
G7_DATASET_IDS = ("mmbench", "mmstar")
G7_DATASET_LABELS = {
    "mmbench": "MMBench",
    "mmstar": "MMStar",
}
G7_ACCURACY_PROTOCOLS = ("strict_circular", "standard_item_accuracy")
G7_DATASET_ACCURACY_PROTOCOLS = {
    "mmbench": "strict_circular",
    "mmstar": "standard_item_accuracy",
}
G7_METHODS = ("direct", "autogen", "metagpt", "adma_full")
G7_METHOD_CHOICES = (*G7_METHODS, "all")
G7_METHOD_LABELS = {
    "direct": "Direct",
    "autogen": "AutoGen",
    "metagpt": "MetaGPT",
    "fixed_adma": "Fixed-ADMA",
    "adma_full": "ADMA-Full",
}
G7_SAMPLE_SELECTION_MODES = ("sequential", "random", "stratified")
G7_FORMAL_CONTROLLER_TRAIN_PER_DOMAIN = 500
G7_FORMAL_CONTROLLER_VAL_PER_DOMAIN = 100
G7_FORMAL_CONTROLLER_SELECTION_PER_DOMAIN = 10
G7_FORMAL_CONTROLLER_ROLLOUT_WORKERS = 40
G7_FORMAL_CONTROLLER_VALIDATION_WORKERS = 20
G7_DEFAULT_CHECKPOINT_DIR = Path(
    "output/g7_retrained_controller/checkpoints/best"
)
G7_LEGACY_CHECKPOINT_SHA256 = {
    "77bf53846a39c76fa00d5060909a0c161c72990f61f79e0f7db21f9f50653f04"
}


@dataclass(frozen=True, slots=True)
class G7InferenceSample:
    row_id: str
    base_id: str
    circular_pass: int
    question: str
    hint: str
    options: dict[str, str]
    category: str
    l2_category: str
    source: str
    split: str
    image_base64: str = field(repr=False)
    dataset_id: str = "mmbench"
    dataset_label: str = "MMBench"
    accuracy_protocol: str = "strict_circular"

    @property
    def option_count(self) -> int:
        return len(self.options)


@dataclass(frozen=True, slots=True)
class G7Sample:
    row_id: str
    base_id: str
    circular_pass: int
    question: str
    hint: str
    options: dict[str, str]
    answer: str
    category: str
    l2_category: str
    source: str
    split: str
    image_base64: str = field(repr=False)
    dataset_id: str = "mmbench"
    dataset_label: str = "MMBench"
    accuracy_protocol: str = "strict_circular"

    @property
    def option_count(self) -> int:
        return len(self.options)

    def inference_view(self) -> G7InferenceSample:
        return G7InferenceSample(
            row_id=self.row_id,
            base_id=self.base_id,
            circular_pass=self.circular_pass,
            question=self.question,
            hint=self.hint,
            options=dict(self.options),
            category=self.category,
            l2_category=self.l2_category,
            source=self.source,
            split=self.split,
            image_base64=self.image_base64,
            dataset_id=self.dataset_id,
            dataset_label=self.dataset_label,
            accuracy_protocol=self.accuracy_protocol,
        )


@dataclass(slots=True)
class G7RunConfig:
    dataset_path: Path
    output_root: Path
    output_dir: Path | None = None
    provider: str = "custom"
    model: str = ""
    api_key: str = ""
    base_url: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    judge_base_url: str = ""
    judge_max_tokens: int = 384
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float | None = None
    max_retries: int | None = None
    llm_parse_max_retries: int = 2
    method: str = "direct"
    evaluation_mode: str = "circular"
    image_detail: str = "auto"
    limit: int | None = 10
    offset: int = 0
    sample_selection: str = "stratified"
    sample_seed: int = 20260716
    method_order_seed: int = 20260716
    replicate_id: int = 0
    category: str = ""
    l2_category: str = ""
    sample_id: str = ""
    workers: int = 1
    max_rounds: int = 6
    controller_training_horizon: int = 6
    adma_min_revision_rounds: int = 2
    adma_gold_teacher: bool = False
    checkpoint_dir: Path | None = G7_DEFAULT_CHECKPOINT_DIR
    runtime_checkpoint_dir: Path | None = field(default=None, repr=False)
    checkpoint_sha256_override: str = field(default="", repr=False)
    checkpoint_manifest_payload: dict[str, Any] = field(default_factory=dict, repr=False)
    checkpoint_manifest_sha256_override: str = field(default="", repr=False)
    checkpoint_manifest_verified_override: bool = field(default=False, repr=False)
    allow_legacy_checkpoint: bool = False
    allow_unverified_checkpoint: bool = False
    verbose: bool = False
    resume: bool = True
    fail_on_error: bool = True
    enable_thinking: bool = False
    verify_vision_capability: bool = True
    vision_probe_result: dict[str, Any] = field(default_factory=dict, repr=False)
    judge_vision_probe_result: dict[str, Any] = field(default_factory=dict, repr=False)
    confidence_level: float = G7_DEFAULT_CONFIDENCE_LEVEL
    bootstrap_resamples: int = G7_DEFAULT_BOOTSTRAP_RESAMPLES
    statistics_seed: int = G7_DEFAULT_STATISTICS_SEED
    framework_timeout: float = 300.0
    metagpt_runtime_dir: Path = Path("app/experiment/g7/metagpt_runtime")


@dataclass(slots=True)
class G7Prediction:
    row_id: str
    base_id: str
    circular_pass: int
    option_count: int
    category: str
    l2_category: str
    expected_answer: str
    predicted_answer: str
    expected_option_text: str
    predicted_option_text: str
    correct: bool
    status: str
    confidence: float | None
    reasoning: str
    raw_response: str
    model: str
    llm_calls: int
    total_tokens: int
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    method: str = "direct"
    controller_name: str = "direct"
    total_rounds: int = 1
    role_calls: dict[str, int] = field(default_factory=dict)
    role_tokens: dict[str, int] = field(default_factory=dict)
    role_latency_ms: dict[str, float] = field(default_factory=dict)
    controller_trace: list[dict[str, Any]] = field(default_factory=list)
    wall_latency_ms: float = 0.0
    attempt_id: str = ""
    attempt_number: int = 0
    consensus_reached: bool = False
    agreement_score: float | None = None
    dataset_id: str = "mmbench"
    dataset_label: str = "MMBench"
    accuracy_protocol: str = "strict_circular"
    evidence_trace: list[dict[str, Any]] = field(default_factory=list)
    framework_name: str = "native"
    framework_version: str = ""
    framework_protocol_version: str = ""
    framework_stop_reason: str = ""


@dataclass(slots=True)
class G7ReliabilityAudit:
    base_id: str
    method: str
    status: str
    evidence_supported: bool | None
    independent_support: bool | None
    rationale: str
    judge_model: str
    prompt_version: str
    formal: bool
    llm_calls: int
    total_tokens: int
    latency_ms: float
    wall_latency_ms: float
    error: str = ""
    attempt_id: str = ""
    attempt_number: int = 0
    raw_response: str = ""
