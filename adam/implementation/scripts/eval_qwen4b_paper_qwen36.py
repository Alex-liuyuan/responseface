"""Cross-backbone runner for frozen v13 Qwen4B controller on qwen3.6-35b-a3b.

Keeps all frozen controller/evaluation/counter files unmodified by registering a
provider-validated qwen3.6-35b-a3b prompt counter (validated on 24 dev requests
across all 4 domains with 0-token max error) before delegating to
scripts.eval_qwen4b_paper.main().
"""
import json
from pathlib import Path

from budgeted.budget import PromptQuote, prompt_identity
from core.contracts import FatalRunError
from experiments.multiround_advantage_20261111.counter import (
    MARGIN,
    Counter as BaseQwen35Counter,
    create_counter as base_create_counter,
)

QWEN36_MODEL = "qwen3.6-35b-a3b"
VALIDATION_CERT = Path(__file__).resolve().parent / "QWEN36_COUNTER_VALIDATION.json"


class Qwen36Counter(BaseQwen35Counter):
    def __init__(self, activate=True):
        super().__init__(activate=activate)
        if activate:
            cert = json.loads(VALIDATION_CERT.read_text())
            assert cert.get("passed") is True and cert.get("requests_checked", 0) >= 20
            assert cert.get("model", "").lower() == QWEN36_MODEL
            assert cert.get("reservation_margin") == MARGIN

    def native_count(self, payload):
        if (payload["model"].lower() != QWEN36_MODEL
                or payload.get("enable_thinking") is not False
                or payload.get("tools")):
            raise FatalRunError("Unsupported model/thinking/tools counting contract")
        image_extra = 0
        for message in payload["messages"]:
            content = message["content"]
            if isinstance(content, list):
                for item in content:
                    if item["type"] == "image_url":
                        if item["image_url"].get("detail", "auto") != "auto":
                            raise FatalRunError("Unvalidated image detail mode")
                        image_extra += self.image_tokens(item["image_url"]["url"]) - 1
                    elif item["type"] != "text":
                        raise FatalRunError("Unsupported multimodal item")
        ids = self.tokenizer.apply_chat_template(
            payload["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )["input_ids"]
        return len(ids) + image_extra

    def quote(self, payload):
        native = self.native_count(payload)
        return PromptQuote(
            prompt_identity(payload),
            payload["model"],
            native + MARGIN,
            "qwen36-native-assets-provider-validated-plus256-v1",
            True,
            self.activate,
        )


def dispatch_create_counter(model):
    if model.lower() == QWEN36_MODEL:
        return Qwen36Counter()
    return base_create_counter(model)

