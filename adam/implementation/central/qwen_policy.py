"""Qwen3.5 controller: frozen multimodal prefix, trainable final-MLP LoRA readout."""
import base64
from functools import lru_cache
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock

import torch
from torch import nn

from central.policy import Controller, FEATURES, Rule, STAGES, _record, features
from core.contracts import digest


SCHEMA = "adma-central-qwen35-readout-v1"
import os
DEFAULT_MODEL = Path(os.environ.get("ADMA_BASE_MODEL", "models/Qwen3.5-0.8B"))


class FrozenQwen:
    def __init__(self, path, device="cpu"):
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil, Qwen3_5ForConditionalGeneration
        from transformers import __version__ as transformers_version

        path = Path(path).resolve(strict=True)
        names = {"config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"}
        names.update(p.name for p in path.glob("*.safetensors"))
        self._fingerprints = {}
        for name in sorted(names):
            with (path / name).open("rb") as stream:
                self._fingerprints[name] = file_digest(stream, "sha256").hexdigest()
        self.identity = digest([SCHEMA, self._fingerprints, transformers_version, str(torch.__version__)])
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.processor = Qwen2VLImageProcessorPil.from_pretrained(path, local_files_only=True)
        full = Qwen3_5ForConditionalGeneration.from_pretrained(path, local_files_only=True, use_safetensors=True)
        self.model = full.model.requires_grad_(False).eval().to(device)
        self.lm_head = full.get_output_embeddings().requires_grad_(False).eval().to(device)
        eos = full.generation_config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        self.device = torch.device(device)
        self.lock = Lock()
        self.encode = lru_cache(maxsize=32)(self._encode)
        text = self.model.language_model
        self.down = text.layers[-1].mlp.down_proj
        self.norm = text.norm
        self.hidden_size = self.down.out_features
        self.intermediate_size = self.down.in_features
        self.norm_weight = self.norm.weight.detach().float().cpu()
        self.eps = self.norm.eps
        self.image_token_id = full.config.image_token_id
        if (self.hidden_size, self.intermediate_size, len(text.layers)) != (1024, 3584, 24):
            raise ValueError("Expected the local Qwen3.5-0.8B weights")

    def __deepcopy__(self, memo):
        return self

    @torch.no_grad()
    def _encode(self, text, image_base64):
        # Keep role-provided text from creating image/role delimiters.
        clean = re.sub(r"<\|[^\r\n]*?\|>", " ", text)
        with self.lock:
            ids = self.tokenizer(clean, truncation=True, max_length=384, add_special_tokens=False)["input_ids"]
            media = {}
            if image_base64:
                from PIL import Image

                raw = base64.b64decode(image_base64.split(",", 1)[-1], validate=True)
                with Image.open(BytesIO(raw)) as opened:
                    image = opened.convert("RGB")
                    image.thumbnail((448, 448))
                media = dict(self.processor(images=image, return_tensors="pt"))
                count = int(media["image_grid_thw"][0].prod()) // self.processor.merge_size**2
                start, end = self.tokenizer.convert_tokens_to_ids(["<|vision_start|>", "<|vision_end|>"])
                ids = [start, *([self.image_token_id] * count), end, *ids]
            ids = torch.tensor([ids], device=self.device)
            inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                          **{name: value.to(self.device) for name, value in media.items()})
            if media:
                inputs["mm_token_type_ids"] = (ids == self.image_token_id).int()
            captured = {}

            def capture(name):
                def hook(_module, args):
                    captured[name] = args[0][0, -1].detach().float().cpu().tolist()
                return hook

            handles = (self.down.register_forward_pre_hook(capture("ffn")),
                       self.norm.register_forward_pre_hook(capture("residual")))
            try:
                self.model(**inputs, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            return dict(model=self.identity, image=bool(media), **captured)


def previous_action_observation(board):
    if not board.last_result:
        return ""
    data = {key: value for key, value in board.last_result.items()
            if key not in {"source_request", "new_check"}}
    observation = "Previous action and result: " + json.dumps(data, ensure_ascii=True)
    if board.feedback_repair:
        history = [{key: value for key, value in event.items() if key in {
            "operation", "target", "failure", "rejection", "next_check", "guidance_rejection", "candidate_changed"
        }} for event in board.feedback_history[-4:-1]]
        observation += "\nRecent steps: " + json.dumps(history, ensure_ascii=True)
    return observation


def _observation(stage, board, directive):
    report = board.report
    if not report or report["basis"] != board.facts("context"):
        report = {}
    points = "; ".join(
        f"[{', '.join(point['refs'])}] {' '.join(point['text'].split())[:140]}"
        for point in report.get("points", [])[:2]
    )
    summary = report.get("summary", "")[:340]
    next_check = (f"Coordinator next check: {report['next_check'][:280]}\n"
                  if report.get("next_check") else "")
    version = board.proposals.get(board.current)
    question = board.view.question[:500]
    role = "public" if stage == "schedule" else directive.role
    agenda = f"{directive.operation} {directive.target}" if directive is not None else "choose next action"
    claims = "; ".join(f"{key} ({issue.claim}): {issue.reason[:120]}"
                       for key, issue in list(board.open_issues().items())[:3])
    packet = board.packet_for(role)
    checks = "; ".join(f"{key} {e.kind}: {e.finding}"[:190] for key, e in list(board.evidence.items())[-3:]
                       if e.version == board.current)
    arbitration = ""
    if board.adaptive_arbitration and board.arbiter_feedback:
        ruling = board.arbiter_feedback["ruling"]
        if ruling["version"] == board.current:
            recorded = board.verdicts.get(board.current)
            active = "current" if recorded and recorded.source_request == ruling["source_request"] else "requires verification"
            arbitration = f"Arbiter feedback ({active}): {ruling['label']}. {ruling['reason'][:260]}\n"
    previous = previous_action_observation(board)
    previous = previous + "\n" if previous else ""
    return (f"ADMA {stage}; role {role}; agenda: {agenda}\n{previous}Question: {question}\n{arbitration}"
            f"{next_check}Coordinator findings: {points}\nCoordinator: {summary}\n"
            f"Options: {str(board.view.options)[:400]}\n"
            f"Current proposal: {version.candidate.answer[:100] if version else ''}\n"
            f"Open issues: {claims}\n"
            f"Role context: {packet['summary'][:300] if packet else ''}\n"
            f"Checks: {checks}\nOriginal material: {board.view.context[:500]}\nDecision state:")


class QwenRule(Rule):
    def __init__(self, backbone):
        self.backbone = backbone

    def fingerprint(self):
        return digest([super().fingerprint(), self.backbone.identity, SCHEMA])

    def select(self, stage, board, choices, rng=None, directive=None):
        selection, record = super().select(stage, board, choices, rng, directive)
        if len(choices) > 1:
            record["qwen"] = self.backbone.encode(_observation(stage, board, directive), board.view.image_base64)
        return selection, record


class QwenController(Controller):
    def __init__(self, model=DEFAULT_MODEL, *, device="cpu", active=STAGES, rank=8, seed=20261120):
        if type(rank) is not int or not 1 <= rank <= 64:
            raise ValueError("LoRA rank must be between 1 and 64")
        super().__init__(seed, active=active)
        self.backbone = model if isinstance(model, FrozenQwen) else FrozenQwen(model, device)
        self.rank = rank
        self.register_buffer("norm_weight", self.backbone.norm_weight.clone())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.lora_a = nn.Linear(self.backbone.intermediate_size, rank, bias=False)
            self.lora_b = nn.Linear(rank, self.backbone.hidden_size, bias=False)
            nn.init.zeros_(self.lora_b.weight)
            self.fusion = nn.Linear(self.backbone.hidden_size + FEATURES, 64)
        del self.encoder

    def controller_hidden(self, context):
        if not context or context.get("model") != self.backbone.identity:
            raise ValueError("Missing or incompatible Qwen rollout activations")
        device = self.norm_weight.device
        residual = torch.as_tensor(context["residual"], dtype=torch.float32, device=device)
        ffn = torch.as_tensor(context["ffn"], dtype=torch.float32, device=device)
        if residual.shape != (self.backbone.hidden_size,) or ffn.shape != (self.backbone.intermediate_size,):
            raise ValueError("Unexpected Qwen activation shape")
        # No later attention block consumes this token: the LoRA residual can be trained from cached inputs.
        hidden = residual + 2 * self.lora_b(self.lora_a(ffn))
        return hidden * torch.rsqrt(hidden.square().mean() + self.backbone.eps) * (1 + self.norm_weight)

    def compute(self, stage, rows, context=None):
        hidden = self.controller_hidden(context)
        device = hidden.device
        structured = torch.as_tensor(rows, dtype=torch.float32, device=device)
        encoded = self.fusion(torch.cat((structured, hidden.expand(len(structured), -1)), dim=-1)).tanh()
        return self.heads[stage](encoded).flatten(), self.values[stage](encoded.mean(dim=0)).squeeze()

    def reference_policy(self):
        return QwenRule(self.backbone)

    @torch.no_grad()
    def select(self, stage, board, choices, rng=None, directive=None):
        if stage not in self.active or len(choices) == 1:
            return self.reference.select(stage, board, choices, rng, directive)
        rows = features(stage, board, choices, directive)
        context = self.backbone.encode(_observation(stage, board, directive), board.view.image_base64)
        probs = self.compute(stage, rows, context)[0].softmax(0).cpu()
        if not torch.isfinite(probs).all():
            raise ValueError("Invalid Qwen policy probabilities")
        index = int(probs.argmax() if rng is None else torch.multinomial(probs, 1, generator=rng))
        return choices[index], _record(stage, choices, index, rows, probs.tolist(), True) | {"qwen": context}

    def fingerprint(self):
        return digest([SCHEMA, self.backbone.identity, self.rank, super().fingerprint()])

    def save(self, path):
        torch.save(dict(schema=SCHEMA, active=list(self.active), rank=self.rank, model=self.backbone.identity,
                        weights=self.state_dict()), path)

    @classmethod
    def load(cls, path, *, model=DEFAULT_MODEL, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != SCHEMA:
            raise ValueError("Incompatible Qwen policy checkpoint")
        policy = cls(model, device=device, active=payload["active"], rank=payload["rank"])
        if payload["model"] != policy.backbone.identity:
            raise ValueError("Checkpoint base model fingerprint mismatch")
        policy.load_state_dict(payload["weights"])
        return policy
