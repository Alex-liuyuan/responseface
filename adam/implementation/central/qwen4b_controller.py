"""Qwen3.5-4B multimodal learned router and LoRA-trainable instruction controller."""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import re
from threading import Lock

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from central.guidance_grounding import evidence_anchors, holding_facts, table_ratio_check, terms
from central.instructions import checked_instruction, guidance_problem
from central.protocol import Directive, ROLES
from central.qwen_policy import previous_action_observation
from core.contracts import AttemptFailed, BudgetExceeded, digest
from scripts import run_paper_adma as paper


import os
QWEN4B_PATH = Path(os.environ.get("ADMA_CONTROLLER_MODEL", "models/Qwen3.5-4B"))
SCHEMA = "adma-central-qwen35-4b-v3"
MAX_DIRECTIVE_TOKENS = 160
MAX_ANALYSIS_TOKENS = 160

OPTION_LEAK = re.compile(
    r"\b(?:option|choice)\s+[A-E]\b|"
    r"\b(?:choose|select|pick|switch\s+to|change\s+to|replace\s+with|answer\s+is|correct\s+(?:answer|option|choice)\s+is)\s+(?:option\s+)?[A-E]\b",
    re.I,
)
NON_VISION_SPECIAL = re.compile(r"<\|(?!vision_start\||image_pad\||vision_end\|)[^\r\n]*?\|>")


def _has_repetition_loop(text):
    words = re.findall(r"[a-z0-9]+", text.casefold())
    if len(words) < 16:
        return False
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    top = Counter(grams).most_common(1)[0][1]
    return top >= 3


def _clean_sentence(text):
    text = " ".join(text.strip().split())
    text = re.sub(r"^[\"'`]+|[\"'`]+$", "", text).strip()
    text = re.sub(r"^(?:[PEC]\d+\s*:\s*)+", "", text).strip()
    if text and text[-1] not in ".?!":
        last_end = max(text.rfind("."), text.rfind("?"), text.rfind("!"))
        if last_end >= 40:
            text = text[:last_end + 1]
        else:
            text = text + "."
    return text


def _candidate_arithmetic_flags(board):
    if not board.current:
        return 0.0, 0.0, 0.0
    proposal = board.proposals[board.current].candidate
    has_calc = 0.0
    calc_disagrees = 0.0
    for item in proposal.evidence:
        if isinstance(item, dict) and item.get("location") == "computed_arithmetic":
            check = item.get("check") or {}
            if check.get("available"):
                has_calc = 1.0
                if check.get("agrees_with_candidate") is False:
                    calc_disagrees = 1.0
    ratio_disagrees = 0.0
    ratio = table_ratio_check(board.view, proposal.answer)
    if ratio is not None and ratio.get("agrees_with_candidate") is False:
        ratio_disagrees = 1.0
    return has_calc, calc_disagrees, ratio_disagrees


def router_scalar_features(domain, candidate, verify_logodds, has_calc=0.0, calc_disagrees=0.0, ratio_disagrees=0.0):
    reason = candidate.get("reasoning", "") if isinstance(candidate, dict) else getattr(candidate, "reasoning", "")
    conf = candidate.get("confidence", 0.0) if isinstance(candidate, dict) else getattr(candidate, "confidence", 0.0)
    claims = candidate.get("claims", []) if isinstance(candidate, dict) else getattr(candidate, "claims", [])
    evidence = candidate.get("evidence", []) if isinstance(candidate, dict) else getattr(candidate, "evidence", [])
    return np.array([
        float(verify_logodds),
        float(conf or 0.0),
        float(np.log1p(len(reason))),
        float(np.log1p(len(claims))),
        float(np.log1p(len(evidence))),
        float(has_calc),
        float(calc_disagrees),
        float(ratio_disagrees),
        *(float(domain == d) for d in paper.DOMAINS),
    ], dtype=np.float32)


def suspicion_feature_vector(domain, logodds, indep_margin, calc_disagrees=0.0, ratio_disagrees=0.0):
    """9-dim domain-aware feature vector for calibrated suspicion & routing models."""
    has_indep = 1.0 if indep_margin is not None else 0.0
    clamped_margin = float(np.clip(indep_margin, -8.0, 8.0)) if indep_margin is not None else 0.0
    return np.array([
        float(np.clip(logodds, -8.0, 8.0)),
        clamped_margin,
        has_indep,
        float(calc_disagrees),
        float(ratio_disagrees),
        *(float(domain == d) for d in paper.DOMAINS),
    ], dtype=np.float32)


def domain_router_feature_vector(domain, candidate, logodds, indep_margin, calc_disagrees=0.0, ratio_disagrees=0.0):
    """11-dim domain-aware feature vector for calibrated step-1 routing."""
    base = suspicion_feature_vector(domain, logodds, indep_margin, calc_disagrees, ratio_disagrees)
    reason = candidate.get("reasoning", "") if isinstance(candidate, dict) else getattr(candidate, "reasoning", "")
    conf = candidate.get("confidence", 0.0) if isinstance(candidate, dict) else getattr(candidate, "confidence", 0.0)
    return np.concatenate([
        base,
        np.array([float(conf or 0.0), float(np.log1p(len(reason)))], dtype=np.float32),
    ])


def build_verify_messages(view, cand):
    opts = "\n".join(f"{k}: {v}" for k, v in view.options) if view.options else ""
    ctx = view.context[:2800] if view.context else ""
    img_marker = "\nImage: <|vision_start|><|image_pad|><|vision_end|>" if view.image_base64 else ""
    ans = cand["answer"] if isinstance(cand, dict) else cand.answer
    reason = (cand.get("reasoning", "") if isinstance(cand, dict) else cand.reasoning)[:800]
    user = (
        f"Domain: {view.domain}\nQuestion: {view.question[:1400]}\n"
        + (f"Options:\n{opts}\n" if opts else "")
        + (f"Context:\n{ctx}\n" if ctx else "")
        + img_marker
        + f"\nProposed Answer: {ans}\nProposed Reasoning: {reason}\n\n"
        + "Is the proposed answer completely correct and strictly supported by the original evidence? Reply with a single word: Yes or No."
    )
    user = NON_VISION_SPECIAL.sub(" ", user)
    return [
        {"role": "system", "content": (
            "You are a strict multimodal verifier. Check whether the proposed answer matches the "
            "original evidence, table calculations, legal holding, or image. Reply only Yes or No."
        )},
        {"role": "user", "content": user},
    ]


NOISE_ANCHORS = set(
    "after against all also although and are around back based because been before being best both "
    "but can could did doe does each even first five for four from good ha had has have into just "
    "kind main many may might more most much must not one only other over same second should some "
    "such than that the their them then there these they thi third this those three through two "
    "under upon very wa was were what when where whether which while who whom whose why will with "
    "without would".split()
)


def _restore_intact_words(cues, source_text):
    """Map stemmed cues back to intact surface words in source_text when possible."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", source_text or "")
    by_low = {}
    for w in words:
        lw = w.lower()
        by_low.setdefault(lw, w)
    out = []
    seen = set()
    for c in cues:
        cl = c.lower()
        chosen = by_low.get(cl)
        if chosen is None and len(cl) >= 4:
            for lw, orig in by_low.items():
                if lw.startswith(cl) and len(lw) <= len(cl) + 4:
                    chosen = orig
                    break
        tok = (chosen or c).lower()
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def _clean_anchor_cues(view, anchors):
    """Return clean, intact non-stopword cues satisfying guidance_problem without word salad."""
    opt_text = " ".join(str(v) for _, v in (view.options or ()))
    full_src = f"{view.question or ''} {view.context or ''} {opt_text}"
    legal_cues = []
    if anchors.get("citation_excerpt"):
        raw = set(anchors.get("option_distinctions", ()))
        facts = terms(holding_facts(anchors["citation_excerpt"]))
        overlap = [t for t in sorted(raw & facts) if len(t) >= 4 and t not in NOISE_ANCHORS]
        if not overlap:
            overlap = [t for t in sorted(raw) if len(t) >= 4 and t not in NOISE_ANCHORS]
        legal_cues = _restore_intact_words((overlap or sorted(raw))[:4], full_src)
    subj_cues = []
    if anchors.get("subject_terms"):
        clean = [t for t in anchors["subject_terms"] if len(t) >= 3 and t not in NOISE_ANCHORS]
        subj_cues = _restore_intact_words((clean or list(anchors["subject_terms"]))[:3], full_src)
    return legal_cues, subj_cues


def _normalize_mc_letter(val):
    m = re.search(r"\b([A-E])\b", str(val or "").strip().upper())
    return m.group(1) if m else ""


def _parse_numeric_value(val):
    s = str(val or "").strip().lower().replace(",", "").replace("$", "")
    if not s:
        return None
    mult = 1.0
    if "billion" in s:
        mult = 1e9
    elif "million" in s:
        mult = 1e6
    elif "thousand" in s:
        mult = 1e3
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0)) * mult, ("%" in s or "percent" in s)
    except ValueError:
        return None


def _answers_equivalent(view, ans_a, ans_b):
    if view.options:
        ka, kb = _normalize_mc_letter(ans_a), _normalize_mc_letter(ans_b)
        return bool(ka and kb and ka == kb)
    sa = " ".join(str(ans_a or "").strip().lower().split())
    sb = " ".join(str(ans_b or "").strip().lower().split())
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    na, nb = _parse_numeric_value(sa), _parse_numeric_value(sb)
    if na is not None and nb is not None:
        va, _ = na
        vb, _ = nb
        for cand_b in (vb, vb * 100.0, vb / 100.0, vb * 1e6, vb / 1e6, vb * 1e3, vb / 1e3):
            denom = max(abs(va), abs(cand_b), 1e-9)
            if abs(va - cand_b) / denom <= 0.0005:
                return True
    return False


def _sanitize_evidence_answer_free(text, view, audit_answer=""):
    """Strip option letters, final numeric answers, forbidden ruling verbs, and non-ASCII."""
    s = " ".join(str(text or "").encode("ascii", "ignore").decode("ascii").split())
    if not s:
        return ""
    s = re.sub(r"\b(?:option|choice|answer|alternative)\s*(?:is\s*)?[:#]?\s*\(?[A-E]\)?\b", "the competing candidate", s, flags=re.I)
    s = re.sub(r"\(\s*[A-E]\s*\)", "", s)
    s = re.sub(r"\b(?:choose|select|pick|switch\s+to|change\s+to|replace\s+with)\s+(?:option\s+)?[A-E]\b", "re-evaluate the candidates", s, flags=re.I)
    s = re.sub(r"\b(?:return|issue|set|output)\s+(?:the\s+)?(?:verdict\s+)?(?:accept|reject|defer)\b", "reach a clear ruling", s, flags=re.I)
    s = re.sub(r"\b(?:accept|reject|submit)\s+(?:the\s+)?(?:proposal|answer|conclusion)\b", "evaluate the proposal", s, flags=re.I)
    if not view.options and audit_answer:
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", str(audit_answer))
        for num in sorted(set(nums), key=len, reverse=True):
            if len(num.replace(",", "")) >= 2:
                s = re.sub(r"(?<!\d)" + re.escape(num) + r"(?!\d)", "the recalculated figure", s)
        parsed = _parse_numeric_value(audit_answer)
        if parsed is not None:
            v = abs(parsed[0])
            for scale in (1.0, 1e-6, 1e-3, 100.0):
                sv = v * scale
                if 1.0 <= sv < 1e7:
                    for fmt in (f"{sv:.2f}", f"{sv:.1f}"):
                        s = re.sub(r"(?<!\d)" + re.escape(fmt) + r"(?!\d)", "the recalculated figure", s)
    s = " ".join(s.split()).strip(" .;,:")
    if len(s) > 260:
        cut = s[:260]
        last_sp = cut.rfind(" ")
        s = cut[:last_sp] if last_sp > 140 else cut
    return s


def build_directive_messages(view, operation, role, target, cand, *,
                             suspicious=True, open_issues=None, prev_obs="",
                             issue_feedback="", analysis="", competing_info=None,
                             include_context=True, include_image=True):
    """Shared train/inference multimodal prompt builder for controller directive generation."""
    anchors = evidence_anchors(view, detailed=True)
    legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
    opts = "\n".join(f"{k}: {v}" for k, v in view.options) if view.options else ""

    requirements = [
        f"Start directly with the imperative instruction (no '{target}:' prefix, no quotes, no markdown).",
        "Cite E0 explicitly when referring to the original image, table, or source text.",
        "Write 2 crisp, grammatical English imperative sentences (under 520 characters total).",
        "NEVER output a final answer, option letter (A/B/C/D/E), numerical result, or verdict (accept/reject/defer).",
        "NEVER dump comma-separated keyword lists; integrate any anchor concepts naturally into fluent prose.",
        "Keep Sentence 1 strictly neutral and grounded in E0; NEVER invent unverified facts or parrot P1's claims as true.",
        "Use ASCII characters only.",
    ]
    if anchors.get("citation_excerpt") and legal_cues:
        cues = ", ".join(legal_cues)
        requirements.append(
            f"You MUST use the exact verb 'Compare' (or 'Contrast') together with the word 'holding' or 'citation' to compare the cited holding with the preceding facts in E0, naturally using at least one of: {cues}."
        )
    if anchors.get("spatial_referent"):
        requirements.append(
            f"Explicitly compare competing subjects by position or depth and include the exact word '{anchors['spatial_referent']}'."
        )
    if anchors.get("ratio_rows"):
        requirements.append(
            f"Explicitly instruct to divide {' and '.join(anchors['ratio_rows'])} and verify units."
        )
    if subj_cues:
        requirements.append(
            "Naturally reference at least one concrete task subject (never as a word list): " + ", ".join(subj_cues) + "."
        )

    if operation == "challenge":
        if suspicious:
            actionable_mandate = (
                " Treat P1 as unverified and direct an independent from-scratch re-evaluation of E0 across all "
                "competing alternatives; strictly forbid superficial wording or phrasing nitpicks that leave P1's "
                "answer unchanged. Sentence 2 MUST instruct that if E0 reveals an answer-level defect or a better-"
                "supported competing alternative, the challenger's check_method must explicitly require the proposer "
                "to recompute or re-evaluate all competing candidates from E0 and replace the final answer field "
                "rather than only rephrasing reasoning."
            )
            domain_goal = {
                "finqa": (
                    "Audit Mode: DEFECT_CHALLENGE. Write a concrete, case-specific financial challenge directive grounded in E0. "
                    "Sentence 1 must name the exact financial metric, table rows, years, or footnote definitions from E0 "
                    "relevant to this specific question and instruct the challenger to independently verify the extraction, "
                    "formula, numerator/denominator, sign, and scale/unit without trusting P1's calculation. Never claim E0 "
                    "lacks data or instruct refusing to calculate; require recomputing directly from the available figures in E0."
                    + actionable_mandate
                ),
                "lawqa": (
                    "Audit Mode: DEFECT_CHALLENGE. Write a sharp, neutral, anti-anchoring legal-holding challenge directive. "
                    "Sentence 1 must instruct the challenger to compare every material "
                    "factual condition immediately preceding <HOLDING> in E0 against both P1's holding and the strongest "
                    "competing candidate holdings to test whether P1 omits a key prerequisite or mismatches the factual context. "
                    "Evaluate strictly among the provided candidate holdings without asking to rewrite option wording."
                    + actionable_mandate
                ),
                "mmbench": (
                    "Audit Mode: DEFECT_CHALLENGE. Write a sharp, neutral, anti-anchoring visual-inspection challenge directive. "
                    "Sentence 1 must instruct the challenger to independently inspect the decisive visible objects, text, "
                    "counts, attributes, or spatial relations in image E0 from scratch without trusting P1's description "
                    "and test every competing option directly against E0 (do not mention tables or rows)."
                    + actionable_mandate
                ),
                "mmstar": (
                    "Audit Mode: DEFECT_CHALLENGE. Write a sharp, neutral, anti-anchoring visual-inspection challenge directive. "
                    "Sentence 1 must instruct the challenger to independently inspect the decisive visible objects, labels, "
                    "geometry, measurements, counts, or spatial relations in image E0 from scratch without trusting P1's "
                    "description and test every competing option directly against E0 (do not mention tables or rows)."
                    + actionable_mandate
                ),
            }.get(view.domain, "Audit Mode: DEFECT_CHALLENGE. Write a neutral, actionable challenge directive grounded in E0." + actionable_mandate)
            role_goal = domain_goal
        else:
            if view.domain == "lawqa":
                role_goal = (
                    "Audit Mode: CONFIRMATION_CHECK. Write a disciplined confirmation-check challenge directive for legal "
                    "holding matching. Start Sentence 1 with 'Compare the cited holding in E0 against the preceding facts, "
                    "noting that <HOLDING> is intentionally blank in E0,' and focus on the key legal principle. Sentence 2 MUST "
                    "explicitly instruct: 'Raise a dispute ONLY if another provided candidate holding clearly contradicts the active "
                    "holding against the preceding facts, never for absent verbatim phrasing or option wording rewrites.'"
                )
            else:
                role_goal = (
                    "Audit Mode: CONFIRMATION_CHECK. Write a disciplined confirmation-check challenge directive grounded in E0. "
                    "Sentence 1 must verify the single decisive source figure, visible object, or key fact in E0 supporting P1's "
                    "core conclusion (do NOT ask whether E0 rules out every minor nuance or rounding detail). Sentence 2 MUST "
                    "explicitly say: 'Raise a dispute ONLY if E0 directly contradicts this core fact or final answer, strictly "
                    "avoiding minor wording, rounding, or stylistic objections.'"
                )
    elif operation == "revise":
        oi = json.dumps(open_issues or {}, ensure_ascii=True)
        role_goal = (
            "Write a concrete revision directive. Direct the proposer to re-verify E0 independently against the "
            "open challenger finding, recompute or re-evaluate all competing options strictly from E0, and replace "
            "the final answer whenever E0 contradicts the prior choice rather than merely rewording the reasoning. "
            f"Open issues: {oi}"
        )
    elif operation == "review_revision":
        oi = json.dumps(open_issues or {}, ensure_ascii=True)
        law_note = " Note that <HOLDING> is intentionally blank in E0, so do not maintain objections solely for missing verbatim text." if view.domain == "lawqa" else ""
        role_goal = (
            f"Write a focused review directive for {target}. Direct the challenger to check strictly against E0 "
            f"whether the failure condition still materially contradicts the revised proposal ({oi}), and withdraw "
            "the dispute cleanly if the revised proposal resolved the substantive factual issue." + law_note
        )
    elif operation == "arbitrate":
        law_note = " Remember <HOLDING> is intentionally blank in E0, so judge strictly by substantive alignment with the preceding facts." if view.domain == "lawqa" else ""
        role_goal = (
            "Write a decisive arbitration directive. Direct the arbiter to weigh the current proposal and any "
            "open issues directly against E0, verify the core answer-evidence alignment, and issue a decisive "
            "ruling based on E0 rather than deferring unnecessarily." + law_note
        )
    else:
        role_goal = (
            f"Write a concise imperative directive for {role} ({operation}) referencing E0 and {target} "
            "to resolve the decisive factual question."
        )

    user_parts = [
        f"Domain: {view.domain}",
        f"Operation: {operation}, Role: {role}, Target: {target}",
        f"Question: {view.question[:1200]}",
    ]
    if opts and operation == "challenge":
        user_parts.append("Public options:\n" + opts[:900])
    if include_context and view.context and operation == "challenge":
        user_parts.append("Source context excerpt:\n" + view.context[:2400])
    if anchors.get("citation_excerpt") and operation == "challenge":
        user_parts.append("Facts immediately before <HOLDING>: " + holding_facts(anchors["citation_excerpt"]))
    if include_image and view.image_base64 and operation == "challenge":
        user_parts.append("Image: <|vision_start|><|image_pad|><|vision_end|>")
    if cand is not None:
        ans = cand["answer"] if isinstance(cand, dict) else cand.answer
        reason = (cand.get("reasoning", "") if isinstance(cand, dict) else cand.reasoning)[:500]
        user_parts.append(f"Current proposal answer: {ans}")
        user_parts.append(f"Current proposal reasoning: {reason}")
    if operation == "challenge" and suspicious and competing_info:
        p1_txt = (competing_info.get("p1_text") or "").strip()
        alt_txt = (competing_info.get("alt_text") or "").strip()
        if p1_txt and alt_txt:
            user_parts.append(
                "Neutral competing interpretations to contrast directly against E0 on the EXACT question target "
                "(NEVER output any option letter A/B/C/D/E, NEVER declare a winner, and NEVER nitpick irrelevant attributes):\n"
                f"- Active proposal interpretation: {p1_txt[:240]}\n"
                f"- Strongest competing interpretation: {alt_txt[:240]}"
            )
    if analysis:
        user_parts.append(
            "Internal audit cue (convert into a neutral, open, falsifiable E0 verification test across all competing options; "
            "NEVER assume the cue is guaranteed, NEVER reveal an answer, numeric result, or option letter):\n"
            + analysis[:600]
        )
    if prev_obs:
        user_parts.append(prev_obs[:420])
    if issue_feedback:
        hints = []
        if "missing_holding_comparison" in issue_feedback:
            hints.append("Start with 'Compare the cited holding in E0 against the preceding facts'")
        if "missing_legal_distinction" in issue_feedback and legal_cues:
            hints.append(f"Naturally include the word '{legal_cues[0]}'")
        if "option_leak" in issue_feedback:
            hints.append("Remove ALL single option letters (A/B/C/D/E) such as 'Option C' or 'selection of C'")
        if "missing_confirmation_guard" in issue_feedback:
            hints.append("Include Sentence 2: 'Raise a dispute ONLY if E0 directly contradicts the core answer.'")
        if "missing_task_focus" in issue_feedback and subj_cues:
            hints.append(f"Naturally include the task term '{subj_cues[0]}'")
        extra_hint = (" Fix instructions: " + "; ".join(hints) + ".") if hints else ""
        user_parts.append(f"Previous draft failed validator ({issue_feedback}).{extra_hint} Keep it strictly answer-free and under 520 chars.")

    user_text = NON_VISION_SPECIAL.sub(" ", "\n".join(user_parts))
    system_text = role_goal + "\nStrict constraints:\n- " + "\n- ".join(requirements)
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


class LoRALinear(nn.Module):
    """Lightweight trainable LoRA wrapper around a frozen nn.Linear layer."""
    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.scale = alpha / rank
        dev = base_linear.weight.device
        self.lora_a = nn.Linear(base_linear.in_features, rank, bias=False, device=dev, dtype=torch.float32)
        self.lora_b = nn.Linear(rank, base_linear.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)
        self.enabled = True

    def forward(self, x):
        base_out = self.base(x)
        if not self.enabled:
            return base_out
        delta = self.lora_b(self.lora_a(x.float())) * self.scale
        return base_out + delta.to(base_out.dtype)


class FrozenQwen4B:
    """Thread-safe Qwen3.5-4B multimodal backbone with top-layer MLP+Attention LoRA adapters."""
    def __init__(self, path=QWEN4B_PATH, device="cuda:2", lora_layers=8, lora_rank=16):
        from transformers import AutoTokenizer, Qwen2VLImageProcessorPil, Qwen3_5ForConditionalGeneration
        from transformers import __version__ as transformers_version

        self.path = Path(path).resolve(strict=True)
        names = {"config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"}
        names.update(p.name for p in self.path.glob("*.safetensors"))
        self._fingerprints = {}
        for name in sorted(names):
            with (self.path / name).open("rb") as stream:
                self._fingerprints[name] = file_digest(stream, "sha256").hexdigest()
        self.identity = digest([SCHEMA, self._fingerprints, transformers_version, str(torch.__version__)])
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.processor = Qwen2VLImageProcessorPil.from_pretrained(self.path, local_files_only=True)
        self.full_model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16
        ).requires_grad_(False).eval().to(self.device)
        eos = self.full_model.generation_config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        self.image_token_id = self.full_model.config.image_token_id
        self.hidden_size = self.full_model.config.text_config.hidden_size
        self.yes_id = self.tokenizer("Yes", add_special_tokens=False)["input_ids"][0]
        self.no_id = self.tokenizer("No", add_special_tokens=False)["input_ids"][0]
        self.letter_ids = {L: self.tokenizer(L, add_special_tokens=False)["input_ids"][0] for L in "ABCDE"}
        self.lock = Lock()
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f'qwen4b-{device}')
        self.lora_modules = {}
        self.lora_layers = int(lora_layers)
        self.lora_rank = int(lora_rank)
        if lora_layers > 0:
            self._attach_lora(lora_layers, lora_rank)

    def _run_on_device(self, fn):
        def _wrapped():
            with torch.no_grad():
                if self.device.type == 'cuda':
                    with torch.cuda.device(self.device):
                        return fn()
                return fn()
        return self._gpu_exec.submit(_wrapped).result()

    def _attach_lora(self, lora_layers, lora_rank):
        layers = self.full_model.model.language_model.layers
        start = max(0, len(layers) - lora_layers)
        for idx in range(start, len(layers)):
            layer = layers[idx]
            for attr in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(layer.mlp, attr) and isinstance(getattr(layer.mlp, attr), nn.Linear):
                    wrapped = LoRALinear(getattr(layer.mlp, attr), rank=lora_rank)
                    setattr(layer.mlp, attr, wrapped)
                    self.lora_modules[f"layers.{idx}.mlp.{attr}"] = wrapped
            if hasattr(layer, "self_attn"):
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(layer.self_attn, attr) and isinstance(getattr(layer.self_attn, attr), nn.Linear):
                        wrapped = LoRALinear(getattr(layer.self_attn, attr), rank=lora_rank)
                        setattr(layer.self_attn, attr, wrapped)
                        self.lora_modules[f"layers.{idx}.self_attn.{attr}"] = wrapped

    def set_lora_enabled(self, enabled: bool):
        for mod in self.lora_modules.values():
            mod.enabled = enabled

    def lora_state_dict(self):
        return {
            f"{name}.{sub}": getattr(mod, sub).weight.detach().cpu()
            for name, mod in self.lora_modules.items()
            for sub in ("lora_a", "lora_b")
        }

    def load_lora_state_dict(self, state):
        if not state:
            return
        for name, mod in self.lora_modules.items():
            if f"{name}.lora_a" in state:
                mod.lora_a.weight.data.copy_(state[f"{name}.lora_a"].to(self.device, dtype=torch.float32))
                mod.lora_b.weight.data.copy_(state[f"{name}.lora_b"].to(self.device, dtype=torch.float32))

    def lora_parameters(self):
        params = []
        for mod in self.lora_modules.values():
            params.extend([mod.lora_a.weight, mod.lora_b.weight])
        return params

    def _prepare_inputs(self, messages, image_base64=None, max_image_side=560, prefix_text="", target_text=None):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
        if prefix_text:
            ids = ids + self.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        prompt_len = len(ids)
        target_ids = None
        if target_text is not None:
            eos_id = next(iter(self.eos_ids)) if self.eos_ids else self.tokenizer.eos_token_id
            target_ids = self.tokenizer(target_text, add_special_tokens=False)["input_ids"] + [eos_id]
            ids = ids + target_ids
        media = {}
        if image_base64 and self.image_token_id in ids:
            raw = base64.b64decode(image_base64.split(",", 1)[-1], validate=True)
            with Image.open(BytesIO(raw)) as im:
                im = im.convert("RGB")
                im.thumbnail((max_image_side, max_image_side))
            media = {k: v.to(self.device) for k, v in self.processor(images=im, return_tensors="pt").items()}
            pos = ids.index(self.image_token_id)
            cnt = int(media["image_grid_thw"][0].prod()) // self.processor.merge_size**2
            ids = ids[:pos] + [self.image_token_id] * cnt + ids[pos + 1:]
            prompt_len += (cnt - 1)
        inp = torch.tensor([ids], device=self.device)
        kw = dict(input_ids=inp, **media)
        if media:
            kw["mm_token_type_ids"] = (inp == self.image_token_id).int()
        return kw, prompt_len, target_ids

    @torch.no_grad()
    def verify_forward(self, view, cand):
        """Single multimodal forward pass returning (logodds_no_minus_yes, hidden_vec)."""
        msgs = build_verify_messages(view, cand)
        def _work():
            self.set_lora_enabled(True)
            kw, _, _ = self._prepare_inputs(msgs, image_base64=view.image_base64, max_image_side=560)
            self.full_model.model.rope_deltas = None
            out = self.full_model(**kw, use_cache=False, output_hidden_states=True)
            logits = out.logits[0, -1].float()
            logodds = float(logits[self.no_id] - logits[self.yes_id])
            hidden = out.hidden_states[-1][0, -1].float().cpu().numpy()
            return logodds, hidden
        return self._run_on_device(_work)

    def _build_indep_mc_prompt(self, view):
        opts = "\n".join(f"{k}: {v}" for k, v in view.options)
        ctx = view.context[:3200] if view.context else ""
        img_marker = "\nImage: <|vision_start|><|image_pad|><|vision_end|>" if view.image_base64 else ""
        extra = ""
        anchors = evidence_anchors(view, detailed=True)
        if anchors.get("citation_excerpt"):
            extra = "\nFacts before <HOLDING>: " + holding_facts(anchors["citation_excerpt"])
        user = (
            f"Domain: {view.domain}\nQuestion: {view.question[:1400]}\nOptions:\n{opts}\n"
            + (f"Context:\n{ctx}\n" if ctx else "")
            + extra + img_marker
            + "\nChoose the single best option letter from the options above. Reply with ONLY the single letter."
        )
        user = NON_VISION_SPECIAL.sub(" ", user)
        return [
            {"role": "system", "content": "You are an accurate multimodal exam solver. Output only the single best option letter."},
            {"role": "user", "content": user},
        ]

    def indep_mc_logits_grad(self, view):
        """Differentiable independent MC option logits over valid keys (for multi-task LoRA training)."""
        if not view.options:
            return None, []
        def _norm_opt(val):
            m = re.search(r"\b([A-E])\b", str(val or "").strip().upper())
            return m.group(1) if m else str(val or "").strip().upper()[:1]
        valid_keys = []
        for k, _ in view.options:
            nk = _norm_opt(k)
            if nk in self.letter_ids and nk not in valid_keys:
                valid_keys.append(nk)
        if len(valid_keys) < 2:
            return None, []
        msgs = self._build_indep_mc_prompt(view)
        kw, _, _ = self._prepare_inputs(msgs, image_base64=view.image_base64, max_image_side=512)
        self.full_model.model.rope_deltas = None
        logits = self.full_model(**kw, use_cache=False).logits[0, -1].float()
        idx = torch.tensor([self.letter_ids[k] for k in valid_keys], device=self.device, dtype=torch.long)
        return logits.index_select(0, idx), valid_keys

    @torch.no_grad()
    def indep_mc_details(self, view, cand, use_lora=False):
        """Single-pass independent option-logit audit without seeing P1 (zero sycophancy)."""
        if not view.options:
            return None
        msgs = self._build_indep_mc_prompt(view)
        def _norm_opt(val):
            m = re.search(r"\b([A-E])\b", str(val or "").strip().upper())
            return m.group(1) if m else str(val or "").strip().upper()[:1]
        opt_map = {}
        for k, v in view.options:
            nk = _norm_opt(k)
            if nk in self.letter_ids:
                opt_map[nk] = str(v).strip()
        valid_keys = list(opt_map.keys())
        p1_ans = cand["answer"] if isinstance(cand, dict) else cand.answer
        p1_k = _norm_opt(p1_ans)
        if p1_k not in valid_keys or len(valid_keys) < 2:
            return None
        def _work():
            prev_states = {name: mod.enabled for name, mod in self.lora_modules.items()}
            self.set_lora_enabled(bool(use_lora))
            try:
                kw, _, _ = self._prepare_inputs(msgs, image_base64=view.image_base64, max_image_side=560)
                self.full_model.model.rope_deltas = None
                logits = self.full_model(**kw, use_cache=False).logits[0, -1].float()
                return {k: float(logits[self.letter_ids[k]]) for k in valid_keys}
            finally:
                for name, mod in self.lora_modules.items():
                    mod.enabled = prev_states[name]
        scores = self._run_on_device(_work)
        best_other_k = max((k for k in valid_keys if k != p1_k), key=lambda k: scores[k])
        margin = scores[best_other_k] - scores[p1_k]
        semantic = not all(re.fullmatch(r"[A-Za-z0-9]", txt) for txt in opt_map.values())
        return {
            "margin": float(margin),
            "best_other_key": best_other_k,
            "p1_text": opt_map[p1_k] if semantic else "",
            "alt_text": opt_map[best_other_k] if semantic else "",
            "semantic": semantic,
        }

    @torch.no_grad()
    def indep_mc_margin(self, view, cand, use_lora=False):
        details = self.indep_mc_details(view, cand, use_lora=use_lora)
        return details["margin"] if details is not None else None

    @torch.no_grad()
    def diagnose_defect_fast(self, view, cand, competing_info=None):
        """Fast non-thinking Stage-1 multimodal defect diagnosis for suspicious challenge steps."""
        opts = "\n".join(f"{k}: {v}" for k, v in view.options) if view.options else ""
        ctx = view.context[:3000] if view.context else ""
        anchors = evidence_anchors(view, detailed=True)
        extra = ""
        if anchors.get("citation_excerpt"):
            extra = "\nFacts before <HOLDING>: " + holding_facts(anchors["citation_excerpt"])
        img_marker = "\nImage: <|vision_start|><|image_pad|><|vision_end|>" if view.image_base64 else ""
        ans = cand["answer"] if isinstance(cand, dict) else cand.answer
        reason = (cand.get("reasoning", "") if isinstance(cand, dict) else cand.reasoning)[:600]
        comp_note = ""
        if competing_info and competing_info.get("alt_text"):
            comp_note = (
                f"\nCompeting interpretation to compare neutrally: {competing_info['alt_text'][:220]}"
            )
        domain_hint = {
            "finqa": "Independently check the exact table row, year, formula, numerator/denominator, weighting, unit, and sign in E0 against P1.",
            "lawqa": "Compare every factual condition immediately before <HOLDING> in E0 against P1's holding and the competing interpretation (note <HOLDING> is intentionally blank).",
            "mmbench": "Inspect image E0 directly for the decisive object, text, count, or scene cue without trusting P1's description.",
            "mmstar": "Inspect image E0 directly for the decisive visible object, label, geometry/measurement, count, or spatial relation without trusting P1's description.",
        }.get(view.domain, "Independently verify P1 against E0.")
        user = (
            f"Domain: {view.domain}\nQuestion: {view.question[:1200]}\n"
            + (f"Options:\n{opts[:900]}\n" if opts else "")
            + (f"Context:\n{ctx}\n" if ctx else "")
            + extra + img_marker
            + f"\nActive Proposal (P1): answer={ans}\nP1 Reasoning: {reason}{comp_note}\n\n"
            + f"{domain_hint}\n"
            + "Output strictly 2 concise lines (NO option letters A/B/C/D/E, NO final numeric answer):\n"
            + "SUSPECTED_FLAW: <the single most concrete potential error or mismatch in P1>\n"
            + "E0_CHECK: <the exact observable table cells, factual condition, or visual cue in E0 that resolves it>"
        )
        user = NON_VISION_SPECIAL.sub(" ", user)
        msgs = [
            {"role": "system", "content": "You are a rigorous multimodal defect auditor. Identify the most concrete checkable flaw in P1 from E0 without stating any answer or option letter."},
            {"role": "user", "content": user},
        ]
        return self.generate_text(
            msgs,
            image_base64=view.image_base64 if view.image_base64 else None,
            max_new_tokens=115,
            temperature=0.0,
            repetition_penalty=1.08,
            use_lora=False,
        )

    def verify_logodds_grad(self, view, cand):
        """Differentiable verifier logodds (No - Yes) for LoRA training."""
        msgs = build_verify_messages(view, cand)
        kw, _, _ = self._prepare_inputs(msgs, image_base64=view.image_base64, max_image_side=512)
        self.full_model.model.rope_deltas = None
        out = self.full_model(**kw, use_cache=False)
        logits = out.logits[0, -1].float()
        return logits[self.no_id] - logits[self.yes_id]

    def sequence_logprob(self, messages, target_text, image_base64=None, *, mean=False):
        """Differentiable log-probability of target_text given messages + optional image."""
        kw, prompt_len, target_ids = self._prepare_inputs(
            messages, image_base64=image_base64, max_image_side=512, target_text=target_text
        )
        self.full_model.model.rope_deltas = None
        out = self.full_model(**kw, use_cache=False)
        # Predict token at position t from logits at t-1, for t in [prompt_len, prompt_len + len(target_ids))
        t_len = len(target_ids)
        shift_logits = out.logits[0, prompt_len - 1:prompt_len - 1 + t_len].float()
        labels = torch.tensor(target_ids, device=self.device, dtype=torch.long)
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        return tok_lp.mean() if mean else tok_lp.sum()

    @torch.no_grad()
    def generate_text(self, messages, image_base64=None, max_new_tokens=MAX_DIRECTIVE_TOKENS,
                      temperature=0.0, repetition_penalty=1.10, prefix_text="", max_image_side=560, use_lora=True):
        def _work():
            prev_states = {name: mod.enabled for name, mod in self.lora_modules.items()}
            self.set_lora_enabled(bool(use_lora))
            try:
                kw, _, _ = self._prepare_inputs(messages, image_base64=image_base64,
                                                max_image_side=max_image_side, prefix_text=prefix_text)
                self.full_model.model.rope_deltas = None
                prompt_len = kw["input_ids"].shape[1]
                gen_kwargs = dict(
                    max_new_tokens=max_new_tokens,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=list(self.eos_ids),
                )
                if temperature and temperature > 0:
                    gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.9)
                else:
                    gen_kwargs.update(do_sample=False)
                out = self.full_model.generate(**kw, **gen_kwargs)
                return self.tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
            finally:
                for name, mod in self.lora_modules.items():
                    mod.enabled = prev_states[name]
        return self._run_on_device(_work)


class Qwen4BMultimodalController:
    """Learned multimodal router + LoRA single-stage instruction generator on Qwen3.5-4B."""
    def __init__(self, backbone: FrozenQwen4B, router_weights=None, *,
                 suspicion_tau=-0.5, enable_finqa_verify=False, arbitrate_after_withdraw=True,
                 two_stage_challenge=False, indep_weight=0.35, use_lora_for_generation=True,
                 use_lora_for_indep_mc=False, suspicion_model=None, mmbench_circular_offset=0.55):
        self.backbone = backbone
        self.router_weights = router_weights or {
            "mode": "logodds_threshold",
            "threshold": 0.5,
        }
        self.suspicion_tau = float(suspicion_tau)
        self.enable_finqa_verify = bool(enable_finqa_verify)
        self.arbitrate_after_withdraw = bool(arbitrate_after_withdraw)
        self.two_stage_challenge = bool(two_stage_challenge)
        self.indep_weight = float(indep_weight)
        self.use_lora_for_generation = bool(use_lora_for_generation)
        self.use_lora_for_indep_mc = bool(use_lora_for_indep_mc)
        self.suspicion_model = suspicion_model
        self.mmbench_circular_offset = float(mmbench_circular_offset)
        self._verify_cache = {}
        self._cache_lock = Lock()

    def fingerprint(self):
        lora_hash = digest({k: round(v.float().sum().item(), 6) for k, v in sorted(self.backbone.lora_state_dict().items())})
        return digest([
            SCHEMA, self.backbone.identity, lora_hash, self.router_weights,
            self.suspicion_tau, self.enable_finqa_verify, self.arbitrate_after_withdraw,
            self.two_stage_challenge, self.indep_weight, self.use_lora_for_generation,
            self.use_lora_for_indep_mc, self.suspicion_model,
        ])

    def _get_verify(self, board):
        key = (board.view.row_id, board.current, board.view.fingerprint())
        with self._cache_lock:
            if key in self._verify_cache:
                return self._verify_cache[key]
        cand = board.proposals[board.current].candidate
        logodds, hidden = self.backbone.verify_forward(board.view, cand)
        with self._cache_lock:
            if len(self._verify_cache) > 16384:
                self._verify_cache.clear()
            self._verify_cache[key] = (logodds, hidden)
        return logodds, hidden

    def _get_indep_details(self, board):
        key = ("indep_mc_details", board.view.row_id, board.current, board.view.fingerprint())
        with self._cache_lock:
            if key in self._verify_cache:
                return self._verify_cache[key]
        cand = board.proposals[board.current].candidate
        details = self.backbone.indep_mc_details(board.view, cand, use_lora=self.use_lora_for_indep_mc)
        with self._cache_lock:
            self._verify_cache[key] = details
        return details

    def _get_indep_margin(self, board):
        details = self._get_indep_details(board)
        return details["margin"] if details is not None else None

    def combined_suspicion_score(self, board):
        logodds, hidden = self._get_verify(board)
        indep_margin = self._get_indep_margin(board)
        comb = float(logodds) + (self.indep_weight * float(indep_margin) if indep_margin is not None else 0.0)
        return comb, logodds, indep_margin, hidden

    def is_suspicious(self, board):
        logodds, _ = self._get_verify(board)
        indep_details = self._get_indep_details(board)
        indep_margin = indep_details["margin"] if indep_details is not None else None
        _, calc_disagrees, ratio_disagrees = _candidate_arithmetic_flags(board)
        if calc_disagrees > 0.5 or ratio_disagrees > 0.5:
            return True, logodds, indep_details
        sm = self.suspicion_model
        if isinstance(sm, dict) and sm.get("mode") == "domain_logistic":
            vec = suspicion_feature_vector(board.view.domain, logodds, indep_margin, calc_disagrees, ratio_disagrees)
            center = np.asarray(sm["center"], dtype=np.float32)
            scale = np.asarray(sm["scale"], dtype=np.float32)
            coef = np.asarray(sm["coefficients"], dtype=np.float32)
            score = float(((vec - center) / scale) @ coef + sm["intercept"])
            indep_override = sm.get("indep_override_tau")
            susp = bool(score > float(sm.get("threshold", 0.0)))
            if indep_override is not None and indep_margin is not None and indep_margin > float(indep_override):
                susp = True
            return susp, logodds, indep_details
        if isinstance(sm, dict) and sm.get("mode") == "domain_threshold":
            comb = float(logodds) + (self.indep_weight * float(indep_margin) if indep_margin is not None else 0.0)
            tau = float((sm.get("thresholds") or {}).get(board.view.domain, self.suspicion_tau))
            indep_disagrees = (indep_margin is not None and indep_margin > float(sm.get("indep_override_tau", 0.0)))
            return bool(comb > tau or indep_disagrees), logodds, indep_details
        indep_disagrees = (indep_margin is not None and indep_margin > 0.0)
        return bool(logodds > self.suspicion_tau or indep_disagrees), logodds, indep_details

    def predict_challenge_advantage(self, board):
        comb, logodds, indep_margin, hidden = self.combined_suspicion_score(board)
        has_calc, calc_disagrees, ratio_disagrees = _candidate_arithmetic_flags(board)
        if calc_disagrees > 0.5 or ratio_disagrees > 0.5:
            return 5.0, comb
        cand = board.proposals[board.current].candidate
        feats = router_scalar_features(
            board.view.domain, cand, comb, has_calc, calc_disagrees, ratio_disagrees
        )
        rw = self.router_weights
        mode = rw.get("mode", "logodds_threshold")
        if mode == "domain_logistic":
            vec = domain_router_feature_vector(
                board.view.domain, cand, logodds, indep_margin, calc_disagrees, ratio_disagrees
            )
            center = np.asarray(rw["center"], dtype=np.float32)
            scale = np.asarray(rw["scale"], dtype=np.float32)
            coef = np.asarray(rw["coefficients"], dtype=np.float32)
            if len(coef) == 9:
                vec = vec[:9]
            score = float(((vec - center) / scale) @ coef + rw["intercept"])
            thr = float(rw.get("threshold", 0.0))
            if board.view.domain == "mmbench":
                thr += self.mmbench_circular_offset
            return score - thr, comb
        if mode == "ridge_hybrid":
            center = np.asarray(rw["center"], dtype=np.float32)
            scale = np.asarray(rw["scale"], dtype=np.float32)
            coef = np.asarray(rw["coefficients"], dtype=np.float32)
            z_scalar = (feats - center) / scale
            score = float(z_scalar @ coef + rw["intercept"])
            if rw.get("hidden_coef") is not None:
                h_center = np.asarray(rw["hidden_center"], dtype=np.float32)
                h_scale = float(rw.get("hidden_scale", 1.0))
                h_coef = np.asarray(rw["hidden_coef"], dtype=np.float32)
                score += float(((hidden - h_center) / h_scale) @ h_coef)
            return score - float(rw.get("threshold", 0.0)), comb
        if mode == "ridge_scalar":
            center = np.asarray(rw["center"], dtype=np.float32)
            scale = np.asarray(rw["scale"], dtype=np.float32)
            coef = np.asarray(rw["coefficients"], dtype=np.float32)
            score = float(((feats - center) / scale) @ coef + rw["intercept"])
            return score - float(rw.get("threshold", 0.0)), comb
        return float(comb - rw.get("threshold", 0.5)), comb

    def select(self, stage, board, choices):
        by_op = {m.operation: m for m in reversed(choices)}
        if stage != "schedule":
            return choices[0], {}
        if not board.current:
            return paper.select_rule(board, choices), {}
        if "finish" in by_op:
            return by_op["finish"], {"route_reason": "finish_legal"}
        if (board.last_result or {}).get("operation") == "propose" and len(board.proposals) == 1:
            if "challenge" in by_op and "arbitrate" in by_op:
                adv, logodds = self.predict_challenge_advantage(board)
                if adv > 0:
                    if (self.enable_finqa_verify and board.view.domain == "finqa"
                            and "verify" in by_op and not _candidate_arithmetic_flags(board)[0]):
                        return by_op["verify"], {"route_reason": "verify_first", "adv": adv, "logodds": logodds}
                    return by_op["challenge"], {"route_reason": "learned_challenge", "adv": adv, "logodds": logodds}
                return by_op["arbitrate"], {"route_reason": "learned_arbitrate", "adv": adv, "logodds": logodds}
        prior = board.last_result or {}
        if (self.arbitrate_after_withdraw
                and prior.get("operation") == "review_revision"
                and prior.get("disposition") == "withdraw"
                and not board.open_issues()
                and "arbitrate" in by_op):
            return by_op["arbitrate"], {"route_reason": "converge_arbitrate"}
        return paper.select_rule(board, choices), {"route_reason": "rule_continuation"}

    def _validate(self, board, move, raw_text, *, suspicious=True):
        target = move.target or "E0"
        body = _clean_sentence(raw_text)
        if not body or not body.isascii():
            return None, "non_ascii_or_empty"
        if _has_repetition_loop(body):
            return None, "repetition_loop"
        if OPTION_LEAK.search(body):
            return None, "option_leak"
        if "E0" not in body:
            body = f"Inspect E0 carefully. {body}"
        full = f"{target}: {body}"
        checked = checked_instruction(board, move, full)
        if not checked:
            return None, "format_or_authority"
        prob = guidance_problem(board, move, checked)
        if prob is not None:
            return None, prob
        if move.operation == "challenge" and not suspicious:
            low = checked.lower()
            if "only if" not in low or "contradict" not in low:
                return None, "missing_confirmation_guard"
        return checked, None

    def _fallback_grounded(self, board, move):
        target = move.target or "E0"
        base = paper.fixed_instruction(board, move)
        if checked_instruction(board, move, base) and guidance_problem(board, move, base) is None:
            return base
        anchors = evidence_anchors(board.view, detailed=True)
        cues = sorted(set(anchors.get("option_distinctions", [])) | terms(board.view.question))[:6]
        focus = ", ".join(cues) or "the core task facts"
        return f"{target}: Compare the active claim directly with E0 on {focus} and verify whether a competing conclusion fits better."

    def _same_backbone_anti_anchored_audit(self, board, cand, audit_client, audit_budget, audit_path):
        """Budget-accounted, same-backbone blind verification (no access to P1) for suspicious challenges."""
        view = board.view
        dom_tip = {
            "finqa": "Extract exact raw table rows, years, units, and signs first, write the exact arithmetic formula, and compute cleanly.",
            "lawqa": "Match the exact legal rule and factual prerequisites immediately preceding <HOLDING>, eliminating mismatched postures.",
            "mmbench": "Inspect every visible detail, text label, spatial relation, and count in the image directly before checking options.",
            "mmstar": "Inspect the image geometry, labels, counts, colors, or diagram axes directly before evaluating options.",
        }.get(view.domain, "Verify the core evidence directly from scratch.")
        prompt = f"Domain: {view.domain}\nQuestion: {view.question}\n"
        if view.options:
            prompt += "Options:\n" + "\n".join(f"{k}: {v}" for k, v in view.options) + "\n"
        if view.context:
            prompt += f"Context:\n{view.context}\n"
        prompt += (
            f"\n{dom_tip}\n"
            "Return ONE valid JSON object with exactly 3 concise keys (keep total output under 320 words so JSON never truncates):\n"
            '{"brief_check": "concise step-by-step verification from evidence (<=140 words)", '
            '"decisive_evidence": "1-2 concise sentences stating the exact deciding visual detail, table rows/years/period/unit/operation, or factual distinction in E0 that determines the answer without mentioning any option letter or final computed number", '
            '"answer": "ONLY the single option letter A-E for multiple choice, or ONLY the final number/unit for numeric questions"}'
        )
        if view.image_base64:
            encoded = view.image_base64
            if encoded.startswith("data:"):
                url = encoded
            else:
                prefix = base64.b64decode(encoded[:64] + "=" * ((-len(encoded[:64])) % 4))
                mime = "image/png" if prefix.startswith(b"\x89PNG") else "image/jpeg"
                url = f"data:{mime};base64,{encoded}"
            content = [{"type": "text", "text": prompt},
                       {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}]
        else:
            content = prompt
        messages = [
            {"role": "system", "content": "You are a meticulous independent auditor. Solve cleanly from scratch and output valid JSON."},
            {"role": "user", "content": content},
        ]
        meta = {
            "domain": view.domain,
            "base_id": view.base_id,
            "row_id": view.row_id,
            "operation": "controller_anti_anchored_audit",
            "minimum_output": 192,
        }

        def validate(raw, _):
            if not isinstance(raw, dict):
                raise ValueError("Expected JSON object")
            ans = str(raw.get("answer", "")).strip()
            ev = str(raw.get("decisive_evidence", "")).strip()
            bc = str(raw.get("brief_check", "")).strip()
            if not ans:
                raise ValueError("Missing answer")
            if view.options:
                k = _normalize_mc_letter(ans)
                if not k:
                    raise ValueError("Missing option key")
                ans = k
            return {"answer": ans, "decisive_evidence": ev, "brief_check": bc}

        try:
            return audit_client.ask(audit_path, messages, audit_budget, meta, validate, compact_retry=messages)
        except (AttemptFailed, BudgetExceeded):
            return None

    def _build_grounding_prefix(self, view, anchors, legal_cues, subj_cues):
        if anchors.get("citation_excerpt"):
            cue_txt = ", ".join(legal_cues[:3]) if legal_cues else "the key factual prerequisites"
            return f"Compare the cited holding in E0 against the preceding facts on {cue_txt}"
        if anchors.get("spatial_referent"):
            sr = anchors["spatial_referent"]
            subj = subj_cues[0] if subj_cues else "the target subject"
            return f"Compare competing subjects in E0 by position and depth to locate the {sr} {subj}"
        if anchors.get("ratio_rows"):
            r0, r1 = anchors["ratio_rows"]
            return f"Verify E0 by dividing {r0} by {r1} with consistent units and sign"
        subj = ", ".join(subj_cues[:2]) if subj_cues else "the decisive task evidence"
        if view.domain == "finqa":
            return f"Verify the exact table rows, formula, sign, and units for {subj} in E0"
        if view.image_base64:
            return f"Inspect image E0 directly on {subj}"
        return f"Verify the core evidence on {subj} directly in E0"

    def _verifier_guided_followup(self, board, move):
        """Preserve full task/anchor grounding from fixed_instruction while adding concise, step-indexed convergence guidance."""
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        is_law_blank = bool(anchors.get("citation_excerpt") or view.domain == "lawqa")

        suspicious = True
        indep_margin = None
        if board.current and move.operation == "arbitrate" and not board.open_issues():
            suspicious, _, indep_details = self.is_suspicious(board)
            indep_margin = indep_details["margin"] if indep_details is not None else None

        base_full = paper.fixed_instruction(board, move)
        base_body = re.sub(r"^[PEC]\d+\s*:\s*", "", base_full).strip()
        if len(base_body) > 360:
            base_body = base_body[:360].rsplit(" ", 1)[0].rstrip(",;:") + "."
        if base_body and base_body[-1] not in ".?!":
            base_body += "."

        ver_tag = board.current or "the active proposal"
        round_num = len(board.feedback_history) + 1

        if move.operation == "revise":
            law_guard = " Select strictly among the provided candidate holdings without rewriting option text." if is_law_blank else ""
            suffix = (
                f" At step {round_num} revision of {ver_tag}, re-check every open issue directly against E0 "
                f"and update the final answer field whenever E0 supports a different candidate.{law_guard}"
            )
        elif move.operation == "review_revision":
            law_guard = " Judge strictly among the provided candidate holdings rather than requiring verbatim <HOLDING> text or wording rewrites." if is_law_blank else ""
            suffix = (
                f" At step {round_num} review of {ver_tag}, withdraw the dispute cleanly if the revised proposal resolves "
                f"the substantive E0 contradiction; maintain only if E0 still directly contradicts the revised final answer.{law_guard}"
            )
        else:  # arbitrate
            if is_law_blank:
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, evaluate substantive legal fit strictly among the provided candidate holdings "
                    "against E0 and issue a decisive ruling rather than deferring for blank <HOLDING> text."
                )
            elif not suspicious and not board.open_issues():
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, verify substantive alignment with E0 and issue a decisive ruling "
                    "rather than deferring over minor phrasing nuances."
                )
            else:
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, weigh each remaining issue directly against E0 and issue a decisive ruling "
                    "on the best-supported candidate."
                )

        body = f"{base_body}{suffix}"
        if "E0" not in body:
            body = f"{body} Ground strictly in E0."

        valid_text, prob = self._validate(board, move, body, suspicious=True)
        if valid_text is not None:
            return {
                "instruction": valid_text,
                "valid": True,
                "decoder_attempts": 1,
                "image_conditioned": bool(view.image_base64),
                "suspicious": bool(suspicious),
                "indep_margin": None if indep_margin is None else round(float(indep_margin), 3),
                "verifier_guided_followup": True,
            }
        fb = self._fallback_grounded(board, move)
        return {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 1,
            "image_conditioned": bool(view.image_base64),
            "suspicious": bool(suspicious),
            "indep_margin": None if indep_margin is None else round(float(indep_margin), 3),
            "rejected_decodes": {str(prob): 1},
        }

    def instruct_for_supervision(self, board, move, profile, rng):
        if move.operation in {"revise", "review_revision", "arbitrate"}:
            return self._verifier_guided_followup(board, move)
        failures = Counter()
        suspicious = True
        indep_margin = None
        indep_details = None
        if move.operation == "challenge" and board.current:
            suspicious, _, indep_details = self.is_suspicious(board)
            indep_margin = indep_details["margin"] if indep_details is not None else None
        cand = board.proposals[board.current].candidate if board.current else None

        # Budget-accounted same-backbone anti-anchored audit on visual domains (mmbench/mmstar) when 4B flags suspicious.
        # Used strictly as a high-precision visual false-alarm filter (blind agreement -> CONFIRMATION_CHECK).
        # On disagreement and on text/numeric domains (finqa/lawqa), preserve pure in-distribution 4B LoRA generation
        # without injecting OOD audit cues into the trained LoRA prompt.
        audit_analysis = ""
        audit_status = None
        audit_ctx = getattr(board, "_controller_audit_ctx", None)
        if (move.operation == "challenge" and suspicious and cand is not None
                and audit_ctx is not None and board.view.domain in {"mmbench", "mmstar"}):
            audit_client, audit_budget, audit_path = audit_ctx
            if audit_budget.remaining_tokens >= 3500:
                audit_res = self._same_backbone_anti_anchored_audit(
                    board, cand, audit_client, audit_budget, audit_path
                )
                if audit_res is not None:
                    if _answers_equivalent(board.view, cand.answer, audit_res["answer"]):
                        audit_status = "agree"
                        if indep_margin is None or indep_margin <= 1.25:
                            suspicious = False
                    else:
                        audit_status = "disagree"

        open_issues = {
            k: {"claim": v.claim, "condition": v.failure_condition[:160], "check": v.check_method[:160]}
            for k, v in list(board.open_issues().items())[:3]
        }
        prev_obs = previous_action_observation(board) or ""
        include_image = bool(board.view.image_base64 and move.operation == "challenge")
        competing_info = None
        analysis = audit_analysis
        if move.operation == "challenge" and suspicious:
            if indep_details and indep_details.get("semantic"):
                competing_info = indep_details
            if self.two_stage_challenge and cand is not None and competing_info is None and not analysis:
                analysis = self.backbone.diagnose_defect_fast(board.view, cand, competing_info=None)
        use_lora = bool(self.use_lora_for_generation and move.operation == "challenge" and suspicious)
        for attempt in range(4):
            msgs = build_directive_messages(
                board.view, move.operation, move.role, move.target or "E0", cand,
                suspicious=suspicious, open_issues=open_issues, prev_obs=prev_obs,
                issue_feedback=", ".join(failures), analysis=analysis, competing_info=competing_info,
                include_context=True, include_image=include_image,
            )
            temp = 0.0 if attempt < 2 else 0.40
            raw = self.backbone.generate_text(
                msgs,
                image_base64=board.view.image_base64 if include_image else None,
                max_new_tokens=MAX_DIRECTIVE_TOKENS,
                temperature=temp,
                repetition_penalty=1.10,
                use_lora=use_lora,
            )
            valid_text, prob = self._validate(board, move, raw, suspicious=suspicious)
            if valid_text is not None:
                return {
                    "instruction": valid_text,
                    "valid": True,
                    "decoder_attempts": attempt + 1,
                    "image_conditioned": bool(include_image),
                    "suspicious": bool(suspicious),
                    "anti_anchored_audit": audit_status,
                    "indep_margin": None if indep_margin is None else round(float(indep_margin), 3),
                    "rejected_decodes": dict(failures),
                }
            failures[prob] += 1
        fb = self._fallback_grounded(board, move)
        return {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 4,
            "image_conditioned": bool(include_image),
            "suspicious": bool(suspicious),
            "rejected_decodes": dict(failures),
        }

    def save(self, out_path: Path):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SCHEMA,
            "backbone_identity": self.backbone.identity,
            "lora_layers": self.backbone.lora_layers,
            "lora_rank": self.backbone.lora_rank,
            "router_weights": self.router_weights,
            "suspicion_tau": self.suspicion_tau,
            "enable_finqa_verify": self.enable_finqa_verify,
            "arbitrate_after_withdraw": self.arbitrate_after_withdraw,
            "two_stage_challenge": self.two_stage_challenge,
            "indep_weight": self.indep_weight,
            "use_lora_for_generation": self.use_lora_for_generation,
            "use_lora_for_indep_mc": self.use_lora_for_indep_mc,
            "suspicion_model": self.suspicion_model,
            "lora_state": self.backbone.lora_state_dict(),
        }
        torch.save(payload, out_path)
        return {
            "path": str(out_path),
            "sha256": file_digest(out_path.open("rb"), "sha256").hexdigest(),
            "fingerprint": self.fingerprint(),
        }

    @classmethod
    def load(cls, ckpt_path: Path, backbone: FrozenQwen4B):
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if payload.get("lora_state"):
            backbone.load_lora_state_dict(payload["lora_state"])
        return cls(
            backbone,
            router_weights=payload["router_weights"],
            suspicion_tau=payload.get("suspicion_tau", -0.5),
            enable_finqa_verify=payload.get("enable_finqa_verify", False),
            arbitrate_after_withdraw=payload.get("arbitrate_after_withdraw", True),
            two_stage_challenge=payload.get("two_stage_challenge", False),
            indep_weight=payload.get("indep_weight", 0.35),
            use_lora_for_generation=payload.get("use_lora_for_generation", True),
            use_lora_for_indep_mc=payload.get("use_lora_for_indep_mc", False),
            suspicion_model=payload.get("suspicion_model", None),
        )
