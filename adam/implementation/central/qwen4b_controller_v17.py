"""ADMA v17 multimodal controller: suspicion-adaptive tool & stance routing.

Reuses the frozen Qwen3.5-4B LoRA v10 checkpoint for both learned scheduling (`select`)
and zero-gold suspicion scoring (`predict_challenge_advantage`). During `challenge`:
- Low suspicion (`adv <= 0`): routes to the standard domain verification tool
  (`python_calculator`, `visual_inspector`, `legal_case_analyzer`, `table_text_cross_check`)
  with a conservative confirmation directive to protect correct initial drafts.
- High suspicion (`adv > 0`): routes to `counter_evidence_auditor` with an adversarial
  rival-hypothesis falsification directive to catch subtle traps on wrong initial drafts.

All 5 tools remain identically registered and exposed to both fixed and generated arms.
"""
from collections import Counter
import re

from central.guidance_grounding import evidence_anchors, holding_facts, terms
from central.instructions import GENERIC_TERMS, checked_instruction, guidance_problem
from central.qwen4b_controller import (
    MAX_DIRECTIVE_TOKENS,
    NON_VISION_SPECIAL,
    OPTION_LEAK,
    _clean_anchor_cues,
    _clean_sentence,
    _has_repetition_loop,
)
from central.qwen4b_controller_v16 import (
    META_PROMPT_LEAK_RE,
    OPTION_LEAK_V16,
    Qwen4BMultimodalControllerV16,
    build_v16_tool_challenge_messages,
    recommend_tool_for_view,
)


SCHEMA_V17 = "adma-central-qwen35-4b-v17-suspicion-adaptive-tool-guided"

ADVERSARIAL_CUE_RE = re.compile(
    r"\b(?:rival|flaw|trap|omitted|falsif\w+|counter_evidence_auditor|stronger|dispute|discrepancy)\b",
    re.I,
)


def _best_focus_cue(view, subj_cues: list[str], default: str) -> str:
    q_terms = sorted(terms(view.question) - GENERIC_TERMS)
    for c in subj_cues:
        if c in q_terms:
            return c
    if q_terms:
        return q_terms[0]
    if subj_cues:
        return subj_cues[0]
    return default


def build_v17_adversarial_challenge_messages(
    view,
    target,
    cand,
    *,
    issue_feedback: str = "",
    include_image: bool = True,
):
    """Prompt Qwen3.5-4B to write an answer-free adversarial audit directive for counter_evidence_auditor."""
    anchors = evidence_anchors(view, detailed=True)
    legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
    q_terms = sorted(terms(view.question) - GENERIC_TERMS)
    if not subj_cues:
        subj_cues = q_terms[:4]
    elif q_terms and not (set(subj_cues) & set(q_terms)):
        subj_cues = [q_terms[0]] + subj_cues[:3]
    opts = "\n".join(f"{k}: {v}" for k, v in view.options) if view.options else ""

    if view.domain == "finqa" or (not view.options and not view.image_base64):
        tool_desc = (
            "instruct the challenger to invoke tool counter_evidence_auditor on E0 first to inspect and verify ALL table rows, "
            "footnotes, surrounding prose, periods, units, signs, and denominators in Python and check whether the "
            "active proposal omitted a component or misapplied the calculation"
        )
    elif view.domain == "lawqa" or "<HOLDING>" in (view.question or ""):
        tool_desc = (
            "instruct the challenger to invoke tool counter_evidence_auditor on E0 first (noting that <HOLDING> is "
            "intentionally blank in E0) to compare the exact factual prerequisites, procedural posture, and citation "
            "signal immediately before <HOLDING> and test the strongest rival candidate holding"
        )
    elif view.image_base64 or view.domain in {"mmbench", "mmstar"}:
        tool_desc = (
            "instruct the challenger to invoke tool counter_evidence_auditor on E0 first to inspect the 3x3 coordinate "
            "grid and 2x zoomed high-resolution crop comparing competing visual interpretations, OCR text, counts, or "
            "spatial positions to verify the strongest rival hypothesis"
        )
    else:
        tool_desc = (
            "instruct the challenger to invoke tool counter_evidence_auditor on E0 first to inspect and check E0 carefully "
            "and test the strongest rival interpretation against the active proposal"
        )

    requirements = [
        "Start Sentence 1 directly with 'Invoke tool counter_evidence_auditor on E0 first to ...' (no target prefix, no quotes, no markdown, no backticks).",
        "Write exactly 2 crisp, grammatical English imperative sentences (under 500 characters total) using concrete verification verbs (inspect, verify, check, or compare).",
        "NEVER output any option letter (A, B, C, D, E), computed final numeric answer, specific partial number copied from a draft, or verdict (accept/reject/defer).",
        "NEVER echo meta-instructions or dump comma-separated keyword lists; write natural task-specific prose.",
        "Use ASCII characters only.",
    ]
    if anchors.get("citation_excerpt") and legal_cues:
        cues = ", ".join(legal_cues[:4])
        requirements.append(
            f"Use 'Compare' (or 'Contrast') together with 'holding' or 'citation' to compare the cited holding with the preceding facts in E0, naturally including at least one of: {cues}."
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
        requirements.append("Naturally reference at least one concrete task term: " + ", ".join(subj_cues) + ".")

    law_extra = (
        " Include 'noting that <HOLDING> is intentionally blank in E0' and never dispute missing verbatim holding text."
        if view.domain == "lawqa" else ""
    )
    role_goal = (
        "Write a concise, rigorous, answer-free two-sentence adversarial challenge directive for a Challenger agent. "
        f"The first sentence must {tool_desc}.{law_extra} "
        "The second sentence must instruct the challenger to critically check E0 and the returned counter-evidence audit, "
        "raising a concrete dispute citing E0 and the tool evidence whenever E0 reveals a substantive flaw, omitted detail, "
        "or stronger rival interpretation, and returning no_defect only if the active proposal strictly withstands the rival audit on E0."
    )

    user_parts = [
        f"Domain: {view.domain}",
        f"Operation: challenge, Role: challenger, Target: {target}, Recommended tool: counter_evidence_auditor",
        f"Question: {view.question[:1000]}",
    ]
    if opts:
        user_parts.append("Public options (DO NOT output any option letter):\n" + opts[:800])
    if view.context:
        user_parts.append("Source context excerpt:\n" + view.context[:1800])
    if anchors.get("citation_excerpt"):
        user_parts.append("Facts immediately before <HOLDING>: " + holding_facts(anchors["citation_excerpt"]))
    if include_image and view.image_base64:
        user_parts.append("Image: <|vision_start|><|image_pad|><|vision_end|>")
    if issue_feedback:
        hints = []
        if "missing_tool_name" in issue_feedback:
            hints.append("Include the exact tool name 'counter_evidence_auditor'")
        if "missing_check" in issue_feedback:
            hints.append("Include explicit verification verbs such as 'verify', 'check', 'inspect', or 'compare'")
        if "missing_holding_comparison" in issue_feedback:
            hints.append("Use 'Compare' with 'holding' or 'citation'")
        if "missing_legal_distinction" in issue_feedback and legal_cues:
            hints.append(f"Include the word '{legal_cues[0]}'")
        if "missing_lawqa_blank_guard" in issue_feedback:
            hints.append("Include 'noting that <HOLDING> is intentionally blank in E0'")
        if "option_leak" in issue_feedback:
            hints.append("Remove ALL option letters A/B/C/D/E")
        if "missing_adversarial_cue" in issue_feedback:
            hints.append("Mention testing the strongest rival interpretation and raising a concrete dispute on substantive flaws")
        if "missing_task_focus" in issue_feedback and subj_cues:
            hints.append(f"Include '{subj_cues[0]}'")
        if "missing_subject_comparison" in issue_feedback or "missing_spatial_referent" in issue_feedback:
            sr = anchors.get("spatial_referent", "closest")
            hints.append(f"Compare competing subjects by position or depth and include '{sr}'")
        if hints:
            user_parts.append("Fix these constraints from the previous rejected draft: " + "; ".join(hints) + ".")

    system = (
        "You are an expert ADMA central controller writing a single concise, tool-directing, answer-free directive.\n"
        + role_goal
        + "\nStrict constraints:\n- "
        + "\n- ".join(requirements)
    )
    user = NON_VISION_SPECIAL.sub(" ", "\n".join(user_parts))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Qwen4BMultimodalControllerV17(Qwen4BMultimodalControllerV16):
    """v17 controller: unified zero-gold suspicion score drives both scheduling and tool/stance routing."""

    def predict_challenge_advantage(self, board):
        cache = getattr(board, "_v17_adv_cache", None)
        key = board.current
        if isinstance(cache, dict) and key in cache:
            return cache[key]
        res = super().predict_challenge_advantage(board)
        if key:
            if not isinstance(cache, dict):
                cache = {}
                board._v17_adv_cache = cache
            cache[key] = res
        return res

    def _validate_v17(self, board, move, raw_text, *, required_tool: str = "", adversarial: bool = False):
        if not adversarial:
            return self._validate_v16(board, move, raw_text, required_tool=required_tool)
        target = move.target or "E0"
        body = _clean_sentence(raw_text)
        body = re.sub(r"^[PEC]\d+\s*:\s*", "", body).strip()
        if not body:
            return None, "empty"
        if not body.isascii():
            return None, "non_ascii"
        if _has_repetition_loop(body):
            return None, "repetition_loop"
        if board.view.options and (OPTION_LEAK.search(body) or OPTION_LEAK_V16.search(body)):
            return None, "option_leak"
        if META_PROMPT_LEAK_RE.search(body):
            return None, "meta_prompt_leak"
        if required_tool and required_tool not in body.lower():
            return None, "missing_tool_name"
        if "E0" not in body:
            body = f"Inspect E0 carefully. {body}"
        full = f"{target}: {body}"
        checked = checked_instruction(board, move, full)
        if not checked:
            return None, "format_or_authority"
        prob = guidance_problem(board, move, checked)
        if prob is not None:
            return None, prob
        low = checked.lower()
        if move.operation == "challenge":
            if not ADVERSARIAL_CUE_RE.search(low):
                return None, "missing_adversarial_cue"
            if board.view.domain == "lawqa" and ("blank" not in low and "intentionally" not in low):
                return None, "missing_lawqa_blank_guard"
        return checked, None

    def _deterministic_adversarial_challenge_fallback(self, board, move):
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
        tool_name = "counter_evidence_auditor"

        if view.domain == "lawqa" or anchors.get("citation_excerpt"):
            cue = legal_cues[0] if legal_cues else _best_focus_cue(view, subj_cues, "holding")
            body = (
                f"Invoke tool {tool_name} on E0 first to compare the cited holding against the exact preceding facts, "
                f"procedural posture, and citation signal regarding {cue}, noting that <HOLDING> is intentionally blank in E0. "
                "Critically check E0 and the rival case in the audit evidence, raising a concrete dispute citing E0 and the tool "
                "evidence whenever a rival candidate fits better, and return no_defect only if the active holding strictly beats the rival."
            )
        elif anchors.get("spatial_referent"):
            sr = anchors["spatial_referent"]
            cue = _best_focus_cue(view, subj_cues, "subject")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 grid and 2x zoomed crop comparing competing subjects "
                f"by position and depth to locate the {sr} {cue} and verify the strongest rival visual interpretation. "
                "Critically check E0 and the zoomed rival comparison, raising a concrete dispute citing E0 and the tool evidence "
                "whenever the zoomed pixels expose a flaw or stronger rival candidate, and return no_defect only if the active proposal holds."
            )
        elif anchors.get("ratio_rows"):
            r1, r2 = anchors["ratio_rows"]
            cue = _best_focus_cue(view, subj_cues, "table values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the full table and prose for {cue}, divide {r1} by {r2} with exact years, "
                "units, and signs in Python, and verify whether any line item was omitted or denominator swapped. "
                "Critically check E0 and the Python audit evidence, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 reveals a calculation flaw or rival value, and return no_defect only if the active value strictly matches."
            )
        elif view.domain == "finqa":
            cue = _best_focus_cue(view, subj_cues, "table and prose values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect and verify BOTH the full table and all footnotes/prose for {cue}, "
                "checking for omitted sibling items, wrong period columns, sign reversals, or unit mismatches in Python. "
                "Critically check E0 and the Python audit evidence, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 reveals a substantive flaw or rival value, and return no_defect only if the active proposal holds."
            )
        else:
            cue = _best_focus_cue(view, subj_cues, "visual evidence")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 coordinate grid and 2x zoomed high-resolution crop "
                f"focusing on {cue} and verify the strongest rival interpretation against the active proposal. "
                "Critically check E0 and the zoomed rival comparison, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 reveals a substantive flaw or stronger rival candidate, and return no_defect only if the draft strictly holds."
            )
        valid, _ = self._validate_v17(board, move, body, required_tool=tool_name, adversarial=True)
        if valid is not None:
            return valid
        return self._fallback_grounded(board, move)

    def instruct_for_supervision(self, board, move, profile, rng):
        if move.operation in {"revise", "review_revision", "arbitrate"}:
            return self._followup_directive_v16(board, move)
        if move.operation != "challenge" or not board.current:
            return super().instruct_for_supervision(board, move, profile, rng)

        adv, _logodds = self.predict_challenge_advantage(board)
        suspicious = bool(adv > 0.0)
        cand = board.proposals[board.current].candidate
        include_image = bool(board.view.image_base64)
        failures = Counter()

        if not suspicious:
            tool_name = recommend_tool_for_view(board.view)
            for attempt in range(3):
                msgs = build_v16_tool_challenge_messages(
                    board.view,
                    move.target or "E0",
                    cand,
                    tool_name=tool_name,
                    issue_feedback=", ".join(failures),
                    include_image=include_image,
                )
                temp = 0.0 if attempt == 0 else (0.25 if attempt == 1 else 0.4)
                raw = self.backbone.generate_text(
                    msgs,
                    image_base64=board.view.image_base64 if include_image else None,
                    max_new_tokens=MAX_DIRECTIVE_TOKENS,
                    temperature=temp,
                    repetition_penalty=1.06,
                    use_lora=False,
                )
                valid_text, prob = self._validate_v17(
                    board, move, raw, required_tool=tool_name, adversarial=False
                )
                if valid_text is not None:
                    return {
                        "instruction": valid_text,
                        "valid": True,
                        "decoder_attempts": attempt + 1,
                        "image_conditioned": bool(include_image),
                        "recommended_tool": tool_name,
                        "suspicion_mode": "conservative_confirm",
                        "suspicion_adv": round(float(adv), 4),
                        "rejected_decodes": dict(failures),
                    }
                failures[prob] += 1

            fb = self._deterministic_tool_challenge_fallback(board, move, tool_name)
            return {
                "instruction": fb,
                "valid": True,
                "fallback": True,
                "decoder_attempts": 3,
                "image_conditioned": bool(include_image),
                "recommended_tool": tool_name,
                "suspicion_mode": "conservative_confirm",
                "suspicion_adv": round(float(adv), 4),
                "rejected_decodes": dict(failures),
            }

        tool_name = "counter_evidence_auditor"
        for attempt in range(3):
            msgs = build_v17_adversarial_challenge_messages(
                board.view,
                move.target or "E0",
                cand,
                issue_feedback=", ".join(failures),
                include_image=include_image,
            )
            temp = 0.0 if attempt == 0 else (0.25 if attempt == 1 else 0.4)
            raw = self.backbone.generate_text(
                msgs,
                image_base64=board.view.image_base64 if include_image else None,
                max_new_tokens=MAX_DIRECTIVE_TOKENS,
                temperature=temp,
                repetition_penalty=1.06,
                use_lora=False,
            )
            valid_text, prob = self._validate_v17(
                board, move, raw, required_tool=tool_name, adversarial=True
            )
            if valid_text is not None:
                return {
                    "instruction": valid_text,
                    "valid": True,
                    "decoder_attempts": attempt + 1,
                    "image_conditioned": bool(include_image),
                    "recommended_tool": tool_name,
                    "suspicion_mode": "adversarial_falsify",
                    "suspicion_adv": round(float(adv), 4),
                    "rejected_decodes": dict(failures),
                }
            failures[prob] += 1

        fb = self._deterministic_adversarial_challenge_fallback(board, move)
        return {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 3,
            "image_conditioned": bool(include_image),
            "recommended_tool": tool_name,
            "suspicion_mode": "adversarial_falsify",
            "suspicion_adv": round(float(adv), 4),
            "rejected_decodes": dict(failures),
        }
