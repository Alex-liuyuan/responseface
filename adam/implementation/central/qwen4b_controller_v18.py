"""ADMA v18 multimodal controller: suspicion-adaptive blind-first & deep-verification tool routing.

Reuses the frozen Qwen3.5-4B LoRA v10 checkpoint for both learned scheduling (`select`)
and zero-gold suspicion scoring (`predict_challenge_advantage`). During `challenge`:
- Low suspicion (`adv <= 0`): routes to the standard domain blind verification tool
  (`python_calculator`, `visual_inspector`, `legal_case_analyzer`, `table_text_cross_check`)
  with a conservative confirmation directive to protect correct initial drafts.
- High suspicion (`adv > 0`): routes to `deep_verification_auditor`, which runs the
  100% blind domain verifier first and triggers a strict E0-grounded second-look audit
  (completeness/polarity/per-option elimination) only when the blind pass agreed on a
  high-suspicion case.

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
from central.qwen4b_controller_v17 import _best_focus_cue


SCHEMA_V18 = "adma-central-qwen35-4b-v18-blind-first-deep-verification"

DEEP_AUDIT_CUE_RE = re.compile(
    r"\b(?:deep_verification_auditor|discrepancy|omitted|flaw|rival|contradict\w*|polarity|eliminat\w*|dispute)\b",
    re.I,
)


def build_v18_deep_challenge_messages(
    view,
    target,
    cand,
    *,
    issue_feedback: str = "",
    include_image: bool = True,
):
    """Prompt Qwen3.5-4B to write an answer-free deep-verification directive for deep_verification_auditor."""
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
            "instruct the challenger to invoke tool deep_verification_auditor on E0 first to inspect and verify ALL table rows, "
            "footnotes, surrounding prose, periods, units, signs, and denominators in Python and check whether any sibling item "
            "or formula component was omitted or misapplied"
        )
    elif view.domain == "lawqa" or "<HOLDING>" in (view.question or ""):
        tool_desc = (
            "instruct the challenger to invoke tool deep_verification_auditor on E0 first (noting that <HOLDING> is "
            "intentionally blank in E0) to compare the exact factual prerequisites, procedural posture, and citation "
            "signal immediately before <HOLDING> against competing candidate holdings"
        )
    elif view.image_base64 or view.domain in {"mmbench", "mmstar"}:
        tool_desc = (
            "instruct the challenger to invoke tool deep_verification_auditor on E0 first to inspect the 3x3 coordinate "
            "grid and 2x zoomed high-resolution crop and verify each candidate visual detail (spatial relation, count, "
            "diagram label, or OCR text) by option-by-option elimination"
        )
    else:
        tool_desc = (
            "instruct the challenger to invoke tool deep_verification_auditor on E0 first to inspect and check E0 carefully "
            "for any verifiable discrepancy against the active proposal"
        )

    requirements = [
        "Start Sentence 1 directly with 'Invoke tool deep_verification_auditor on E0 first to ...' (no target prefix, no quotes, no markdown, no backticks).",
        "Write exactly 2 crisp, grammatical English imperative sentences (under 500 characters total) using concrete verification verbs (inspect, verify, check, or compare).",
        "NEVER output any option letter (A, B, C, D, E), computed final numeric answer, specific partial number copied from a draft, or verdict (accept/reject/defer).",
        "NEVER echo meta-instructions or dump comma-separated keyword lists; write natural task-specific prose.",
        "Use ASCII characters only.",
    ]
    if anchors.get("citation_excerpt") and legal_cues:
        cues = ", ".join(legal_cues[:4])
        requirements.append(
            f"Use 'Compare' (or 'Contrast') together with 'holding' or 'citation', include at least one legal prerequisite cue ({cues}), and mention that <HOLDING> is intentionally blank in E0."
        )
    if anchors.get("spatial_referent"):
        sr = anchors["spatial_referent"]
        requirements.append(
            f"Include '{sr}' and compare competing subjects by visible position or depth before checking the attribute."
        )
    if anchors.get("ratio_rows"):
        r1, r2 = anchors["ratio_rows"]
        requirements.append(f"Instruct verifying the ratio by dividing '{r1}' by '{r2}' with matching year and unit.")
    if subj_cues:
        requirements.append(
            f"Naturally weave at least one task-specific focus term from ({', '.join(subj_cues[:3])}) into the verification sentence."
        )

    law_extra = (
        " Include 'noting that <HOLDING> is intentionally blank in E0' and never dispute missing verbatim holding text."
        if view.domain == "lawqa" else ""
    )
    role_goal = (
        "Write a concise, rigorous, answer-free two-sentence verification directive for a Challenger agent. "
        f"The first sentence must {tool_desc}.{law_extra} "
        "The second sentence must instruct the challenger to weigh E0 and the returned deep_verification_auditor evidence objectively, "
        "raising a concrete dispute citing E0 and the tool evidence whenever E0 exposes a verified discrepancy, omitted component, "
        "or stronger rival candidate, and return no_defect if E0 confirms the active proposal."
    )

    user_parts = [
        f"Domain: {view.domain}",
        f"Operation: challenge, Role: challenger, Target: {target}, Recommended tool: deep_verification_auditor",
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
            hints.append("Start Sentence 1 with 'Invoke tool deep_verification_auditor on E0 first to ...'")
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
        if "missing_deep_cue" in issue_feedback:
            hints.append("Mention raising a concrete dispute on any verified discrepancy or omitted detail")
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


class Qwen4BMultimodalControllerV18(Qwen4BMultimodalControllerV16):
    """v18 controller: unified zero-gold suspicion score routes between standard blind tool and deep_verification_auditor."""

    def predict_challenge_advantage(self, board):
        cache = getattr(board, "_v18_adv_cache", None)
        key = board.current
        if isinstance(cache, dict) and key in cache:
            return cache[key]
        res = super().predict_challenge_advantage(board)
        if key:
            if not isinstance(cache, dict):
                cache = {}
                board._v18_adv_cache = cache
            cache[key] = res
        return res

    def _validate_v18(self, board, move, raw_text, *, required_tool: str = "", deep: bool = False):
        if not deep:
            valid, prob = self._validate_v16(board, move, raw_text, required_tool=required_tool)
            if valid is not None and required_tool and f"invoke tool {required_tool} on e0 first" not in valid.lower():
                return None, "missing_exact_invoke_prefix"
            return valid, prob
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
        if required_tool and f"invoke tool {required_tool} on e0 first" not in body.lower():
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
            if not DEEP_AUDIT_CUE_RE.search(low):
                return None, "missing_deep_cue"
            if board.view.domain == "lawqa" and ("blank" not in low and "intentionally" not in low):
                return None, "missing_lawqa_blank_guard"
        return checked, None

    def _deterministic_tool_challenge_fallback(self, board, move, tool_name: str):
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        legal_cues, subj_cues = _clean_anchor_cues(view, anchors)

        if view.domain == "lawqa" or anchors.get("citation_excerpt"):
            cue = legal_cues[0] if legal_cues else _best_focus_cue(view, subj_cues, "holding")
            body = (
                f"Invoke tool {tool_name} on E0 first to compare the cited holding against the exact preceding facts "
                f"and citation signal regarding {cue}, noting that <HOLDING> is intentionally blank in E0. "
                "Weigh E0 and the tool evidence objectively, raising a dispute ONLY if verified E0 evidence clearly contradicts the draft and return no_defect if E0 confirms the draft."
            )
        elif anchors.get("spatial_referent"):
            sr = anchors["spatial_referent"]
            cue = _best_focus_cue(view, subj_cues, "subject")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 grid and 2x zoomed crop comparing competing subjects "
                f"by position and depth to locate the {sr} {cue}. "
                "Weigh E0 and the zoomed verification objectively, raising a dispute ONLY if verified E0 evidence clearly contradicts the draft and return no_defect if E0 confirms the draft."
            )
        elif anchors.get("ratio_rows"):
            r1, r2 = anchors["ratio_rows"]
            cue = _best_focus_cue(view, subj_cues, "table values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the full table and prose for {cue}, dividing {r1} by {r2} with exact years, units, and signs in Python. "
                "Weigh E0 and the Python result objectively, raising a dispute ONLY if verified E0 evidence clearly contradicts the draft and return no_defect if the draft matches."
            )
        elif view.domain == "finqa":
            cue = _best_focus_cue(view, subj_cues, "table and prose values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect and verify the full table and footnotes for {cue} in Python. "
                "Weigh E0 and the Python result objectively, raising a dispute ONLY if verified E0 evidence clearly contradicts the draft and return no_defect if the draft matches."
            )
        else:
            cue = _best_focus_cue(view, subj_cues, "visual evidence")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 grid and 2x zoomed crop focusing on {cue}. "
                "Weigh E0 and the zoomed verification objectively, raising a dispute ONLY if verified E0 evidence clearly contradicts the draft and return no_defect if E0 confirms the draft."
            )
        valid, _ = self._validate_v18(board, move, body, required_tool=tool_name, deep=False)
        if valid is not None:
            return valid
        return super()._deterministic_tool_challenge_fallback(board, move, tool_name)

    def _deterministic_deep_challenge_fallback(self, board, move):
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
        tool_name = "deep_verification_auditor"

        if view.domain == "lawqa" or anchors.get("citation_excerpt"):
            cue = legal_cues[0] if legal_cues else _best_focus_cue(view, subj_cues, "holding")
            body = (
                f"Invoke tool {tool_name} on E0 first to compare the cited holding against the exact preceding facts, "
                f"procedural posture, and citation signal regarding {cue}, noting that <HOLDING> is intentionally blank in E0. "
                "Weigh E0 and the audit evidence objectively, raising a concrete dispute citing E0 and the tool evidence "
                "whenever a verified discrepancy or stronger rival candidate fits E0 better, and return no_defect if E0 confirms the draft."
            )
        elif anchors.get("spatial_referent"):
            sr = anchors["spatial_referent"]
            cue = _best_focus_cue(view, subj_cues, "subject")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 grid and 2x zoomed crop comparing competing subjects "
                f"by position and depth to locate the {sr} {cue} and verify each candidate option against the pixels. "
                "Weigh E0 and the zoomed audit evidence objectively, raising a concrete dispute citing E0 and the tool evidence "
                "whenever the zoomed pixels expose a verified discrepancy, and return no_defect if E0 confirms the draft."
            )
        elif anchors.get("ratio_rows"):
            r1, r2 = anchors["ratio_rows"]
            cue = _best_focus_cue(view, subj_cues, "table values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the full table and prose for {cue}, divide {r1} by {r2} with exact years, "
                "units, and signs in Python, and verify whether any sibling item or denominator was misapplied. "
                "Weigh E0 and the Python audit evidence objectively, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 exposes a verified discrepancy, and return no_defect if the active value matches."
            )
        elif view.domain == "finqa":
            cue = _best_focus_cue(view, subj_cues, "table and prose values")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect and verify BOTH the full table and all footnotes/prose for {cue}, "
                "checking for omitted sibling items, wrong period columns, sign reversals, or unit mismatches in Python. "
                "Weigh E0 and the Python audit evidence objectively, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 exposes a verified discrepancy, and return no_defect if the active proposal matches."
            )
        else:
            cue = _best_focus_cue(view, subj_cues, "visual evidence")
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 coordinate grid and 2x zoomed high-resolution crop "
                f"focusing on {cue} and verify each candidate visual option against the pixels. "
                "Weigh E0 and the zoomed audit evidence objectively, raising a concrete dispute citing E0 and the tool evidence "
                "whenever E0 exposes a verified discrepancy, and return no_defect if E0 confirms the draft."
            )
        valid, _ = self._validate_v18(board, move, body, required_tool=tool_name, deep=True)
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
                valid_text, prob = self._validate_v18(
                    board, move, raw, required_tool=tool_name, deep=False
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

        tool_name = "deep_verification_auditor"
        for attempt in range(3):
            msgs = build_v18_deep_challenge_messages(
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
            valid_text, prob = self._validate_v18(
                board, move, raw, required_tool=tool_name, deep=True
            )
            if valid_text is not None:
                return {
                    "instruction": valid_text,
                    "valid": True,
                    "decoder_attempts": attempt + 1,
                    "image_conditioned": bool(include_image),
                    "recommended_tool": tool_name,
                    "suspicion_mode": "blind_first_deep_verify",
                    "suspicion_adv": round(float(adv), 4),
                    "rejected_decodes": dict(failures),
                }
            failures[prob] += 1

        fb = self._deterministic_deep_challenge_fallback(board, move)
        return {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 3,
            "image_conditioned": bool(include_image),
            "recommended_tool": tool_name,
            "suspicion_mode": "blind_first_deep_verify",
            "suspicion_adv": round(float(adv), 4),
            "rejected_decodes": dict(failures),
        }
