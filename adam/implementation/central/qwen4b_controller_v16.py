"""ADMA v16 multimodal controller: learned scheduling + tool-hinting answer-free directives.

Reuses the frozen Qwen3.5-4B LoRA v10 checkpoint for learned routing (`select`) while
upgrading `instruct_for_supervision` so the central controller explicitly hints which
registered E0 verification tool (`python_calculator`, `visual_inspector`,
`legal_case_analyzer`, `table_text_cross_check`) and E0 focus a role should use.
"""
from collections import Counter
from pathlib import Path
import re

import torch

from central.guidance_grounding import evidence_anchors, holding_facts, terms
from central.instructions import GENERIC_TERMS, checked_instruction, guidance_problem
from central.qwen4b_controller import (
    FrozenQwen4B,
    MAX_DIRECTIVE_TOKENS,
    NON_VISION_SPECIAL,
    OPTION_LEAK,
    Qwen4BMultimodalController,
    _clean_anchor_cues,
    _clean_sentence,
    _has_repetition_loop,
)
from scripts import run_paper_adma as paper


SCHEMA_V16 = "adma-central-qwen35-4b-v16-tool-guided"

OPTION_LEAK_V16 = re.compile(
    r"\b(?:option|choice|letter|selection)\s*(?:is\s*)?[:#]?\s*\(?[A-E]\)?\b|"
    r"\b(?:choose|select|pick|switch\s+to|change\s+to|replace\s+with|answer\s+is|"
    r"correct\s+(?:answer|option|choice)\s+is)\s+(?:option\s+)?\(?[A-E]\)?\b|"
    r"\(\s*[A-E]\s*\)",
    re.I,
)

META_PROMPT_LEAK_RE = re.compile(
    r"specifying\s+the\s+exact\s+concrete\s+focus|leaving\s+the\s+conclusion\s+open|"
    r"sentence\s+[12]\s+must|role_goal|strict\s+constraints",
    re.I,
)


def recommend_tool_for_view(view) -> str:
    """Select the domain-appropriate registered E0 verification tool."""
    if view.domain == "finqa" or (not view.options and not view.image_base64):
        return "python_calculator"
    if view.image_base64 or view.domain in {"mmbench", "mmstar"}:
        return "visual_inspector"
    if view.domain == "lawqa" or "<HOLDING>" in (view.question or ""):
        return "legal_case_analyzer"
    return "table_text_cross_check"


def build_v16_tool_challenge_messages(
    view,
    target,
    cand,
    *,
    tool_name: str,
    issue_feedback: str = "",
    include_image: bool = True,
):
    """Prompt Qwen3.5-4B to write an answer-free, tool-directing challenge instruction."""
    anchors = evidence_anchors(view, detailed=True)
    legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
    if not subj_cues:
        subj_cues = sorted(terms(view.question) - GENERIC_TERMS)[:4]
    opts = "\n".join(f"{k}: {v}" for k, v in view.options) if view.options else ""

    tool_desc = {
        "python_calculator": (
            "instruct the challenger to invoke tool python_calculator on E0 first, scanning BOTH the full table "
            "AND all surrounding prose/footnotes in E0 for every relevant component, unit, sign, and conversion, "
            "and executing the complete calculation in Python (never narrowing to a single partial figure)"
        ),
        "visual_inspector": (
            "instruct the challenger to invoke tool visual_inspector on E0 first to inspect the 3x3 coordinate grid "
            "and 2x zoomed high-resolution crop of the exact task-relevant visual detail (text/OCR, schedule/chart, "
            "diagram arrows, object count, or viewer-perspective spatial relation)"
        ),
        "legal_case_analyzer": (
            "instruct the challenger to invoke tool legal_case_analyzer on E0 first (noting that <HOLDING> is "
            "intentionally blank in E0) to compare the exact factual prerequisites, procedural posture, and citation "
            "signal immediately preceding <HOLDING> against each candidate holding's distinguishing conditions"
        ),
        "table_text_cross_check": (
            "instruct the challenger to invoke tool table_text_cross_check on E0 first to verify exact quotes, "
            "units, and ratios across E0"
        ),
    }[tool_name]

    requirements = [
        f"Start Sentence 1 directly with 'Invoke tool {tool_name} on E0 first to ...' (no '{target}:' prefix, no quotes, no markdown, no backticks).",
        "Write exactly 2 crisp, grammatical English imperative sentences (under 500 characters total).",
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
        f"Write a concise, neutral, answer-free two-sentence challenge directive for a Challenger agent. "
        f"The first sentence must {tool_desc}.{law_extra} "
        "The second sentence must instruct the challenger to inspect the returned tool evidence and raise a concrete "
        "dispute citing E0 and the tool evidence ONLY if the tool-verified E0 evidence clearly contradicts the active "
        "proposal's core fact or final answer, and otherwise return no_defect with empty disputes."
    )

    # Intentionally omit P1's specific answer/numbers so the tool-verification directive stays completely
    # unanchored and checks the full E0 (table + prose + image + all legal prerequisites).
    user_parts = [
        f"Domain: {view.domain}",
        f"Operation: challenge, Role: challenger, Target: {target}, Recommended tool: {tool_name}",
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
            hints.append(f"Include the exact tool name '{tool_name}'")
        if "missing_holding_comparison" in issue_feedback:
            hints.append("Use 'Compare' with 'holding' or 'citation'")
        if "missing_legal_distinction" in issue_feedback and legal_cues:
            hints.append(f"Include the word '{legal_cues[0]}'")
        if "missing_lawqa_blank_guard" in issue_feedback:
            hints.append("Include 'noting that <HOLDING> is intentionally blank in E0'")
        if "option_leak" in issue_feedback:
            hints.append("Remove ALL option letters A/B/C/D/E")
        if "missing_confirmation_guard" in issue_feedback:
            hints.append("Include 'ONLY if' and 'contradict'")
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


class Qwen4BMultimodalControllerV16(Qwen4BMultimodalController):
    """v15 controller: frozen LoRA v10 learned router + tool-hinting supervision directives."""

    def _validate_v16(self, board, move, raw_text, *, required_tool: str = ""):
        target = move.target or "E0"
        body = _clean_sentence(raw_text)
        body = re.sub(r"^[PEC]\d+\s*:\s*", "", body).strip()
        if not body:
            return None, "empty"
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
        if move.operation == "challenge":
            low = checked.lower()
            if "only if" not in low or "contradict" not in low:
                return None, "missing_confirmation_guard"
            if board.view.domain == "lawqa" and ("blank" not in low and "intentionally" not in low):
                return None, "missing_lawqa_blank_guard"
        return checked, None

    def _deterministic_tool_challenge_fallback(self, board, move, tool_name: str):
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        legal_cues, subj_cues = _clean_anchor_cues(view, anchors)
        if not subj_cues:
            subj_cues = sorted(terms(view.question) - GENERIC_TERMS)[:4]

        if view.domain == "lawqa" or anchors.get("citation_excerpt"):
            cue = legal_cues[0] if legal_cues else (subj_cues[0] if subj_cues else "holding")
            body = (
                f"Invoke tool {tool_name} on E0 first to compare the cited holding against all preceding facts and citation signals regarding "
                f"{cue}, noting that <HOLDING> is intentionally blank in E0. "
                "Raise a concrete dispute citing E0 and the tool evidence ONLY if the tool-verified E0 evidence clearly "
                "contradicts the active holding in favor of another provided candidate; otherwise return no_defect with empty disputes."
            )
        elif anchors.get("spatial_referent"):
            sr = anchors["spatial_referent"]
            cue = subj_cues[0] if subj_cues else "subject"
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 grid and 2x zoomed crop comparing competing subjects by position and depth "
                f"to locate the {sr} {cue} and inspect its requested attribute. "
                "Raise a concrete dispute citing E0 and the zoomed crop evidence ONLY if the tool-verified E0 evidence clearly "
                "contradicts the active proposal; if confirmed or ambiguous, return no_defect with empty disputes."
            )
        elif anchors.get("ratio_rows"):
            r1, r2 = anchors["ratio_rows"]
            body = (
                f"Invoke tool {tool_name} on E0 first to scan the full table and surrounding prose, divide {r1} by {r2} with exact years and units in Python. "
                "Raise a concrete dispute citing E0 and the Python calculation evidence ONLY if the verified result clearly "
                "contradicts the active proposal's formula, units, or final value; otherwise return no_defect with empty disputes."
            )
        elif view.domain == "finqa":
            cue = subj_cues[0] if subj_cues else "table and prose values"
            body = (
                f"Invoke tool {tool_name} on E0 first to scan BOTH the full table and all surrounding prose/footnotes for {cue}, "
                "verify units and signs, and execute the complete arithmetic formula in Python. "
                "Raise a concrete dispute citing E0 and the Python calculation evidence ONLY if the verified result clearly "
                "contradicts the active proposal; otherwise return no_defect with empty disputes."
            )
        else:
            cue = subj_cues[0] if subj_cues else "visual evidence"
            body = (
                f"Invoke tool {tool_name} on E0 first to inspect the 3x3 coordinate grid and 2x zoomed high-resolution crop focusing on {cue}. "
                "Raise a concrete dispute citing E0 and the zoomed crop evidence ONLY if the tool-verified E0 evidence clearly "
                "contradicts the active proposal's core fact or final answer; if confirmed or ambiguous, return no_defect with empty disputes."
            )
        valid, _ = self._validate_v16(board, move, body, required_tool=tool_name)
        if valid is not None:
            return valid
        return self._fallback_grounded(board, move)

    def _followup_directive_v16(self, board, move):
        """Crisp, tool-aware, step-indexed follow-up guidance for revise / review_revision / arbitrate."""
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        is_law = bool(anchors.get("citation_excerpt") or view.domain == "lawqa")
        tool_name = recommend_tool_for_view(view)
        tool_evs = [k for k, ev in board.evidence.items() if ev.kind.startswith("tool:")]
        cur_tool_evs = [k for k, ev in board.evidence.items() if ev.kind.startswith("tool:") and ev.version == board.current]
        has_tool = bool(tool_evs)
        ev_tag = cur_tool_evs[-1] if cur_tool_evs else "the verified tool evidence"

        base_full = paper.fixed_instruction(board, move)
        base_body = re.sub(r"^[PEC]\d+\s*:\s*", "", base_full).strip()
        if len(base_body) > 210:
            base_body = base_body[:210].rsplit(" ", 1)[0].rstrip(",;:") + "."
        if base_body and base_body[-1] not in ".?!":
            base_body += "."

        ver_tag = board.current or "the active proposal"
        round_num = len(board.feedback_history) + 1

        if move.operation == "revise":
            law_guard = " Choose strictly among the provided candidate holdings." if is_law else ""
            if has_tool:
                suffix = (
                    f" At step {round_num} revising {ver_tag}, verify open issues directly against E0 and tool verification "
                    f"evidence {ev_tag}, replace the final answer whenever E0 and {ev_tag} support another value or candidate, "
                    f"and keep JSON concise.{law_guard}"
                )
            else:
                suffix = (
                    f" At step {round_num} revising {ver_tag}, re-check open issues directly against E0, "
                    f"replace the final answer whenever E0 supports another candidate, and keep JSON concise.{law_guard}"
                )
        elif move.operation == "review_revision":
            law_guard = " Do not require verbatim <HOLDING> text." if is_law else ""
            tool_ref = f" and tool verification {ev_tag}" if has_tool else ""
            suffix = (
                f" At step {round_num} reviewing {ver_tag}, compare the revised answer against E0{tool_ref}; "
                f"withdraw cleanly if the core E0 discrepancy is now resolved, and maintain only if E0 still contradicts it.{law_guard}"
            )
        else:  # arbitrate
            law_guard = " Do not penalize intentionally blank <HOLDING> text." if is_law else ""
            tool_ref = f" and tool verification {ev_tag}" if has_tool else ""
            if not board.open_issues():
                # Balanced, non-adversarial confirmation check for direct Step-1 or post-withdrawal arbitration
                # (prevents spurious cross-backbone rejections on confident correct drafts).
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, confirm the answer against E0{tool_ref} and issue a decisive "
                    f"ruling grounded in E0; avoid speculative objections when E0 supports {ver_tag}.{law_guard}"
                )
            else:
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, weigh E0{tool_ref}, populate issue_decisions concisely citing E0, "
                    f"and issue a decisive ruling in compact valid JSON.{law_guard}"
                )

        body = f"{base_body}{suffix}"
        if "E0" not in body:
            body = f"{body} Ground strictly in E0."
        valid_text, prob = self._validate_v16(board, move, body, required_tool="")
        if valid_text is not None:
            return {
                "instruction": valid_text,
                "valid": True,
                "decoder_attempts": 1,
                "image_conditioned": bool(view.image_base64),
                "tool_hint": "",
            }
        fb = self._fallback_grounded(board, move)
        if guidance_problem(board, move, fb) == "repeated_check":
            fb_step = f"{fb} (round {round_num})"
            if checked_instruction(board, move, fb_step) and guidance_problem(board, move, fb_step) is None:
                fb = fb_step
        return {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 1,
            "image_conditioned": bool(view.image_base64),
            "rejected_decodes": {str(prob): 1},
        }

    def select(self, stage, board, choices):
        # If a revision made no change after a prior maintain, go straight to arbitrate if legal
        if stage == "schedule":
            hist = getattr(board, "feedback_history", None) or []
            if hist:
                last = hist[-1]
                if last.get("operation") == "revise" and last.get("candidate_changed") is False:
                    arb = next((m for m in choices if m.operation == "arbitrate"), None)
                    if arb is not None and any(ev.get("disposition") == "maintain" for ev in hist):
                        return arb, {"route_reason": "arbitrate_after_unchanged_revise"}
        return super().select(stage, board, choices)

    def instruct_for_supervision(self, board, move, profile, rng):
        if move.operation in {"revise", "review_revision", "arbitrate"}:
            return self._followup_directive_v16(board, move)
        if move.operation != "challenge" or not board.current:
            return super().instruct_for_supervision(board, move, profile, rng)

        cand = board.proposals[board.current].candidate
        tool_name = recommend_tool_for_view(board.view)
        include_image = bool(board.view.image_base64)
        failures = Counter()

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
            valid_text, prob = self._validate_v16(board, move, raw, required_tool=tool_name)
            if valid_text is not None:
                return {
                    "instruction": valid_text,
                    "valid": True,
                    "decoder_attempts": attempt + 1,
                    "image_conditioned": bool(include_image),
                    "recommended_tool": tool_name,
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
            "rejected_decodes": dict(failures),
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
