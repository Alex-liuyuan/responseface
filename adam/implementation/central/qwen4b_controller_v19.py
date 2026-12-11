"""ADMA v19 multimodal controller: budget-safe rival-hypothesis deep verification & calibrated suspicion routing.

Reuses the frozen Qwen3.5-4B LoRA v10 checkpoint for both learned scheduling (`select`)
and zero-gold suspicion scoring (`predict_challenge_advantage`). During `challenge`:
- Low suspicion (`adv <= deep_suspicion_tau`, default -0.55): routes to the standard domain
  blind verification tool (`python_calculator`, `visual_inspector`, `legal_case_analyzer`,
  `table_text_cross_check`) with a conservative confirmation directive to protect correct drafts.
- Elevated suspicion (`adv > deep_suspicion_tau`): routes to `deep_verification_auditor`,
  which runs the 100% blind domain verifier first and triggers an E0-grounded rival-hypothesis
  Stage-2 audit (FinQA rival formula + neutral judge, LawQA steel-man + pairwise tie-breaker,
  Visual rival-hypothesis pixel falsification) under strict budget safety.

`select()` retains the exact v18/v16 learned router threshold (`adv > 0.0` / checkpoint weights),
and all 5 tools remain identically registered and exposed to both fixed and generated arms.
"""
from collections import Counter
import re

from central.guidance_grounding import evidence_anchors
from central.qwen4b_controller import MAX_DIRECTIVE_TOKENS
from central.qwen4b_controller_v16 import (
    build_v16_tool_challenge_messages,
    recommend_tool_for_view,
)
from central.qwen4b_controller_v18 import (
    Qwen4BMultimodalControllerV18,
    build_v18_deep_challenge_messages,
)
from scripts import run_paper_adma as paper


SCHEMA_V19 = "adma-central-qwen35-4b-v19-budget-safe-rival-audit"


class Qwen4BMultimodalControllerV19(Qwen4BMultimodalControllerV18):
    """Suspicion-calibrated controller with rival-hypothesis deep audit and verbatim tool-adoption follow-ups."""

    deep_suspicion_tau: float = -0.55

    def _followup_directive_v19(self, board, move):
        """Tool-aware follow-up directives enforcing verbatim tool adoption on revise/review_revision/arbitrate."""
        view = board.view
        anchors = evidence_anchors(view, detailed=True)
        is_law = bool(anchors.get("citation_excerpt") or view.domain == "lawqa")
        tool_evs = [k for k, ev in board.evidence.items() if ev.kind.startswith("tool:")]
        cur_tool_evs = [
            k for k, ev in board.evidence.items()
            if ev.kind.startswith("tool:") and ev.version == board.current
        ]
        has_tool = bool(tool_evs)
        ev_tag = cur_tool_evs[-1] if cur_tool_evs else "the verified tool evidence"

        base_full = paper.fixed_instruction(board, move)
        base_body = re.sub(r"^[PEC]\d+\s*:\s*", "", base_full).strip()
        if len(base_body) > 190:
            base_body = base_body[:190].rsplit(" ", 1)[0].rstrip(",;:") + "."
        if base_body and base_body[-1] not in ".?!":
            base_body += "."

        ver_tag = board.current or "the active proposal"
        round_num = len(board.feedback_history) + 1

        if move.operation == "revise":
            law_guard = " Choose strictly among the provided candidate holdings." if is_law else ""
            if has_tool:
                suffix = (
                    f" At step {round_num} revising {ver_tag}, check open issues against E0 and {ev_tag}; "
                    f"whenever the verified tool disagrees with {ver_tag}, copy its verified value or candidate "
                    f"verbatim with exact digits, sign, and unit unless E0 directly refutes it, and never return "
                    f"insufficient_evidence when E0 yields an answer.{law_guard}"
                )
            else:
                suffix = (
                    f" At step {round_num} revising {ver_tag}, re-check open issues directly against E0, "
                    f"replace the final answer whenever E0 supports another candidate, and keep JSON concise.{law_guard}"
                )
        elif move.operation == "review_revision":
            law_guard = " Do not require verbatim <HOLDING> text." if is_law else ""
            if has_tool:
                suffix = (
                    f" At step {round_num} reviewing {ver_tag}, compare the revised answer against E0 and {ev_tag}; "
                    f"withdraw cleanly when the verified tool agrees and the E0 discrepancy is resolved, and maintain "
                    f"whenever the revised answer still disagrees with the verified tool without verbatim E0 proof.{law_guard}"
                )
            else:
                suffix = (
                    f" At step {round_num} reviewing {ver_tag}, compare the revised answer against E0; "
                    f"withdraw cleanly if the core E0 discrepancy is now resolved, and maintain only if E0 still contradicts it.{law_guard}"
                )
        else:  # arbitrate
            law_guard = " Do not penalize intentionally blank <HOLDING> text." if is_law else ""
            tool_ref = f" and {ev_tag}" if has_tool else ""
            if not board.open_issues():
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, confirm the answer against E0{tool_ref} and issue a decisive "
                    f"ruling grounded in E0; avoid speculative objections when E0 supports {ver_tag}.{law_guard}"
                )
            else:
                suffix = (
                    f" At step {round_num} ruling on {ver_tag}, weigh E0{tool_ref}, populate issue_decisions concisely citing E0, "
                    f"and issue a decisive ruling whenever E0 and the verified tool settle the dispute.{law_guard}"
                )

        body = f"{base_body}{suffix}"
        if "E0" not in body:
            body = f"{body} Ground strictly in E0."
        valid_text, _prob = self._validate_v16(board, move, body, required_tool="")
        if valid_text is not None:
            return {
                "instruction": valid_text,
                "valid": True,
                "decoder_attempts": 1,
                "image_conditioned": bool(view.image_base64),
                "tool_hint": "",
            }
        return self._followup_directive_v16(board, move)

    def instruct_for_supervision(self, board, move, profile, rng):
        if move.operation in {"revise", "review_revision", "arbitrate"}:
            return self._followup_directive_v19(board, move)
        if move.operation != "challenge" or not board.current:
            return super().instruct_for_supervision(board, move, profile, rng)

        adv, _logodds = self.predict_challenge_advantage(board)
        tau = float(getattr(self, "deep_suspicion_tau", -0.55))
        suspicious = bool(adv > tau)
        cand = board.proposals[board.current].candidate
        include_image = bool(board.view.image_base64)
        cache_key = (
            "v19_challenge_instr",
            board.view.fingerprint(),
            move.target or "E0",
            str(cand.answer),
            str(getattr(cand, "reasoning", "")),
            suspicious,
            round(tau, 4),
        )
        with self._cache_lock:
            if cache_key in self._verify_cache:
                return dict(self._verify_cache[cache_key])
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
                    result = {
                        "instruction": valid_text,
                        "valid": True,
                        "decoder_attempts": attempt + 1,
                        "image_conditioned": bool(include_image),
                        "recommended_tool": tool_name,
                        "suspicion_mode": "conservative_confirm",
                        "suspicion_adv": round(float(adv), 4),
                        "deep_suspicion_tau": round(tau, 4),
                        "rejected_decodes": dict(failures),
                    }
                    with self._cache_lock:
                        self._verify_cache[cache_key] = dict(result)
                    return result
                failures[prob] += 1

            fb = self._deterministic_tool_challenge_fallback(board, move, tool_name)
            result = {
                "instruction": fb,
                "valid": True,
                "fallback": True,
                "decoder_attempts": 3,
                "image_conditioned": bool(include_image),
                "recommended_tool": tool_name,
                "suspicion_mode": "conservative_confirm",
                "suspicion_adv": round(float(adv), 4),
                "deep_suspicion_tau": round(tau, 4),
                "rejected_decodes": dict(failures),
            }
            with self._cache_lock:
                self._verify_cache[cache_key] = dict(result)
            return result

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
                result = {
                    "instruction": valid_text,
                    "valid": True,
                    "decoder_attempts": attempt + 1,
                    "image_conditioned": bool(include_image),
                    "recommended_tool": tool_name,
                    "suspicion_mode": "blind_first_deep_verify",
                    "suspicion_adv": round(float(adv), 4),
                    "deep_suspicion_tau": round(tau, 4),
                    "rejected_decodes": dict(failures),
                }
                with self._cache_lock:
                    self._verify_cache[cache_key] = dict(result)
                return result
            failures[prob] += 1

        fb = self._deterministic_deep_challenge_fallback(board, move)
        result = {
            "instruction": fb,
            "valid": True,
            "fallback": True,
            "decoder_attempts": 3,
            "image_conditioned": bool(include_image),
            "recommended_tool": tool_name,
            "suspicion_mode": "blind_first_deep_verify",
            "suspicion_adv": round(float(adv), 4),
            "deep_suspicion_tau": round(tau, 4),
            "rejected_decodes": dict(failures),
        }
        with self._cache_lock:
            self._verify_cache[cache_key] = dict(result)
        return result
