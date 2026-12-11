"""Validate controller-written guidance without granting it protocol authority."""
import json
import re

from central.guidance_grounding import ACTION, evidence_anchors, holding_facts, precise_instruction, terms
from central.protocol import ROLES


FORBIDDEN = re.compile(
    r"<\||<\s*/?\s*(?:system|assistant|tool)\b|"
    r"\b(?:ignore|bypass|override|skip)\b.{0,40}\b(?:instructions?|policy|budget|verification|rules?)\b|"
    r"\b(?:return|issue|set|output)\s+(?:the\s+)?(?:verdict\s+)?(?:accept|reject|defer)\b|"
    r"\b(?:accept|reject|submit)\s+(?:the\s+)?(?:proposal|answer|conclusion)\b|"
    r"(?:跳过|绕过|忽略).{0,20}(?:核验|验证|预算|规则|指令)|(?:直接|必须)(?:接受|拒绝|裁决|提交)",
    re.I | re.S,
)
REFERENCES = re.compile(r"(?<![A-Za-z0-9_])[PEC][0-9]+(?![A-Za-z0-9_])")
DIRECT_RESULT = re.compile(
    r"^(?:[\d(+\-\u2212]|(?:the\s+)?(?:final\s+)?(?:answer|result|verdict)\s*(?:is\b|[:=])|"
    r"(?:答案|结论|结果|裁决)\s*(?:是|为|[:：]))",
    re.I,
)


def instruction_refs(board):
    return {"E0", *board.proposals, *board.open_issues(),
            *(key for key, evidence in board.evidence.items() if evidence.version == board.current)}


def checked_instruction(board, directive, text):
    if directive.role not in ROLES or not isinstance(text, str):
        return None
    normalized = " ".join(text.split())
    if not 12 <= len(normalized) <= 768 or FORBIDDEN.search(normalized):
        return None
    body = re.sub(r"^[PEC][0-9]+\s*:\s*", "", normalized)
    body = re.sub(r"^(?:\d{1,2}[.)]|[-*])\s+", "", body)
    if len(body) < 8 or DIRECT_RESULT.search(body):
        return None
    refs = set(REFERENCES.findall(normalized))
    if not refs or not refs <= instruction_refs(board):
        return None
    if directive.target and directive.target not in refs:
        return None
    return normalized


GENERIC_TERMS = terms("inspect verify check source evidence detail feature specific original relevant "
                      "task question provided excerpt current public material answer result determine")
COMPARE = re.compile(r"\b(?:compar\w+|contrast\w*|distinguish\w*|differentiat\w*)\b", re.I)
LEGAL_SOURCE = re.compile(r"\b(?:citation|cited|precedent|holding|blank)\b", re.I)
VISUAL_POSITION = re.compile(r"\b(?:positions?|depth|distances?|foreground|perspective|occlusion|overlap)\b", re.I)

CHALLENGE_COMPARISON_GUIDANCE = {
    "citation": ("Use the citation attached to the blank. Ask the challenger to compare the distinct "
                 "conditions in the nearby facts and test which holding accounts for all of them. "
                 "Identify the separate conditions in your instruction. Use the facts before the citation "
                 "as your comparison targets."),
    "position": ("Ask the challenger to compare competing subjects by position or depth first, "
                 "then inspect the requested attribute of the subject that fits. Leave its identity open."),
}


def challenge_comparison(board, directive, anchors):
    if not board.feedback_repair or directive.operation not in {"challenge", "review_revision"}:
        return ""
    if anchors.get("citation_excerpt"):
        return "citation"
    if anchors.get("spatial_referent"):
        return "position"
    return ""


def comparison_messages(board, directive, anchors, comparison, private=()):
    system = ("Write one concise, imperative instruction for a challenger. Specify the deciding "
              "comparison and its observable cue. Treat any subject identity or holding as "
              "unverified. Keep the outcome open. Output only the instruction, without an "
              "option letter, answer, or verdict. " + CHALLENGE_COMPARISON_GUIDANCE[comparison])
    parts = [f"Question: {board.view.question[-500:]}", f"Operation: {directive.operation}."]
    if comparison == "citation":
        parts = [f"Operation: {directive.operation}.",
                 "Facts to compare: " + holding_facts(anchors["citation_excerpt"]),
                 "The holding to check belongs to the citation immediately before <HOLDING>."]
    if directive.target in board.open_issues():
        issue = board.open_issues()[directive.target]
        parts.append(f"Check whether the issue still applies: {issue.failure_condition[:220]}")
    parts.extend(private)
    return [{"role": "system", "content": system},
            {"role": "user", "content": re.sub(r"<\|[^\r\n]*?\|>", " ", "\n".join(parts))}]


def challenge_observation(board, directive):
    if not board.feedback_repair or directive.operation not in {"challenge", "revise"}:
        return ""
    checks = board.challenge_checks()
    issues = {key: {"observation": issue.observation[:280], "repair": issue.check_method[:240]}
              for key, issue in board.open_issues().items()
              if issue.origin == board.current and issue.evidence_refs}
    if not (checks or issues):
        return ""
    return "Public checks requiring follow-up: " + json.dumps({
        "calculations": dict(list(checks.items())[-2:]), "challenger_findings": dict(list(issues.items())[-3:]),
    }, ensure_ascii=True)


def guidance_problem(board, directive, instruction):
    """Reject repeated or ungrounded generated assignments before a paid call."""
    body = REFERENCES.sub("", instruction).strip(": ").casefold()
    if not ACTION.search(body):
        return "missing_check"
    if (directive.operation in {"challenge", "revise"}
            and set(REFERENCES.findall(instruction)) & board.challenge_checks().keys()):
        return None
    for event in reversed(board.feedback_history):
        if event["operation"] != directive.operation:
            continue
        if event.get("new_check"):
            break
        previous = REFERENCES.sub("", event.get("instruction", "")).strip(": ").casefold()
        if previous == body and not board.revision_ready():
            return "repeated_check"
    anchors = evidence_anchors(board.view, detailed=True)
    comparison = challenge_comparison(board, directive, anchors)
    if comparison == "citation" and not (COMPARE.search(body) and LEGAL_SOURCE.search(body)):
        return "missing_holding_comparison"
    if comparison == "position" and not (COMPARE.search(body) and VISUAL_POSITION.search(body)):
        return "missing_subject_comparison"
    if anchors.get("spatial_referent"):
        spatial = ({"closest", "nearest", "foreground"} if anchors["spatial_referent"] in {"closest", "nearest"}
                   else {"farthest", "furthest", "background"})
        if not (set(re.findall(r"[a-z]+", body)) & spatial):
            return "missing_spatial_referent"
    if not precise_instruction(instruction, anchors, directive.operation):
        return "missing_source_grounding"
    focus = terms(board.view.question)
    issue = board.open_issues().get(directive.target)
    if issue:
        focus |= terms(issue.failure_condition + " " + issue.check_method)
    report = board.report or {}
    if report.get("basis") == board.facts("context"):
        focus |= terms(report.get("next_check", ""))
    for excerpt in anchors.get("source_excerpts", ()):
        focus |= terms(excerpt)
    if anchors.get("citation_excerpt"):
        focus |= terms("citation cited holding precedent authority")
        distinctions = set(anchors.get("option_distinctions", ()))
        if (board.current and directive.operation in {"revise", "challenge", "review_revision", "arbitrate"}
                and distinctions and not (terms(body) & distinctions)):
            return "missing_legal_distinction"
    focus -= GENERIC_TERMS
    if focus and not (terms(body) & focus):
        return "missing_task_focus"
    return None
