"""Locate public evidence for controller-generated role instructions."""
import re
from decimal import Decimal, ROUND_HALF_UP, localcontext


RATIO = re.compile(r"\b(?:ratio|proportion) of (.+?) (?:to|versus) (.+?)[?.]?$", re.I)
TABLE_NUMBER = re.compile(r"[-+]?\s*\$?\s*\d+(?:,\d{3})*(?:\.\d+)?")
ACTION = re.compile(r"\b(?:compare|divide|trace|locate|read|recalculate|recompute|verify|"
                    r"check|inspect|match|count|distinguish|identify|review|calculate|"
                    r"extract|measure|follow|test|evaluate|confirm)\b", re.I)
ARITHMETIC = re.compile(r"\b(?:divide|ratio|quotient|proportion)\b", re.I)
IMAGE_LABEL = re.compile(r"\b(?:panel|letter|label)\s+['\"]?([A-Z0-9])\b", re.I)
SPATIAL_REFERENT = re.compile(r"\b(?:closest|nearest|farthest|furthest)\b", re.I)
STOPWORDS = set("the a an of in for to is was were what which that these this total amount value "
                "number from by as between or and how under does did their its context result "
                "image photo picture figure diagram show shown letter label panel displayed".split())


def terms(text):
    return {word.rstrip("s") for word in re.findall(r"[a-z]{3,}", text.casefold())
            if word not in STOPWORDS}


def holding_facts(excerpt):
    """Keep the nearby facts before the cited authority, including the preceding sentence."""
    before_blank = excerpt.partition("<HOLDING>")[0]
    citation = list(re.finditer(r"\b(?:see(?:\s+also)?|cf\.)\s+[A-Z]", before_blank))
    facts = before_blank[:citation[-1].start()] if citation else before_blank
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", facts.strip())
    return " ".join(sentences[-2:])[-480:]


def table_ratio_check(view, answer):
    """Verify the structured x:1 format for an unambiguous total-to-total ratio."""
    match = RATIO.search(view.question.strip()) if view.domain == "finqa" and not view.options else None
    if not match or not all(re.match(r"total\s+", part, re.I) for part in match.groups()):
        return None
    rows = [[cell.strip() for cell in line.split("|")] for line in view.context.splitlines() if "|" in line]
    totals = [(index, column) for index, row in enumerate(rows) for column, cell in enumerate(row[1:], 1)
              if cell.casefold() in {"total", "payments due by period total"}]
    if len(totals) != 1:
        return None
    header, column = totals[0]
    cells = {}
    for phrase in match.groups():
        keys = terms(phrase) - {"operating", "lease"}
        if not keys:
            return None
        matches = [row for row in rows[header + 1:] if len(row) == len(rows[header])
                   and keys <= terms(row[0]) and TABLE_NUMBER.fullmatch(row[column])]
        if len(matches) != 1:
            return None
        row = matches[0]
        cells[row[0]] = row[column]
    if len(cells) != 2:
        return None
    numerator, denominator = (Decimal(re.sub(r"[\s$,]", "", cell)) for cell in cells.values())
    if not denominator:
        return None
    with localcontext() as context:
        context.prec = max(28, len(numerator.as_tuple().digits) + len(denominator.as_tuple().digits) + 8)
        rounded = (numerator / denominator).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return {"source_cells": cells, "column": rows[header][column], "precision": 3,
            "agrees_with_candidate": answer == f"{rounded:.3f}:1"}


def evidence_anchors(view, *, detailed=False):
    lines = [line.strip() for line in view.context.splitlines() if line.strip()]
    if view.domain == "lawqa" and "<HOLDING>" in view.question:
        left, _, right = view.question.partition("<HOLDING>")
        anchors = {"citation_excerpt": left[-400:] + "<HOLDING>" + right[:120]}
        if detailed and view.options:
            option_terms = [terms(option) for _, option in view.options]
            distinct_terms = set.union(*option_terms) - set.intersection(*option_terms)
            generic = terms("cited citation precedent holding relevant specific text verify excerpt party court case")
            anchors["option_distinctions"] = sorted(distinct_terms - generic)[:40]
        return anchors
    table_rows = [line.partition("|")[0].strip() for line in lines if "|" in line]
    ratio = RATIO.search(view.question.strip()) if view.domain == "finqa" else None
    if ratio and table_rows:
        operands = []
        for phrase in ratio.groups():
            words = terms(phrase)
            row = max(table_rows, key=lambda name: (len(words & terms(name)), -len(name)))
            if words & terms(row):
                operands.append(re.sub(r"\s*\(\s*\d+\s*\)$", "", row))
        if len(set(operands)) == 2:
            return {"ratio_rows": operands}
    if view.image_base64:
        labels = [label.upper() for label in IMAGE_LABEL.findall(view.question)]
        comparison = SPATIAL_REFERENT.search(view.question)
        return {"image": True, "subject_terms": sorted(terms(view.question)),
                "embedded_labels": bool(view.options) and all(
                    re.fullmatch(r"[A-Za-z0-9]", option.strip()) for _, option in view.options)
                } | ({"question_labels": labels} if labels else {}) | (
                    {"spatial_referent": comparison[0].lower()} if detailed and comparison else {})
    words = terms(view.question)
    ranked = sorted(enumerate(lines), key=lambda item: (-len(words & terms(item[1])), item[0]))
    evidence = [line[:230] for _, line in ranked[:3] if words & terms(line)]
    return {"source_excerpts": evidence}


def precise_instruction(instruction, anchors, operation):
    if not instruction or not ACTION.search(instruction):
        return False
    if anchors.get("ratio_rows") and operation in {"propose", "revise", "arbitrate"}:
        mentioned = terms(instruction)
        rows = [terms(row) for row in anchors["ratio_rows"]]
        shared = rows[0] & rows[1]
        return bool(ARITHMETIC.search(instruction)) and all(mentioned & (row - shared or row) for row in rows)
    if anchors.get("image") and operation in {"propose", "revise"}:
        mentioned = terms(instruction)
        subject = set(anchors["subject_terms"])
        cited_labels = {label.upper() for label in IMAGE_LABEL.findall(instruction)}
        if subject and not (subject & mentioned) and not (cited_labels & set(anchors.get("question_labels", []))):
            return False
    return True
