"""Observable checks, not gold correctness or semantic support certification."""
import ast
from decimal import Decimal, localcontext
import math
import re
from .contracts import Candidate


def confidence(value):
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value)


def parse_candidate(obj, request_id, input_view):
    if not isinstance(obj.get('answer'), (str, int, float)) or isinstance(obj.get('answer'), bool):
        raise ValueError('Missing answer')
    answer = str(obj['answer']).strip()
    if not answer or not isinstance(obj.get('reasoning'), str):
        raise ValueError('Answer/reasoning required')
    if input_view.options:
        answer = answer.upper()
        if answer not in dict(input_view.options):
            raise ValueError('Expected one question-text option label')
    claims = obj.get('claims', [])
    evidence = obj.get('evidence', [])
    if not isinstance(claims, list) or not isinstance(evidence, list):
        raise ValueError('Claims and evidence must be lists')
    if not all(isinstance(c, dict) and isinstance(c.get('id'), str) and
               isinstance(c.get('text'), str) for c in claims):
        raise ValueError('Each claim needs id and text')
    if len({c['id'] for c in claims}) != len(claims):
        raise ValueError('Duplicate claim ID')
    if not all(isinstance(e, dict) and isinstance(e.get('quote'), str) and
               isinstance(e.get('location'), str) for e in evidence):
        raise ValueError('Each evidence item needs quote and location')
    return Candidate(answer, obj['reasoning'], confidence(obj.get('confidence')),
                     evidence, claims, request_id)


def parse_disputes(obj, request_id, candidate):
    disputes = obj.get('disputes')
    if not isinstance(disputes, list):
        raise ValueError('Disputes array required')
    ids = {c['id'] for c in candidate.claims}
    result = []
    for d in disputes:
        if not isinstance(d, dict) or d.get('claim_id') not in ids or not isinstance(d.get('reason'), str):
            raise ValueError('Dispute must reference an actual claim')
        if not d['reason'].strip():
            raise ValueError('Empty dispute')
        result.append({'claim_id': d['claim_id'], 'reason': d['reason'], 'source_request': request_id})
    return result


def checks(input_view, candidate):
    text = input_view.visible_text()
    grounded = sum(bool(e['quote']) and e['quote'] in text and e['location'] == 'input_text'
                   for e in candidate.evidence)
    return dict(evidence_quote_count=len(candidate.evidence), exact_text_quotes=grounded,
        quote_check_available=bool(candidate.evidence), source_request=candidate.source_request,
        interpretation='Exact quote presence only; image descriptions and semantic entailment are not verified')


def evaluate_expression(expression):
    """Bounded decimal arithmetic, no eval, functions, names, indexing or exponentiation."""
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError('Invalid expression length')
    tree = ast.parse(expression, mode='eval')
    if len(list(ast.walk(tree))) > 64:
        raise ValueError('Expression too complex')
    numbers = []

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            value = Decimal(str(node.value))
            numbers.append(value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add): value = left + right
            elif isinstance(node.op, ast.Sub): value = left - right
            elif isinstance(node.op, ast.Mult): value = left * right
            else: value = left / right
        else:
            raise ValueError('Unsupported arithmetic operation')
        if not value.is_finite() or abs(value) > Decimal('1e15'):
            raise ValueError('Arithmetic limit exceeded')
        return value

    with localcontext() as ctx:
        ctx.prec = 40
        value = evaluate(tree)
    return str(value), numbers


def arithmetic_check(obj, input_view, request_id):
    """Keep unsuccessful extraction as evidence; never silently certify it."""
    expression = obj.get('expression', '')
    sources = obj.get('number_sources', [])
    result = dict(expression=expression, source_request=request_id, available=False,
                  source_quotes_verified=False, semantic_extraction_verified=False)
    try:
        value, literals = evaluate_expression(expression)
        if not isinstance(sources, list):
            raise ValueError('Number source list required')
        sourced = set()
        text = input_view.visible_text()
        for s in sources:
            if not isinstance(s, dict) or not isinstance(s.get('quote'), str) or not s['quote'] or s['quote'] not in text:
                raise ValueError('Untraceable numeric source')
            n = Decimal(str(s['value']))
            quote_numbers = {Decimal(v.replace(',', '')) for v in re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?', s['quote'])}
            if n not in quote_numbers:
                raise ValueError('Operand not found in supplied quote')
            sourced.add(abs(n))
        # 100 is allowed only with an explicit percent-conversion explanation.
        if obj.get('percent_conversion') is True:
            sourced.add(Decimal(100))
        if not all(abs(x) in sourced for x in literals):
            raise ValueError('Unsourced expression literal')
        result.update(available=True, result=value, source_quotes_verified=True, number_sources=sources)
    except (ValueError, TypeError, KeyError, SyntaxError, ArithmeticError):
        result['error'] = 'Unsupported arithmetic or untraceable operand; must not be treated as verified'
    return result
