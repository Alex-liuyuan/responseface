"""Schema-derived bounded features. No correctness label enters the encoder."""
import math
import re
import numpy as np
from .contracts import ACTIONS


DOMAINS = ('lawqa', 'finqa', 'mmbench', 'mmstar')
FEATURE_NAMES = tuple('domain_'+d for d in DOMAINS) + (
    'has_image', 'input_log_length', 'option_count', 'numeric_density', 'percent_mentioned',
    'answer_length', 'confidence', 'confidence_available', 'claim_count', 'dispute_count',
    'quote_count', 'quote_match_fraction', 'quote_check_available', 'verifications_done',
    'remaining_call_fraction', 'answer_changed', 'independent_disagrees',
    'arithmetic_available', 'arithmetic_quotes_verified', 'image_reinspected',
) + tuple('used_'+a.value for a in ACTIONS)


def encode(state):
    text = state.input.visible_text()
    fb = state.feedback
    confidence = state.candidate.confidence
    values = [float(state.input.domain == d) for d in DOMAINS]
    values += [float(bool(state.input.image_base64)), min(1., math.log1p(len(text))/12),
        min(1., len(state.input.options)/10), min(1., len(re.findall(r'\d+', text))/100),
        float('%' in text or 'percent' in text.lower()), min(1., len(state.candidate.answer)/100),
        confidence if confidence is not None else 0., float(confidence is not None),
        min(1., len(state.candidate.claims)/10), min(1., len(state.disputes)/10),
        min(1., fb.get('evidence_quote_count', 0)/10),
        fb.get('exact_text_quotes', 0)/max(1, fb.get('evidence_quote_count', 0)),
        float(fb.get('quote_check_available', False)), min(1., len(state.history)/3),
        state.budget.remaining/max(1, state.budget.limit), float(fb.get('answer_changed', False)),
        float(fb.get('independent_disagrees', False)), float(fb.get('arithmetic_available', False)),
        float(fb.get('arithmetic_quotes_verified', False)), float(fb.get('image_reinspected', False))]
    values += [float(any(h['action'] == a.value for h in state.history)) for a in ACTIONS]
    vector = np.asarray(values, dtype=np.float32)
    if len(vector) != len(FEATURE_NAMES) or not np.isfinite(vector).all():
        raise ValueError('Invalid feature schema or values')
    return vector
