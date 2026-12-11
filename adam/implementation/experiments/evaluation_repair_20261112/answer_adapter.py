"""Gold-free normalization of explicit option labels/text; contradictions are rejected."""
import re


def clean(text):
    return ' '.join(text.strip().strip('"\'').split()).casefold().rstrip('.。')


def option_answer(value,options):
    if not options or value is None or not isinstance(value,str) or not value.strip():return value
    allowed={str(k).upper():v for k,v in options}
    text=value.strip()
    if text.upper() in allowed:return text.upper()
    # Full option text is accepted only if it uniquely identifies one option.
    matches=[k for k,v in allowed.items() if clean(text)==clean(v)]
    if len(matches)==1:return matches[0]
    # Do not scan arbitrary reasoning for an answer letter.
    match=re.match(r'(?:(?:the\s+)?(?:answer|option)\s*(?:is\s*)?[:：]?\s*)?(?:\(([A-Za-z])\)|([A-Za-z]))',text,re.I)
    if not match:raise ValueError('Ambiguous option response')
    letter=(match.group(1) or match.group(2)).upper()
    remainder=text[match.end():]
    if remainder and not (remainder[0].isspace() or remainder[0] in '.、:：)-'):
        raise ValueError('Option label lacks a boundary')
    tail=remainder.lstrip(' .、:：)\t\r\n-').strip()
    if letter not in allowed:raise ValueError('Option label outside current question options')
    if tail and clean(tail)!=clean(allowed[letter]):raise ValueError('Option label and text disagree')
    return letter
