"""Dataset access and gold scoring are outside the inference core."""
from dataclasses import dataclass
import hashlib
import random
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from core.contracts import InputView, digest
from core.legacy import modules


# Source recalculations are recorded in the 20261126 FinQA audit protocols.
# Keep frozen test scores reproducible while excluding disputed labels from training.
REVIEWED_LABEL_CONFLICTS = {
    ("finqa", "FinQA/test/CME/2017/page_40.pdf-2"): "2% label, 15.79% annualized from the source",
    ("finqa", "FinQA/test/JPM/2015/page_82.pdf-2"): "27% label, 46.51% from the source table",
}

REVIEWED_SCORING_AMBIGUITIES = {
    ("finqa", "FinQA/test/AMT/2007/page_29.pdf-4"): "footnote and table use different occupied areas",
    ("finqa", "FinQA/test/AMT/2016/page_49.pdf-1"): "question and answer program reverse the price change",
    ("finqa", "FinQA/test/DISH/2011/page_122.pdf-4"): "payment at closing versus cumulative purchase price",
    ("finqa", "FinQA/test/ETR/2011/page_301.pdf-3"): "question does not specify a mean and requests different units",
    ("finqa", "FinQA/test/JPM/2009/page_175.pdf-4"): "trading net assets are labeled total equity",
    ("finqa", "FinQA/test/LMT/2016/page_49.pdf-2"): "operating costs plus expenses versus separate operating expenses",
    ("finqa", "FinQA/test/STT/2009/page_127.pdf-3"): "reference value and program disagree on loss change",
}


@dataclass(frozen=True)
class GoldRecord:
    domain: str
    sample: object


def convert(domain, sample):
    view = InputView(domain, sample.base_id, sample.row_id, sample.question,
        getattr(sample, 'context', ''), getattr(sample, 'hint', ''), tuple(sample.options.items()),
        getattr(sample, 'image_base64', ''))
    return view, GoldRecord(domain, sample)


def score(gold, answer):
    _, _, text_data, normalize_label = modules()
    if gold.domain in {'lawqa', 'finqa'}:
        prediction = text_data.normalize_text_prediction(gold.sample, answer)
        return bool(text_data.evaluate_text_answer(gold.sample, prediction))
    return normalize_label(answer, allowed_labels=gold.sample.options) == gold.sample.answer


_FINQA_NUMBER = re.compile(
    r"(?P<number>[+-]?\s*\$?\s*(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+))"
    r"\s*(?P<unit>%|percent|(?:basis points?|bps?)|:\s*1)?", re.I)
_FINQA_BOOLEAN = {"yes": True, "true": True, "no": False, "false": False}


def _final_number(text):
    match = _FINQA_NUMBER.fullmatch(text)
    if not match:
        return None
    unit = (match["unit"] or "").casefold()
    value = Decimal(re.sub(r"[\s$,]", "", match["number"]))
    if unit in {"%", "percent"}:
        return value, "percent"
    if unit in {"basis point", "basis points", "bp", "bps"}:
        return value / 100, "percent"
    return value, "ratio" if unit.startswith(":") else "number"


def score_training(gold, answer):
    """Require a standalone answer before crediting an executed training action."""
    if (gold.domain, gold.sample.base_id) in REVIEWED_LABEL_CONFLICTS:
        return False
    observed = answer.strip().casefold()
    expected = str(gold.sample.answer).strip().casefold()
    if not observed:
        return False
    if gold.domain == "finqa":
        number = _final_number(expected)
        if number is not None:
            return _final_number(observed) == number
        if expected in _FINQA_BOOLEAN:
            return _FINQA_BOOLEAN.get(observed) == _FINQA_BOOLEAN[expected]
    return observed == expected


def score_financial_diagnostic(gold, answer):
    """Expose precision/representation differences without changing frozen scores."""
    key = (gold.domain, gold.sample.base_id)
    if key in REVIEWED_LABEL_CONFLICTS:
        return "label_conflict"
    if key in REVIEWED_SCORING_AMBIGUITIES:
        return "source_or_question_ambiguity"
    if gold.domain != "finqa":
        return None
    if score_training(gold, answer):
        return "strict_match"
    observed = _final_number(answer.strip().casefold())
    expected = _final_number(str(gold.sample.answer).strip().casefold())
    if observed is None or expected is None:
        return "different"
    value, unit = observed
    target, target_unit = expected
    if unit == target_unit:
        try:
            if value.quantize(Decimal(1).scaleb(target.as_tuple().exponent), rounding=ROUND_HALF_UP) == target:
                return "matches_reference_precision"
        except InvalidOperation:
            pass
    if unit == "percent" and target_unit == "number":
        question = gold.sample.question.casefold()
        if "percent" in question and value / 100 == target:
            return "equivalent_percent"
    return "different"


def selections(seed, train_per_domain=10, dev_per_domain=5, calibration_per_domain=2):
    if not 0 < calibration_per_domain < train_per_domain or dev_per_domain < 1:
        raise ValueError('Invalid selection size')
    data, _, _, _ = modules()
    split = data.load_splits()  # Original exclusions against all historical panels checked by loader.
    groups = {'collect': [], 'smoke': [], 'development': []}
    calibration = set()
    for domain in data.DOMAINS:
        pools = {}
        for name in ['train', 'dev']:
            pool = sorted(split[name][domain], key=lambda x: x[0].base_id if isinstance(x, list) else x.base_id)
            random.Random(int(digest([seed, domain, name])[:16], 16)).shuffle(pool)
            pools[name] = pool
        if len(pools['train']) <= train_per_domain or len(pools['dev']) < dev_per_domain:
            raise ValueError('Requested subset exceeds frozen pool')
        for i, item in enumerate(pools['train'][:train_per_domain]):
            sample = item[0] if isinstance(item, list) else item
            groups['collect'].append([convert(domain, sample)])
            if i < calibration_per_domain:
                calibration.add((domain, sample.base_id))
        item = pools['train'][train_per_domain]
        groups['smoke'].append([convert(domain, item[0] if isinstance(item, list) else item)])
        for item in pools['dev'][:dev_per_domain]:
            samples = item if isinstance(item, list) else [item]
            groups['development'].append([convert(domain, s) for s in samples])
    ids = {name: {(ps[0][0].domain, ps[0][0].base_id) for ps in group} for name, group in groups.items()}
    assert not ids['collect'] & ids['development'] and not ids['smoke'] & ids['collect']
    assert not ids['smoke'] & ids['development']
    # Input-content identity excludes IDs; permutation labels canonicalized by option text.
    content = {}
    for name, grouped in groups.items():
        content[name] = {digest([v.domain, v.question, v.context, v.hint,
                                sorted(text for _, text in v.options), v.image_base64])
                         for pairs in grouped for v, _ in pairs}
    assert not content['collect'] & content['development']
    return groups, calibration


def public_manifest(groups, calibration):
    return dict(groups={name: [[dict(domain=v.domain, base_id=v.base_id, row_id=v.row_id,
        input_sha256=v.fingerprint(), gold_sha256=digest(str(g.sample.answer))) for v, g in pairs]
        for pairs in group] for name, group in groups.items()},
        calibration_base_ids=sorted([list(x) for x in calibration]),
        test_inference=False, visual_split='Research split from legacy DEV/MMStar, not official training split',
        history_note='V2 has used parts of these training/dev pools. This is development, not independent confirmation.')


def confirmation_groups(manifest):
    """Require an explicit, provenance-reviewed panel; never pick based on results."""
    if manifest.get('selection_uses_predictions') is not False or not manifest.get('history_review'):
        raise ValueError('Confirmation manifest requires outcome-independent selection and documented history review')
    data, runner, text_data, _ = modules()
    split = data.load_splits()
    groups = []
    for domain in data.DOMAINS:
        requested = manifest['domains'][domain]['base_ids']
        if len(requested) != len(set(requested)) or not requested:
            raise ValueError('Duplicate/empty confirmation IDs')
        protected_samples = list(runner.panel(domain))
        protected = {s.base_id for s in protected_samples}
        for partition in ['train', 'dev']:
            protected |= {item[0].base_id if isinstance(item, list) else item.base_id for item in split[partition][domain]}
            for item in split[partition][domain]:
                protected_samples.extend(item if isinstance(item, list) else [item])
        if set(requested) & protected:
            raise ValueError('Confirmation intersects historical evaluation or training/development identities')
        if domain in {'lawqa', 'finqa'}:
            config = runner.config_for(domain, 'direct')
            samples = text_data.load_text_samples(dataset_id=domain, dataset_path=config.dataset_path,
                split='test', limit=None, offset=0, selection='sequential', sample_seed=20261111)
        else:
            config = runner.config_for(domain, 'direct')
            config.limit = None
            config.sample_selection = 'sequential'
            samples = runner.load_samples(config)
        found = {}
        for s in samples:
            if s.base_id in requested:
                found.setdefault(s.base_id, []).append(convert(domain, s))
        if set(found) != set(requested):
            raise ValueError('Confirmation ID unavailable in pinned dataset')
        def content_key(v):
            return digest([v.question, v.context, v.hint, sorted(text for _, text in v.options), v.image_base64])
        protected_views = [convert(domain, sample)[0] for sample in protected_samples]
        protected_content = {content_key(v) for v in protected_views}
        protected_images = {digest(v.image_base64) for v in protected_views if v.image_base64}
        for pairs in found.values():
            for v, _ in pairs:
                if content_key(v) in protected_content or (v.image_base64 and digest(v.image_base64) in protected_images):
                    raise ValueError('Confirmation has exact input/image overlap with protected historical data')
        groups.extend(found[bid] for bid in requested)
    return groups
