import re


_NEGATION = r'(negative|neg|not amplified|non[- ]?amplified|0\b|1\+|score 0|score 1)'
_POSITIVE = r'(positive|pos|amplified|overexpressed|over-expression|3\+|score 3)'
_EQUIVOCAL = r'(equivocal|2\+|score 2|borderline|indeterminate)'

CLINICAL_LABEL_SPECS = {
    'her2': ('negative', 'positive', 'equivocal'),
    'subtype': ('idc', 'ilc', 'mucinous', 'medullary', 'papillary', 'metaplastic'),
    'er': ('negative', 'positive', 'equivocal'),
    'pr': ('negative', 'positive', 'equivocal'),
    'grade': ('1', '2', '3'),
    'lymph_node': ('negative', 'positive'),
    'margin': ('negative', 'positive'),
}

CLINICAL_LABEL_KEYS = tuple(CLINICAL_LABEL_SPECS.keys())


def _first_match(pattern, text):
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def _normalize_report(report):
    report = str(report).lower()
    report = report.replace('_', ' ')
    report = re.sub(r'\s+', ' ', report)
    return report.strip()


def _marker_status(report, marker):
    text = _normalize_report(report)
    marker = marker.lower()
    if marker in {'er', 'pr'}:
        marker_pattern = rf'\b{marker}\b'
    else:
        marker_pattern = marker.replace(' ', r'\s*')
    window_pattern = rf'{marker_pattern}[^.;,\n]{{0,45}}'
    reverse_pattern = rf'({_POSITIVE}|{_NEGATION}|{_EQUIVOCAL})[^.;,\n]{{0,20}}{marker_pattern}'

    for window in re.findall(window_pattern, text):
        status = _nearest_status(window)
        if status:
            return status

    reverse = re.search(reverse_pattern, text, re.IGNORECASE)
    if reverse:
        return _nearest_status(reverse.group(0))
    return None


def _nearest_status(window):
    candidates = []
    for label, pattern in (
        ('equivocal', _EQUIVOCAL),
        ('negative', _NEGATION),
        ('positive', _POSITIVE),
    ):
        match = re.search(pattern, window, re.IGNORECASE)
        if match:
            candidates.append((match.start(), label))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def extract_her2(report):
    return _marker_status(report, 'her2') or _marker_status(report, 'her-2')


def extract_brca_subtype(report):
    text = _normalize_report(report)
    if re.search(r'\b(invasive\s+lobular\s+carcinoma|lobular\s+carcinoma|ilc)\b', text):
        return 'ilc'
    if re.search(r'\b(invasive\s+ductal\s+carcinoma|ductal\s+carcinoma|idc)\b', text):
        return 'idc'
    if re.search(r'\b(mucinous|medullary|papillary|metaplastic)\b.*\bcarcinoma\b', text):
        return _first_match(r'\b(mucinous|medullary|papillary|metaplastic)\b', text)
    return None


def extract_pathology_entities(report):
    text = _normalize_report(report)
    entities = {}

    subtype = extract_brca_subtype(text)
    if subtype:
        entities['subtype'] = subtype

    her2 = extract_her2(text)
    if her2:
        entities['her2'] = her2

    er = _marker_status(text, 'er') or _marker_status(text, 'estrogen receptor')
    if er:
        entities['er'] = er

    pr = _marker_status(text, 'pr') or _marker_status(text, 'progesterone receptor')
    if pr:
        entities['pr'] = pr

    grade = re.search(r'\b(?:grade|nottingham grade|histologic grade)\s*[:=]?\s*(1|2|3|i{1,3}|one|two|three)\b', text)
    if grade:
        entities['grade'] = _normalize_grade(grade.group(1))

    ki67 = re.search(r'\bki[- ]?67[^0-9]{0,20}(\d{1,3})\s*%', text)
    if ki67:
        entities['ki67'] = _bucket_percentage(int(ki67.group(1)))

    if re.search(r'\blymph[^.;,\n]{0,40}\b(negative|not identified|free of|no metastasis|0/\d+)\b', text):
        entities['lymph_node'] = 'negative'
    elif re.search(r'\blymph[^.;,\n]{0,40}\b(positive|metastasis|metastatic|[1-9]\d*/\d+)\b', text):
        entities['lymph_node'] = 'positive'

    if re.search(r'\bmargin[^.;,\n]{0,40}\b(negative|clear|free|uninvolved)\b', text):
        entities['margin'] = 'negative'
    elif re.search(r'\bmargin[^.;,\n]{0,40}\b(positive|involved)\b', text):
        entities['margin'] = 'positive'

    size = re.search(r'\b(?:tumou?r size|size|largest dimension)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(cm|mm)\b', text)
    if size:
        value = float(size.group(1))
        if size.group(2) == 'mm':
            value = value / 10.0
        entities['tumor_size'] = _bucket_size_cm(value)

    return entities


def extract_clinical_label_ids(report):
    entities = extract_pathology_entities(report)
    label_ids = []
    for key, labels in CLINICAL_LABEL_SPECS.items():
        value = entities.get(key)
        label_ids.append(labels.index(value) if value in labels else -100)
    return label_ids


def compute_clinical_scores(gts, res):
    entity_tp = entity_fp = entity_fn = 0
    contradiction = 0
    comparable = 0
    her2_gold, her2_pred = [], []
    subtype_gold, subtype_pred = [], []

    for key in gts:
        gt_report = gts[key][0] if isinstance(gts[key], list) else gts[key]
        pred_report = res[key][0] if isinstance(res[key], list) else res[key]
        gt_entities = extract_pathology_entities(gt_report)
        pred_entities = extract_pathology_entities(pred_report)

        gt_items = set(gt_entities.items())
        pred_items = set(pred_entities.items())
        entity_tp += len(gt_items & pred_items)
        entity_fp += len(pred_items - gt_items)
        entity_fn += len(gt_items - pred_items)

        for entity_key, gt_value in gt_entities.items():
            pred_value = pred_entities.get(entity_key)
            if pred_value is not None:
                comparable += 1
                if pred_value != gt_value:
                    contradiction += 1

        if 'her2' in gt_entities:
            her2_gold.append(gt_entities['her2'])
            her2_pred.append(pred_entities.get('her2', 'missing'))
        if 'subtype' in gt_entities:
            subtype_gold.append(gt_entities['subtype'])
            subtype_pred.append(pred_entities.get('subtype', 'missing'))

    scores = {
        'CLIN_ENTITY_P': _safe_div(entity_tp, entity_tp + entity_fp),
        'CLIN_ENTITY_R': _safe_div(entity_tp, entity_tp + entity_fn),
        'CLIN_ENTITY_F1': _f1(entity_tp, entity_fp, entity_fn),
        'CLIN_CONTRADICTION_RATE': _safe_div(contradiction, comparable),
        'HER2_ACC': _accuracy(her2_gold, her2_pred),
        'HER2_F1': _macro_f1(her2_gold, her2_pred),
        'SUBTYPE_ACC': _accuracy(subtype_gold, subtype_pred),
        'SUBTYPE_F1': _macro_f1(subtype_gold, subtype_pred),
        'HER2_SUPPORT': float(len(her2_gold)),
        'SUBTYPE_SUPPORT': float(len(subtype_gold)),
    }
    return scores


def compute_evidence_ablation_scores(gts, normal_res, ablated_res):
    normal_scores = compute_clinical_scores(gts, normal_res)
    ablated_scores = compute_clinical_scores(gts, ablated_res)
    scores = {}
    for key, value in normal_scores.items():
        if key.endswith('_SUPPORT'):
            scores[f'ABL_{key}'] = value
            continue
        scores[f'ABL_NORMAL_{key}'] = value
        scores[f'ABL_ABLATED_{key}'] = ablated_scores[key]
        if key.endswith('CONTRADICTION_RATE'):
            scores[f'ABL_DELTA_{key}'] = ablated_scores[key] - value
        else:
            scores[f'ABL_DELTA_{key}'] = value - ablated_scores[key]
    scores['ABL_REPORT_CHANGED_RATE'] = _changed_rate(normal_res, ablated_res)
    return scores


def _normalize_grade(value):
    lookup = {'i': '1', 'ii': '2', 'iii': '3', 'one': '1', 'two': '2', 'three': '3'}
    return lookup.get(value.lower(), value.lower())


def _bucket_percentage(value):
    if value < 10:
        return '<10'
    if value < 20:
        return '10-19'
    if value < 50:
        return '20-49'
    return '>=50'


def _bucket_size_cm(value):
    if value < 1:
        return '<1cm'
    if value < 2:
        return '1-2cm'
    if value < 5:
        return '2-5cm'
    return '>=5cm'


def _safe_div(num, denom):
    return float(num) / float(denom) if denom else 0.0


def _f1(tp, fp, fn):
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return _safe_div(2 * precision * recall, precision + recall)


def _accuracy(gold, pred):
    if not gold:
        return 0.0
    return sum(g == p for g, p in zip(gold, pred)) / float(len(gold))


def _macro_f1(gold, pred):
    if not gold:
        return 0.0
    labels = sorted(set(gold) | set(pred))
    f1s = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        f1s.append(_f1(tp, fp, fn))
    return sum(f1s) / float(len(f1s))


def _changed_rate(normal_res, ablated_res):
    if not normal_res:
        return 0.0
    changed = 0
    for key in normal_res:
        normal = normal_res[key][0] if isinstance(normal_res[key], list) else normal_res[key]
        ablated = ablated_res[key][0] if isinstance(ablated_res[key], list) else ablated_res[key]
        changed += int(_normalize_report(normal) != _normalize_report(ablated))
    return changed / float(len(normal_res))
