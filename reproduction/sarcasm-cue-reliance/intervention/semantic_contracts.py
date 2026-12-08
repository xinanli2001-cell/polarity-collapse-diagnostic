"""Conservative, reviewed-text contracts for the registered Round 16 claims.

This is not an academic-language classifier. Every registered occurrence is
bound to its own complete paragraph (table rows also depend on caption/header
contracts). Only whitespace is normalized. Even a benign rewrite requires an
explicit review of the frozen JSON; verification/build never refreshes it.
"""
from pathlib import Path
import json
import re

CONTRACT_PATH = Path(__file__).with_name('semantic_contracts.json')


def normalize(text):
    return re.sub(r'\s+', ' ', text).strip()


def paragraph_at(text, start, end):
    left, right = paragraph_span(text, start, end)
    return normalize(text[left:right])


def paragraph_span(text, start, end):
    boundaries = list(re.finditer(r'\n\s*\n', text))
    left = max([0] + [m.end() for m in boundaries if m.end() <= start])
    right = min([len(text)] + [m.start() for m in boundaries if m.start() >= end])
    return left, right


def table_structure(text):
    """Lock model order, spans, column ranges and the eight-column tabular."""
    ident = 'TABLE_GROUPS.tab:mitig'
    labels = list(re.finditer(re.escape(r'\label{tab:mitig}'), text))
    if len(labels) != 1:
        return [{'id': ident, 'kind': 'structure', 'detail': 'expected exactly one Table VII label'}]
    pos = labels[0].start()
    end = text.find(r'\end{table}', pos)
    block = text[pos:end] if end >= 0 else ''
    match = re.search(r'\\begin\{tabular\}\{([^}]*)\}(.*?)endpoint\s*&', block, re.S)
    expected = (r'\toprule & \multicolumn{3}{c}{BERT} & '
                r'\multicolumn{3}{c}{RoBERTa} & \\ '
                r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}')
    if not match or match[1] != 'lccccccc' or normalize(match[2]) != normalize(expected):
        return [{'id': ident, 'kind': 'structure',
                 'detail': 'expected BERT spanning columns 2-4, RoBERTa 5-7, each multicolumn{3}, in an eight-column table',
                 'observed': normalize(match[0]) if match else None}]
    return []


def load_contracts():
    data = json.loads(CONTRACT_PATH.read_text(encoding='utf-8'))
    if data.get('schema') != 'round16.semantic-context.v1':
        raise ValueError('unsupported semantic context contract')
    return data


def method_container_spans(text, selector):
    """Locate the complete container independently of its frozen body text.

    A paragraph is bounded by blank lines; a LaTeX caption by balanced braces
    inside its uniquely labelled table. Missing/duplicate selectors are errors,
    even if a copy of the expected wording survives somewhere else.
    """
    if selector['kind'] == 'paragraph':
        anchor = r'\s+'.join(re.escape(part) for part in selector['anchor'].split())
        matches = list(re.finditer(anchor, text))
        if len(matches) != 1:
            raise ValueError(f'expected one paragraph anchor, found {len(matches)}')
        return [paragraph_span(text, matches[0].start(), matches[0].end())]
    if selector['kind'] != 'latex_caption':
        raise ValueError('unsupported method container kind')
    labels = list(re.finditer(re.escape(r'\label{' + selector['table_label'] + '}'), text))
    if len(labels) != 1:
        raise ValueError(f'expected one table label, found {len(labels)}')
    tables = [m for m in re.finditer(r'\\begin\{table\}(.*?)\\end\{table\}', text, re.S)
              if m.start() <= labels[0].start() < m.end()]
    if len(tables) != 1:
        raise ValueError('caption must belong to one complete labelled table')
    table = tables[0]
    captions = list(re.finditer(r'\\caption\s*\{', table.group(0)))
    if len(captions) != 1:
        raise ValueError(f'expected one caption command, found {len(captions)}')
    caption = captions[0]
    start = table.start() + caption.start()
    brace = table.start() + caption.end() - 1
    depth = 0
    cursor = brace
    while cursor < table.end():
        char = text[cursor]
        if char == '\\':  # escaped braces do not delimit LaTeX groups
            cursor += 2
            continue
        if char == '%':
            # Comments may hide a closing brace; skip through the actual line.
            newline = text.find('\n', cursor)
            cursor = newline if newline >= 0 else table.end()
            continue
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return [(start, cursor + 1)]
        cursor += 1
    raise ValueError('caption has no balanced closing brace')


def method_failures(texts, contracts, *, table_only=False):
    failures = []
    for rule in contracts['methods']:
        if table_only and not rule['id'].startswith('SEMANTIC.table.'):
            continue
        expected = normalize(rule['text'])
        text = texts.get(rule['file'], '')
        actual = []
        error = None
        try:
            spans = method_container_spans(text, rule['container'])
            actual = [normalize(text[start:end]) for start, end in spans]
        except (KeyError, ValueError) as exc:
            error = str(exc)
        if error or actual != [expected]:
            failures.append({'id': rule['id'], 'kind': 'semantic', 'file': rule['file'],
                             'detail': error or 'complete method/caption container differs from reviewed text',
                             'expected_containers': 1, 'actual_containers': len(actual),
                             'actual_contexts': actual,
                             'claim_ids': rule['claim_ids']})
    return failures


def verify_semantics(texts, claims):
    contracts = load_contracts()
    failures = method_failures(texts, contracts)
    checked = 0
    expected_ids = set()
    for claim in claims:
        cid = claim['claim_id']
        for index, occ in enumerate(claim['occurrences']):
            ident = f'SEMANTIC.{cid}.occ{index + 1}'
            expected_ids.add(ident)
            rule = contracts['occurrences'].get(ident)
            metadata = {k: claim.get(k) for k in ('stated_test', 'sidedness', 'family_id', 'semantics')}
            rel, pattern, where = occ[:3]
            text = texts.get(rel, '')
            matches = list(re.finditer(pattern, text))
            actual = [paragraph_at(text, m.start(), m.end()) for m in matches]
            if (rule is None or rule['metadata'] != metadata or rule['file'] != rel
                    or rule['where'] != where or rule['contexts'] != actual):
                failures.append({'id': ident, 'kind': 'semantic', 'claim_ids': [cid],
                                 'file': rel, 'where': where,
                                 'detail': 'registered occurrence context or registry semantics changed',
                                 'actual_contexts': actual})
            checked += len(matches)
    if set(contracts['occurrences']) != expected_ids:
        failures.append({'id': 'SEMANTIC.registry_scope', 'kind': 'semantic',
                         'claim_ids': [], 'detail': 'semantic contract and registry rule sets differ'})
    failures += table_structure(texts.get('docs/manuscript.tex', ''))
    return {'scope': 'reviewed registered contexts; whitespace-only normalization; no arbitrary semantic inference',
            'rules': len(expected_ids), 'method_rules': len(contracts['methods']),
            'checked_positions': checked, 'failures': failures}
