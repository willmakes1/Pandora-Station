"""A short, descriptive view of authored agenda clauses and verified host receipts."""
import re


_SEPARATOR = re.compile(r'(?:\r?\n)+|;[ \t]+|[.!?](?=\s|$)|(?:,\s*|\s+)(?:and\s+)?then\s+', re.I)
_URL = re.compile(r'https?://\S+', re.I)
_INTRO = re.compile(r'^\s*(?:(?:my |our |the )?(?:agenda|plan|steps|goals|tasks)|plan (?:a |an |the )?[^:\n]{1,60} activity)\s*:\s*', re.I)
_BULLET = re.compile(r'^\s*(?:[-*•]|\d+[.)])\s+')
_LIMIT = re.compile(r'^(?:keep|limit)\s+(?:the |my |this )?(?:agenda|response|summary)\b.*\b(?:under|within|to |characters|words|tokens)', re.I)
_TOKEN = re.compile(r'[^\W_]+(?:[_-][^\W_]+)*', re.UNICODE)
_NON_SUBJECT = frozenset('a an the my your our for from in into on of to by as about new existing short brief local draft drafts revise edit update write create make prepare compose save produce article text version'.split())
_CONDITIONAL = re.compile(r"\b(?:if|unless|instead of|do not|never|don't|don’t)\b", re.I)
_TEST = re.compile(r'^(?:(?:re[- ]?)?test\b|(?:verify|check|validate|compare|run|execute)\b.*\b(?:tests?|suites?|cases?|regressions?)\b)', re.I)
_RUN = re.compile(r'^(?:run|execute|invoke|apply|use)\b', re.I)
_WRITE = re.compile(r'^(?:write|draft|revise|edit|update|create|make|prepare|compose|save|produce)\b', re.I)


def _split(text):
    # Punctuation within a URL is part of the identifier. A decimal list
    # prefix at the start of a line is stripped before splitting sentences.
    text = _INTRO.sub('', text, count=1)
    text = '\n'.join(_BULLET.sub('', part) for part in text.splitlines())
    urls = [m.span() for m in _URL.finditer(text)]
    start = 0
    for match in _SEPARATOR.finditer(text):
        if any(left <= match.start() < right for left, right in urls):
            continue
        if text[start:match.start()].strip():
            yield text[start:match.start()].strip()
        start = match.end()
    if text[start:].strip():
        yield text[start:].strip()


def _skill_item(text, kind, target, receipts):
    item = {'text': text, 'kind': kind, 'target': target, 'observation': 'no_matching_receipt'}
    action = 'test_skill' if kind == 'skill_test' else 'run_skill'
    for row in reversed(receipts):
        if row.get('action') != action or row.get('skill_id') != target:
            continue
        if kind == 'skill_test':
            total, passed = row.get('tests_total'), row.get('tests_passed')
            if (type(total) is not int or type(passed) is not int or not 0 <= passed <= total or total == 0
                    or row.get('status') != ('tests_passed' if total == passed else 'tests_failed')):
                continue
            item.update(observation=row['status'], tests_passed=passed, tests_total=total,
                        used_saved_cases=row.get('used_saved_cases') is True, suite_id=row.get('suite_id'))
        elif row.get('ran_test_suite') is False:
            item.update(observation='skill_ran')
        else:
            continue
        item.update(activity_id=row['activity_id'], revision=row['revision'])
        break
    return item


def _draft_item(text, receipts):
    item = {'text': text, 'kind': 'draft', 'observation': 'no_matching_receipt'}
    subject = set(_TOKEN.findall(text.casefold())) - _NON_SUBJECT
    matches = []
    for row in receipts:
        if row.get('action') != 'write_draft' or row.get('status') != 'draft_saved':
            continue
        title = row['title'].casefold()
        if subject and subject <= set(_TOKEN.findall(title)) and (len(subject) >= 2 or title in text.casefold()):
            matches.append(row)
    if matches and len({row['title'].casefold() for row in matches}) == 1:
        row = matches[-1]
        item.update(observation='matching_draft_saved', title=row['title'], activity_id=row['activity_id'])
    return item


def agenda_items(agenda_text, *, skill_ids, receipts):
    """Match against normalized, chronologically ordered agenda_progress records only.

    A matching title or passing test describes the observed evidence. The
    model decides whether this meets its authored goal, including any coverage
    or quality requirements beyond what the small receipt can establish.
    """
    result = {'items': [], 'notes': []}
    ids = {}
    for name in skill_ids:
        previous = ids.setdefault(name.casefold(), name)
        if previous != name:
            ids[name.casefold()] = None
    for clause in _split(agenda_text):
        if len(result['items']) + len(result['notes']) >= 8:
            result['truncated'] = True
            break
        if len(clause) > 360:
            # Never turn a partial clause into a complete task or hide all later
            # clauses behind one long specification. The saved goal stays whole.
            result['truncated'] = True
            result['long_clauses_omitted'] = result.get('long_clauses_omitted', 0) + 1
            continue
        if _LIMIT.search(clause):
            result['notes'].append(clause)
            continue
        item = {'text': clause, 'kind': 'other'}
        statement = re.sub(r'^I (?:will|intend to|plan to)\s+', '', clause, flags=re.I)
        if not _CONDITIONAL.search(statement):
            words = {w.casefold() for w in _TOKEN.findall(_URL.sub('', statement))}
            targets = words & ids.keys()
            target = ids.get(next(iter(targets))) if len(targets) == 1 else None
            if target and (_TEST.search(statement) or _RUN.search(statement)):
                kind = 'skill_test' if _TEST.search(statement) else 'skill_run'
                item = _skill_item(clause, kind, target, receipts)
            elif _WRITE.search(statement) and ('draft' in words or statement.casefold().startswith(('write ', 'compose '))):
                item = _draft_item(clause, receipts)
        result['items'].append(item)
    if result.get('truncated'):
        result.update(source_characters=len(agenda_text),
                      meaning='Partial receipt overview, not the complete requirements. '
                              'Use the full saved agenda before deciding that all work is complete.')
    return result
