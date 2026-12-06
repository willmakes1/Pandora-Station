"""Select observed regression evidence; never invent cases or run model code here."""
import hashlib
import json

from .skill_testing import resolve_test_cases, cases_digest
from .tool_outcomes import skill_outcome
from .skill_test_limits import MAX_RESOLVED_TEST_CASES, MAX_SAVED_SUITES

MAX_DISCOVERY_RECEIPTS = 64


def definition_digest(definition):
    content = {key: definition[key] for key in ('id', 'revision', 'kind', 'code', 'steps') if key in definition}
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def passing_regression_suites(memory, current, *, check=lambda: None):
    """Validated passing examples for this exact source, without running code."""
    records = memory.skill_test_activities(current['id'], current['revision'], limit=MAX_DISCOVERY_RECEIPTS + 1)
    if len(records) > MAX_DISCOVERY_RECEIPTS:
        raise ValueError('Automatic regression discovery exceeds 64 receipts. Inspect and choose an explicit from_test suite.')
    digest = definition_digest(current)
    suites = []
    for activity in records:
        check()
        plan = activity.get('plan') or {}
        params = plan.get('parameters') or {}
        result = activity.get('result') or {}
        if params.get('id') != current['id'] or activity.get('status') != 'completed':
            continue
        if plan.get('action') == 'test_skill':
            if params.get('revision') != current['revision'] or result.get('passed') is not True:
                continue
            tests = result
        elif plan.get('action') in {'update_skill', 'adopt_skill'}:
            if result.get('revision') != current['revision'] or result.get('candidate_saved') is not True:
                continue
            tests = result.get('candidate_tests') or {}
        else:
            continue
        outcome = skill_outcome(plan, result, test_id=activity['id'])
        if (outcome.get('status') not in {'tests_passed', 'skill_saved_tested'} or
                tests.get('definition_sha256') != digest or not outcome.get('suite_id')):
            raise ValueError('A current-revision passing receipt has inconsistent source/test evidence; inspect it before editing.')
        suite_id = outcome['suite_id']
        cases, _ = resolve_test_cases(memory, {'id': current['id'], 'revision': current['revision'], 'from_test': suite_id}, check=check)
        if tests.get('cases_sha256') != cases_digest(cases) or len(tests.get('cases', [])) != len(cases):
            raise ValueError('A current-revision passing receipt has inconsistent suite evidence; inspect it before editing.')
        selected = {'from_test': suite_id, 'evidence_activity': activity['id'],
            'tested_revision': current['revision'], 'definition_sha256': digest,
            'case_count': len(cases), 'selection': 'largest_passed_current_revision'}
        suites.append((selected, cases))
    return suites


def automatic_regression_suite(memory, current, *, check=lambda: None):
    """Cover all retained passing current-source cases, without inventing tests.

    Reuse a single covering suite when possible. Otherwise select complementary
    saved roots for the existing grouped test runner. Bounds fail closed rather
    than silently dropping a previously demonstrated behavior.
    """
    suites = passing_regression_suites(memory, current, check=check)
    if not suites:
        return None
    known, expected_by_input = set(), {}
    keyed = []
    for metadata, cases in suites:
        keys = set()
        for case in cases:
            check()
            context = cases_digest([case['context']])
            expected = cases_digest([case['expected']])
            if context in expected_by_input and expected_by_input[context] != expected:
                raise ValueError('Known passing suites contain conflicting expectations for the same input; inspect the saved evidence before editing.')
            expected_by_input[context] = expected
            keys.add(cases_digest([case]))
        keyed.append((metadata, keys))
        known.update(keys)
    if len(known) > MAX_RESOLVED_TEST_CASES:
        raise ValueError(f'Known passing regressions exceed {MAX_RESOLVED_TEST_CASES} unique cases; candidate not saved. No cases were discarded.')
    covering = next((metadata for metadata, keys in keyed if keys == known), None)
    if covering:
        return covering
    selected, remaining = [], set(known)
    while remaining:
        check()
        best = max(keyed, key=lambda row: len(row[1] & remaining))
        selected.append(best[0])
        remaining -= best[1]
        if len(selected) > MAX_SAVED_SUITES:
            raise ValueError(f'Known passing regressions need consolidated saved suites (at most {MAX_SAVED_SUITES} roots per check). '
                             'Use test_skill from_tests to combine existing suites, then retry; candidate not saved and no cases were discarded.')
    return {'from_tests': [row['from_test'] for row in selected],
            'evidence_activities': [row['evidence_activity'] for row in selected],
            'tested_revision': current['revision'], 'definition_sha256': definition_digest(current),
            'case_count': len(known), 'selection': 'combined_passed_current_revision'}


def regression_coverage(memory, current, cases, *, check=lambda: None):
    """Compare selected examples with retained passing examples, not behavior.

    This reports examples only. The update guard decides whether the selected
    contract covers enough evidence to preserve the current saved skill.
    """
    check()
    try:
        suites = passing_regression_suites(memory, current, check=check)
    except ValueError:
        check()
        return {'status': 'unavailable', 'source_revision': current['revision']}
    selected = {cases_digest([case]) for case in cases}
    known, omitted_suites = set(), []
    for metadata, saved_cases in suites:
        check()
        keys = {cases_digest([case]) for case in saved_cases}
        known.update(keys)
        if keys - selected and metadata['from_test'] not in omitted_suites:
            omitted_suites.append(metadata['from_test'])
    return {'status': 'compared', 'source_revision': current['revision'],
        'definition_sha256': definition_digest(current), 'selected_cases_sha256': cases_digest(cases),
        'known_case_count': len(known), 'covered_case_count': len(known & selected),
        'omitted_case_count': len(known - selected), 'omitted_suite_count': len(omitted_suites),
        'omitted_suite_ids': omitted_suites[:8], 'suite_ids_truncated': len(omitted_suites) > 8}
