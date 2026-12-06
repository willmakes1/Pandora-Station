"""Bounded tests of pinned local skills; returned actions are data, never dispatched."""
import hashlib
import json
import time

from .local_skills import validate_skill_reference, validate_skill_steps
from .skill_sandbox import run_skill, SkillSandboxCancelled
from .tool_outcomes import is_test_id, skill_outcome
from .skill_test_limits import MAX_TEST_CASES, MAX_SAVED_SUITES, MAX_RESOLVED_TEST_CASES, MAX_SUITE_LOOKUPS


def _encoded(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError('Skill tests require finite JSON data.') from exc


def _output(value):
    if not isinstance(value, dict) or set(value) - {'text', 'actions'}:
        raise ValueError('Expected skill output has only text and actions.')
    text = value.get('text', '')
    if not isinstance(text, str) or len(text) > 4000 or '\0' in text:
        raise ValueError('Expected text must be a bounded string.')
    actions = value.get('actions', [])
    if not isinstance(actions, list) or len(actions) > 4:
        raise ValueError('Expected actions must be a list of at most four primitives.')
    if any(not isinstance(row, dict) or set(row) != {'action', 'parameters'} for row in actions):
        raise ValueError('Skill output actions must be complete {action, parameters} objects, not action-name strings.')
    return {'text': text, 'actions': validate_skill_steps(actions) if actions else []}


def validate_skill_test(params):
    if not isinstance(params, dict) or set(params) not in ({'id', 'revision', 'cases'}, {'id', 'revision', 'from_test'},
                                                         {'id', 'revision', 'from_tests'}):
        raise ValueError('test_skill requires id, revision and exactly one of cases, from_test or from_tests.')
    reference = validate_skill_reference({key: params[key] for key in ('id', 'revision')})
    if 'from_tests' in params:
        ids = params['from_tests']
        if (not isinstance(ids, list) or not 2 <= len(ids) <= MAX_SAVED_SUITES or
                any(not is_test_id(item) for item in ids) or len(set(ids)) != len(ids)):
            raise ValueError(f'from_tests requires 2 to {MAX_SAVED_SUITES} distinct saved test activity ids.')
        return reference | {'from_tests': list(ids)}
    if 'from_test' in params:
        if not is_test_id(params['from_test']):
            raise ValueError('from_test must be an existing 32-character lowercase activity id.')
        return reference | {'from_test': params['from_test']}
    if len(_encoded(params).encode('utf-8')) > 10_000:
        raise ValueError('Skill tests exceed the 10000-byte request limit.')
    cases = params['cases']
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_TEST_CASES:
        raise ValueError(f'Supply one to {MAX_TEST_CASES} skill test cases.')
    normalized = []
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or set(case) != {'context', 'expected'}:
            raise ValueError('Each test case requires exactly context and expected.')
        if not isinstance(case['context'], dict) or len(_encoded(case['context']).encode('utf-8')) > 3000:
            raise ValueError('Each test context must be a JSON object of at most 3000 bytes.')
        if not isinstance(case['expected'], dict) or not case['expected']:
            raise ValueError('State an expected text or actions value; an empty expectation is not a test.')
        try:
            expected = _output(case['expected'])
        except ValueError as exc:
            raise ValueError(f'cases[{index}].expected is invalid: {exc}') from exc
        normalized.append({'context': json.loads(json.dumps(case['context'], ensure_ascii=False, allow_nan=False)),
                           'expected': expected})
    return reference | {'cases': normalized}


def cases_digest(cases):
    # Object order can matter to utilities such as CSV converters. Preserve it.
    data = json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def _update_test_source(activity):
    """Expose a tested grouped update's original suite references, never new cases.

    Single-suite updates already preserve their original root. A grouped update
    needs its own durable activity as the union root for subsequent revisions.
    """
    plan = (activity or {}).get('plan') or {}
    params = plan.get('parameters') or {}
    result = (activity or {}).get('result') or {}
    if not isinstance(result, dict):
        return None
    automatic = result.get('automatic_test') or {}
    if not isinstance(automatic, dict):
        return None
    if (plan.get('action') not in {'update_skill', 'adopt_skill'}
            or type(params.get('expected_revision')) is not int or params['expected_revision'] < 1
            or automatic.get('selection') != 'combined_passed_current_revision'):
        return None
    if activity.get('status') != 'completed':
        raise ValueError('Grouped update test activity is not complete.')
    outcome = skill_outcome(plan, result, test_id=activity['id'])
    if outcome['status'] not in {'skill_saved_tested', 'candidate_tests_failed'}:
        raise ValueError('Grouped update test evidence is inconsistent.')
    return {'id': params['id'], 'revision': params['expected_revision'] + 1,
            'from_tests': list(automatic['from_tests'])}, result['candidate_tests']


def resolve_test_cases(memory, params, *, check=lambda: None):
    """Resolve a bounded suite DAG; preserve source cases and ordered provenance."""
    params = validate_skill_test(params)
    if 'cases' in params:
        return params['cases'], {}
    cache, active = {}, set()
    lookups = 0

    def merge(groups):
        combined, seen, expected_by_input = [], set(), {}
        for cases, _ in groups:
            for case in cases:
                check()
                key = cases_digest([case])
                context = cases_digest([case['context']])
                expected = cases_digest([case['expected']])
                if context in expected_by_input and expected_by_input[context] != expected:
                    raise ValueError('Saved suites have conflicting expectations for the same input; choose the intended contract separately.')
                expected_by_input[context] = expected
                if key in seen: continue
                seen.add(key); combined.append(case)
                if len(combined) > MAX_RESOLVED_TEST_CASES:
                    raise ValueError(f'Combined saved suites exceed {MAX_RESOLVED_TEST_CASES} unique cases; no cases were run or discarded.')
        return combined

    def read(identifier, depth=0):
        nonlocal lookups
        check()
        if identifier in active:
            raise ValueError('Saved test references contain a cycle.')
        if depth >= 16:
            raise ValueError('Too many saved test reference levels; use original suite activity ids.')
        if identifier in cache: return cache[identifier]
        lookups += 1
        if lookups > MAX_SUITE_LOOKUPS:
            raise ValueError('Saved test references exceed the bounded lookup budget.')
        active.add(identifier)
        activity = memory.get_activity(identifier)
        if activity is None and hasattr(memory, 'path'):
            from .expert_library import retained_skill_activity
            activity = retained_skill_activity(memory, identifier)
        plan = (activity or {}).get('plan') or {}
        from .skill_creation import creation_test_source
        creation = creation_test_source(activity) or _update_test_source(activity)
        if not activity or activity.get('status') != 'completed' or (plan.get('action') != 'test_skill' and creation is None):
            raise ValueError('The saved test activity is missing or did not complete.')
        source = validate_skill_test(creation[0] if creation else plan.get('parameters'))
        if source['id'] != params['id']:
            raise ValueError('The saved suite belongs to a different skill.')
        result = creation[1] if creation else activity.get('result')
        outcome = skill_outcome({'action':'test_skill','parameters':source} if creation else plan, result, test_id=identifier)
        if outcome['status'] not in {'tests_passed', 'tests_failed'}:
            raise ValueError('The saved test activity has inconsistent execution evidence.')
        if 'cases' in source:
            cases = source['cases']
            root = identifier
        elif 'from_test' in source:
            cases, root = read(source['from_test'], depth + 1)
            if result['source_test_id'] != root:
                raise ValueError('The saved suite provenance is inconsistent.')
        else:
            groups = [read(item, depth + 1) for item in source['from_tests']]
            if result['source_test_ids'] != [root for _, root in groups]:
                raise ValueError('The grouped saved suite provenance is inconsistent.')
            cases, root = merge(groups), identifier
        if 'cases_sha256' in result and result['cases_sha256'] != cases_digest(cases):
            raise ValueError('The saved suite fingerprint no longer matches its cases.')
        if len(result['cases']) != len(cases):
            raise ValueError('The saved suite case count no longer matches its evidence.')
        active.remove(identifier)
        cache[identifier] = (cases, root)
        return cases, root

    if 'from_test' in params:
        cases, root = read(params['from_test'])
        return cases, {'reused_test_id': params['from_test'], 'source_test_id': root}
    groups = [read(identifier) for identifier in params['from_tests']]
    return merge(groups), {'reused_test_ids': params['from_tests'], 'source_test_ids': [root for _, root in groups]}


def saved_test_reference(memory, identifier):
    """Bounded catalog metadata from an actual completed receipt, not model IDs."""
    if not is_test_id(identifier):
        raise ValueError('Invalid saved test activity id.')
    activity = memory.get_activity(identifier)
    if activity is None and hasattr(memory, 'path'):
        from .expert_library import retained_skill_activity
        activity = retained_skill_activity(memory, identifier)
    from .skill_creation import creation_test_source
    creation = creation_test_source(activity) or _update_test_source(activity)
    if not activity or ((activity.get('plan') or {}).get('action') != 'test_skill' and creation is None):
        raise ValueError('No saved test activity at this id.')
    source = validate_skill_test(creation[0] if creation else activity['plan']['parameters'])
    cases, evidence = resolve_test_cases(memory, {'id': source['id'], 'revision': source['revision'], 'from_test': identifier})
    root = memory.get_activity(evidence['source_test_id'])
    if root is None and hasattr(memory, 'path'):
        from .expert_library import retained_skill_activity
        root = retained_skill_activity(memory, evidence['source_test_id'])
    root_creation = creation_test_source(root) or _update_test_source(root)
    return {'id': evidence['source_test_id'], 'skill_id': source['id'],
            'tested_revision': (root_creation[0] if root_creation else root['plan']['parameters'])['revision'], 'case_count': len(cases)}


def _evidence(value):
    encoded = _encoded(value)
    metadata = {'sha256': hashlib.sha256(encoded.encode('utf-8')).hexdigest(), 'characters': len(encoded)}
    return metadata | ({'value': value} if len(encoded) <= 1200 else {'excerpt': encoded[:1200], 'truncated': True})


def _bounded_test_receipt(result):
    """Leave room inside the activity's 20000-character result envelope.

    Keep original evidence hashes and sizes. Large values become explicitly
    marked excerpts, just as with the existing per-value evidence limit.
    Comparisons always use complete outputs before this storage reduction.
    """
    for limit in (600, 300, 150, 75, 0):
        if len(json.dumps(result, ensure_ascii=False, allow_nan=False)) <= 18000:
            return result
        for row in result['cases']:
            for field in ('input', 'expected', 'actual'):
                evidence = row.get(field)
                if not isinstance(evidence, dict): continue
                encoded = _encoded(evidence['value']) if 'value' in evidence else evidence.get('excerpt', '')
                if len(encoded) > limit:
                    evidence.pop('value', None)
                    evidence.update(excerpt=encoded[:limit], truncated=True)
    if len(json.dumps(result, ensure_ascii=False, allow_nan=False)) > 18000:
        raise ValueError('Skill-test receipt cannot fit its bounded activity envelope.')
    return result


def test_saved_skill(memory, params, *, cancel=None, authorize=None):
    params = validate_skill_test(params)
    started = time.perf_counter()
    def check():
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Skill testing interrupted.')
        if authorize is not None: authorize()
    check()
    cases, suite = resolve_test_cases(memory, params, check=check)
    rows = []
    definition = None
    for number, case in enumerate(cases, 1):
        if cancel is not None and cancel.is_set():
            raise SkillSandboxCancelled('Skill testing interrupted.')
        if authorize is not None: authorize()
        # Recheck enabled state on every case; execute only the pinned revision.
        definition = memory.resolve_skill(params['id'], params['revision'])
        row = {'case': number, 'input': _evidence(case['context']), 'expected': _evidence(case['expected'])}
        try:
            output = (run_skill(definition['code'], case['context'], cancel=cancel)
                      if definition['kind'] == 'javascript' else {'actions': definition['steps']})
            actual = _output(output)
            row.update(passed=actual == case['expected'], actual=_evidence(actual))
        except SkillSandboxCancelled:
            raise
        except (ValueError, RuntimeError) as exc:
            row.update(passed=False, error=str(exc)[:600])
        if authorize is not None: authorize()
        rows.append(row)
    if cancel is not None and cancel.is_set():
        raise SkillSandboxCancelled('Skill testing interrupted.')
    return _bounded_test_receipt({'skill_id': params['id'], 'revision': params['revision'], **suite, 'cases_sha256': cases_digest(cases),
            'definition_sha256': _evidence({key: definition[key] for key in ('id', 'revision', 'kind', 'code', 'steps') if key in definition})['sha256'],
            'passed': all(row['passed'] for row in rows), 'cases': rows,
            'seconds': time.perf_counter() - started, 'actions_executed': 0,
            'test_scope': 'Exact output comparisons in the bounded JS VM; workflows compare planned actions only.',
            'limitation': 'Passing supplied examples is not independent review or proof of general correctness.'})
