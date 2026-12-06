"""One bounded original test observation alongside saved expert advice.

No model calls, test execution, arbitrary queries or writes. Saved suites use
the existing bounded resolver and retain their original cases and provenance.
Old consultations without a material-record pin are explicitly unpinned.
"""
from copy import deepcopy
import hashlib
import json

from .consultation_assessment import activity_evidence_sha256
from .expert_consultation import consultation_sources
from .skill_testing import _encoded, validate_skill_test, cases_digest, resolve_test_cases
from .tool_outcomes import skill_outcome
from .skill_test_limits import MAX_TEST_CASES, MAX_RESOLVED_TEST_CASES

MAX_EVIDENCE_CHARS = 1600


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


def _value(evidence, *, expected=None, compare=False):
    if not isinstance(evidence, dict): raise ValueError('Missing evidence envelope.')
    if set(evidence) == {'sha256', 'characters', 'excerpt', 'truncated'} and evidence['truncated'] is True:
        return None, False  # Never silently promote a saved excerpt to a full value.
    if set(evidence) != {'sha256', 'characters', 'value'}: raise ValueError('Invalid evidence envelope.')
    encoded = _encoded(evidence['value'])
    if (type(evidence['characters']) is not int or len(encoded) != evidence['characters']
            or hashlib.sha256(encoded.encode('utf-8')).hexdigest() != evidence['sha256']
            or compare and encoded != _encoded(expected)):
        raise ValueError('Saved value differs from its fingerprint or requested case.')
    return deepcopy(evidence['value']), True


def consultation_evidence(memory, row):
    references = consultation_sources(row)
    if references is None: return None
    assessment = row['source'].get('self_assessment') or {}
    if not isinstance(assessment, dict): return None
    work = assessment.get('recent_work') or {}
    if not isinstance(work, dict): return None
    records = work.get('records', [])
    if not isinstance(records, list): return None
    candidates = [record for record in records[:3] if isinstance(record, dict)
                  and (record.get('action') == 'test_skill' or record.get('action') in {'update_skill', 'adopt_skill'}
                       and (record.get('outcome') or {}).get('status') in {'skill_saved_tested', 'candidate_tests_failed'})
                  and any(read['parameters'] == {'section': 'skill_tests', 'id': record.get('id')}
                          for read in references['reads'])]
    if not candidates: return None
    record = candidates[0]
    frame = {'job_id': row['id'], 'activity_id': record['id'],
             'source_sha256': row['source_sha256'], 'scope': 'historical_saved_test_comparisons',
             'selection': 'latest referenced test/candidate; failing cases first; at most 2 cases',
             'status': 'unavailable', 'snapshot_match': 'not_checked', 'tests_executed_now': False,
             'test_case_values_included': False, 'cases_complete': False, 'cases': []}
    activity = memory.get_activity(record['id'])  # Outside the job lock; referenced suites resolve below.
    if activity is None:
        return dict(frame, status='missing')
    try:
        if activity.get('id') != record['id']: return dict(frame, status='inconsistent')
        digest = activity_evidence_sha256(activity)
        frame['activity_evidence_sha256'] = digest
        pin = record.get('activity_evidence_sha256')
        if pin is not None and pin != digest:
            return dict(frame, status='changed', snapshot_match='mismatch')
        frame['snapshot_match'] = 'matched' if pin is not None else 'unpinned_current_record'
        return saved_test_evidence(activity, frame, memory=memory)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        return dict(frame, status='inconsistent', cases=[], cases_complete=False, test_case_values_included=False)


def saved_test_evidence(activity, metadata=None, *, memory=None):
    frame = dict(metadata or {}, status='unavailable', tests_executed_now=False,
                 test_case_values_included=False, cases_complete=False, cases=[])
    frame.setdefault('activity_id', activity.get('id'))
    try:
        plan = activity.get('plan') or {}
        if activity.get('status') != 'completed':
            return frame
        result = activity.get('result')
        if plan.get('action') in {'update_skill', 'adopt_skill'}:
            candidate = skill_outcome(plan, result, test_id=activity['id'])
            if candidate.get('status') not in {'skill_saved_tested', 'candidate_tests_failed'}:
                return dict(frame, status='inconsistent')
            frame.update(test_subject='saved_candidate' if candidate['candidate_saved'] else 'rejected_candidate',
                         candidate_saved=candidate['candidate_saved'])
            result = result['candidate_tests']
            # Validation-only projection of the real guarded receipt. It is
            # never persisted, executed or mistaken for a standalone activity.
            from .skill_creation import creation_test_source
            creation = creation_test_source(activity)
            plan = {'action': 'test_skill', 'parameters': creation[0] if creation else {'id': candidate['skill_id'],
                'revision': candidate['candidate_revision'], 'from_test': result['reused_test_id']}}
        elif plan.get('action') == 'test_skill':
            frame['test_subject'] = 'installed_revision'
        else: return frame
        params = validate_skill_test(plan.get('parameters'))
        outcome = skill_outcome(plan, result, test_id=activity['id'])
        if outcome['status'] not in {'tests_passed', 'tests_failed'}:
            return dict(frame, status='inconsistent')
        if 'cases' in params:
            requested_cases, lineage = params['cases'], {}
        elif memory is None:
            return dict(frame, status='saved_suite_reference_not_expanded')
        else:
            try: requested_cases, lineage = resolve_test_cases(memory, params)
            except (ValueError, TypeError, KeyError): return dict(frame, status='saved_suite_unavailable')
        if (result.get('cases_sha256') != cases_digest(requested_cases)
                or len(result['cases']) != len(requested_cases)
                or any(result.get(key) != value for key, value in lineage.items())):
            return dict(frame, status='inconsistent')
        frame.update(skill_id=params['id'], tested_revision=params['revision'],
                     tests_total=outcome['tests_total'], tests_passed=outcome['tests_passed'],
                     suite_source='saved_reference' if lineage else 'explicit_cases')
        cases = []
        for number, (saved, requested) in enumerate(zip(result['cases'], requested_cases), 1):
            if type(saved.get('case')) is not int or saved['case'] != number:
                raise ValueError('Inconsistent case numbering.')
            value = {'case': number, 'passed': saved['passed']}
            for field, expected in (('input', requested['context']), ('expected', requested['expected']), ('actual', None)):
                if field == 'actual' and field not in saved:
                    if not isinstance(saved.get('error'), str) or saved['passed']:
                        raise ValueError('Missing actual output or error evidence.')
                    continue
                content, complete = _value(saved[field], expected=expected, compare=field != 'actual')
                if complete: value[field] = content
            value['values_complete'] = all(field in value for field in ('input', 'expected', 'actual'))
            if value['values_complete'] and value['passed'] != (value['actual'] == value['expected']):
                raise ValueError('Saved comparison is inconsistent.')
            cases.append(value)
        for case in sorted(cases, key=lambda case: (case['passed'], case['case']))[:2]:
            candidate = dict(frame, cases=frame['cases'] + [case])
            # Keep room for final status flags without ever cutting a JSON value.
            if _size(candidate) <= MAX_EVIDENCE_CHARS - 50: frame['cases'].append(case)
        frame['test_case_values_included'] = any(case['values_complete'] for case in frame['cases'])
        frame['cases_complete'] = len(frame['cases']) == len(cases) and all(case['values_complete'] for case in frame['cases'])
        frame['status'] = 'complete' if frame['cases_complete'] else 'partial'
        return frame
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        return dict(frame, status='inconsistent', cases=[], cases_complete=False, test_case_values_included=False)


def evidence_outcome(frame, job_id, source_sha256, *, visible_complete):
    """Only fixed metadata enters the selector, never case text or instructions."""
    if (not isinstance(frame, dict) or frame.get('job_id') != job_id
            or frame.get('source_sha256') != source_sha256
            or frame.get('scope') != 'historical_saved_test_comparisons'
            or frame.get('tests_executed_now') is not False
            or frame.get('status') not in {'complete', 'partial', 'missing', 'changed', 'inconsistent', 'unavailable', 'saved_suite_reference_not_expanded', 'saved_suite_unavailable'}
            or frame.get('snapshot_match') not in {'not_checked', 'matched', 'mismatch', 'unpinned_current_record'}
            or type(frame.get('cases_complete')) is not bool
            or type(frame.get('test_case_values_included')) is not bool
            or not isinstance(frame.get('cases'), list) or len(frame['cases']) > 2):
        return None
    from .tool_outcomes import is_test_id
    if not is_test_id(frame.get('activity_id')): return None
    cases = frame['cases']
    if frame['status'] not in {'complete', 'partial'}:
        if cases or frame['cases_complete'] or frame['test_case_values_included']: return None
    else:
        maximum = MAX_RESOLVED_TEST_CASES if frame.get('suite_source') == 'saved_reference' else MAX_TEST_CASES
        if (type(frame.get('tests_total')) is not int or not 1 <= frame['tests_total'] <= maximum
                or type(frame.get('tests_passed')) is not int or not 0 <= frame['tests_passed'] <= frame['tests_total']):
            return None
        for case in cases:
            if (not isinstance(case, dict) or type(case.get('case')) is not int
                    or not 1 <= case['case'] <= frame['tests_total'] or type(case.get('passed')) is not bool
                    or type(case.get('values_complete')) is not bool
                    or case['values_complete'] != all(key in case for key in ('input', 'expected', 'actual'))):
                return None
        complete = len(cases) == frame['tests_total'] and all(case['values_complete'] for case in cases)
        if (len({case['case'] for case in cases}) != len(cases)
                or frame['cases_complete'] != complete or (frame['status'] == 'complete') != complete
                or frame['test_case_values_included'] != any(case['values_complete'] for case in cases)):
            return None
    return {'test_evidence_status': frame['status'], 'test_evidence_snapshot_match': frame['snapshot_match'],
            **({'test_subject': frame['test_subject']} if frame.get('test_subject') in {'installed_revision', 'saved_candidate', 'rejected_candidate'} else {}),
            'test_activity_id': frame['activity_id'], 'tests_executed_now': False,
            'test_case_values_included': visible_complete and frame['test_case_values_included'],
            'test_cases_complete': visible_complete and frame['cases_complete'],
            'test_cases_shown': len(frame['cases']) if visible_complete else 0}
