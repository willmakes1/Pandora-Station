"""Read a skill with bounded original evidence; never infer, test or install it."""
from copy import deepcopy
import json

from .automatic_skill_tests import definition_digest
from .consultation_assessment import activity_evidence_sha256
from .expert_consultation import advice_frame
from .expert_evidence import saved_test_evidence
from .local_skills import validate_skill_reference

SOURCE = 'pandora.own_memory.skill_evidence'
MAX_RELATED_CHARS = 3500


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


def saved_skill_tests(memory, definition):
    """Read bounded test evidence, without expert-job scans or execution."""
    params = {'id': definition['id'], 'revision': definition['revision']}
    evidence = {'source': SOURCE, 'skill_id': params['id'], 'read_revision': params['revision'],
        'tests_executed_now': False, 'history_complete': False,
        'test_selection': 'latest matching saved-source test in 16 candidates, else latest test or guarded candidate',
        'test_status': 'no_matching_test_in_recent_window'}
    from .memory import _rows
    with memory._operation() as conn:
        rows = _rows(conn, "MATCH (a:Activity) WHERE a.status='completed' AND a.payload CONTAINS $skill "
            "AND (a.payload CONTAINS $test OR a.payload CONTAINS $edit OR a.payload CONTAINS $adopt) "
            "RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 17",
            {'skill': '"id": ' + json.dumps(params['id']), 'test': '"action": "test_skill"',
             'edit': '"action": "update_skill"', 'adopt': '"action": "adopt_skill"'})
    candidates = []
    for row in rows[:16]:
        activity = json.loads(row['payload']); plan = activity.get('plan') or {}
        if (plan.get('parameters') or {}).get('id') != params['id']: continue
        if (plan.get('action') == 'test_skill' or plan.get('action') in {'update_skill', 'adopt_skill'}
                and isinstance((activity.get('result') or {}).get('candidate_tests'), dict)):
            candidates.append(activity)
    evidence['test_candidate_window_has_more'] = len(rows) > 16
    if candidates:
        digest = definition_digest(definition)
        def tests_for(activity):
            result = activity.get('result') or {}
            return result if activity['plan']['action'] == 'test_skill' else result.get('candidate_tests') or {}
        def matches(activity):
            tests = tests_for(activity)
            return ((activity.get('result') or {}).get('candidate_saved') is not False
                    and tests.get('revision') == params['revision'] and tests.get('definition_sha256') == digest)
        activity = next((a for a in candidates if matches(a)), candidates[0])
        frame = saved_test_evidence(activity, {'activity_evidence_sha256': activity_evidence_sha256(activity),
            'scope': 'historical_saved_test_comparisons'}, memory=memory)
        frame['matches_read_source'] = frame.get('test_subject') != 'rejected_candidate' and matches(activity)
        frame['matches_current_revision'] = (frame.get('test_subject') != 'rejected_candidate'
            and frame.get('tested_revision') == definition.get('current_revision'))
        evidence.update(test_status=frame['status'], saved_test=frame)
    return evidence


def skill_test_summary(memory, definition):
    """Compact, independent verification metadata for skill discovery."""
    evidence = saved_skill_tests(memory, definition)
    frame = evidence.get('saved_test') or {}
    result = {'status': 'unknown', 'tests_executed_now': False, 'history_complete': False,
        'evidence_status': evidence['test_status'],
        'candidate_limit': 16, 'candidate_window_has_more': evidence['test_candidate_window_has_more']}
    if not frame:
        result['unknown_reason'] = 'No matching test found in this bounded window; lifetime test history is unknown.'
        return result
    result['read'] = {'action': 'read_self', 'parameters': {'section': 'skill_tests', 'id': frame['activity_id']}}
    if frame.get('status') not in {'complete', 'partial'}:
        result['unknown_reason'] = 'A saved test exists, but its evidence could not be validated. Do not infer that no tests ran.'
        return result
    result.update({key: frame[key] for key in ('tested_revision', 'tests_total', 'tests_passed',
        'matches_read_source', 'matches_current_revision', 'test_subject')})
    if frame['matches_read_source'] and frame['matches_current_revision']:
        result['status'] = 'passed_current_source' if frame['tests_passed'] == frame['tests_total'] else 'failed_current_source'
    else:
        result['status'] = 'other_source_or_revision'
    if frame['test_subject'] == 'rejected_candidate':
        result['status'] = 'rejected_candidate_only'
    return result


def inspect_skill(memory, params):
    params = validate_skill_reference(params)
    definition = memory.get_skill(params['id'], params['revision'])
    if definition is None: raise ValueError('The requested skill revision does not exist.')
    evidence = saved_skill_tests(memory, definition)
    evidence.update(expert_selection='latest matching consultation only; not all expert reviews',
        expert_status='no_matching_consultation_in_bounded_history')
    # Existing table bounds cap this read at64jobs. Association uses typed
    # captured skill identity, never a model-generated goal or prose match.
    for job in memory.list_code_proposals(full=True):
        if job.get('kind') != 'consultation': continue
        assessment = (job.get('source') or {}).get('self_assessment') or {}
        if not isinstance(assessment, dict): continue
        work = assessment.get('recent_work') or {}
        if not isinstance(work, dict): continue
        records = work.get('records', [])
        if not isinstance(records, list): continue
        matching = [r.get('outcome') or {} for r in records[:3] if isinstance(r, dict)
                    and isinstance(r.get('outcome'), dict) and r['outcome'].get('skill_id') == params['id']]
        if not matching: continue
        frame = advice_frame(job)
        evidence['expert_job_read'] = {'action': 'read_self', 'parameters': {'section': 'code_jobs', 'id': job['id']}}
        evidence['expert_status'] = 'advice_unavailable' if frame is None else 'advice_omitted_for_budget'
        if frame is not None:
            frame = dict(frame, captured_skill_revisions=sorted({r['revision'] for r in matching if type(r.get('revision')) is int}))
            candidate = dict(evidence, consultation_advice=frame, expert_status='unverified_advice_included')
            if _size(candidate) <= MAX_RELATED_CHARS: evidence = candidate
        break
    if _size(evidence) > MAX_RELATED_CHARS:
        evidence.pop('saved_test', None)
        evidence['test_status'] = 'evidence_omitted_for_budget'
    return dict(definition, related_evidence=evidence)


def related_evidence_metadata(observed, *, visible_complete):
    evidence = observed.get('related_evidence')
    if (not isinstance(evidence, dict) or evidence.get('source') != SOURCE
            or evidence.get('skill_id') != observed.get('id') or evidence.get('read_revision') != observed.get('revision')
            or evidence.get('tests_executed_now') is not False or evidence.get('history_complete') is not False):
        return None
    result = {'scope': 'skill_source_with_related_evidence', 'history_complete': False,
              'test_results_included': False, 'expert_advice_included': False}
    frame = evidence.get('saved_test') or {}
    if (isinstance(frame, dict) and frame.get('status') in {'complete', 'partial'} and frame.get('skill_id') == observed['id']
            and type(frame.get('tests_total')) is int and type(frame.get('tests_passed')) is int
            and 0 <= frame['tests_passed'] <= frame['tests_total']
            and type(frame.get('tested_revision')) is int and type(frame.get('cases_complete')) is bool
            and isinstance(frame.get('activity_id'), str)
            and type(frame.get('matches_read_source')) is bool and type(frame.get('matches_current_revision')) is bool):
        result.update(test_results_included=visible_complete is True,
            saved_test={key: deepcopy(frame[key]) for key in ('activity_id', 'tested_revision', 'tests_total', 'tests_passed',
                'matches_read_source', 'matches_current_revision', 'cases_complete')})
        if frame.get('test_subject') in {'installed_revision', 'saved_candidate', 'rejected_candidate'}:
            result['saved_test']['test_subject'] = frame['test_subject']
        if type(frame.get('candidate_saved')) is bool: result['saved_test']['candidate_saved'] = frame['candidate_saved']
    advice = evidence.get('consultation_advice') or {}
    if isinstance(advice, dict) and advice.get('advice_complete') is True and advice.get('advice_verified') is False:
        result['expert_advice_included'] = visible_complete is True
        result['expert_advice_verified'] = False
    return result
