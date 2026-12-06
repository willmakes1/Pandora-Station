"""Read current skill presence separately from a proposal's historical flags."""
import hashlib
import json
import re
from .local_skills import MAX_CODE_CHARS


def _hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def current_installation(memory, row):
    """One graph lock covers the fresh job and current skill; never run code."""
    from .coding_proposals import public_code_job, _read_job, validate_job_observation
    from .memory import _rows
    from .owned_trash import is_trashed
    from .self_inspection import _json
    if not isinstance(row, dict) or row.get('status') != 'ready' or row.get('kind', 'proposal') not in {'creation', 'proposal'}:
        return None
    job = {key: row.get(key) for key in ('id', 'skill_id', 'source_revision', 'status')}
    if row.get('kind') == 'creation': job['kind'] = 'creation'
    try: validate_job_observation(job)
    except (ValueError, TypeError): return None
    code = row.get('code')
    if (row.get('syntax_checked') is not True or not isinstance(code, str) or not code.strip()
            or len(code) > MAX_CODE_CHARS or row.get('code_sha256') != _hash(code)):
        return None
    public = public_code_job(row, full=True)
    result = {'proposal_id': row['id'], 'skill_id': row['skill_id'], 'source_revision': row['source_revision'],
        'job_record_sha256': _hash(_json(public)), 'candidate_code_sha256': _hash(code),
        'scope': 'current_skill_head', 'tests_checked': False, 'adoption_history_checked': False}
    with memory._operation() as conn:
        fresh = _read_job(conn, row['id'])
        if fresh is None or public_code_job(fresh, full=True) != public:
            return dict(result, status='unavailable', reason='job_changed')
        if is_trashed(conn, 'skill', row['skill_id']):
            return dict(result, status='removed')
        heads = _rows(conn, 'MATCH (s:LocalSkill {id:$id}) RETURN s.current_revision AS revision,s.enabled AS enabled',
                      {'id': row['skill_id']})
        if not heads: return dict(result, status='not_installed')
        head = heads[0]
        if type(head['revision']) is not int or head['revision'] < 1 or type(head['enabled']) is not bool:
            return dict(result, status='unavailable', reason='invalid_head')
        revisions = _rows(conn, 'MATCH (r:LocalSkillRevision {id:$id}) RETURN r.kind AS kind,r.definition_json AS definition',
                          {'id': row['skill_id'] + ':' + str(head['revision'])})
        if len(revisions) != 1: return dict(result, status='unavailable', reason='invalid_head')
        revision = revisions[0]
        try: definition = json.loads(revision['definition'])
        except (ValueError, TypeError): return dict(result, status='unavailable', reason='invalid_head')
        kind = revision['kind']
        if (kind not in {'javascript', 'workflow'} or not isinstance(definition, dict)
                or definition.get('id') != row['skill_id'] or definition.get('enabled') is not head['enabled']
                or (kind == 'javascript' and not isinstance(definition.get('code'), str))):
            return dict(result, status='unavailable', reason='invalid_head')
        code_hash = _hash(definition['code']) if kind == 'javascript' else None
        return dict(result, status='installed', revision=head['revision'], enabled=head['enabled'], kind=kind,
                    current_code_sha256=code_hash, code_matches_proposal=code_hash == result['candidate_code_sha256'])


def installation_outcome(value, job, record_hash):
    """Only bounded, identity-bound host metadata may enter a tool receipt."""
    fields = {'proposal_id', 'skill_id', 'source_revision', 'job_record_sha256', 'candidate_code_sha256',
              'scope', 'tests_checked', 'adoption_history_checked', 'status'}
    if (not isinstance(value, dict) or not isinstance(job, dict) or job.get('status') != 'ready'
            or not isinstance(value.get('status'), str)): return None
    if value.get('status') == 'installed':
        fields |= {'revision', 'enabled', 'kind', 'current_code_sha256', 'code_matches_proposal'}
    elif value.get('status') == 'unavailable': fields |= {'reason'}
    elif value.get('status') not in {'not_installed', 'removed'}: return None
    if set(value) != fields: return None
    if (value['proposal_id'] != job.get('id') or value['skill_id'] != job.get('skill_id')
            or type(value['source_revision']) is not int or value['source_revision'] != job.get('source_revision')
            or value['job_record_sha256'] != record_hash or value['scope'] != 'current_skill_head'
            or value['tests_checked'] is not False or value['adoption_history_checked'] is not False): return None
    for key in ('job_record_sha256', 'candidate_code_sha256'):
        if not isinstance(value[key], str) or not re.fullmatch(r'[a-f0-9]{64}', value[key]): return None
    if value['status'] == 'unavailable' and value['reason'] not in ('job_changed', 'invalid_head'): return None
    if value['status'] == 'installed':
        kind, digest = value['kind'], value['current_code_sha256']
        if (type(value['revision']) is not int or value['revision'] < 1 or type(value['enabled']) is not bool
                or type(value['code_matches_proposal']) is not bool): return None
        if kind == 'javascript':
            if not isinstance(digest, str) or not re.fullmatch(r'[a-f0-9]{64}', digest): return None
        elif kind != 'workflow' or digest is not None: return None
        if value['code_matches_proposal'] is not (digest == value['candidate_code_sha256']): return None
    return dict(value)


def current_skill_tests(memory, row, installation):
    """Reuse saved evidence, then recheck the job/head; never execute a test."""
    if not installation or installation.get('status') != 'installed': return None
    from .skill_inspection import skill_test_summary
    definition = memory.get_skill(installation['skill_id'], installation['revision'])
    if (not definition or definition.get('revision') != installation['revision']
            or definition.get('current_revision') != installation['revision']): return None
    try: summary = skill_test_summary(memory, definition)
    except (ValueError, TypeError, KeyError): return None
    # Each reader owns its own graph operation. Never nest MemoryStore calls.
    if current_installation(memory, row) != installation: return None
    value = {'scope': 'saved_tests_for_current_skill_head',
        'proposal_id': installation['proposal_id'], 'skill_id': installation['skill_id'],
        'revision': installation['revision'], 'job_record_sha256': installation['job_record_sha256'],
        'current_code_sha256': installation['current_code_sha256'],
        'status': summary['status'], 'tests_executed_now': False, 'history_complete': False,
        'candidate_limit': 16, 'candidate_window_has_more': summary['candidate_window_has_more']}
    for key in ('read', 'tested_revision', 'tests_total', 'tests_passed',
                'matches_read_source', 'matches_current_revision', 'test_subject'):
        if key in summary: value[key] = summary[key]
    return skill_tests_outcome(value, installation)


def skill_tests_outcome(value, installation):
    """Validate fixed metadata bound to the already validated installation."""
    if not isinstance(value, dict) or not installation or installation.get('status') != 'installed': return None
    fields = {'scope', 'proposal_id', 'skill_id', 'revision', 'job_record_sha256', 'current_code_sha256',
              'status', 'tests_executed_now', 'history_complete', 'candidate_limit', 'candidate_window_has_more'}
    if (value.get('scope') != 'saved_tests_for_current_skill_head' or value.get('tests_executed_now') is not False
            or value.get('history_complete') is not False or type(value.get('candidate_limit')) is not int
            or value['candidate_limit'] != 16 or type(value.get('candidate_window_has_more')) is not bool
            or type(value.get('revision')) is not int): return None
    if any(value.get(key) != installation[key] for key in
           ('proposal_id', 'skill_id', 'revision', 'job_record_sha256', 'current_code_sha256')): return None
    if 'read' in value:
        from .tool_outcomes import is_test_id
        read = value['read']
        if (not isinstance(read, dict) or set(read) != {'action', 'parameters'} or read['action'] != 'read_self'
                or not isinstance(read['parameters'], dict) or set(read['parameters']) != {'section', 'id'}
                or read['parameters']['section'] != 'skill_tests' or not is_test_id(read['parameters']['id'])): return None
        fields.add('read')
    if value.get('status') != 'unknown':
        from .skill_test_limits import MAX_RESOLVED_TEST_CASES
        fields |= {'tested_revision', 'tests_total', 'tests_passed', 'matches_read_source', 'matches_current_revision', 'test_subject'}
        if (not fields <= value.keys() or 'read' not in value or type(value['tested_revision']) is not int
                or value['tested_revision'] < 1 or type(value['tests_total']) is not int
                or type(value['tests_passed']) is not int or not 0 <= value['tests_passed'] <= value['tests_total'] <= MAX_RESOLVED_TEST_CASES
                or value['tests_total'] < 1 or type(value['matches_read_source']) is not bool
                or type(value['matches_current_revision']) is not bool
                or not isinstance(value['test_subject'], str)
                or value['test_subject'] not in {'installed_revision', 'saved_candidate', 'rejected_candidate'}): return None
        rejected = value['test_subject'] == 'rejected_candidate'
        if value['matches_current_revision'] is not (not rejected and value['tested_revision'] == value['revision']): return None
        if rejected and value['matches_read_source']: return None
        if value['matches_read_source'] and not value['matches_current_revision']: return None
        expected = ('rejected_candidate_only' if rejected else
            ('passed_current_source' if value['tests_passed'] == value['tests_total'] else 'failed_current_source')
            if value['matches_read_source'] and value['matches_current_revision'] else 'other_source_or_revision')
        if value['status'] != expected: return None
    if set(value) != fields: return None
    from copy import deepcopy
    return deepcopy(value)


def installation_report(value, saved_tests=None):
    """Report a validated snapshot without implying tests or adoption causality."""
    status = value['status']
    if status == 'unavailable': return 'The current installation could not be verified; inspect the skill again.'
    if status == 'not_installed': return 'The proposal is ready; ' + value['skill_id'] + ' is not currently installed.'
    if status == 'removed': return value['skill_id'] + ' is currently removed; the proposal remains a historical draft.'
    label = value['skill_id'] + ' revision ' + str(value['revision'])
    state = 'enabled' if value['enabled'] else 'disabled'
    match = 'matches' if value['code_matches_proposal'] else 'differs from'
    report = label + ' is installed and ' + state + '; its code ' + match + ' this proposal.'
    if not saved_tests: return report + ' This check did not verify tests or how it was installed.'
    status = saved_tests['status']
    if status in {'passed_current_source', 'failed_current_source'}:
        report += ' Saved tests for this revision: ' + str(saved_tests['tests_passed']) + '/' + str(saved_tests['tests_total']) + ' passed.'
    elif status == 'rejected_candidate_only': report += ' The saved test found concerns a rejected candidate, not this installed revision.'
    elif status == 'other_source_or_revision': report += ' The saved test found concerns other code or another revision.'
    else: report += ' No validated matching test was found in the recent bounded window; lifetime test history is unknown.'
    return report + ' No tests ran now; adoption provenance was not checked.'
