"""Durable contracts for the bounded repair worker; no model/code execution here.

Capture the exact enabled source and original suite before queuing. These host
APIs do not grant permissions or install anything. A worker must enforce live
policy, storage reservation, cancellation and guarded commits independently.
"""
from copy import deepcopy
import json
import re
import time
import uuid

from .coding_proposals import _digest, _encoded, source_definition, proposal_prompt, validate_code_assist
from .skill_testing import validate_skill_test, resolve_test_cases, cases_digest

SKILL_REPAIR_SCHEMA = (
    'CREATE NODE TABLE IF NOT EXISTS SkillRepair(id STRING,status STRING,payload STRING,created_epoch DOUBLE,updated_epoch DOUBLE,PRIMARY KEY(id))',
)
ACTIVE = frozenset({'queued', 'coding', 'testing', 'prepared'})
TERMINAL = frozenset({'completed', 'rejected', 'failed', 'cancelled', 'interrupted'})
CAPACITY, MAX_RECORDS = 2, 64


def validate_repair_id(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r'repair-[a-f0-9]{24}', identifier):
        raise ValueError('Use an observed repair- identifier.')
    return identifier


def validate_repair_request(params):
    if not isinstance(params, dict) or set(params) != {'id', 'revision', 'goal', 'from_test'}:
        raise ValueError('A repair requires id, revision, goal and an original from_test suite.')
    request = validate_code_assist({'operation': 'request', **{k: params[k] for k in ('id', 'revision', 'goal')}})
    suite = validate_skill_test({k: params[k] for k in ('id', 'revision', 'from_test')})
    return {k: request[k] for k in ('id', 'revision', 'goal')} | {'from_test': suite['from_test']}


def validate_repair_action(params):
    if not isinstance(params, dict): raise ValueError('Repair requires an operation object.')
    operation = params.get('operation')
    if operation == 'request':
        return {'operation': operation, **validate_repair_request({k:v for k,v in params.items() if k != 'operation'})}
    if operation in {'status', 'inspect', 'cancel', 'delete'}:
        allowed = {'operation', 'id'}
        if operation == 'inspect': allowed.add('offset')
        if not {'operation', 'id'} <= set(params) or set(params) - allowed:
            raise ValueError('Repair inspection/cancellation/deletion needs its exact ID.')
        result = {'operation': operation, 'id': validate_repair_id(params['id'])}
        if operation == 'inspect':
            offset = params.get('offset', 0)
            if type(offset) is not int or not 0 <= offset <= 1_000_000: raise ValueError('Invalid repair page offset.')
            result['offset'] = offset
        return result
    raise ValueError('Choose request, status, inspect, cancel or delete for repair_skill.')


def public_repair(row):
    value = deepcopy(row)
    value.pop('run_token', None)
    # A queued or interrupted workflow is not evidence of a successful save.
    value['read_hint'] = 'Inspect this repair record and its original request Activity for actual stage and test/save evidence.'
    return value


def repair_observation(memory, row):
    """Small actual status; historical completion is separate from current head."""
    value = {k:row[k] for k in ('id', 'status', 'skill_id', 'source_revision', 'save_status')}
    if row.get('saved_revision') is not None:
        value['saved_revision'] = row['saved_revision']
        current = memory.get_skill(row['skill_id'])
        value['current_matches_saved'] = bool(current and current['revision'] == row['saved_revision'] and current['current_enabled'])
    outcome = row.get('outcome') or {}
    for key in ('tests_passed', 'tests_total'):
        if type(outcome.get(key)) is int: value[key] = outcome[key]
    if row.get('reason'): value['reason'] = row['reason'][:480]
    return value


def repair_tool_outcome(call, observed):
    """Fixed receipt fields only; free-form goal/source/error text is excluded."""
    if not isinstance(call, dict) or not isinstance(observed, dict): return None
    action, params = call.get('action'), call.get('parameters') or {}
    if action == 'repair_skill' and params.get('operation') != 'inspect':
        row = observed
        if params.get('operation') == 'delete':
            try: validate_repair_id(params.get('id'))
            except ValueError: return None
            if row.get('id') == params['id'] and row.get('deleted') is True and row.get('scope') == 'repair_record_only':
                return {'status': 'repair_deleted', 'repair_id': row['id']}
            return None
    else:
        from .self_inspection import inspection_call
        reading = inspection_call(call)
        if not reading or reading['parameters'].get('section') != 'repairs': return None
        row = observed.get('repair_job')
        if not isinstance(row, dict) or row.get('id') != reading['parameters'].get('id'): return None
    try:
        identifier = validate_repair_id(row.get('id'))
        from .local_skills import validate_skill_reference
        validate_skill_reference({'id': row.get('skill_id'), 'revision': row.get('source_revision')})
    except ValueError: return None
    if action == 'repair_skill' and params.get('operation') == 'request':
        if row['skill_id'] != params.get('id') or row['source_revision'] != params.get('revision'): return None
    elif action == 'repair_skill' and row['id'] != params.get('id'): return None
    unavailable = {'status': 'repair_evidence_unavailable', 'repair_id': identifier}
    stage = row.get('status')
    if stage not in ACTIVE | TERMINAL: return unavailable
    save = row.get('save_status')
    if save not in {'not_saved', 'saved', 'saved_unverified'}: return unavailable
    value = {'status': 'repair_pending' if stage in ACTIVE else 'repair_' + stage,
             'repair_id': identifier, 'stage': stage, 'skill_id': row['skill_id'],
             'source_revision': row['source_revision'], 'save_status': save}
    outcome = row.get('outcome') if isinstance(row.get('outcome'), dict) else row
    if stage in {'completed', 'rejected'}:
        total, passed = outcome.get('tests_total'), outcome.get('tests_passed')
        if type(total) is not int or not 1 <= total <= 32 or type(passed) is not int or not 0 <= passed <= total:
            return unavailable
        value.update(tests_total=total, tests_passed=passed)
        if stage == 'completed':
            if save != 'saved' or passed != total or row.get('saved_revision') != row['source_revision'] + 1: return unavailable
            value['saved_revision'] = row['saved_revision']
            if type(row.get('current_matches_saved')) is bool: value['current_matches_saved'] = row['current_matches_saved']
        elif save != 'not_saved' or passed == total: return unavailable
    return value


def _read(conn, identifier):
    from .memory import _rows
    validate_repair_id(identifier)
    found = _rows(conn, 'MATCH (r:SkillRepair {id:$id}) RETURN r.payload AS payload', {'id': identifier})
    return json.loads(found[0]['payload']) if found else None


def _write(conn, row):
    from .memory import _rows
    row['updated_epoch'] = time.time()
    _rows(conn, 'MATCH (r:SkillRepair {id:$id}) SET r.status=$status,r.payload=$payload,r.updated_epoch=$updated',
          {'id': row['id'], 'status': row['status'], 'payload': _encoded(row), 'updated': row['updated_epoch']})


def _activity(conn, identifier):
    from .memory import _rows
    found = _rows(conn, 'MATCH (a:Activity {id:$id}) RETURN a.payload AS payload', {'id': identifier})
    return json.loads(found[0]['payload']) if found else None


def _save_evidence(conn, activity_id):
    from .memory import _rows
    if not activity_id: return 'not_saved'
    saved = _rows(conn, 'MATCH (r:LocalSkillRevision {activity_id:$id}) RETURN r.revision AS revision', {'id': activity_id})
    return 'saved_unverified' if saved else 'not_saved'


def _prospective_result(pending):
    """Internal comparison form only; never present this as an observed save."""
    if not isinstance(pending, dict) or pending.get('commit_pending') is not True or pending.get('candidate_saved') is not False:
        raise ValueError('Prepared evidence must explicitly say the candidate is not saved.')
    value = deepcopy(pending)
    value.pop('commit_pending'); value['candidate_saved'] = True
    return value


class SkillRepairMixin:
    def create_skill_repair(self, params, *, request_activity_id):
        """Capture a bounded immutable contract; the caller owns live permission."""
        from .memory import _REGISTRY_LOCK, _rows
        params = validate_repair_request(params)
        with _REGISTRY_LOCK:
            source = source_definition(self.get_skill(params['id']))
            if source['revision'] != params['revision']:
                raise ValueError('The repair must name the current enabled source revision.')
            proposal_prompt(source, params['goal'])  # Same complete-source budget as coding help.
            cases, _ = resolve_test_cases(self, {k: params[k] for k in ('id', 'revision', 'from_test')})
            capture = {'skill_id': params['id'], 'source_revision': params['revision'],
                       'source_sha256': _digest(source), 'goal': params['goal'],
                       'from_test': params['from_test'], 'cases_sha256': cases_digest(cases), 'case_count': len(cases)}
            fingerprint = _digest(capture)
            with self._operation(write=True) as conn:
                parent = _activity(conn, request_activity_id)
                if not parent or parent.get('status') != 'running' or (parent.get('plan') or {}).get('action') != 'repair_skill':
                    raise ValueError('Repair creation requires its running host request Activity.')
                accepted = parent['plan'].get('parameters')
                if isinstance(accepted, dict) and accepted.get('operation') == 'request':
                    accepted = {k:v for k,v in validate_repair_action(accepted).items() if k != 'operation'}
                if validate_repair_request(accepted) != params:
                    raise ValueError('Repair parameters differ from the accepted request.')
                rows = _rows(conn, 'MATCH (r:SkillRepair) RETURN r.payload AS payload')
                records = [json.loads(r['payload']) for r in rows]
                for row in records:
                    if row['status'] in ACTIVE and row['request_sha256'] == fingerprint:
                        return public_repair(row) | {'reused_active_request': True}
                if len(records) >= MAX_RECORDS: raise ValueError('Repair history is full; delete a terminal repair first.')
                if sum(r['status'] in ACTIVE for r in records) >= CAPACITY: raise ValueError('The repair queue is full.')
                now = time.time()
                row = capture | {'id': 'repair-' + uuid.uuid4().hex[:24], 'status': 'queued',
                    'request_activity_id': request_activity_id, 'request_sha256': fingerprint,
                    'proposal_id': None, 'save_status': 'not_saved',
                    'created_epoch': now, 'updated_epoch': now}
                _rows(conn, 'CREATE (:SkillRepair {id:$id,status:$status,payload:$payload,created_epoch:$created,updated_epoch:$updated})',
                      {'id': row['id'], 'status': row['status'], 'payload': _encoded(row), 'created': now, 'updated': now})
            return public_repair(row)

    def skill_repair(self, identifier):
        with self._operation() as conn: return _read(conn, identifier)

    def list_skill_repairs(self):
        from .memory import _rows
        with self._operation() as conn:
            rows = _rows(conn, 'MATCH (r:SkillRepair) RETURN r.payload AS payload ORDER BY r.created_epoch LIMIT 65')
        if len(rows) > MAX_RECORDS: raise ValueError('Repair history exceeds its bound.')
        return [public_repair(json.loads(row['payload'])) for row in rows]

    def verify_skill_repair_inputs(self, identifier):
        """Read-only revalidation; use before tests and again at commit boundary."""
        from .memory import _REGISTRY_LOCK
        with _REGISTRY_LOCK:
            row = self.skill_repair(identifier)
            if not row or row['status'] not in ACTIVE: raise ValueError('The repair is no longer active.')
            source = source_definition(self.get_skill(row['skill_id']))
            if _digest(source) != row['source_sha256']: raise ValueError('The captured source changed; repair cannot overwrite it.')
            cases, _ = resolve_test_cases(self, {'id': row['skill_id'], 'revision': row['source_revision'], 'from_test': row['from_test']})
            if cases_digest(cases) != row['cases_sha256'] or len(cases) != row['case_count']:
                raise ValueError('The original repair tests changed or are unavailable.')
            return row

    def attach_repair_proposal(self, identifier, proposal_id):
        from .coding_proposals import _read_job
        with self._operation(write=True) as conn:
            row, job = _read(conn, identifier), _read_job(conn, proposal_id)
            if not row or row['status'] != 'queued': raise ValueError('Only a queued repair can receive a coding job.')
            if (not job or job.get('kind') != 'proposal' or job['status'] not in {'queued', 'running', 'ready'}
                    or job['source_sha256'] != row['source_sha256'] or job['goal'] != row['goal']):
                raise ValueError('The coding job does not match this repair contract.')
            row.update(proposal_id=proposal_id, status='coding'); _write(conn, row)
            return public_repair(row)

    def claim_skill_repair(self, identifier):
        """Claim background testing without occupying the foreground Activity slot."""
        from .coding_proposals import _read_job
        with self._operation(write=True) as conn:
            row = _read(conn, identifier)
            if not row or row['status'] != 'coding': return None
            job = _read_job(conn, row['proposal_id'])
            activity = _activity(conn, row['request_activity_id'])
            if (not job or job.get('kind') != 'proposal' or job['status'] != 'ready'
                    or job['source_sha256'] != row['source_sha256']):
                raise ValueError('Repair proposal is not ready for guarded adoption.')
            if activity and activity.get('status') == 'running': return None
            if not activity or activity.get('status') != 'completed':
                raise ValueError('The originating repair request has not been acknowledged.')
            row.update(status='testing', run_token=uuid.uuid4().hex,
                       candidate_sha256=job['code_sha256'])
            _write(conn, row)
            return deepcopy(row)

    @staticmethod
    def _checked_outcome(row, result):
        from .tool_outcomes import skill_outcome
        if not isinstance(result, dict): raise ValueError('Guarded repair evidence must be an object.')
        request = {'id': row['skill_id'], 'expected_revision': row['source_revision'],
                   'proposal_id': row['proposal_id'], 'from_test': row['from_test']}
        outcome = skill_outcome({'action': 'adopt_skill', 'parameters': request}, result)
        tests = (result or {}).get('candidate_tests') or {}
        receipt = (result or {}).get('proposal_receipt') or {}
        if (not outcome or outcome['status'] not in {'skill_saved_tested', 'candidate_tests_failed'}
                or tests.get('cases_sha256') != row['cases_sha256']
                or outcome['tests_total'] != row['case_count']
                or receipt.get('source_sha256') != row['source_sha256']
                or receipt.get('candidate_sha256') != row.get('candidate_sha256')):
            raise ValueError('Guarded evidence does not match the pinned repair contract.')
        return outcome

    def prepare_skill_repair(self, identifier, run_token, result):
        """Persist passing evidence BEFORE the guarded source commit; not completion."""
        with self._operation(write=True) as conn:
            row = _read(conn, identifier)
            if not row or row['status'] != 'testing' or row.get('run_token') != run_token:
                raise ValueError('The repair testing claim was revoked.')
            outcome = self._checked_outcome(row, _prospective_result(result))
            if outcome['status'] != 'skill_saved_tested': raise ValueError('Only a passing candidate can be prepared.')
            row.update(status='prepared', prepared_result=deepcopy(result), save_status='not_saved')
            _write(conn, row)
            return public_repair(row)

    @staticmethod
    def _saved_revision(conn, row):
        from .memory import _rows
        saved = _rows(conn, 'MATCH (r:LocalSkillRevision {activity_id:$id}) RETURN r.skill_id AS skill_id,r.revision AS revision,r.kind AS kind,r.definition_json AS definition', {'id': row['request_activity_id']})
        if not saved: return None
        if len(saved) != 1 or saved[0]['skill_id'] != row['skill_id'] or saved[0]['revision'] != row['source_revision'] + 1:
            raise ValueError('The request owns a different saved skill revision.')
        definition = json.loads(saved[0]['definition'])
        digest = _digest({'id': row['skill_id'], 'revision': saved[0]['revision'],
                          'kind': saved[0]['kind'], 'code': definition.get('code')})
        tests = (row.get('prepared_result') or {}).get('candidate_tests') or {}
        if digest != tests.get('definition_sha256'):
            raise ValueError('The saved source differs from the prepared tested candidate.')
        return saved[0]['revision']

    def finish_skill_repair(self, identifier, run_token, result):
        """A model's claim cannot finish a job: require tests AND committed source."""
        with self._operation(write=True) as conn:
            row = _read(conn, identifier)
            if not row or row['status'] not in {'testing', 'prepared'} or row.get('run_token') != run_token: return False
            outcome = self._checked_outcome(row, result)
            if outcome['status'] == 'skill_saved_tested':
                if row['status'] != 'prepared' or _digest(result) != _digest(_prospective_result(row.get('prepared_result'))):
                    raise ValueError('The completed result must match prepared test evidence.')
                revision = self._saved_revision(conn, row)
                if revision is None: raise ValueError('No committed repair revision exists.')
                row.update(status='completed', save_status='saved', saved_revision=revision)
            else:
                if row['status'] != 'testing' or _save_evidence(conn, row['request_activity_id']) != 'not_saved':
                    raise ValueError('Rejected candidate evidence conflicts with a prepared or saved repair.')
                row.update(status='rejected', save_status='not_saved')
            row.update(outcome=outcome, result=deepcopy(result)); row.pop('prepared_result', None)
            row.pop('run_token', None); _write(conn, row)
            return public_repair(row)

    def cancel_skill_repair(self, identifier, *, interrupted=False):
        return self._stop_skill_repair(identifier, 'interrupted' if interrupted else 'cancelled',
                                      'Repair stopped; inspect retained evidence before retrying.')

    def fail_skill_repair(self, identifier, reason, *, run_token=None):
        if not isinstance(reason, str) or not reason or len(reason) > 480:
            raise ValueError('Repair failure needs a bounded reason.')
        return self._stop_skill_repair(identifier, 'failed', reason, run_token=run_token)

    def _stop_skill_repair(self, identifier, status, reason, *, run_token=None):
        with self._operation(write=True) as conn:
            row = _read(conn, identifier)
            if not row: raise ValueError('Repair was not found.')
            if run_token is not None and row.get('run_token') != run_token: return public_repair(row)
            if row['status'] in ACTIVE:
                try:
                    revision = self._saved_revision(conn, row) if row['status'] == 'prepared' else None
                except ValueError:
                    # Cancellation still closes a corrupt/mismatched record;
                    # it must not turn uncertain retained work into success.
                    revision = None
                if revision is not None:
                    result = _prospective_result(row['prepared_result'])
                    row.update(status='completed', save_status='saved', saved_revision=revision,
                               result=result, outcome=self._checked_outcome(row, result), recovered_save=True)
                    row.pop('prepared_result', None)
                else:
                    row.update(status=status,
                               save_status=_save_evidence(conn, row['request_activity_id']),
                               reason=reason)
                row.pop('run_token', None); _write(conn, row)
            return public_repair(row)

    def delete_skill_repair(self, identifier):
        from .memory import _rows
        with self._operation(write=True) as conn:
            row = _read(conn, identifier)
            if not row: raise ValueError('Repair was not found.')
            if row['status'] in ACTIVE: raise ValueError('Stop the active repair before deleting its record.')
            _rows(conn, 'MATCH (r:SkillRepair {id:$id}) DELETE r', {'id': identifier})
        return {'id': identifier, 'deleted': True, 'scope': 'repair_record_only'}
