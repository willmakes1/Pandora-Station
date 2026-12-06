"""One guarded repair step on the existing code worker; no extra model/thread."""
import threading

from .modification_log import COMMIT_LOCK
from .skill_repairs import ACTIVE, validate_repair_action
from .guarded_skill_update import apply_skill_update


class SkillRepairWorkerMixin:
    def submit_repair(self, params, *, request_activity_id=None, cancel=None):
        params = validate_repair_action(params)
        if params['operation'] == 'status':
            from .skill_repairs import repair_observation
            row = self.memory.skill_repair(params['id'])
            if row is None: raise ValueError('Repair was not found.')
            return repair_observation(self.memory, row)
        if params['operation'] == 'inspect':
            from .self_inspection import inspect_repairs
            return inspect_repairs(self.memory, {'section': 'repairs', 'id': params['id'], 'offset': params['offset']})
        with self._lock, COMMIT_LOCK, self._write_budget():
            if cancel is not None and cancel.is_set(): raise InterruptedError('Repair operation interrupted.')
            operation = params['operation']
            if operation == 'request':
                if not self._allowed or self._stop.is_set(): raise ValueError('Skill repair requires learning and skill permissions.')
                request = {k:v for k,v in params.items() if k != 'operation'}
                row = self.memory.create_skill_repair(request, request_activity_id=request_activity_id)
                if not row.get('reused_active_request'):
                    job = None
                    try:
                        job = self.memory.create_code_proposal({'operation': 'request',
                            **{k: request[k] for k in ('id', 'revision', 'goal')}}, repair_owner=row['id'])
                        row = self.memory.attach_repair_proposal(row['id'], job['id'])
                    except Exception as exc:
                        if job: self.memory.cancel_code_proposal(job['id'])
                        self.memory.fail_skill_repair(row['id'], str(exc)[:480] or 'Repair submission failed.')
                        raise
                self._repairs_pending = True
            elif operation == 'cancel':
                row = self._cancel_repair(params['id'])
            else:
                row = self.memory.delete_skill_repair(params['id'])
            self._wake.set()
            return row

    def _cancel_repair(self, identifier, *, interrupted=False):
        row = self.memory.skill_repair(identifier)
        if row is None: raise ValueError('Repair was not found.')
        if self._current_repair == identifier: self._cancel.set()
        proposal = self.memory.code_proposal(row['proposal_id']) if row.get('proposal_id') else None
        if proposal and proposal.get('repair_owner') == identifier:
            self.memory.cancel_code_proposal(proposal['id'])
            if self._current == proposal['id']: self._cancel.set()
        return self.memory.cancel_skill_repair(identifier, interrupted=interrupted)

    def _interrupt_repairs(self, *, all_pending):
        rows = self.memory.list_skill_repairs()
        affected = [row for row in rows if row['status'] in ACTIVE and
                    (all_pending or row['status'] in {'testing', 'prepared'})]
        if affected:
            with COMMIT_LOCK, self._write_budget():
                for row in affected: self._cancel_repair(row['id'], interrupted=True)
        self._repairs_pending = any(row['status'] in ACTIVE for row in self.memory.list_skill_repairs())

    def _advance_repairs(self):
        """Called only by the existing code worker, after proposals can finish."""
        for row in self.memory.list_skill_repairs():
            if row['status'] not in {'queued', 'coding'}: continue
            with self._lock:
                if not self._allowed or self._stop.is_set() or self._admission_hold.is_set(): return
            request = self.memory.get_activity(row['request_activity_id'])
            if request and request['status'] == 'running': continue
            job = self.memory.code_proposal(row['proposal_id']) if row.get('proposal_id') else None
            reason = None
            if not request or request['status'] != 'completed': reason = 'The original repair request was not acknowledged or was removed.'
            elif not job: reason = 'The linked coding proposal is unavailable.'
            elif job['status'] in {'failed', 'cancelled'}: reason = 'The coding proposal ' + job['status'] + ': ' + job.get('error', '')
            if reason is not None:
                with self._lock, COMMIT_LOCK, self._write_budget():
                    self.memory.fail_skill_repair(row['id'], reason[:480])
                continue
            if job['status'] == 'ready': self._execute_repair(row['id'])
        with self._lock:
            self._repairs_pending = any(row['status'] in ACTIVE for row in self.memory.list_skill_repairs())

    def _execute_repair(self, identifier):
        claim = None
        with self._write_budget():
            try:
                with self._lock, COMMIT_LOCK:
                    if not self._allowed or self._stop.is_set() or self._admission_hold.is_set(): return
                    self.memory.verify_skill_repair_inputs(identifier)
                    claim = self.memory.claim_skill_repair(identifier)
                    if claim is None: return
                    self._current_repair = identifier
                    self._cancel = threading.Event(); cancel = self._cancel
                token = claim['run_token']

                def check(_guarded=True):
                    with self._lock:
                        current = self.memory.skill_repair(identifier)
                        if (cancel.is_set() or not self._allowed or self._stop.is_set() or not current
                                or current['status'] not in {'testing', 'prepared'} or current.get('run_token') != token):
                            raise InterruptedError('Repair claim or permission was revoked.')

                def prepare(pending):
                    with self._lock, COMMIT_LOCK:
                        check(); self.memory.verify_skill_repair_inputs(identifier)
                        self.memory.prepare_skill_repair(identifier, token, pending)

                def commit(definition, verify=None):
                    with self._lock, COMMIT_LOCK:
                        check(); self.memory.verify_skill_repair_inputs(identifier)
                        if verify: verify()
                        before = self.memory.get_skill(claim['skill_id']) if self._repair_observer else None
                        saved = self.memory.update_skill(definition, source='reflection', activity_id=claim['request_activity_id'])
                        if self._repair_observer:
                            try: self._repair_observer(definition, saved, before, claim['request_activity_id'])
                            except Exception as exc:
                                self.error = 'Optional repair observation failed: ' + str(exc)[:350]
                        return saved

                params = {'id': claim['skill_id'], 'expected_revision': claim['source_revision'],
                          'proposal_id': claim['proposal_id'], 'from_test': claim['from_test']}
                result = apply_skill_update(self.memory, params, commit=commit, cancel=cancel,
                                            authorize=check, before_commit=prepare)
                with self._lock, COMMIT_LOCK:
                    self.memory.finish_skill_repair(identifier, token, result)
            except Exception as exc:
                with self._lock, COMMIT_LOCK:
                    current = self.memory.skill_repair(identifier)
                    if current and current['status'] in ACTIVE:
                        self.memory.fail_skill_repair(identifier, str(exc)[:480] or 'Repair failed.',
                                                      run_token=claim['run_token'] if claim else None)
            finally:
                with self._lock: self._current_repair = None
