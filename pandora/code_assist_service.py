"""One CPU proposal/review worker, independent of chat; no model-selected paths.

Every graph mutation reserves storage. Stop fences publication before returning;
close drains the writer before its MemoryStore can be closed or reset.
"""
from contextlib import contextmanager
import threading

from .background_coder import BackgroundCoder, cached_coder_status
from .coding_proposals import validate_code_assist
from .modification_log import COMMIT_LOCK
from .storage_budget import StorageBudgetError
from .repair_worker import SkillRepairWorkerMixin


class CodeAssistService(SkillRepairWorkerMixin):
    def __init__(self, memory, storage, *, coder_factory=BackgroundCoder, state_provider=None, repair_observer=None):
        self.memory, self.storage, self.factory = memory, storage, coder_factory
        self._state_provider = state_provider
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._allowed = False
        self._admission_hold = threading.Event()
        self._consultation_context = None
        self._cancel = threading.Event()
        self._current = None
        self._current_repair = None
        self._repairs_pending = False
        self._repair_observer = repair_observer
        self._coder = None
        self._recovered = False
        self._inventory_pending = False
        self.error = ''
        self._shutdown_error = ''
        self.worker = threading.Thread(target=self._work, name='Pandora background code proposals', daemon=True)
        self.worker.start()

    def _size(self):
        total = 0
        for path in self.memory.path.parent.glob(self.memory.path.name + '*'):
            try:
                if path.is_file(): total += path.stat().st_size
            except FileNotFoundError: pass
        return total

    @contextmanager
    def _write_budget(self):
        token = self.storage.reserve(128 * 1024**2)
        before = None
        try:
            before = self._size()
            yield
        finally:
            # Concurrent graph writers can overcount until the next inventory;
            # undercounting or discarding a partial failed write is not allowed.
            self.storage.commit(token, max(128 * 1024, self._size() - before if before is not None else 0))

    def set_allowed(self, allowed, *, settings=None, blocking=True):
        if not self._lock.acquire(blocking=blocking):
            if not allowed:
                self._cancel.set()
            return False
        try:
            if settings is not None:
                from .expert_consultation import consultation_context
                self._consultation_context = consultation_context(settings)
            allowed = bool(allowed) and not self._stop.is_set()
            if self._allowed == allowed: return
            self._allowed = allowed
            if not allowed:
                self._cancel.set()
                if self._coder is not None: self._coder.stop()
            self._wake.set()
        finally:
            self._lock.release()

    def set_admission_hold(self, held):
        """Pause new claims without cancelling an active or queued proposal."""
        previous = self._admission_hold.is_set()
        if held:
            self._admission_hold.set()
        else:
            self._admission_hold.clear()
        if previous and not held:
            self._wake.set()

    def admission_drained(self):
        """Nonblocking UI readiness check after a new-claim hold was installed."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            return not (self._current or self._current_repair)
        finally:
            self._lock.release()

    def submit(self, params, *, cancel=None, request_context=None):
        params = validate_code_assist(params)
        with self._lock:
            if self._stop.is_set() or not self._allowed:
                raise ValueError('Background code assistance requires learning and skill permissions.')
            if cancel is not None and cancel.is_set():
                raise InterruptedError('Code request interrupted before submission.')
            if params['operation'] == 'compare':
                from .plan_comparison import compare_plan
                return compare_plan(self.memory, params, cancel=cancel)
            if params['operation'] == 'inspect':
                from .self_inspection import inspect_code_jobs, inspection_call
                call = inspection_call({'action': 'code_assist', 'parameters': params})
                return inspect_code_jobs(self.memory, call['parameters'])
            assessment = None
            planning_source = None
            if params['operation'] == 'plan':
                from .expert_planning import capture_plan_source
                planning_source = capture_plan_source(self.memory, self._consultation_context, params, request_context)
            if params['operation'] == 'consult' and 'draft_id' not in params:
                from .consultation_assessment import runtime_evidence
                assessment = runtime_evidence(self._state_provider() if self._state_provider else None,
                                              self.storage.snapshot())
            with COMMIT_LOCK, self._write_budget():
                if params['operation'] in {'create', 'request', 'review', 'consult', 'plan'}:
                    result = self.memory.create_code_proposal(params, context=self._consultation_context,
                                                              assessment_runtime=assessment,
                                                              **({'planning_source': planning_source} if planning_source is not None else {}))
                elif params['operation'] == 'cancel':
                    result = self.memory.cancel_code_proposal(params['id'])
                    if self._current == params['id']: self._cancel.set()
                    if result.get('repair_owner'):
                        owner = self.memory.skill_repair(result['repair_owner'])
                        if owner and owner['status'] in {'queued', 'coding', 'testing', 'prepared'}:
                            self._cancel_repair(owner['id'])
                else:
                    result = self.memory.delete_code_proposal(params['id'])
            self._wake.set()
            return result

    def status(self):
        with self._lock:
            return {'allowed': self._allowed, 'stopping': self._stop.is_set(),
                    'active_id': self._current, 'error': self.error,
                    'repair_active_id': self._current_repair,
                    'runtime': self._coder.status() if self._coder else cached_coder_status()}

    def stop(self):
        with self._lock:
            self._stop.set(); self._allowed = False; self._cancel.set()
            if self._coder is not None: self._coder.stop()
            self._wake.set()

    def close(self, timeout=15):
        self.stop()
        self.worker.join(timeout)
        if self.worker.is_alive():
            raise RuntimeError('Background coder has not drained; keep its memory open and retry shutdown.')
        if self._shutdown_error:
            # A failed runtime drain must remain retryable even though the graph
            # writer is already gone. Do not silently report all models closed.
            if self._coder is not None: self._coder.close()
            self._shutdown_error = ''

    def _interrupt(self, *, all_pending):
        if not any(row['status'] == 'running' or all_pending and row['status'] == 'queued'
                   for row in self.memory.list_code_proposals()): return
        with COMMIT_LOCK, self._write_budget():
            self.memory.interrupt_code_proposals(include_queued=all_pending)

    def _work(self):
        try:
            while True:
                if not self._wake.wait(2):
                    if self._inventory_pending:
                        snapshot = self.storage.snapshot()
                        if not snapshot['known'] or snapshot['stale']: continue
                    elif not self._repairs_pending:
                        continue
                self._wake.clear()
                try:
                    with self._lock:
                        if not self._allowed:
                            preserve_queue = self._stop.is_set() and self._admission_hold.is_set()
                            self._interrupt(all_pending=not preserve_queue)
                            self._interrupt_repairs(all_pending=not preserve_queue)
                            if self._coder is not None:
                                self._coder.close(); self._coder = None
                            if self._stop.is_set(): break
                            continue
                        if self._admission_hold.is_set():
                            continue
                        if not self._recovered:
                            self._interrupt(all_pending=False)
                            self._interrupt_repairs(all_pending=False)
                            self._recovered = True
                    while self._allowed and not self._stop.is_set() and not self._admission_hold.is_set():
                        if not any(row['status'] == 'queued' for row in self.memory.list_code_proposals()): break
                        with self._write_budget():
                            with self._lock:
                                if not self._allowed or self._stop.is_set() or self._admission_hold.is_set(): break
                                job = self.memory.claim_code_proposal()
                                if job is None: break
                                self._current = job['id']; self._cancel = threading.Event()
                                cancel = self._cancel
                            try:
                                self._process(job, cancel)
                            finally:
                                with self._lock: self._current = None
                        self._advance_repairs()
                    self._advance_repairs()
                    self._inventory_pending = False
                    with self._lock: self.error = ''
                except Exception as exc:
                    with self._lock:
                        self.error = str(exc)[:480]
                        self._inventory_pending = isinstance(exc, StorageBudgetError)
                    # No tight retry on storage/model errors. A new request or
                    # explicit permission change wakes the service again.
                    if self._stop.is_set(): break
        finally:
            try:
                if self._coder is not None: self._coder.close()
            except Exception as exc:
                self._shutdown_error = self.error = str(exc)[:480]

    def _process(self, job, cancel):
        result_key = 'review' if job.get('kind', 'proposal') in {'review', 'consultation', 'planning'} else 'code'
        plan_json = None
        try:
            with self._lock:
                if cancel.is_set() or not self._allowed or self._stop.is_set():
                    raise InterruptedError('Code assistance interrupted.')
                if self._coder is not None and self._coder.status().get('closed'):
                    self._coder.close(); self._coder = None
                if self._coder is None: self._coder = self.factory()
                coder = self._coder
            generate = coder.plan if job.get('kind') == 'planning' else coder.consult if job.get('kind') == 'consultation' else coder.review if result_key == 'review' else coder.propose
            result = generate(job['source'], job['goal'], cancel)
            output, metrics, failure, advice = result[result_key], result['metrics'], None, result.get('advice')
            plan_json = result.get('plan_json')
        except Exception as exc:
            output, metrics, failure, advice = None, {}, str(exc)[:480], None
        with self._lock, COMMIT_LOCK:
            if cancel.is_set() or not self._allowed or self._stop.is_set():
                # It may already have been explicitly cancelled and deleted.
                if self.memory.code_proposal(job['id']) is not None:
                    self.memory.cancel_code_proposal(job['id'])
            else:
                try:
                    self.memory.finish_code_proposal(job['id'], job['run_token'],
                        **{result_key: output}, advice=advice, error=failure, metrics=metrics, cancel=cancel,
                        **({'plan_json': plan_json} if plan_json is not None else {}))
                except Exception as exc:
                    self.memory.finish_code_proposal(job['id'], job['run_token'], error=str(exc)[:480])
