"""Bounded background rehearsals, isolated from live decisions and evidence."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import json
import threading
import time
import uuid

from jsonschema import Draft202012Validator

from .action_sequences import LinkedCancellation
from .controller_delegation import restricted_action_schema
from .rehearsal_contract import compare_rehearsal_measure, validate_rehearsal_request
from .fast_controller_pool import BoundedTaskPool, FCMPoolBusy
from .rehearsal_environment import (
    ReplayMismatch, ReplayRehearsal, RehearsalCancelled, get_rehearsal_capabilities,
    public_checkpoint, public_signature,
)


_ORIGIN_FIELDS = ('session_id', 'start_id', 'decision_id', 'frame_id', 'transition_id',
                  'checkpoint_id', 'request_id', 'environment_id', 'game_id',
                  'action_index', 'action_count', 'accepted_actions', 'total_actions', 'premise_revision')


def _accepted_runs(receipts):
    runs = []
    for row in receipts:
        action = row['action']
        if runs and runs[-1]['action'] == action:
            runs[-1]['count'] += 1
        else:
            runs.append({'action': deepcopy(action), 'count': 1})
    return runs


def _origin(value):
    if not isinstance(value, dict):
        raise ValueError('A rehearsal origin must identify its public checkpoint.')
    return {key: deepcopy(value[key]) for key in _ORIGIN_FIELDS
            if key in value and type(value[key]) in (str, int, bool, type(None))}


def _context(value):
    """Freeze caller-selected public memory outside the model's assignment schema."""
    if value is None:
        return {}
    if (not isinstance(value, dict) or set(value) - {'notes', 'beliefs'}
            or not isinstance(value.get('notes', ''), str)
            or not isinstance(value.get('beliefs', []), (list, tuple))):
        raise ValueError('Rehearsal context requires host-selected notes and beliefs.')
    from .fast_controller import _contains_pixels
    if _contains_pixels(value):
        raise ValueError('Rehearsal memory context must be text evidence.')
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


class _TaskGroup:
    """Small joinable view of admitted jobs, without another scheduler."""
    def __init__(self, jobs):
        self.jobs = tuple(jobs)

    def is_alive(self):
        return any(not job['finished'].is_set() for job in self.jobs)

    def join(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        for job in self.jobs:
            if (job.get('runner') is threading.current_thread()
                    or getattr(job.get('handle'), '_thread', None) is threading.current_thread()):
                continue
            job['finished'].wait(None if end is None else max(0, end - time.monotonic()))


class RehearsalService:
    """Admit independent branches through the shared pool, without a backlog.

    ``proposer`` is optional and must honor its cancellation argument. It sees
    public pixels/schema, the explicit assignment and bounded branch feedback.
    The caller owns inference scheduling; this service never loads a model.
    """
    def __init__(self, environment, initial_state, *, proposer=None, callback=None, preview_callback=None):
        self.environment = environment
        self.proposer, self.callback = proposer, callback
        # This consumer must coalesce delivery, not enqueue frames. It is
        # separate from the durable lifecycle/report callback below.
        self.preview_callback = preview_callback
        self.controller_effort_policy = deepcopy(getattr(proposer, 'controller_effort_policy', None))
        self.initial_signature = public_signature(initial_state)
        self._journal = []
        self.pool = getattr(proposer, 'pool', None)
        self._owns_pool = self.pool is None
        if self._owns_pool:
            self.pool = BoundedTaskPool(1)
        self.report_limit = max(4, 2 * self.pool.capacity['maximum'])
        self._reports = deque(maxlen=self.report_limit)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._worker = None
        self._scheduling = None
        self._jobs = {}
        self._joining = []
        self._scope = 'rehearsal:' + uuid.uuid4().hex
        self._closed = False
        self._status = {'status': 'idle', 'question': ''}
        self._stats = {'jobs': 0, 'replay_actions': 0, 'branch_actions': 0}

    @property
    def status(self):
        with self._lock:
            if self._jobs and not self._closed:
                return deepcopy(next(iter(self._jobs.values()))['status'])
            return deepcopy(self._status)

    @property
    def capacity(self):
        return dict(self.pool.capacity)

    @property
    def active_tasks(self):
        with self._lock:
            return [deepcopy(job['status']) for job in self._jobs.values()]

    @property
    def stats(self):
        with self._lock:
            return dict(self._stats)

    def record(self, action, state):
        """Append only an action whose acceptance the live session confirmed."""
        if not isinstance(action, dict):
            raise ValueError('An accepted rehearsal journal action must be an object.')
        row = {'action': deepcopy(action), 'signature': public_signature(state)}
        with self._lock:
            if self._closed:
                return
            self._journal.append(row)

    def _publish(self, value):
        callback = self.callback
        if callable(callback):
            try:
                callback(dict(deepcopy(value), emitted_at=time.time()))
            except Exception:
                # A display consumer cannot grant actions or fail the live turn.
                pass

    def _preview(self, status, assignment, request_id, branch_id, origin, frame, *,
                 role, actions=0, replayed=0, action=None):
        """Forward existing public PNG bytes without retaining or recording them."""
        callback = self.preview_callback
        if not callable(callback):
            return
        policy = self.controller_effort_policy or {}
        model = policy.get('model_id') or getattr(getattr(self.proposer, 'controller', None), 'model_id', '')
        event = {'type': 'rehearsal_frame', 'scope': 'rehearsal',
                 'request_id': request_id, 'branch_id': branch_id, 'origin': deepcopy(origin),
                 'status': status, 'frame_role': role, 'question': assignment['question'],
                 'branch_actions': actions, 'max_actions': assignment['max_actions'],
                 'replayed_actions': replayed, 'controller_model_id': model if isinstance(model, str) else '',
                 'frame_png': frame['frame_png'], 'width': frame['width'], 'height': frame['height']}
        if action is not None:
            event['action'] = deepcopy(action)
        try:
            callback(event)
        except Exception:
            pass  # Display failures never affect action authority, reports or accounting.

    def submit(self, assignment, current_state, *, origin, cancel, context=None):
        """Snapshot the accepted prefix before live actions can move onward."""
        try:
            public = public_checkpoint(current_state)
            checked = validate_rehearsal_request(assignment, public['action_schema'],
                controller_effort_policy=self.controller_effort_policy,
                max_assignments=self.pool.capacity['maximum'])
            origin = _origin(origin)
            context = _context(context)
        except (ValueError, TypeError, KeyError):
            return {'status': 'invalid', 'reason': 'The rehearsal assignment or public origin is invalid.'}
        with self._lock:
            if self._closed:
                return {'status': 'closed', 'reason': 'The rehearsal service is closed.'}
            capabilities = get_rehearsal_capabilities(self.environment)
            if not capabilities['available']:
                return {'status': 'unavailable', 'reason': capabilities['reason']}
            if cancel.is_set():
                return {'status': 'cancelled', 'reason': 'The originating decision was cancelled.'}
            expected = self._journal[-1]['signature'] if self._journal else self.initial_signature
            if public_signature(current_state) != expected:
                return {'status': 'unavailable', 'reason': 'The current public checkpoint is not the accepted journal prefix.'}
            prefix = deepcopy(self._journal)
            rows = checked if isinstance(checked, list) else [checked]
            if len(rows) > self.pool.capacity['available']:
                return {'status': 'busy', 'reason': 'No capacity for the complete rehearsal batch.'}
            ready = threading.Event()
            jobs, workers = [], []
            for row in rows:
                request_id = uuid.uuid4().hex
                fork = getattr(self.proposer, 'fork', None)
                proposer = fork() if callable(fork) else self.proposer
                job = {'id': request_id, 'assignment': row, 'proposer': proposer,
                       'started': False, 'finished': threading.Event(), 'request': None,
                       'status': {'status': 'replaying', 'question': row['question'], 'request_id': request_id}}
                jobs.append(job)
                def work(linked, job=job):
                    ready.wait()
                    with self._lock:
                        job['started'] = True
                        job['runner'] = threading.current_thread()
                    try:
                        self._run(job['assignment'], deepcopy(prefix), deepcopy(public), deepcopy(origin),
                                  linked, job['id'], job['proposer'], context=context)
                    finally:
                        job['finished'].set()
                workers.append(work)
            self._jobs.update((job['id'], job) for job in jobs)
            linked = LinkedCancellation(cancel, self._stop)
            try:
                handles = self.pool.submit_batch(workers, scope=self._scope, cancel=linked)
            except BaseException as exc:
                for job in jobs:
                    self._jobs.pop(job['id'], None)
                ready.set()
                if isinstance(exc, FCMPoolBusy):
                    return {'status': 'busy', 'reason': 'No capacity for the complete rehearsal batch.'}
                raise
            self._stats['jobs'] += len(jobs)
            # Keep all in-flight jobs joinable even when another batch is admitted.
            self._joining = [job for job in self._joining if not job['finished'].is_set()] + jobs
            self._worker = _TaskGroup(self._joining)
            for job, handle in zip(jobs, handles):
                job['handle'] = handle
            self._scheduling = threading.current_thread()
            try:
                for job in jobs:
                    self._publish(dict(job['status'], status='scheduled'))
            finally:
                self._scheduling = None
                ready.set()
        for job, handle in zip(jobs, handles):
            def finished(future, job=job):
                if not future.cancelled():
                    return
                # The generic pool may cancel before invoking our worker. Still
                # close the logical branch and deliver its terminal evidence.
                stopped = threading.Event()
                stopped.set()
                job['runner'] = threading.current_thread()
                try:
                    self._run(job['assignment'], deepcopy(prefix), deepcopy(public), deepcopy(origin),
                              stopped, job['id'], job['proposer'], context=context)
                finally:
                    job['finished'].set()
            handle.future.add_done_callback(finished)
        # A scheduling callback can close before workers pass the start gate.
        # Complete its deferred join outside the admission lock.
        if self._closed:
            self.close()
        ids = [job['id'] for job in jobs]
        return {'status': 'scheduled', **({'request_ids': ids} if isinstance(checked, list) else {'request_id': ids[0]})}

    def drain(self):
        with self._lock:
            result = list(self._reports)
            self._reports.clear()
            return deepcopy(result)

    def cancel(self, request_id):
        """Cancel only one admitted branch, without touching live work or peers."""
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return False
            handle, request = job.get('handle'), job['request']
        if handle is not None:
            handle.cancel()
        if request is not None:
            try:
                request.interrupt()
            except Exception:
                pass
        return True

    def _progress(self, status, assignment, request_id, reason, frame, replayed=0):
        branch_id = None
        with self._lock:
            if self._closed:
                return
            current = {'status': status, 'question': assignment['question'], 'request_id': request_id}
            if request_id in self._jobs:
                branch_id = self._jobs[request_id]['status'].get('branch_id')
                if branch_id:
                    current['branch_id'] = branch_id
                self._jobs[request_id]['status'] = current
        self._publish({'status': status, 'question': assignment['question'], 'result': 'inconclusive',
                       'request_id': request_id, **({'branch_id': branch_id} if branch_id else {}),
                       'reason': reason, 'replayed_actions': replayed, 'branch_actions': 0,
                       'keyframes': [deepcopy(frame)]})

    def _run(self, assignment, journal, checkpoint, origin, cancel, request_id, proposer=None, *, context=None):
        started = time.perf_counter()
        replay_finished = None
        request = None
        branch = None
        first = deepcopy(checkpoint['observation'])
        final = deepcopy(first)
        status, reason = 'completed', 'The assigned branch work completed.'
        measured = {'result': 'inconclusive', 'reason': 'no_measure', 'scope': 'branch_pixels'}
        complete = False
        assessment = None
        adaptive_steps = 0
        previewed_actions = 0
        failure_category = None
        try:
            request = ReplayRehearsal(self.environment.create_rehearsal_environment,
                self.initial_signature, journal, checkpoint, cancel=cancel,
                live_environment=self.environment)
            with self._lock:
                if request_id in self._jobs:
                    self._jobs[request_id]['request'] = request
                    self._jobs[request_id]['status']['branch_id'] = request.branch_id
            self._progress('replaying', assignment, request_id,
                           'Reconstructing the accepted public action prefix.', first)
            self._preview('replaying', assignment, request_id, request.branch_id, origin,
                          first, role='origin')
            branch = request.open()
            state = branch.reset()
            replay_finished = time.perf_counter()
            self._progress('running', assignment, request_id,
                           'Evaluating the isolated branch.', first, request.replayed_actions)
            self._preview('running', assignment, request_id, branch.branch_id, origin,
                          first, role='current', replayed=request.replayed_actions)
            initial_schema = deepcopy(state['action_schema'])
            initial_epoch = deepcopy(state.get('observation_epoch'))
            actions = deepcopy(assignment['actions'])
            controller = assignment.get('controller')
            measure = assignment.get('measure')
            each = bool(measure and measure.get('each'))
            stopped = False
            while not stopped:
                for action_index, action in enumerate(actions):
                    if cancel.is_set():
                        raise RehearsalCancelled('The rehearsal branch was cancelled.')
                    before = public_checkpoint(state)['observation']
                    state = branch.step(action, f'{request_id}:{branch.accepted_actions}')
                    final = public_checkpoint(state)['observation']
                    previewed_actions = branch.accepted_actions
                    self._preview('running', assignment, request_id, branch.branch_id, origin,
                                  final, role='current', actions=previewed_actions,
                                  replayed=request.replayed_actions, action=action)
                    if each:
                        measured = compare_rehearsal_measure(measure, before, final)
                        measured['step'] = branch.accepted_actions
                        if measured['result'] != 'matched':
                            status, reason = 'checkpoint', 'The per-action public pixel test did not match.'
                            stopped = True
                            break
                    if (state.get('terminal') or state['action_schema'] != initial_schema
                            or state.get('observation_epoch') != initial_epoch):
                        status, reason = 'checkpoint', 'The branch reached a terminal or changed environment checkpoint.'
                        # A boundary after the final selected action completes
                        # that sequence. Evaluate its endpoint without granting
                        # another action in the changed environment.
                        complete = action_index + 1 == len(actions)
                        stopped = True
                        break
                if stopped:
                    break
                # All selected actions completed. A controller allowance is a
                # ceiling, never a requirement to manufacture additional work.
                if not controller or adaptive_steps >= controller['max_steps']:
                    complete = True
                    break
                remaining = assignment['max_actions'] - branch.accepted_actions
                if remaining <= 0:
                    complete = True
                    reason = 'The explicit branch action allowance was reached.'
                    break
                if not callable(proposer):
                    status, reason = 'handoff', 'No rehearsal controller is available for adaptive follow-up.'
                    break
                if cancel.is_set():
                    raise RehearsalCancelled('The rehearsal branch was cancelled.')
                feedback = {'scope': 'rehearsal', 'branch_id': branch.branch_id,
                            'accepted_runs': _accepted_runs(branch.receipts), 'branch_actions': branch.accepted_actions,
                            'remaining_actions': remaining,
                            'steps_remaining': controller['max_steps'] - adaptive_steps,
                            'measurement': deepcopy(measured)}
                if context:
                    feedback['origin_context'] = deepcopy(context)
                if assessment:
                    feedback['previous_controller_note_unverified'] = deepcopy(assessment)
                adaptive_steps += 1
                proposal = proposer(public_checkpoint(state), deepcopy(assignment), feedback, cancel)
                if cancel.is_set():
                    raise RehearsalCancelled('The rehearsal branch was cancelled.')
                if (isinstance(proposal, dict) and set(proposal) == {'handoff'}
                        and isinstance(proposal['handoff'], str) and proposal['handoff'].strip()):
                    assessment = {'verified': False, 'handoff': proposal['handoff'][:4000]}
                    status, reason, complete = 'handoff', 'The controller returned its branch to the main reasoner.', True
                    break
                adaptive_schema = restricted_action_schema(initial_schema, controller)
                response_schema = {'type': 'object', 'properties': {
                    'actions': {'type': 'array', 'minItems': 1, 'maxItems': remaining, 'items': adaptive_schema},
                    'notes': {'type': 'string', 'maxLength': 4000},
                    'reason': {'type': 'string', 'maxLength': 4000}},
                    'required': ['actions', 'notes', 'reason'], 'additionalProperties': False}
                if not Draft202012Validator(response_schema).is_valid(proposal):
                    status, reason = 'invalid', 'The controller response exceeded its explicit branch authority.'
                    break
                assessment = {'verified': False, 'notes': proposal['notes'], 'reason': proposal['reason']}
                actions = deepcopy(proposal['actions'])
            if measure:
                if each and measured['result'] in ('mismatched', 'inconclusive'):
                    pass
                elif not complete:
                    measured = {'result': 'inconclusive', 'reason': 'incomplete_execution', 'scope': 'branch_pixels'}
                elif not each:
                    measured = compare_rehearsal_measure(measure, first, final)
        except BaseException as exc:
            status = 'cancelled' if cancel.is_set() or isinstance(exc, RehearsalCancelled) else 'error'
            reason = ('The rehearsal branch was cancelled.' if status == 'cancelled' else
                      'The isolated branch could not be verified or completed.')
            failure_category = ('cancelled' if status == 'cancelled' else
                                'replay_mismatch' if isinstance(exc, ReplayMismatch) else 'execution_error')
            # Exceptions can contain transport/evaluator details; those are not
            # observations or valid model evidence and never enter the report.
            if measured['result'] != 'mismatched':
                measured = {'result': 'inconclusive', 'reason': status, 'scope': 'branch_pixels'}
        finally:
            receipts = []
            if branch is not None:
                # An accepted action can finish just as cancellation arrives.
                # Its public frame remains useful, but it is not live evidence.
                receipts = branch.receipts
                if receipts:
                    final = receipts[-1]['after']['observation']
            if request is not None:
                request.close()
            replayed = request.replayed_actions if request is not None else 0
            count = branch.accepted_actions if branch is not None else 0
            branch_id = request.branch_id if request is not None else request_id
            # Cancellation can arrive after acceptance but before step returns.
            # Publish that already-rendered accepted frame, then the terminal
            # frame, even when close() initiated cancellation.
            for receipt in receipts[previewed_actions:]:
                self._preview('running', assignment, request_id, branch_id, origin,
                              receipt['after']['observation'], role='current',
                              actions=receipt['index'] + 1, replayed=replayed, action=receipt['action'])
            keyframes = [first] if first == final else [first, final]
            # Exploration produces public observations, not a verified claim.
            # Keep the measurement result separate from execution success.
            result = ('observed' if not assignment.get('measure') and count
                      and status in ('completed', 'checkpoint', 'handoff') else measured['result'])
            ended = time.perf_counter()
            timing = {'total_seconds': ended - started,
                      'replay_seconds': (replay_finished or ended) - started,
                      'branch_seconds': ended - replay_finished if replay_finished is not None else 0.0}
            report = {'scope': 'rehearsal', 'request_id': request_id,
                      'branch_id': request.branch_id if request is not None else request_id,
                      'origin': origin, 'question': assignment['question'], 'expected': assignment['expected'],
                      'status': status, 'result': result, 'reason': reason,
                      'measurement': {**deepcopy(assignment.get('measure', {})), **measured}, 'completed': complete,
                      'replayed_actions': replayed, 'branch_actions': count,
                      'accepted_runs': _accepted_runs(receipts),
                      'adaptive_steps': adaptive_steps, 'keyframes': keyframes,
                      'assignment_mode': 'adaptive' if assignment.get('controller') else 'fixed',
                      'timing': timing, 'measurement_reason': measured.get('reason', '')}
            controller_calls = getattr(proposer, 'inference_calls', None)
            if not assignment.get('controller'):
                controller_calls = 0
            if type(controller_calls) is int:
                report['controller_calls'] = controller_calls
            if failure_category is not None:
                report['failure_category'] = failure_category
            if assessment is not None:
                report['model_assessment'] = assessment
            event = {key: deepcopy(report[key]) for key in
                     ('status', 'question', 'result', 'reason', 'replayed_actions', 'branch_actions', 'keyframes',
                      'request_id', 'branch_id', 'assignment_mode', 'adaptive_steps', 'timing',
                      'measurement_reason', 'completed')}
            if 'controller_calls' in report:
                event['controller_calls'] = report['controller_calls']
            with self._lock:
                self._stats['replay_actions'] += replayed
                self._stats['branch_actions'] += count
                self._reports.append(report)
                self._status = {'status': 'closed' if self._closed else status,
                                'question': assignment['question'], 'result': result}
            self._publish(event)
            self._preview(status, assignment, request_id, branch_id, origin, final,
                          role='final', actions=count, replayed=replayed,
                          action=receipts[-1]['action'] if receipts else None)
            with self._lock:
                job = self._jobs.pop(request_id, None)
                if job is not None:
                    # Join metadata must not retain closed branch receipts or
                    # a completed controller's image cache until the next batch.
                    job['request'] = job['proposer'] = job['assignment'] = None

    def close(self):
        with self._lock:
            self._closed = True
            self._stop.set()
            jobs = tuple(self._jobs.values())
            worker = self._worker
            scheduling_here = self._scheduling is threading.current_thread()
            self._status = {'status': 'closed', 'question': self._status.get('question', '')}
        self.pool.cancel_scope(self._scope)
        for job in jobs:
            request = job['request']
            if request is None:
                continue
            try:
                request.interrupt()
            except Exception:
                # Even a broken optional abort hook must not skip joining the
                # cooperative worker and its ordinary close/finally cleanup.
                pass
        # A cooperative proposer receives cancellation above. Join outside the
        # lock so worker finalization, transport cleanup and callback can finish.
        if scheduling_here:
            return
        if worker is not None:
            worker.join()
        if self._owns_pool:
            self.pool.close()
