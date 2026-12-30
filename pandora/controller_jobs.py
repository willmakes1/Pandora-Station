"""Explicit local controller work over existing permission-checked tools.

Prepared jobs use a bounded session mailbox, never a second task database.
There is no polling, background discovery, model download or automatic retry.
"""
from collections import OrderedDict
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import json
import threading
import uuid


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _pointer(value, pointer):
    from .harness_bindings import json_pointer
    exists, selected = json_pointer(value, pointer)
    if not exists:
        raise ValueError('Evidence pointer is missing from the actual tool receipt.')
    return selected


def _text(value):
    if isinstance(value, str):
        if 'data:image/' in value.lower():
            raise ValueError('Select textual evidence or a local observer report.')
        return value
    def clean(item):
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items()
                    if k not in {'frame_png', 'image_base64', 'image_url', 'png_base64'}}
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, (bytes, bytearray, memoryview)):
            raise ValueError('Controller evidence must be textual.')
        return item
    return _text(_json(clean(value)))


def _work_scope(memory):
    method = getattr(memory, 'current_agenda', None)
    value = method() if callable(method) else {}
    return {key: value.get(key) for key in ('id', 'goal', 'status')} if isinstance(value, dict) else {}


def read_sources(sources, *, dispatch, memory, invocation, check):
    """Resolve actual receipts; the requesting model supplies no source bodies."""
    output = []
    for source in sources:
        check()
        if 'activity_id' in source:
            row = memory.get_activity(source['activity_id']) if memory is not None else None
            receipt = row.get('result') if isinstance(row, dict) else None
            if (not isinstance(receipt, dict) or receipt.get('actor') != 'harley-pc'
                    or not isinstance(receipt.get('operation'), str)
                    or not receipt.get('request_id') or not receipt.get('session_id')
                    or row.get('status') not in ('completed', 'failed')):
                raise ValueError('Use a terminal Activity containing an actual host tool receipt.')
            origin, operation = source['activity_id'], receipt['operation']
        else:
            child = uuid.uuid5(uuid.NAMESPACE_URL, invocation + ':source:' + source['id']).hex
            receipt = dispatch(source['read'], child)
            operation = source['read']['operation']
            if (not isinstance(receipt, dict) or receipt.get('operation') != operation
                    or receipt.get('ok') is not True or receipt.get('actor') != 'harley-pc'):
                raise ValueError('The evidence read did not complete successfully.')
            origin = receipt.get('activity_id') or receipt.get('request_id')
            if not origin:
                raise ValueError('The evidence read has no host provenance.')
        selected = _pointer(receipt, source.get('pointer', '/result' if 'result' in receipt else ''))
        content = _text(selected)
        output.append({'id': source['id'], 'revision': _digest(content), 'content': content,
            'provenance': {'operation': operation, 'receipt_id': origin}})
    check()
    return output


class ControllerJobSession:
    """Bounded pending results over the shared pool; no per-turn background work."""
    def __init__(self, pool):
        from .controller_tasks import TaskResultCache
        self.pool = pool
        self.cache = TaskResultCache()
        self._lock = threading.RLock()
        self._batches = OrderedDict()
        self._closed = False

    def close(self):
        with self._lock:
            self._closed = True
            batches = list(self._batches.values())
        for batch in batches:
            self.cancel(batch['id'])

    def cancel(self, ident):
        with self._lock:
            batch = self._batches.get(ident)
        if batch is None:
            return {'id': ident, 'status': 'unavailable', 'reason': 'session_result_unavailable'}
        batch['cancel'].set()
        for scope in batch['scopes']:
            self.pool.cancel_scope(scope)
        return {'id': ident, 'status': 'cancelled'}

    def start(self, tasks, evidence, *, current, parent_cancel, scope, model_identity, settings_identity):
        from .action_sequences import LinkedCancellation
        from .controller_tasks import execute_task
        fingerprint = _digest([scope, tasks, evidence, model_identity, settings_identity])
        with self._lock:
            if self._closed or parent_cancel.is_set() or not current():
                return {'status': 'cancelled', 'reason': 'request_no_longer_current'}
            for batch in self._batches.values():
                if batch['fingerprint'] == fingerprint and not batch['cancel'].is_set():
                    if not batch['current']():
                        self.cancel(batch['id'])
                        continue
                    return self.report(batch['id'])
            active = sum(sum(not future.done() for future in b['futures']) for b in self._batches.values())
            if active + len(tasks) > self.pool.max_workers:
                return {'status': 'busy', 'reason': 'controller_capacity_in_use',
                        'available': max(0, self.pool.max_workers - active)}
            while len(self._batches) >= 16:
                old = next((key for key, b in self._batches.items() if all(f.done() for f in b['futures'])), None)
                if old is None:
                    return {'status': 'busy', 'reason': 'controller_capacity_in_use'}
                self._batches.pop(old)
            ident = uuid.uuid4().hex
            local = threading.Event()
            linked = LinkedCancellation(parent_cancel, local)
            batch = {'id': ident, 'fingerprint': fingerprint, 'cancel': local, 'futures': [],
                     'tasks': deepcopy(tasks), 'evidence': deepcopy(evidence), 'current': current,
                     'scopes': [], 'scope': deepcopy(scope)}
            self._batches[ident] = batch
            gate, threads = threading.Event(), []
            for task in tasks:
                future = Future()
                task_scope = 'controller-job:' + ident + ':' + _digest([scope, task, evidence])
                batch['scopes'].append(task_scope)
                batch['futures'].append(future)
                def work(task=deepcopy(task), future=future, task_scope=task_scope):
                    gate.wait()
                    try:
                        result = ({'status': 'cancelled', 'reason': 'request_no_longer_current'}
                                  if linked.is_set() else execute_task(
                            {k: v for k, v in task.items() if k != 'id'}, evidence=evidence,
                            pool=self.pool, scope=task_scope, cancel=linked, is_current=current,
                            cache=self.cache, model_identity=model_identity, settings_identity=settings_identity))
                        future.set_result(dict(result, id=task['id']))
                    except Exception:
                        future.set_result({'id': task['id'], 'status': 'unavailable',
                                           'reason': 'controller_task_failed'})
                threads.append(threading.Thread(target=work, name='Pandora evidence task', daemon=True))
            started = []
            try:
                for thread in threads:
                    thread.start()
                    started.append(thread)
            except BaseException:
                local.set()
                for thread, task, future in zip(threads, batch['tasks'], batch['futures']):
                    if thread not in started:
                        future.set_result({'id': task['id'], 'status': 'cancelled',
                                           'reason': 'controller_task_start_failed'})
                gate.set()
                raise
            gate.set()
            return self.report(ident)

    def report(self, ident, *, wait=False):
        with self._lock:
            batch = self._batches.get(ident)
        if batch is None:
            return {'id': ident, 'status': 'unavailable', 'reason': 'session_result_unavailable'}
        if wait:
            for future in batch['futures']:
                future.result()
        if batch['cancel'].is_set() or self._closed:
            return {'id': ident, 'status': 'cancelled'}
        if not batch['current']():
            self.cancel(ident)
            return {'id': ident, 'status': 'stale', 'reason': 'task_or_settings_changed'}
        results = [deepcopy(f.result()) for f in batch['futures'] if f.done()]
        done = len(results) == len(batch['futures'])
        unresolved = any(r['status'] != 'completed' for r in results)
        return {'id': ident, 'status': 'review' if done and unresolved else 'completed' if done else 'running',
                'tasks': results, 'pending': len(batch['futures']) - len(results),
                'verification': 'references_only', 'correctness_verified': False,
                'source_scope': 'captured_tool_receipts',
                'sources': [{'id': row['id'], 'revision': row['revision']} for row in batch['evidence']]}


def _settings(host):
    # Desktop current() reads Qt widgets. Workers use the configuration snapshot
    # published by the GUI; non-desktop hosts may expose only current().
    value = getattr(host, 'settings', None)
    if not isinstance(value, dict):
        method = getattr(host, 'current', None)
        value = method() if callable(method) else {}
    return value if isinstance(value, dict) else {}


def _runtime(host, cancel):
    from .config import validate_fcm_settings
    from .fast_controller_conversation import ConversationFastController
    settings = dict(_settings(host))
    if settings.get('agent_fcm_enabled') is not True:
        raise ValueError('Enable Fast controller in Agent Config to run controller workflow steps.')
    values = validate_fcm_settings(settings)
    owner = getattr(host, '_conversation_fcm', None)
    if owner is None:
        owner = host._conversation_fcm = ConversationFastController()
    controller, _generation, _signature = owner._ensure(settings, owner.scope or 'controller-jobs')
    pool = controller.pool
    with pool._lock:
        session = getattr(pool, '_workflow_jobs', None)
        if session is None:
            session = pool._workflow_jobs = ControllerJobSession(pool)
            owner.resources.callback(session.close)
    epoch = getattr(host, 'chat_epoch', None)
    def current():
        if (cancel.is_set() or getattr(host, '_closed', False) or owner.controller is not controller
                or getattr(host, '_conversation_fcm', None) is not owner
                or getattr(host, 'chat_epoch', None) != epoch):
            return False
        now = _settings(host)
        return now.get('agent_fcm_enabled') is True and all(
            now.get(key, value) == value for key, value in values.items())
    return session, controller, values, current


def execute_controller_job(payload, *, host, dispatch, cancel, invocation, check):
    from .controller_job_contract import validate_request
    request = validate_request(payload)
    check()
    memory = getattr(host, 'memory', None)
    scope = {'epoch': getattr(host, 'chat_epoch', None), 'work': _work_scope(memory)}
    if request['mode'] in ('collect', 'cancel'):
        owner = getattr(host, '_conversation_fcm', None)
        pool = getattr(getattr(owner, 'controller', None), 'pool', None)
        session = getattr(pool, '_workflow_jobs', None)
        if session is None:
            return {'id': request['id'], 'status': 'unavailable', 'reason': 'session_result_unavailable'}
        if request['mode'] == 'cancel':
            return session.cancel(request['id'])
        batch = session._batches.get(request['id'])
        if batch and batch['scope'] != scope:
            session.cancel(request['id'])
            return {'id': request['id'], 'status': 'stale', 'reason': 'work_scope_changed'}
        return session.report(request['id'])
    session, controller, settings, current = _runtime(host, cancel)
    check()
    if request['mode'] == 'test':
        return _run_test(request, session=session, controller=controller, settings=settings,
                         current=current, scope=scope, dispatch=dispatch, cancel=cancel,
                         invocation=invocation, check=check, memory=memory)
    evidence = read_sources(request['sources'], dispatch=dispatch, memory=memory,
                            invocation=invocation, check=check)
    result = session.start(request['tasks'], evidence, current=current, parent_cancel=cancel,
        scope=scope, model_identity=controller.model_id, settings_identity=settings)
    if request['mode'] == 'run' and 'id' in result:
        result = session.report(result['id'], wait=True)
    check()
    if _work_scope(memory) != scope['work']:
        if 'id' in result:
            session.cancel(result['id'])
        return {'status': 'stale', 'reason': 'work_scope_changed'}
    return result


def _run_test(request, *, session, controller, settings, current, scope, dispatch, cancel, invocation, check,
              memory):
    """Execute only the main-selected scenario; language never grants an effect."""
    from .workspace_sequences import _failure
    receipts, outcomes = [], []
    for index, step in enumerate(request['steps']):
        check()
        if not current() or _work_scope(memory) != scope['work']:
            return {'status': 'stale', 'execution_started': bool(receipts), 'steps': receipts}
        child = uuid.uuid5(uuid.NAMESPACE_URL, invocation + ':test:' + str(index)).hex
        receipt = dispatch(step, child)
        receipts.append(receipt)
        if _failure(receipt):
            return {'status': 'blocked', 'execution_started': True, 'steps': receipts,
                    'reason': 'test_step_failed', 'correctness_verified': False}
        for rule in request['checks']:
            if rule['step'] != index:
                continue
            try:
                actual = _pointer(receipt, rule['pointer'])
                passed = type(actual) is type(rule['equals']) and actual == rule['equals']
            except ValueError:
                actual, passed = None, False
            outcomes.append({'step': index, 'pointer': rule['pointer'], 'expected': rule['equals'],
                             'actual': actual, 'passed': passed})
            if not passed:
                return {'status': 'review', 'execution_started': True, 'steps': receipts,
                        'checks': outcomes, 'checks_passed': False, 'correctness_verified': False}
    check()
    if not current() or _work_scope(memory) != scope['work']:
        return {'status': 'stale', 'execution_started': bool(receipts), 'steps': receipts}
    evidence = [{'id': 'test', 'revision': _digest(outcomes), 'content': _json(outcomes),
                 'provenance': {'operation': 'controller_task', 'receipt_id': invocation}}]
    task = {'id': 'outcome', 'role': 'test_outcome', 'objective': request['objective'],
            'source_ids': ['test'], 'checks': ['The requested observable checks passed.']}
    result = session.start([task], evidence, current=current, parent_cancel=cancel, scope=scope,
                           model_identity=controller.model_id, settings_identity=settings)
    if 'id' in result:
        result = session.report(result['id'], wait=True)
    if not current() or _work_scope(memory) != scope['work']:
        return {'status': 'stale', 'execution_started': bool(receipts), 'steps': receipts}
    return {'status': 'completed' if result.get('status') == 'completed' else 'review',
            'steps': receipts, 'checks': outcomes, 'checks_passed': True,
            'controller': result, 'verification': 'specified_receipt_checks_only',
            'execution_started': True, 'correctness_verified': False}
