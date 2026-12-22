"""In-process Code events and optional operator reservations for shared VM files.

This layer observes validated tool requests, never generation text. Only confirmed
receipts report saved revisions. It is independent of model context and storage.
"""
from __future__ import annotations

import threading
import time

from .mini_task_contract import RUN_OPERATIONS, relative_path
from .project_contract import project_path

_LOCK = threading.Lock()
_HOLDS = {}         # (session, /work-relative name) -> dialog token
_WRITERS = {}       # call token -> (session, exact path or None, checkout paths)
_KINDS = {
    'read': 'read', 'read_lines': 'read', 'list': 'list',
    'write': 'write', 'append': 'write', 'edit': 'write', 'replace_lines': 'write',
    'document_template': 'write', 'delete': 'delete',
    **{operation: 'run' for operation in RUN_OPERATIONS},
}
_PROJECT = {'inspect': 'read', 'save': 'write', 'apply': 'write', 'list': 'list',
            'launch': 'run', 'stop': 'stop', 'changes': 'read', 'status': 'read',
            'logs': 'read', 'observe': 'read', 'interact': 'run', 'test': 'run', 'replay': 'run'}
_RUN_ONLY = {'logs', 'status', 'observe', 'interact', 'test', 'replay'}


def _matches(writer, session_id, path):
    session, target, checkout = writer
    if session != session_id:
        return False
    if checkout:
        # Apply takes a run ID, not a project root. Protect matching suffixes
        # until the VM confirms the checkout's actual project in its receipt.
        return any(path == name or path.endswith('/' + name) for name in checkout)
    return target is None or path == target


def hold_file(session_id, path, owner):
    """Take a manual hold unless another editor or an in-flight writer owns it."""
    if not session_id or owner is None:
        return False
    key = (session_id, relative_path(path))
    with _LOCK:
        if any(_matches(writer, *key) for writer in _WRITERS.values()):
            return False
        if key in _HOLDS and _HOLDS[key] != owner:
            return False
        _HOLDS[key] = owner
        return True


def release_file(session_id, path, owner):
    key = (session_id, path)
    with _LOCK:
        if key in _HOLDS and _HOLDS[key] == owner:
            del _HOLDS[key]
            return True
        return False


def _join(project, path):
    return project + '/' + path if project and path else path


def _text(value, size):
    if not isinstance(value, str):
        return ''
    return value[-size:].replace('\x00', '\ufffd')


def _observed(event, receipt):
    data = receipt.get('result') if event['operation'] == 'project' else receipt
    data = data if isinstance(data, dict) else {}
    run, file = data.get('run') or {}, data.get('file') or {}
    project = data.get('project') or {}
    root = project.get('project_path', run.get('project_path', event['project_path']))
    before, after = receipt.get('before_manifest'), receipt.get('after_manifest')
    changed = [_join(root, name) for name in data.get('applied', ())]
    digest = file.get('sha256') or data.get('source_sha256') or ''
    if isinstance(before, dict) and isinstance(after, dict):
        changed = sorted(name for name in (before.keys() | after.keys()) if before.get(name) != after.get(name))
        digest = after.get(event['path'], digest)
    edit = data.get('source_edit') or {}
    execution = data.get('source_execution') or {}
    saved = edit.get('status') == 'committed' or execution.get('source_saved') is True
    if saved:
        digest = digest or edit.get('content_sha256') or execution.get('source_sha256') or ''
        if not changed and event['path'] and (edit.get('workspace_changed') or execution.get('workspace_changed')):
            changed.append(event['path'])
    code = run.get('exit_code', data.get('exit_code'))
    failed = (receipt.get('ok') is not True or bool(data.get('failure'))
              or run.get('state') in ('lost', 'failed', 'timeout')
              or (code not in (0, None) and run.get('state') != 'stopped'))
    event.update(phase='failed' if failed else 'finished', changed=bool(changed),
                 changed_paths=changed[:128], changed_count=len(changed), saved=saved,
                 project_path=root, revision=project.get('revision') or run.get('revision') or '',
                 sha256=digest, run_id=run.get('run_id', event['run_id']), run_state=run.get('state', ''),
                 stdout=_text(data.get('stdout'), 16384), stderr=_text(data.get('stderr'), 16384),
                 exit_code=code if type(code) is int else None,
                 message=_text(data.get('error') or data.get('failure') or run.get('error') or
                               data.get('message'), 512))
    if failed and not event['message']:
        event['message'] = f'Exited with code {code}' if code else 'Workspace operation failed.'


def _emit(controller, event, phase, *, receipt=None, content=None, message=''):
    """Never let display failures affect an operation or its evidence."""
    try:
        if controller is None or getattr(controller, '_closed', False) or getattr(controller, '_private_analysis_active', False):
            return
        from .generation_diagnostics import _PRIVATE_GENERATION
        if _PRIVATE_GENERATION.get():
            return
        emit = getattr(controller, 'emit', None)
        window = getattr(controller, 'window', None)
        if not callable(emit):
            return
        if (receipt and event['operation'] == 'project' and receipt.get('ok') is True
                and receipt.get('execution_scope') == 'isolated_vm_project'
                and receipt.get('session_id') == event['session_id']
                and getattr(controller, 'visual_monitor', None) is not None):
            run = (receipt.get('result') or {}).get('run') or {}
            if (run.get('agent_launch') is True and run.get('runtime') != 'editor'
                    and run.get('run_id') and (not event['run_id'] or run['run_id'] == event['run_id'])
                    and (run.get('preview') or {}).get('kind') in ('native', 'web')):
                # The monitor independently checks this ID using the configured
                # VM. Never forward URLs, private sockets, output, or source.
                emit('visual_run', session_id=event['session_id'], run_id=run['run_id'],
                     state=run.get('state'), mode=event['mode'])
        unopened = window is not None and getattr(window, 'code_workspace_dialog', None) is None
        if unopened and (receipt is None or event['kind'] not in ('read', 'write', 'run')
                         or event.get('mode') in _RUN_ONLY):
            return
        payload = dict(event, phase=phase, message=message, timestamp_ns=time.monotonic_ns())
        if receipt is not None:
            _observed(payload, receipt)
        elif (isinstance(content, str) and len(content) <= 65536
              and not any(ord(c) < 32 and c not in '\r\n\t' for c in content)
              and len(content.encode('utf8')) <= 65536):
            payload['draft_text'] = content  # Full proposed replacement only. Never a partial patch.
        if unopened:
            # The user can open Code mid-task. Retain only a navigation pointer,
            # never output, drafts or diagnostic text for an unopened window.
            if not recent_source(payload):
                return
            payload = {key: payload.get(key) for key in
                       ('session_id', 'phase', 'kind', 'path', 'changed_paths', 'saved', 'start_line', 'timestamp_ns')}
        emit('code_activity', activity=payload)
    except Exception:
        pass


def recent_source(event):
    """One in-memory source pointer. The UI rechecks the session and current manifest."""
    if (not event.get('session_id') or event.get('kind') not in ('read', 'write', 'run')
            or event.get('mode') in _RUN_ONLY
            or (event.get('phase') != 'finished' and not event.get('saved'))):
        return None
    path = event.get('path') or next(iter(event.get('changed_paths') or ()), '')
    if not path:
        return None
    try:
        path = relative_path(path)
    except (TypeError, ValueError):
        return None
    line = event.get('start_line') or 1
    return (event['session_id'], path, line if type(line) is int and line > 0 else 1)


def observe_operation(params, *, activity_id, request_id, session_id, controller, payload, dispatch):
    """Wrap one authorized leaf operation, including those inside a sequence."""
    op = params['operation']
    mode = payload['mode'] if payload else ''
    kind = _PROJECT.get(mode) if op == 'project' else _KINDS.get(op)
    if not kind:
        return dispatch()
    args = payload or params
    root = project_path(args.get('project_path', '')) if payload else ''
    # A controller is relative to the target run, whose root is only known
    # after dispatch. Never mark a same-named file at the workspace root.
    path = '' if mode == 'test' else _join(root, args.get('path') or args.get('entry', ''))
    event = dict(session_id=session_id, activity_id=activity_id, request_id=request_id,
                 operation=op, mode=mode, kind=kind, path=path, project_path=root,
                 start_line=args.get('start_line'), end_line=args.get('end_line'),
                 run_id=args.get('run_id', ''), exit_code=None, stdout='', stderr='',
                 sha256='', changed=False, changed_paths=[], saved=False)
    token = object()
    writing = kind in ('write', 'delete') or op in RUN_OPERATIONS
    if writing:
        # One-shot script tools can export an entire new /work snapshot.
        # The separate project launch runs a checkout and never takes this hold.
        writer = (session_id, None if op in RUN_OPERATIONS else path, args.get('paths', ()))
        with _LOCK:
            blocked = any(_matches(writer, *key) for key in _HOLDS)
            if not blocked:
                _WRITERS[token] = writer
        if blocked:
            message = ('The operator has reserved a file in Code. This operation could overwrite it. '
                       'No operation ran. Wait for release or continue with unrelated work.')
            _emit(controller, event, 'blocked', message=message)
            failure = dict(ok=False, operation=op, error=message, failure_stage='operator_file_hold',
                           execution_scope='operator_file_hold', error_type='OperatorFileHold',
                           execution_started=False, workspace_changed=False, actor='harley-pc',
                           session_id=session_id, request_id=request_id, correctness_verified=False)
            if payload:
                failure['result'] = dict(ok=False, message=message, execution_started=False)
            return failure
    try:
        content = args.get('content') if mode == 'save' or op in ('write', 'execute_code') else None
        _emit(controller, event, 'started', content=content)
        receipt = dispatch()
        _emit(controller, event, 'finished', receipt=receipt)
        return receipt
    except Exception as exc:
        _emit(controller, event, 'failed', message=_text(str(exc), 512))
        raise
    finally:
        if writing:
            with _LOCK:
                _WRITERS.pop(token, None)
