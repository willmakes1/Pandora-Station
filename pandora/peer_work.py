"""Audited, bounded joint work in the isolated VM; no host code execution."""
from __future__ import annotations

from contextlib import nullcontext
import json
import hashlib
import itertools
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import threading
import time
import uuid

from .agent_runtime import planning_reasoning
from .group_control import GroupControlWatcher
from .peer_planning import JSONCommandRemote, json_digest
from .peer_work_protocol import PROTOCOL_VERSION, parse_action, recent_history, work_messages
from .mini_task_contract import WORKSPACE_OPERATIONS as TOOLS, RUN_OPERATIONS, validate_mini_task
from .workspace_registry import MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS

ACTORS = ('harley-pc', 'mini-harley')


class UncertainTaskState(RuntimeError):
    """An uncertain mutation must be stopped, never silently replayed."""


class WorkRemote(JSONCommandRemote):
    """Long work calls remain cancellable; status/close use bounded control I/O."""
    def visual_test(self, payload, check):
        """One call for the full test. EOF interrupts the guest between batches."""
        if payload.get('op') != 'project_control' or payload['payload']['mode'] not in ('test', 'replay'):
            raise ValueError('Expected a visual test request.')
        check()
        with subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
            done = threading.Event()
            response = []
            def receive():
                try:
                    response.append(proc.stdout.readline(256 * 1024 + 1))
                finally:
                    done.set()
            try:
                proc.stdin.write(json.dumps(payload).encode() + b'\n')
                proc.stdin.flush()
                threading.Thread(target=receive, daemon=True).start()
                while not done.wait(.25):
                    check()
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if response and len(response[0]) <= 256 * 1024:
            try:
                reply = json.loads(response[0])
                if not proc.returncode and isinstance(reply, dict) and reply.get('ok') is True:
                    return reply['result']
            except (KeyError, ValueError):
                pass
        raise UncertainTaskState('Visual test connection ended. Observe the preview before further input.')

    def request(self, payload):
        if payload.get('op') not in {'work_respond', 'task_execute'}:
            return super().request(payload)
        result = self._respond(payload)
        if len(result.stdout) > 128 * 1024**2:
            raise RuntimeError('Remote work response exceeds its size limit.')
        try:
            value = json.loads(result.stdout)
        except ValueError:
            raise RuntimeError('Remote work returned invalid transport JSON.') from None
        if result.returncode or not isinstance(value, dict) or value.get('ok') is not True:
            kind = value.get('error_type') if isinstance(value, dict) else None
            safe = kind if kind in {'ValueError', 'PermissionError', 'TimeoutError', 'RuntimeError', 'OSError'} else 'WorkerError'
            raise RuntimeError(f'Remote work request failed ({safe}).')
        return value['result']


class SandboxClient:
    def __init__(self, remote, *, session_id=None):
        self.remote = remote
        self.session_id = session_id
        self._active = None

    def status(self):
        return self.remote.request({'op': 'status'})

    def open(self, session_id):
        return self.remote.request({'op': 'work_open', 'session_id': session_id})

    def close(self, session_id):
        return self.remote.request({'op': 'work_close', 'session_id': session_id})

    def result(self, session_id, request_id=None):
        value = {'op': 'task_status', 'session_id': session_id}
        if request_id is not None:
            value['request_id'] = request_id
        return self.remote.request(value)

    def snapshot(self, session_id):
        # This bounded read-only control RPC remains available after the
        # cancellable task/inference transport has been latched off.
        return self.remote.request({'op': 'task_snapshot', 'session_id': session_id})

    def invoke(self, params, cancel=None, request_id=None, actor='harley-pc', session_id=None,
               *, workspace_read_chars=None, character_policy=None):
        if actor not in ACTORS or not isinstance(params, dict) or params.get('operation') not in TOOLS:
            raise ValueError('Unknown work actor or operation.')
        params = validate_mini_task(params)
        if workspace_read_chars is not None and (type(workspace_read_chars) is not int or workspace_read_chars < 0):
            raise ValueError('Workspace read size must be a nonnegative integer; 0 disables its optional cap.')
        session = str(uuid.UUID(session_id or self.session_id))
        identifier = str(uuid.UUID(request_id)) if request_id else str(uuid.uuid4())
        if cancel is not None and cancel.is_set():
            raise InterruptedError('Sandbox work was cancelled before admission.')
        request = {'session_id': session, 'request_id': identifier, **params}
        envelope = {'op': 'task_execute', 'request': request, 'actor': actor}
        if workspace_read_chars is not None:
            envelope['workspace_read_chars'] = workspace_read_chars
        if character_policy is not None:
            from .limits_policy import policy_settings
            envelope['character_policy'] = policy_settings(character_policy)
        self._active = (session, identifier)
        monitor_done = threading.Event()
        def observe_cancel():
            while not monitor_done.wait(.05):
                if cancel is not None and cancel.is_set():
                    try:
                        self.cancel_pending()
                    except Exception:
                        pass  # Receipt reconciliation/final closure report actual state.
                    return
        monitor = threading.Thread(target=observe_cancel, daemon=True)
        if cancel is not None:
            monitor.start()
        try:
            receipt = self.remote.request(envelope)
        except Exception:
            # One read-only reconciliation; never resubmit an uncertain mutation.
            receipt = self.result(session, identifier)
            if not isinstance(receipt, dict) or 'ok' not in receipt:
                raise
        finally:
            monitor_done.set()
            self._active = None
        if (isinstance(receipt, dict) and receipt.get('session_id') == session
                and receipt.get('request_id') == identifier and receipt.get('status') == 'running'):
            self.close(session)
            raise UncertainTaskState('Prior sandbox operation is still running; session admission was closed.')
        if (not isinstance(receipt, dict) or receipt.get('session_id') != session
                or receipt.get('request_id') != identifier or receipt.get('actor') != actor
                or receipt.get('operation') != params['operation']):
            raise RuntimeError('Sandbox receipt identity does not match the requested action.')
        return receipt

    def cancel_pending(self):
        active = self._active
        self.remote.cancel_pending()
        if active is not None:
            self.close(active[0])  # Host operation closes admission and cancels executor jobs.


def configured_sandbox_client(config_path=None):
    from .workspace_backend import workspace_config_path
    path = Path(config_path) if config_path is not None else workspace_config_path()
    config = json.loads(path.read_text('utf8'))
    if config.get('executor_available') is not True:
        raise PermissionError('The owner has not enabled the VM sandbox executor.')
    if config_path is None:
        from .sandbox_runtime_sync import ensure_local_runtime
        ensure_local_runtime(path)
    session = config.get('task_session_id')
    if session is not None:
        session = str(uuid.UUID(session))
    return SandboxClient(WorkRemote(config['remote_argv'], timeout=None), session_id=session)


def _save(path, value, budget=None):
    temporary = path.with_suffix('.tmp')
    data = json.dumps(value, ensure_ascii=False, indent=2).encode('utf8')
    previous = path.stat().st_size if path.exists() else 0
    if budget is not None:
        if budget.snapshot()['stale']:
            budget.scan_now()
        reservation = budget.reserve(len(data))
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
        if budget is not None:
            actual = path.stat().st_size if path.exists() else 0
            budget.commit(reservation, max(0, actual - previous))


def _error(exc):
    return {'ok': False, 'error_type': type(exc).__name__, 'message': str(exc)[:800]}


def finish_evidence(history, current_manifest, actor, data_revision="no_volume"):
    """Validate execution/readback evidence, never a model's claim of success."""
    runs = [(index, row) for index, row in enumerate(history)
            if (row.get('action') or {}).get('action') in RUN_OPERATIONS
            and row.get('result', {}).get('ok') is True and row['result'].get('exit_code') == 0
            and data_revision is not None and row['result'].get('data_before', 'no_volume') ==
                row['result'].get('data_after', 'no_volume') == data_revision
            and row['result'].get('before_manifest') == row['result'].get('after_manifest') == current_manifest]
    if not current_manifest or not runs:
        return {'ok': False, 'error_type': 'UnverifiedFinish',
                'message': 'No successful Python execution is tied to the current unchanged artifacts.'}
    run_index, run = runs[-1]
    peer = next(name for name in ACTORS if name != run['actor'])
    reads = [(index, row) for index, row in enumerate(history[run_index + 1:], run_index + 1)
             if row.get('actor') == peer and (row.get('action') or {}).get('action') in {'read', 'read_lines'}
             and row.get('result', {}).get('ok') is True
             and row['result'].get('after_manifest') == current_manifest
             and row['result'].get('data_after', 'no_volume') == data_revision
             and row['result'].get('path') in current_manifest]
    if not reads:
        return {'ok': False, 'error_type': 'UnverifiedFinish',
                'message': 'The other peer has not read back current artifacts after the successful run.'}
    assessments = [row for row in history[reads[-1][0] + 1:]
                   if row.get('actor') == peer and (row.get('action') or {}).get('action') == 'discuss']
    if actor != peer and not assessments:
        return {'ok': False, 'error_type': 'UnverifiedFinish',
                'message': 'Peer readback has no subsequent peer assessment.'}
    return {'ok': True, 'verification_run_id': run['result']['request_id'],
            'verification_actor': run['actor'], 'peer_readback_actor': peer,
            'peer_readback_ids': [row['result']['request_id'] for _, row in reads],
            'artifact_manifest': current_manifest,
            'limitation': 'Successful Python execution and peer readback are observed; test quality and full goal correctness still require assessment.'}


def export_workspace(sandbox, session, directory, *, max_bytes=16 * 1024**2):
    """Read actual saved text into the audit, never execute or reopen a session."""
    destination = Path(directory).resolve()
    snapshot = sandbox.snapshot(session)
    if (not isinstance(snapshot, dict) or snapshot.get('ok') is not True
            or snapshot.get('read_only') is not True or snapshot.get('session_id') != session
            or not isinstance(snapshot.get('manifest'), dict) or not isinstance(snapshot.get('files'), dict)
            or set(snapshot['manifest']) != set(snapshot['files'])):
        raise ValueError('Workspace snapshot identity or read-only contract is invalid.')
    result = {'manifest': snapshot['manifest'], 'receipts': [snapshot],
              'exported': [], 'errors': [], 'bytes': 0}
    for name, expected in result['manifest'].items():
        try:
            relative = PurePosixPath(name)
            if (relative.is_absolute() or '..' in relative.parts or not relative.parts or ':' in name or '\\' in name
                    or getattr(os.path, 'isreserved', lambda _: False)(name)):
                raise ValueError('Unsafe exported artifact path.')
            target = destination.joinpath(*relative.parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('Artifact path leaves the export directory.')
            body = snapshot['files'][name]
            if not isinstance(body, str):
                raise ValueError('Artifact was not returned as complete text.')
            content = body.encode('utf8')
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('Artifact hash does not match the observed manifest.')
            if result['bytes'] + len(content) > max_bytes:
                raise ValueError('Workspace export reached its byte limit.')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            result['bytes'] += len(content)
            result['exported'].append({'path': name, 'sha256': expected, 'bytes': len(content)})
        except Exception as exc:
            result['errors'].append({'path': name, **_error(exc)})
    return result


class _CancelGroup:
    def __init__(self, remote, sandbox):
        self.remote, self.sandbox = remote, sandbox

    def cancel_pending(self):
        try:
            self.remote.cancel_pending()
        finally:
            self.sandbox.cancel_pending()


def run_work_session(client, remote, sandbox, *, context, system_prompt, artifact_dir,
                     group_store, max_turns_per_actor=None, max_seconds=None, session_id=None,
                     expected_mini_context_sha256=None, operator_cancel=None, progress=None,
                     application_client=False, budget=None, turn_thinking=None, specialist_settings=None,
                     memory=None):
    if max_turns_per_actor is not None and (type(max_turns_per_actor) is not int or max_turns_per_actor <= 0):
        raise ValueError('Optional turn limit must be a positive integer.')
    if max_seconds is not None and (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
                                    or not 1 <= max_seconds <= threading.TIMEOUT_MAX):
        raise ValueError('Optional time limit must be positive and supported by the system timer.')
    if specialist_settings is not None:
        from .specialist_runtime import prepare_conversation_client
        # Install the delegating owner before the watcher captures it, so group
        # cancellation and unload reach whichever cached model is actually active.
        client = prepare_conversation_client(client, specialist_settings, [])
    session = str(uuid.UUID(session_id)) if session_id else str(uuid.uuid4())
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'work_transcript.json'
    from .config import DATA, ROOT
    from .storage_budget import StorageBudget
    # The headless runner is a separate process from the GUI. Use its own
    # reservation ledger, counting the same whole-project storage inventory.
    if budget is None and directory.resolve().is_relative_to(DATA.resolve()):
        budget = StorageBudget(ROOT if DATA.is_relative_to(ROOT) else DATA, metadata_path=directory / 'storage_budget.json')
    report = {'session_id': session, 'protocol_version': PROTOCOL_VERSION,
        'started_epoch': time.time(), 'max_turns_per_actor': max_turns_per_actor,
        'max_seconds': max_seconds, 'context_sha256': json_digest(context), 'turns': [],
        'expected_mini_context_sha256': expected_mini_context_sha256,
        'history': [], 'errors': [], 'closed': False, 'outcome': 'running',
        'execution_scope': 'isolated shared VM workspace', 'owner_review_required': False,
        'tool_calls': 0, 'tasks_executed': 0, 'verified_finish': False}
    _save(directory / 'context.json', context, budget)
    _save(path, report, budget)
    cancel, timed_out = threading.Event(), threading.Event()
    cancellation = _CancelGroup(remote, sandbox)
    headless = {'running': True, 'pending': False, 'inference': False, 'state': 'Starting bounded work'}
    def publish():
        try:
            group_store.record_headless(session, **headless, resident=group_store.worker_resident(client))
        except Exception as exc:
            if _error(exc) not in report['errors']:
                report['errors'].append(_error(exc))
    watcher = GroupControlWatcher(group_store, cancel, client, cancellation, status_callback=publish, operator_cancel=operator_cancel)
    def expire():
        timed_out.set(); cancel.set()
        try:
            client.cancel()
        finally:
            cancellation.cancel_pending()
    timer = None
    if max_seconds is not None:
        timer = threading.Timer(max_seconds, expire)
        timer.daemon = True
    opened = False
    try:
        policy = group_store.status()
        if policy.get('review_required') is not False:
            raise PermissionError('Operator policy has not enabled work without prior review.')
        watcher.start(); watcher.require_awake()
        status = sandbox.status()
        if status.get('execution_available') is not True or status.get('review_required') is not False:
            raise PermissionError('Installed VM sandbox capability is unavailable.')
        if expected_mini_context_sha256 is not None and status.get('context_snapshot_sha256') != expected_mini_context_sha256:
            raise PermissionError('Installed Mini memory does not match this prepared session.')
        result = sandbox.open(session)
        if not result.get('opened') or result.get('session_id') != session:
            raise RuntimeError('VM work session was not opened.')
        opened = True
        report['initial_sandbox_status'] = status
        report['session_open_receipt'] = result
        if timer is not None:
            timer.start()
        for index in itertools.count() if max_turns_per_actor is None else range(2 * max_turns_per_actor):
            watcher.require_awake()
            if cancel.is_set():
                raise InterruptedError('Work session time limit or cancellation reached.')
            actor, own_turn = ACTORS[index % 2], index // 2 + 1
            reasoning = turn_thinking() if actor == ACTORS[0] and turn_thinking is not None else None
            if progress is not None:
                progress(actor, own_turn, None)
            request_id = str(uuid.uuid4())
            row = {'actor': actor, 'own_turn': own_turn, 'request_id': request_id,
                   'raw_json': '', 'complete': False}
            report['turns'].append(row)
            started = time.monotonic()
            headless.update(inference=actor == ACTORS[0], pending=True, state=f'{actor} choosing work')
            publish(); _save(path, report, budget)
            try:
                recent, skipped = recent_history(report['history'])
                if actor == ACTORS[0]:
                    messages = work_messages(actor, context, recent, own_turn,
                                             max_turns_per_actor, system_prompt, history_start=skipped)
                    if specialist_settings is not None:
                        from .specialist_runtime import prepare_planning_client, planning_coding_task
                        client = prepare_planning_client(client, specialist_settings, messages,
                            coding_task=planning_coding_task(context, report['history']), scope='work-together session')
                    row.update(messages=messages, prompt_sha256=json_digest(messages), model=client.model_id)
                    _save(path, report, budget)
                    with planning_reasoning(reasoning) if reasoning is not None else nullcontext():
                        for token in client.stream_peer_work(client.model_id, messages, cancel):
                            if not cancel.is_set():
                                row['raw_json'] += token
                            if len(row['raw_json']) > 128 * 1024**2:
                                raise ValueError('Work response exceeds its text limit.')
                    row['metrics'] = dict(client.last_metrics)
                    row['model'] = getattr(client, 'model_id', row['model'])
                else:
                    request = {'op': 'work_respond', 'session_id': session, 'request_id': request_id,
                               'history': recent, 'history_start': skipped, 'own_turn': own_turn, 'max_turns': max_turns_per_actor}
                    response = remote.request(request)
                    row['remote_response'] = response
                    row['raw_json'] = response.get('reply', '')
                    if (response.get('session_id') != session or response.get('request_id') != request_id
                            or response.get('node_id') != actor or response.get('review_required') is not False):
                        raise ValueError('Mini work response identity or permission does not match this turn.')
                    if expected_mini_context_sha256 is not None and response.get('context_snapshot_sha256') != expected_mini_context_sha256:
                        raise InterruptedError('Mini memory changed during this prepared session.')
                    row.update(model=response.get('model'), prompt_sha256=response.get('prompt_sha256'))
                    if response.get('hit_output_limit') or response.get('finish_reason') == 'length':
                        raise ValueError('Peer response reached its output limit and is incomplete.')
                watcher.require_awake()
                if group_store.status().get('review_required') is not False:
                    raise InterruptedError('Operator policy now requires review; work admission stopped.')
                if cancel.is_set():
                    raise InterruptedError('Work session was cancelled.')
                action = parse_action(row['raw_json'])
                row['action'], row['complete'] = action, True
                headless.update(inference=False, state=f'{actor}: {action["action"]}')
                publish()
                if action['action'] in TOOLS:
                    from .mini_task import checkpoint_before_workspace_effect
                    checkpoint_before_workspace_effect(memory, action['action'])
                    watcher.require_awake()
                    if cancel.is_set():
                        raise InterruptedError('Work session was cancelled.')
                    receipt = sandbox.invoke({'operation': action['action'], **action['parameters']},
                        cancel=cancel, request_id=request_id, actor=actor, session_id=session)
                    report['tool_calls'] += 1
                    if action['action'] in ({'write', 'append', 'edit', 'replace_lines', 'delete'} | RUN_OPERATIONS) and receipt.get('ok') is True:
                        report['tasks_executed'] += 1
                elif action['action'] == 'reference':
                    from .reference_library import inspect_references
                    args = dict(action['parameters'], section='references')
                    args['offset'] = int(args['offset'])
                    page = inspect_references(args, cancel=cancel)
                    receipt = {'ok': True, 'reference': page}
                    report['tool_calls'] += 1
                elif action['action'] == 'finish':
                    listing = sandbox.invoke({'operation': 'list'}, cancel=cancel,
                        actor=actor, session_id=session)
                    report.setdefault('verification_observations', []).append(listing)
                    report['tool_calls'] += 1
                    receipt = finish_evidence(report['history'], listing.get('after_manifest', {}) if listing.get('ok') else {}, actor, listing.get('data_after', 'no_volume'))
                    if receipt['ok']:
                        report.update(outcome='finished_with_execution_evidence', verified_finish=True)
                elif action['action'] == 'wait':
                    receipt = {'ok': True, 'wait_reason': action['parameters']['reason']}
                    report['outcome'] = 'model_chose_wait'
                else:
                    receipt = {'ok': True, 'delivered_to_peer': True, 'text': action['parameters']['text']}
                row['result'] = receipt
                report['history'].append({'actor': actor, 'action': action, 'result': receipt})
            except Exception as exc:
                row['result'] = ({'ok': False, 'error_type': 'SessionTimeLimit',
                                  'message': 'Session time limit reached.', 'original_error': _error(exc)}
                                 if timed_out.is_set() else _error(exc))
                report['history'].append({'actor': actor, 'action': row.get('action'), 'result': row['result']})
                if cancel.is_set() or isinstance(exc, (InterruptedError, UncertainTaskState)):
                    raise
            finally:
                row['elapsed_seconds'] = round(time.monotonic() - started, 3)
                headless.update(inference=False, pending=False)
                _save(path, report, budget)
                if progress is not None:
                    progress(actor, own_turn, row)
            if report['outcome'] in {'finished_with_execution_evidence', 'model_chose_wait'}:
                break
        if report['outcome'] == 'running':
            report['outcome'] = 'turn_limit_reached'
    except Exception as exc:
        report['errors'].append({'ok': False, 'error_type': 'SessionTimeLimit',
                                'message': 'Session time limit reached.', 'original_error': _error(exc)}
                               if timed_out.is_set() else _error(exc))
        report['outcome'] = 'time_limit_reached' if timed_out.is_set() else 'interrupted' if watcher.interrupted else 'session_error'
        if timed_out.is_set():
            report['stop_reason'] = 'Session time limit reached'
    finally:
        if timer is not None:
            timer.cancel()
        cancel.set()
        if opened:
            try:
                report['session_close_receipt'] = sandbox.close(session)
            except Exception as exc:
                report['errors'].append(_error(exc))
            try:
                report['final_sandbox_status'] = sandbox.result(session)
            except Exception as exc:
                report['errors'].append(_error(exc))
            try:
                report['workspace_export'] = export_workspace(sandbox, session, directory / 'workspace')
            except Exception as exc:
                report['workspace_export'] = {'errors': [_error(exc)], 'exported': []}
        try:
            report['remote_final_status'] = sandbox.status()
            report['admission_closed'] = ('active_work_session' in report['remote_final_status']
                and report['remote_final_status']['active_work_session'] != session)
        except Exception as exc:
            report['errors'].append(_error(exc)); report['admission_closed'] = False
        headless.update(inference=False, pending=False, state='Work session ended')
        try:
            watcher.check()
            if not application_client and watcher.retain_resident and group_store.worker_resident(client):
                report['resident_until_stop'] = True
                headless['state'] = 'Work stopped; resident until Stop'
                publish(); _save(path, report, budget)
                watcher.hold_until_stop()
        finally:
            watcher.close()
            if not application_client:
                client.close()
            headless.update(running=False, state='Work session closed')
            publish()
            report.update(closed=True, ended_epoch=time.time())
            _save(path, report, budget)
    return report
