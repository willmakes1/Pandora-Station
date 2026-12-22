"""Headless peer with separately enabled, isolated workspace tools.

This module is deliberately stdlib-only and can be installed with
collaboration_mailbox.py without installing Pandora's Windows UI or tools.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import uuid

try:
    from .collaboration_mailbox import CollaborationMailbox
    from .peer_dialogue import PROTOCOL_VERSION, compact_memory, context_audit, identity, meeting_contract, peer_message, turn_control
except ImportError:  # Standalone installation inside the guest.
    from collaboration_mailbox import CollaborationMailbox
    from peer_dialogue import PROTOCOL_VERSION, compact_memory, context_audit, identity, meeting_contract, peer_message, turn_control

MAX_WIRE_BYTES = 128 * 1024**2
MAX_PROMPT_CHARS = 18000
PLANNING_STYLE = " You use a small CPU model. Aim for at most 110 words."


def _installed_worker_identity(pid):
    """Return only the exact installed worker identity, never a model/server PID."""
    if sys.platform != 'linux':
        return None
    try:
        proc = Path('/proc') / str(pid)
        command = (proc/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        expected = [b'/usr/bin/python3', b'/opt/mini-harley/mini_harley_worker.py',
                    b'--config', b'/opt/mini-harley/config.json']
        if command != expected:
            return None
        uid = next(line for line in (proc/'status').read_text().splitlines() if line.startswith('Uid:')).split()[1:]
        if not all(int(value) == os.getuid() for value in uid):
            return None
        tail = (proc/'stat').read_text().rsplit(')', 1)[1].split()
        if tail[0] == 'Z':
            return None
        return {'pid': pid, 'uid': os.getuid(), 'start_tick': tail[19]}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def _terminate_installed_worker(identity):
    """Terminate one identity-checked HTTP worker; native model stays loaded."""
    if identity['pid'] == os.getpid() or _installed_worker_identity(identity['pid']) != identity:
        return False
    try:
        descriptor = os.pidfd_open(identity['pid'])
    except ProcessLookupError:
        return True
    try:
        if _installed_worker_identity(identity['pid']) != identity:
            return False
        try:
            signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        except ProcessLookupError:
            return True
    finally:
        os.close(descriptor)
    for _ in range(40):
        if _installed_worker_identity(identity['pid']) != identity:
            return True
        time.sleep(.05)
    raise RuntimeError('Owned HTTP worker did not exit after cancellation')


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compact_context(context):
    return compact_memory(context)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoint redirects are forbidden")


class MiniHarleyWorker:
    def __init__(self, config, completion=None):
        self.config = dict(config)
        if config.get("planning_only") is not True and config.get("bounded_work_enabled") is not True:
            raise ValueError("An installed planning or bounded-work capability is required.")
        self.review_required = config.get("owner_review_required", True)
        if type(self.review_required) is not bool:
            raise ValueError("Owner review policy must be a boolean")
        self.work_enabled = config.get("bounded_work_enabled", False)
        if type(self.work_enabled) is not bool:
            raise ValueError("Work capability must be a boolean")
        self.node = config["node_id"]
        self.peer = config["peer_id"]
        self.root = Path(config["state_dir"]).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.mailbox = CollaborationMailbox(self.root / "mailbox.sqlite", self.node,
                                             config["node_tokens"])
        self.db = sqlite3.connect(str(self.root / "turns.sqlite"))
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("CREATE TABLE IF NOT EXISTS turns (id TEXT PRIMARY KEY, digest TEXT NOT NULL, status TEXT NOT NULL, result TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS work_admission (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS work_inference (request_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, pid INTEGER NOT NULL, uid INTEGER NOT NULL, start_tick TEXT NOT NULL)")
        self.db.commit()
        self.completion = completion or self._complete
        self._native_completion = completion is None
        self.work_completion = completion or (lambda messages: self._complete(messages, work=True))

    def _complete(self, messages, *, work=False):
        endpoint = self.config["model_endpoint"].rstrip("/")
        url = urlsplit(endpoint)
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "::1")
                or url.username or url.password or url.path not in ("", "/")
                or url.query or url.fragment):
            raise ValueError("Model endpoint must be a local guest loopback server.")
        output_limit = self.config.get('max_work_tokens', 0) if work else self.config.get('max_tokens', 0)
        if type(output_limit) is not int or output_limit < 0:
            raise ValueError('Output limit must be zero for unlimited generation or a positive integer.')
        payload = {"model": self.config["model_id"], "messages": messages,
                   "temperature": 0, "seed": 0, "stream": False,
                   "max_tokens": output_limit or -1}
        if work:
            try:
                from .peer_work_protocol import work_grammar
            except ImportError:
                from peer_work_protocol import work_grammar
            payload['grammar'] = work_grammar()
        request = urllib.request.Request(endpoint + "/v1/chat/completions",
            data=encode(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        # No proxies, cloud fallback, installers, or model downloads.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        started = time.monotonic()
        with opener.open(request, timeout=None if work else 900) as response:
            raw = response.read(MAX_WIRE_BYTES + 1)
        if len(raw) > MAX_WIRE_BYTES:
            raise ValueError("Oversized model response")
        result = json.loads(raw)
        choice = result["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty or invalid model text")
        usage = result.get("usage", {})
        count = usage.get("completion_tokens") if isinstance(usage, dict) else None
        hit_limit = bool(output_limit and type(count) is int and count >= output_limit)
        # This installed server can label an n_predict cutoff as "stop".
        # Treat an exhausted budget conservatively; never pass partial text on
        # as a finished contribution, even when the reported reason says stop.
        return {"reply": content, "elapsed_seconds": round(time.monotonic() - started, 3),
                "finish_reason": "length" if hit_limit else choice.get("finish_reason"),
                "reported_finish_reason": choice.get("finish_reason"), "usage": usage,
                "output_token_limit": output_limit, "hit_output_limit": hit_limit,
                "model": result.get("model", self.config["model_id"])}

    def _executor(self, *, read_chars=None, legacy_read_defaults=False):
        try:
            from .mini_task_executor import MiniTaskExecutor
            from .workspace_registry import DEFAULT_FILE_READ_CHARS
        except ImportError:
            from mini_task_executor import MiniTaskExecutor
            from workspace_registry import DEFAULT_FILE_READ_CHARS
        return MiniTaskExecutor(self.root / 'tasks', enabled=self.work_enabled,
                                data_mount=self.config.get('data_mount'),
                                read_chars=DEFAULT_FILE_READ_CHARS if read_chars is None else read_chars,
                                legacy_read_defaults=legacy_read_defaults)

    def _active_work(self):
        row = self.db.execute("SELECT value FROM work_admission WHERE key='active_session'").fetchone()
        return row[0] if row and row[0] else None

    def _require_work(self, session_id):
        if not self.work_enabled or self.review_required:
            raise PermissionError('Sandbox work is not enabled by installed owner policy')
        if str(uuid.UUID(session_id)) != session_id or self._active_work() != session_id:
            raise PermissionError('No matching active work session')

    def _close_work(self, session_id=None):
        active = self._active_work()
        if session_id is not None and session_id != active:
            if active:
                raise ValueError('A different work session is active')
        target = active or session_id
        self.db.execute("INSERT OR REPLACE INTO work_admission VALUES ('active_session','')")
        self.db.commit()
        canceled = self._executor().cancel(target) if target and self.work_enabled else None
        project_runs = []
        if target and self.work_enabled:
            try:
                from .project_runtime import stop_workspace_projects
            except ImportError:
                from project_runtime import stop_workspace_projects
            project_runs = stop_workspace_projects(self._executor(), target)
        inference_cancel = self._cancel_work_inference(target) if target else None
        return {'closed': True, 'session_id': target, 'cancel': canceled, 'inference_cancel': inference_cancel,
                'project_runs_stopped': project_runs}

    def _record_work_inference(self, session, request_id):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self._require_work(session)
            if self._native_completion:
                identity = _installed_worker_identity(os.getpid())
                if identity is None:
                    raise RuntimeError('Native work inference requires the installed Linux worker')
                self.db.execute('INSERT INTO work_inference VALUES (?,?,?,?,?)',
                    (request_id, session, identity['pid'], identity['uid'], identity['start_tick']))
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise

    def _cancel_work_inference(self, session):
        rows = self.db.execute("SELECT w.request_id,w.pid,w.uid,w.start_tick FROM work_inference w JOIN turns t ON t.id=w.request_id WHERE w.session_id=? AND t.status='running'", (session,)).fetchall()
        result = {'terminated_http_workers': [], 'skipped': [], 'native_model_restarted': False}
        for request_id, pid, uid, start in rows:
            if pid == os.getpid():
                result['skipped'].append({'request_id': request_id, 'reason': 'current_process_fenced'})
                continue
            identity = {'pid': pid, 'uid': uid, 'start_tick': start}
            current = _installed_worker_identity(pid)
            if current != identity:
                result['skipped'].append({'request_id': request_id, 'reason': 'process_identity_changed'})
                continue
            if not _terminate_installed_worker(identity):
                result['skipped'].append({'request_id': request_id, 'reason': 'process_identity_changed'})
                continue
            failed = {'error_type': 'WorkSessionClosed', 'request_id': request_id, 'session_id': session,
                      'worker_pid': pid, 'cancelled_epoch': time.time(), 'retryable': False,
                      'provenance': 'controller closed admitted work session; owned HTTP worker terminated'}
            self.db.execute("UPDATE turns SET status='failed',result=? WHERE id=? AND status='running'", (encode(failed), request_id))
            self.db.execute('DELETE FROM work_inference WHERE request_id=?', (request_id,))
            self.db.commit()
            result['terminated_http_workers'].append({'request_id': request_id, **identity})
        return result

    def respond_work(self, request):
        session = request['session_id']
        self._require_work(session)
        try:
            from .peer_work_protocol import work_messages, parse_action, PROTOCOL_VERSION as WORK_PROTOCOL_VERSION
        except ImportError:
            from peer_work_protocol import work_messages, parse_action, PROTOCOL_VERSION as WORK_PROTOCOL_VERSION
        request_id = str(uuid.UUID(request['request_id']))
        history = request['history']
        own_turn = request['own_turn']
        skipped = request.get('history_start', 0)
        if not isinstance(history, list) or len(history) > 16 or type(own_turn) is not int:
            raise ValueError('Invalid shared history or work turn')
        if 'history_start' in request:
            valid = (type(skipped) is int and skipped >= 0 and skipped + len(history) == 2 * own_turn - 1
                     and all(isinstance(row, dict) and row.get('actor') == ('harley-pc', 'mini-harley')[(skipped+i) % 2]
                             for i, row in enumerate(history)))
        else:
            # Older callers send the full transcript without a window offset.
            valid = own_turn == 1 + sum(isinstance(row, dict) and row.get('actor') == self.node for row in history)
        if not valid:
            raise ValueError('Work turn does not match actual shared history')
        raw_context = Path(self.config['context_file']).read_bytes()
        if len(raw_context) > 32000:
            raise ValueError('Local context snapshot is oversized')
        context = json.loads(raw_context)
        messages = work_messages(self.node, context, history, own_turn, request['max_turns'], history_start=skipped)
        messages = [{k:v for k,v in row.items() if k in ('role','content')} for row in messages]
        if sum(len(row['content']) for row in messages) > 26000:
            raise ValueError('Work context exceeds Mini budget')
        digest = hashlib.sha256(encode({'session_id': session, 'messages': messages, 'mode': 'bounded_work'}).encode()).hexdigest()
        previous = self.db.execute('SELECT digest,status,result FROM turns WHERE id=?',(request_id,)).fetchone()
        if previous:
            if previous[0] != digest:
                raise ValueError('Work request ID reused with different input')
            if previous[1] == 'complete':
                return json.loads(previous[2])
            raise RuntimeError('Prior work inference is unfinished; inspect without retrying')
        self.db.execute('INSERT INTO turns VALUES (?,?,?,?)',(request_id,digest,'running','{}'))
        self.db.commit()
        try:
            self._record_work_inference(session, request_id)
            result = self.work_completion(messages)
            self._require_work(session)  # A concurrent Pause fences the returned action.
            result.update(request_id=request_id, node_id=self.node, session_id=session,
                          prompt_sha256=digest, context_snapshot_sha256=hashlib.sha256(raw_context).hexdigest(),
                          review_required=False, work_protocol=WORK_PROTOCOL_VERSION)
            try:
                result['parsed_action'] = parse_action(result['reply'])
            except (ValueError, TypeError) as exc:
                result['parse_error'] = str(exc)[:240]
            self.db.execute("UPDATE turns SET status='complete',result=? WHERE id=?",(encode(result),request_id))
            self.db.commit()
            return result
        except Exception as exc:
            self.db.execute("UPDATE turns SET status='failed',result=? WHERE id=?",(encode({'error_type':type(exc).__name__}),request_id))
            self.db.commit()
            raise
        finally:
            self.db.execute('DELETE FROM work_inference WHERE request_id=? AND pid=?', (request_id, os.getpid()))
            self.db.commit()

    def respond(self, request):
        requested_review = request.get("review_required", self.review_required)
        if type(requested_review) is not bool or requested_review != self.review_required:
            raise ValueError("Request does not match installed owner review policy")
        turn_id = str(uuid.UUID(request["request_id"]))
        messages = request.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 16:
            raise ValueError("Expected 1–16 messages")
        if any(not isinstance(m, dict) or set(m) != {"role", "content"}
               or m["role"] not in ("user", "assistant")
               or not isinstance(m["content"], str) for m in messages):
            raise ValueError("Only text messages are supported")
        context_path = self.config.get("context_file")
        context = {}
        context_sha256 = None
        if context_path:
            raw_context = Path(context_path).read_bytes()
            if len(raw_context) > 32000:
                raise ValueError("Local context snapshot is oversized")
            context = json.loads(raw_context)
            context_sha256 = hashlib.sha256(raw_context).hexdigest()
        brief = compact_context(context)
        own_turn = request.get("own_turn", 1 + sum(m["role"] == "assistant" for m in messages))
        total_turns = request.get("total_turns", 3)
        if own_turn != 1 + sum(m["role"] == "assistant" for m in messages):
            raise ValueError("Meeting turn does not match the actual exchange history")
        control = turn_control(self.node, self.peer, own_turn, total_turns,
                               review_required=self.review_required)
        history = [peer_message(self.peer, m["content"]) if m["role"] == "user" else dict(m)
                   for m in messages]
        messages = [{"role": "system", "content": identity(self.node, self.peer) +
                     meeting_contract(self.review_required) + PLANNING_STYLE +
                     "\nSelected saved fields (attributed data):\n" + encode(brief)}] + history + [control]
        if sum(len(m["content"]) for m in messages) > MAX_PROMPT_CHARS:
            raise ValueError("Prompt exceeds the small peer's context budget")
        kind = request.get("kind", "discuss")
        if kind not in ("intro", "discuss", "propose"):
            raise ValueError("Only introduction, discussion or proposals are allowed")
        digest = hashlib.sha256(encode({"messages": messages, "kind": kind}).encode()).hexdigest()
        row = self.db.execute("SELECT digest,status,result FROM turns WHERE id=?", (turn_id,)).fetchone()
        if row:
            if row[0] != digest:
                raise ValueError("Turn ID reused with different input")
            if row[1] == "complete":
                return json.loads(row[2])
            raise RuntimeError("Prior turn is incomplete or failed; inspect it before any retry.")
        if self.mailbox.status().get("paused"):
            raise PermissionError("Planning session is paused or ended; a new session must be opened by the controller")
        self.db.execute("INSERT INTO turns VALUES (?,?,?,?)", (turn_id, digest, "running", "{}"))
        self.db.commit()
        try:
            result = self.completion(messages)
            envelope = self.mailbox.transport_envelope(self.mailbox.send(kind, {"text": result["reply"]},
                recipient_id=self.peer, request_id=turn_id))
            result.update({"request_id": turn_id, "node_id": self.node,
                           "planning_only": True, "envelope": envelope,
                           "review_required": self.review_required,
                           "prompt_sha256": digest, "tasks_executed": 0,
                           "context_snapshot_sha256": context_sha256,
                           "context_projection": "exact_fields_v3", "dialogue_protocol": PROTOCOL_VERSION,
                           "context_audit": context_audit(context),
                           "context_brief_sha256": hashlib.sha256(encode(brief).encode()).hexdigest()})
            self.db.execute("UPDATE turns SET status='complete',result=? WHERE id=?", (encode(result), turn_id))
            self.db.commit()
            return result
        except Exception as exc:
            self.db.execute("UPDATE turns SET status='failed',result=? WHERE id=?",
                            (encode({"error_type": type(exc).__name__}), turn_id))
            self.db.commit()
            raise

    def handle(self, request, *, file_stream=None, import_stream=None):
        if not isinstance(request, dict):
            raise ValueError("Expected a JSON object")
        operation = request.get("op")
        if operation in {'project_control', 'project_stream', 'project_takeover', 'browser_controller'}:
            if not self.work_enabled or self.review_required:
                raise PermissionError('Project access is disabled by installed owner policy')
            try:
                from .project_contract import identifier, validate_project, ProjectSourceMissing
                from .project_runtime import execute_project, connect_run_socket, transfer_input
                from .project_transport import relay_preview
            except ImportError:
                from project_contract import identifier, validate_project, ProjectSourceMissing
                from project_runtime import execute_project, connect_run_socket, transfer_input
                from project_transport import relay_preview
            session = identifier(request.get('session_id'))
            if operation == 'browser_controller':
                if (set(request) != {'op', 'session_id', 'controller'}
                        or file_stream is None or import_stream is None):
                    raise ValueError('Browser controller requires a duplex channel.')
                try:
                    from .project_exercise import browser_channel
                except ImportError:
                    from project_exercise import browser_channel
                self._require_work(session)
                return browser_channel(self._executor(), session, request['controller'], import_stream,
                                       file_stream, lambda: self._require_work(session))
            if operation == 'project_takeover':
                if set(request) != {'op','session_id','run_id','owner'}:
                    raise ValueError('Invalid project control transfer.')
                self._require_work(session)
                return transfer_input(self._executor(), session, identifier(request['run_id']), request['owner'])
            if operation == 'project_stream':
                if set(request) != {'op', 'session_id', 'run_id'} or file_stream is None or import_stream is None:
                    raise ValueError('Project preview requires the fixed duplex transfer channel')
                self._require_work(session)
                connection = connect_run_socket(self._executor(), session, identifier(request.get('run_id')))
                relay_preview(connection, import_stream, file_stream)
                return None
            if set(request) not in ({'op', 'session_id', 'payload'}, {'op', 'session_id', 'payload', 'request_id'}):
                raise ValueError('Invalid project request fields')
            payload = validate_project(request.get('payload'))
            if payload['mode'] in {'save', 'launch', 'stop', 'apply', 'observe', 'interact', 'test', 'replay'}:
                self._require_work(session)
            options = {}
            if payload['mode'] in ('test', 'replay'):
                # The client holds stdin open for the lifetime of a test.
                # Closing the pipe revokes the request without another RPC.
                import select
                if import_stream is None:
                    raise PermissionError('A visual test requires a cancellable channel.')
                poll = select.poll()
                poll.register(import_stream, select.POLLIN | select.POLLHUP | select.POLLERR)
                def check_session():
                    if poll.poll(0):
                        raise InterruptedError('Visual test connection closed.')
                    self._require_work(session)
                options['test_check'] = check_session
            if 'request_id' in request:
                if payload['mode'] != 'launch' and 'run_id' not in payload:
                    raise ValueError('This project operation does not accept a request identity')
                options['request_id'] = identifier(request['request_id'])
            try:
                result = execute_project(self._executor(), session, payload, **options)
            except (ValueError, RuntimeError, OSError) as exc:
                if isinstance(exc, ProjectSourceMissing):
                    return {'ok': False, 'error': 'FileNotFoundError', 'message': str(exc),
                            'file_state': dict(exc.file_state), 'code_executed': False}
                try:
                    from .workspace_edits import SourceEditError
                except ImportError:
                    from workspace_edits import SourceEditError
                if not isinstance(exc, SourceEditError):
                    return {'ok': False, 'error': type(exc).__name__, 'message': str(exc)}
                details = {key: value for key, value in exc.details.items() if key != 'context'}
                return {'ok': False, 'error': 'source_conflict', 'message': str(exc),
                        'source_edit': details, 'code_executed': False}
            if payload['mode'] == 'launch':
                try:
                    self._require_work(session)
                except PermissionError:
                    # Deactivation may race a supervisor's startup. Revoke that
                    # exact new run, never reopen work admission automatically.
                    run_id = (result.get('run') or {}).get('run_id')
                    if run_id:
                        execute_project(self._executor(), session, {'mode': 'stop', 'run_id': run_id})
                    raise
            return result
        if (self.config.get('collaboration_enabled', True) is not True
                and operation in {'receive', 'respond', 'work_respond', 'outbox', 'ack'}):
            raise PermissionError('Peer communication is disabled on the local workspace executor')
        if operation == 'vm_file_import':
            if import_stream is None or file_stream is None:
                raise ValueError('Asset import requires the fixed binary transfer channel')
            self._require_work(request['session_id'])
            try:
                from .mini_workspace_view import stream_workspace_import
            except ImportError:
                from mini_workspace_view import stream_workspace_import
            return stream_workspace_import(self._executor(), request, import_stream, file_stream,
                                           check=lambda: self._require_work(request['session_id']))
        if operation in {'vm_file_sessions', 'vm_file_list', 'vm_file_stream'}:
            if not self.work_enabled:
                raise PermissionError('Mini workspaces are disabled')
            try:
                from .mini_workspace_view import workspace_sessions, workspace_entries, stream_workspace_file
            except ImportError:
                from mini_workspace_view import workspace_sessions, workspace_entries, stream_workspace_file
            executor = self._executor()
            if operation == 'vm_file_sessions' and set(request) == {'op'}:
                return workspace_sessions(executor)
            if operation == 'vm_file_list' and set(request) == {'op', 'session_id', 'area', 'path', 'offset'}:
                return workspace_entries(executor, request['session_id'], request['area'], request['path'], request['offset'])
            if (operation == 'vm_file_stream' and file_stream is not None
                    and set(request) == {'op', 'session_id', 'area', 'path', 'maximum'}):
                stream_workspace_file(executor, request['session_id'], request['area'], request['path'],
                                      request['maximum'], file_stream)
                return None
            raise ValueError('Invalid workspace file request')
        if operation == "status":
            capabilities = self._executor().status() if self.work_enabled else {'execution_available': False}
            context_path = self.config.get('context_file')
            context_hash = hashlib.sha256(Path(context_path).read_bytes()).hexdigest() if context_path else None
            return {"node_id": self.node, "model_id": self.config["model_id"],
                    "context_snapshot_sha256": context_hash,
                    "mailbox": self.mailbox.status(), "planning_only": not self.work_enabled,
                    "planning_channel_only": True,
                    "review_required": self.review_required,
                    "execution_available": capabilities.get('execution_available', False), "active_work_session": self._active_work(),
                    "blender_available": capabilities.get('blender_available', False),
                    'cad_available': capabilities.get('cad_available', False),
                    'slicer_available': capabilities.get('slicer_available', False),
                    'documents_available': capabilities.get('documents_available', False),
                    "sandbox_scope": 'isolated_text_workspace' if capabilities.get('execution_available') else None,
                    "execution_limits": capabilities.get("limits", {}),
                    "execution_scope": "isolated VM Python, text workspace and private data files" if self.work_enabled else None,
                    "tasks_executed": None if self.work_enabled else 0}
        if operation == 'work_open':
            if not self.work_enabled or self.review_required:
                raise PermissionError('Sandbox work is not enabled by installed owner policy')
            session = request['session_id']
            if str(uuid.UUID(session)) != session:
                raise ValueError('Expected a canonical session UUID')
            self.db.execute('BEGIN IMMEDIATE')
            try:
                active = self._active_work()
                if active and active != session:
                    raise PermissionError('Another work session is active')
                self._executor().register_workspace(session)
                self.db.execute("INSERT OR REPLACE INTO work_admission VALUES ('active_session',?)",(session,))
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
            return {'opened': True, 'session_id': session, 'review_required': False}
        if operation == 'work_close':
            return self._close_work(request['session_id'])
        if operation == 'work_respond':
            return self.respond_work(request)
        if operation == 'task_execute':
            task = request['request']
            self._require_work(task['session_id'])
            actor = request['actor']
            if actor not in (self.node, self.peer):
                raise ValueError('Unknown work actor')
            try:
                from .workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS
            except ImportError:
                from workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS
            # Older running hosts expect 3000-character default pages and a
            # 5000-character ceiling. Preserve their receipts during upgrades.
            legacy_reads = 'workspace_read_chars' not in request
            read_chars = request.get('workspace_read_chars', 5000)
            if type(read_chars) is not int or read_chars < 0:
                raise ValueError('Workspace read size must be a nonnegative integer.')
            try:
                from .limits_policy import limit_scope
            except ImportError:
                from limits_policy import limit_scope
            # No guest settings fallback: this host-authorized snapshot is part
            # of the request, never model-supplied task parameters.
            with limit_scope(request.get('character_policy', {})):
                return self._executor(read_chars=read_chars, legacy_read_defaults=legacy_reads).execute(task, actor=actor)
        if operation == 'task_status':
            if request.get('request_id'):
                return self._executor().receipt(request['session_id'],request['request_id'])
            return self._executor().status(request.get('session_id'))
        if operation == 'task_snapshot':
            if not self.work_enabled or set(request) != {'op', 'session_id'}:
                raise PermissionError('Only an enabled workspace snapshot is available')
            session = request['session_id']
            if str(uuid.UUID(session)) != session:
                raise ValueError('Expected a canonical session UUID')
            if self._active_work() == session:
                raise PermissionError('Close work admission before exporting a snapshot')
            executor = self._executor()
            if executor.status(session).get('running'):
                raise RuntimeError('Workspace operations have not finished draining')
            # This is operator readback after closure, never model execution.
            # The executor validates the atomically saved, bounded text bundle.
            files = executor._files(session)
            return {'ok': True, 'session_id': session, 'read_only': True, 'files': files,
                    'manifest': {path: hashlib.sha256(content.encode('utf8')).hexdigest()
                                 for path, content in files.items()}}
        if operation == "receive":
            return self.mailbox.receive(request["envelope"], token=request["token"])
        if operation == "respond":
            return self.respond(request)
        if operation == "pause":
            self._close_work()
            return self.mailbox.pause(request_id=request["request_id"],
                                      reason=request.get("reason", "Waiting for User's review" if self.review_required
                                                         else "Bounded planning session ended"))
        if operation == "outbox":
            return self.mailbox.export_unacknowledged(limit=100)
        if operation == "ack":
            return self.mailbox.acknowledge_delivery(request["request_id"])
        if operation == "transcript":
            return {"turns": [json.loads(row[0]) for row in self.db.execute(
                "SELECT result FROM turns WHERE status='complete' ORDER BY rowid LIMIT 100")],
                "tasks_executed": 0}
        raise PermissionError("Operation unavailable: this peer can only discuss, propose and pause.")

    def close(self):
        self.db.close()
        close = getattr(self.mailbox, "close", None)
        if close:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    worker = MiniHarleyWorker(config)
    try:
        # One request per SSH invocation. The resident model is a separate service.
        raw = sys.stdin.buffer.readline(MAX_WIRE_BYTES + 1)
        if len(raw) > MAX_WIRE_BYTES:
            raise ValueError("Oversized request")
        request = json.loads(raw)
        if isinstance(request, dict) and request.get('op') in {'project_stream', 'browser_controller'}:
            worker.handle(request, file_stream=sys.stdout.buffer, import_stream=sys.stdin.buffer)
        elif isinstance(request, dict) and request.get('op') == 'project_control':
            result = worker.handle(request, import_stream=sys.stdin.buffer)
            print(encode({'ok': True, 'result': result}), flush=True)
        elif isinstance(request, dict) and request.get('op') == 'vm_file_stream':
            worker.handle(request, file_stream=sys.stdout.buffer)
        elif isinstance(request, dict) and request.get('op') == 'vm_file_import':
            result = worker.handle(request, file_stream=sys.stdout.buffer, import_stream=sys.stdin.buffer)
            print(encode({'ok': True, 'result': result}), flush=True)
        else:
            result = worker.handle(request)
            print(encode({"ok": True, "result": result}), flush=True)
    except Exception as exc:
        print(encode({"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:500]}), flush=True)
        return 1
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
