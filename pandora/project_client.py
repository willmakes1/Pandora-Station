"""Operator-only project controls over the configured guest transport.

The transport executable is installed by setup; project source is never passed to
a host shell or interpreter. Mutations are submitted once, without automatic retry.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import subprocess
import threading

from .peer_work import configured_sandbox_client


class ProjectError(RuntimeError):
    def __init__(self, response):
        self.response = response
        super().__init__(str(response.get('message') or response.get('error') or
                             'The workspace could not complete this request.'))


class ProjectClient:
    def __init__(self, sandbox=None):
        sandbox = sandbox if sandbox is not None else configured_sandbox_client()
        self.sandbox = sandbox
        self.remote = sandbox.remote
        self.session_id = sandbox.session_id
        if not self.session_id:
            raise ValueError('Choose an active agent workspace before opening projects.')

    def control(self, mode, project_path='', **payload):
        from .project_contract import validate_project
        request = {'mode': mode, **payload}
        if mode in {'list', 'inspect', 'save', 'launch'}:
            request['project_path'] = project_path
        request = validate_project(request)
        if mode in {'save', 'launch', 'apply'}:
            self._admit()
        result = self.remote.request({'op': 'project_control', 'session_id': self.session_id,
                                      'payload': request})
        if not isinstance(result, dict):
            raise OSError('The workspace returned an invalid project response.')
        if result.get('ok') is False:
            raise ProjectError(result)
        return result

    def _admit(self):
        status = self.sandbox.status()
        if status.get('execution_available') is not True or status.get('review_required') is not False:
            raise PermissionError('Workspace execution is not enabled. Review workspace setup first.')
        active = status.get('active_work_session')
        if active == self.session_id:
            return
        if active is not None:
            raise PermissionError('Another workspace session is active. Its work has been preserved.')
        receipt = self.sandbox.open(self.session_id)
        if (receipt.get('opened') is not True or receipt.get('session_id') != self.session_id
                or receipt.get('review_required') is not False):
            raise PermissionError('The workspace did not admit this project session.')

    def capabilities(self):
        return self.control('capabilities')

    def files(self, project_path=''):
        return self.control('list', project_path)

    def read(self, project_path, path):
        # Editing requires the whole file, not a truncated prefix.
        chunks, offset, digest, first = [], 0, None, None
        while True:
            response = self.control('inspect', project_path, path=path, offset=offset, limit=65536)
            item = response['file']
            if first is None:
                first, digest = response, item['sha256']
            if item['sha256'] != digest:
                raise OSError('This file changed while being read. Refresh and open it again.')
            if item['bytes'] > 1024 * 1024:
                raise ValueError('The editor supports text files up to 1 MiB. Choose a smaller source file.')
            chunks.append(item['content'])
            following = item.get('next_offset')
            if following is None:
                break
            if type(following) is not int or following <= offset:
                raise OSError('The workspace returned an invalid file continuation.')
            offset = following
        first['file'] = {**first['file'], 'content': ''.join(chunks), 'next_offset': None}
        return first

    def save(self, project_path, path, content, expected_sha256):
        return self.control('save', project_path, path=path, content=content,
                            expected_sha256=expected_sha256)

    def launch(self, project_path, runtime, revision, *, entry='', args=None, native=False, assets=None):
        payload = {'runtime': runtime, 'expected_revision': revision, 'args': args or []}
        if entry:
            payload['entry'] = entry
        if native:
            payload['native'] = True
        if assets:
            payload['assets'] = assets
        return self.control('launch', project_path, **payload)

    def status(self, run_id):
        return self.control('status', run_id=run_id)

    def logs(self, run_id, offset=0):
        return self.control('logs', run_id=run_id, offset=offset, limit=65536)

    def stop(self, run_id):
        return self.control('stop', run_id=run_id)

    def takeover(self, run_id, owner):
        """Operator input switch, deliberately outside the agent's project tool."""
        if owner not in ('user', 'agent'):
            raise ValueError('Choose user or agent input.')
        result = self.remote.request({'op': 'project_takeover', 'session_id': self.session_id,
                                      'run_id': run_id, 'owner': owner})
        if not isinstance(result, dict):
            raise OSError('The workspace returned an invalid preview response.')
        if result.get('ok') is not True:
            raise ProjectError(result)
        run = result.get('run')
        if not isinstance(run, dict) or run.get('run_id') != run_id or run.get('input_owner') != owner:
            raise OSError('Input control was not confirmed. Check the live run before retrying.')
        return result

    @contextmanager
    def stream(self, run_id):
        """Open only the guest-approved socket belonging to this run.

        project_stream acknowledges with one JSON line, then relays raw bytes in
        both directions. Only the configured transport is started on the host.
        """
        process = subprocess.Popen(self.remote.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        watchdog = threading.Timer(30, lambda: process.kill() if process.poll() is None else None)
        watchdog.daemon = True
        watchdog.start()
        try:
            request = {'op': 'project_stream', 'session_id': self.session_id, 'run_id': run_id}
            process.stdin.write(json.dumps(request).encode('ascii') + b'\n')
            process.stdin.flush()
            raw = process.stdout.readline(8192)
            if not raw.endswith(b'\n'):
                raise OSError('The preview connection did not return a complete response.')
            header = json.loads(raw)
            if not isinstance(header, dict) or header.get('ok') is not True:
                raise OSError('The preview is unavailable. Check the run output and runtime setup.')
            watchdog.cancel()
            yield process
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
