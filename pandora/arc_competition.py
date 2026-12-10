"""Operator-owned official ARC Competition Mode bridge, separate from practice.

Only the fixed worker receives the API credential, through its private stdin.
No model can choose endpoints, commands, credentials or scorecard operations.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
import queue
import subprocess
import threading

from .arc_environment import _decode, _with_observation_epoch

COMMAND = None  # Optional operator/test override; the normal transport is fixed below.


class _Transport:
    def __init__(self):
        # Never retain SDK stderr: exception bodies may contain credentials.
        child_env = dict(os.environ)
        child_env.pop('ARC_API_KEY', None)
        from .workspace_backend import configured_local_operator_argv
        command = COMMAND or configured_local_operator_argv(['/usr/bin/python3', '/opt/pandora-arc/launch_competition.py'])
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding='utf8',
            env=child_env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.replies, self.lock = queue.Queue(), threading.Lock()
        self.broken = False
        def reader():
            try:
                for line in self.process.stdout:
                    self.replies.put(line)
            finally:
                self.replies.put(None)
        threading.Thread(target=reader, daemon=True).start()

    def call(self, request):
        with self.lock:
            if self.broken:
                raise RuntimeError('Competition transport is unavailable; no action was replayed.')
            try:
                self.process.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
                self.process.stdin.flush()
                line = self.replies.get(timeout=60)
                if line is None:
                    raise OSError('worker ended')
                result = json.loads(line)
            except (OSError, ValueError, queue.Empty):
                self.broken = True
                self.process.kill()
                raise RuntimeError('Competition transport interrupted; state may have advanced. '
                                   'No action or scorecard operation was retried.') from None
            if result.get('ok') is not True:
                error = result.get('error', 'Competition operation failed.')
                if result.get('recoverable'):
                    raise ValueError(error)
                raise RuntimeError(error)
            return _decode(result['value'])

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe and not pipe.closed:
                pipe.close()


class CompetitionArena:
    """One server catalog, one scorecard, one make per environment, sequentially."""
    def __init__(self, *, transport_factory=None, environ=None):
        credential = (os.environ if environ is None else environ).get('ARC_API_KEY', '').strip()
        if not credential:
            raise ValueError('Competition Mode requires ARC_API_KEY in the Pandora process environment. '
                             'No online run was started.')
        self._transport = (transport_factory or _Transport)()
        self._closed, self._active, self._used = False, None, set()
        self.final_score = None
        try:
            initial = self._transport.call({'op': 'initialize', 'api_key': credential})
            self._catalog = initial['environments']
            self.scorecard_id = initial['scorecard_id']
            self.metadata = {key: deepcopy(initial[key]) for key in
                ('sdk_versions', 'harness', 'competition_mode', 'official_verification') if key in initial}
        except Exception:
            self._transport.close()
            raise
        finally:
            credential = None

    def catalog(self):
        return deepcopy(self._catalog)

    def environment(self, game_id, seed=0):
        if self._closed or self._active is not None:
            raise ValueError('Close the current competition environment before opening another.')
        matches = [row for row in self._catalog if game_id in (row['game_id'], row['base_id'])]
        if len(matches) != 1:
            raise ValueError('Select one environment from the server competition catalog.')
        canonical = matches[0]['game_id']
        if canonical in self._used:
            raise ValueError('Competition Mode permits one attempt per environment.')
        if type(seed) is not int or not 0 <= seed <= 2**31 - 1:
            raise ValueError('seed must be a nonnegative 32-bit integer.')
        self._used.add(canonical)
        env = _Environment(self, canonical, seed)
        self._active = env
        return env

    def close(self):
        if self._closed:
            return deepcopy(self.final_score)
        self._closed = True
        try:
            self.final_score = self._transport.call({'op': 'close'})
        except Exception:
            self.final_score = {'status': 'unavailable', 'scorecard_id': self.scorecard_id,
                'competition_mode': True, 'official_score': False,
                'reason': 'Finalization could not be confirmed; no retry or replacement scorecard was created.'}
        finally:
            self._transport.close()
        return deepcopy(self.final_score)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _Environment:
    def __init__(self, arena, game_id, seed):
        self.arena, self.game_id, self.seed = arena, game_id, seed
        self._started, self._closed = False, False

    def _check(self):
        if self._closed or self.arena._closed or self.arena._active is not self:
            raise ValueError('Competition environment is closed.')

    def reset(self):
        self._check()
        if self._started:
            raise ValueError('Initial reset may run once; use a model RESET action for a level reset.')
        self._started = True
        return _with_observation_epoch(self.arena._transport.call({'op': 'open', 'game_id': self.game_id, 'seed': self.seed}))

    def observe(self):
        self._check()
        return _with_observation_epoch(self.arena._transport.call({'op': 'observe'}))

    def step(self, action, request_id):
        self._check()
        return _with_observation_epoch(self.arena._transport.call({'op': 'step', 'action': action, 'request_id': request_id}))

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                if self._started and not self.arena._closed:
                    self.arena._transport.call({'op': 'release'})
            finally:
                if self.arena._active is self:
                    self.arena._active = None
