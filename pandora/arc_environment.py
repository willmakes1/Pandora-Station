"""Host-only bridge to a private offline ARC game process in PandoraWorkspace.

The trial model must receive only observation frames and action_schema. Remaining
fields (including arc_scoring with cached human baselines) are evaluator metrics,
not extra game hints. No model chooses commands,
paths, packages, or game code through this interface.
"""
from __future__ import annotations

import base64
from collections import deque
from contextlib import suppress
from copy import deepcopy
import json
import os
import queue
import subprocess
import threading

# Side-by-side launcher: an already-running app retains the old worker/protocol
# throughout its cohort. Installation is an operator setup step, never a game
# request or an automatic mutation of an active trial.
COMMAND = None  # Optional operator/test override; normal use resolves the owned local VM.


def _decode(value):
    if isinstance(value,list):
        return [_decode(item) for item in value]
    if not isinstance(value,dict):
        return value
    result = {key:_decode(item) for key,item in value.items() if key != 'frame_png_b64'}
    if 'frame_png_b64' in value:
        result['frame_png'] = base64.b64decode(value['frame_png_b64'],validate=True)
    return result


def _with_observation_epoch(state):
    """Map the SDK's stage boundary to the generic host-only checkpoint signal.

    Only a change matters; the value and evaluator metadata are never planner
    input. This host adapter also works with already-installed guest workers.
    """
    state = dict(state)
    level = state.get('levels_completed')
    if type(level) is int and level >= 0:
        state['observation_epoch'] = level
    return state


def _finish_worker(process):
    """An exited worker can leave a buffered Windows pipe that fails on close."""
    if process.poll() is None:
        with suppress(OSError):
            process.kill()
        with suppress(OSError, subprocess.TimeoutExpired):
            process.wait(timeout=5)
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe:
            with suppress(OSError, ValueError):
                pipe.close()


class _Transport:
    def __init__(self):
        from .workspace_backend import configured_local_operator_argv
        command = COMMAND or configured_local_operator_argv(['/usr/bin/python3', '/opt/pandora-arc/launch_scored.py'])
        self.process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            text=True,encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.replies = queue.Queue();self.stderr = deque(maxlen=32);self.lock = threading.Lock()
        def reader():
            try:
                for line in self.process.stdout:
                    self.replies.put(line)
            finally:
                self.replies.put(None)
        def errors():
            for line in self.process.stderr:
                self.stderr.append(line[-500:])
        threading.Thread(target=reader,daemon=True).start()
        self._errors = threading.Thread(target=errors,daemon=True)
        self._errors.start()

    def call(self,request):
        with self.lock:
            try:
                self.process.stdin.write(json.dumps(request,separators=(',',':'))+'\n');self.process.stdin.flush()
                line = self.replies.get(timeout=60)
                if line is None:
                    self._errors.join(timeout=1)
                    raise RuntimeError('ARC worker ended: '+''.join(self.stderr.copy())[-1200:])
                result = json.loads(line)
            except (OSError,queue.Empty,ValueError) as exc:
                self.process.kill()
                raise RuntimeError('ARC transport interrupted; action outcome may be unknown. Do not replay blindly.') from exc
            if result.get('ok') is not True:
                error = result.get('error','ARC operation failed')
                if result.get('recoverable'):
                    raise ValueError(error)
                self.process.kill()
                raise RuntimeError(error)
            return _decode(result['value'])

    def close(self):
        if self.process.poll() is None:
            try:
                self.call({'op':'close'});self.process.wait(timeout=5)
            except Exception:
                pass
        _finish_worker(self.process)


def catalog():
    try:
        transport = _Transport()
        try:
            games = transport.call({'op':'catalog'})
            if not games:
                raise RuntimeError('Empty game catalog.')
            return games
        finally:
            transport.close()
    except (RuntimeError, OSError, ValueError) as exc:
        raise RuntimeError('Offline ARC unavailable in this workspace. Check the VM and run '
                           'python scripts/setup_arc_environment.py to repair ARC. ' + str(exc)) from exc


def checked_catalog(environment_ids=()):
    """Check the actual profile VM before starting a scored attempt or loading a model."""
    games = catalog()
    available = {game['game_id'] for game in games}
    available.update(game['base_id'] for game in games if game.get('base_id'))
    if set(environment_ids) - available:
        raise ValueError('Selected ARC game is unavailable in this workspace. Refresh the game list and select again.')
    return games


class ArcEnvironment:
    def __init__(self,game_id,seed=0,*,competition_rehearsal=False):
        if type(competition_rehearsal) is not bool:
            raise ValueError('Competition rehearsal must be an explicit boolean.')
        self.competition_rehearsal = competition_rehearsal
        self._started = self._closed = False
        self.final_score = None
        self._transport = _Transport()
        try:
            self._initial = _with_observation_epoch(self._transport.call({'op':'open','game_id':game_id,'seed':seed,
                **({'competition_rehearsal': True} if competition_rehearsal else {})}))
        except Exception:
            self._transport.close();raise

    def reset(self):
        if self.competition_rehearsal:
            if self._started or self._closed:
                raise ValueError('Rehearsal initializes once; use a model RESET action for a level reset.')
            self._started = True
            return deepcopy(self._initial)
        return _with_observation_epoch(self._transport.call({'op':'reset'}))

    def observe(self):
        return _with_observation_epoch(self._transport.call({'op':'observe'}))

    def step(self,action:dict,request_id:str):
        return _with_observation_epoch(self._transport.call({'op':'step','action':action,'request_id':request_id}))

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.competition_rehearsal:
            try:
                self.final_score = self._transport.call({'op':'final_score'})
            except Exception:
                self.final_score = {'status':'unavailable', 'score_percent':None,
                    'reason':'Offline rehearsal finalization could not be confirmed.'}
        self._transport.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
