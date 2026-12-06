"""Operator-only group controls, independent of the planning review gate.

The model/tool dispatcher does not expose this module. Soft modes preserve the
owner's review policy and never add capabilities or executable command text.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid


ACTIONS = {'sleep': 'sleep', 'pause': 'paused', 'wake': 'awake', 'stop': 'stopped'}


def default_path(data_root=None):
    if data_root is None:
        from .config import DATA
        data_root = DATA
    return Path(data_root) / 'collaboration/group_control.json'


def _error_type(exc):
    name = type(exc).__name__
    return name if re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}', name) else 'OperationError'


@contextmanager
def _file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if path.stat().st_size == 0:
            stream.write(b'0'); stream.flush()
        deadline = time.monotonic() + 2
        while True:
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Group control is busy.')
                time.sleep(.01)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class GroupControlStore:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.RLock()

    @staticmethod
    def _default():
        return {'version': 1, 'revision': 0, 'mode': 'awake', 'action': None,
            'phase': 'Review required before collaborative work', 'review_required': True,
            'nodes': [{'id': 'pc', 'label': 'Harley PC', 'state': 'unknown', 'model': '',
                       'resident': None, 'inference': False, 'reachable': None},
                      {'id': 'mini', 'label': 'Mini Harley', 'state': 'unknown', 'model': '',
                       'resident': None, 'inference': False, 'reachable': None}],
            'logs': [], 'pending': 0, 'valid': True}

    def _read(self):
        if not self.path.exists():
            return self._default()
        if self.path.stat().st_size > 32768:
            raise ValueError('Group control record is oversized.')
        value = json.loads(self.path.read_text('utf8'))
        if (not isinstance(value, dict) or value.get('version') != 1 or value.get('mode') not in ACTIONS.values()
                or type(value.get('revision')) is not int or value['revision'] < 0
                or type(value.get('review_required')) is not bool):
            raise ValueError('Invalid operator control state.')
        return value

    def status(self):
        try:
            return self._read()
        except (OSError, ValueError, TypeError) as exc:
            return dict(self._default(), mode='paused', valid=False,
                        phase='Control state unavailable', error_type=_error_type(exc))

    def _write(self, value):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), 'utf8')
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def request(self, action):
        if action not in ACTIONS:
            raise ValueError('Unknown operator group action.')
        with self._lock, _file_lock(self.path.with_suffix('.lock')):
            value = self._read()
            value.update(revision=value['revision'] + 1, mode=ACTIONS[action], action=action,
                         phase=f'{action.capitalize()} requested', pending=2, updated_epoch=time.time())
            # Only the explicit operator policy setter changes review policy.
            value['logs'] = (value['logs'] + [{'time': time.time(), 'text': f'Operator requested {action}'}])[-20:]
            self._write(value)
            return {'revision': value['revision'], 'action': action, 'mode': value['mode']}

    def set_review_required(self, required, *, source='operator'):
        """Persist explicit owner policy without waking or acknowledging nodes.

        This method is not a model tool. Its revision is separate from pending
        control receipts, so a policy change cannot invalidate or fabricate them.
        """
        if type(required) is not bool:
            raise ValueError('Review policy must be an explicit boolean.')
        if (not isinstance(source, str) or not 1 <= len(source) <= 160 or source != source.strip()
                or any(ord(character) < 32 for character in source)):
            raise ValueError('A bounded operator policy source is required.')
        with self._lock, _file_lock(self.path.with_suffix('.lock')):
            value = self._read()
            revision = value.get('review_policy_revision', 0)
            if type(revision) is not int or revision < 0:
                raise ValueError('Invalid owner policy revision.')
            value.update(review_required=required, review_policy_revision=revision + 1,
                         review_policy_source=source, review_policy_updated_epoch=time.time())
            if isinstance(value.get('headless'), dict):
                value['headless']['review_required'] = required
            # Preserve pending/failed controls and all node receipts unchanged.
            if value['mode'] == 'awake' and not value.get('pending') and not any(
                    node.get('result_revision') == value['revision'] and node.get('ok') is False
                    for node in value['nodes']):
                value['phase'] = 'Review still required' if required else 'Awake; review not required'
            label = 'required' if required else 'waived for existing permitted sandbox work'
            value['logs'] = (value['logs'] + [{'time': time.time(), 'text': 'Owner review ' + label}])[-20:]
            self._write(value)
            return value

    def record_result(self, revision, node, result):
        if node not in {'pc', 'mini'} or not isinstance(result, dict):
            raise ValueError('Unknown group-control participant or result.')
        # Only public state reaches the UI/control file, never argv/tokens/errors.
        allowed = {'state', 'model', 'resident', 'inference', 'reachable', 'pending', 'ok',
                   'error_type', 'deactivate_after_remote', 'compute_enabled'}
        clean = {k: v for k, v in result.items() if k in allowed and
                 (v is None or type(v) in (bool, int) or isinstance(v, str) and len(v) <= 120)}
        with self._lock, _file_lock(self.path.with_suffix('.lock')):
            value = self._read()
            if value['revision'] != revision:
                return False
            for row in value['nodes']:
                if row['id'] == node:
                    row.update(clean, result_revision=revision)
            failures = [r for r in value['nodes'] if r.get('result_revision') == revision and r.get('ok') is False]
            value['pending'] = sum(r.get('result_revision') != revision or bool(r.get('pending')) for r in value['nodes'])
            value['phase'] = ('Partial failure; inspect node status' if failures else
                'Waiting for models or devices to settle' if value['pending'] else
                ('Review still required' if value['review_required'] else 'Awake; review not required')
                if value['mode'] == 'awake' else value['mode'].capitalize())
            value['logs'] = (value['logs'] + [{'time': time.time(), 'text': f'{node}: {clean.get("state", "updated")}'}])[-20:]
            self._write(value)
        return True

    def record_headless(self, session_id, **result):
        """Public runner ownership status, independent of GUI-owned processes."""
        if not isinstance(session_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', session_id):
            raise ValueError('Invalid headless meeting identifier.')
        allowed = {'running', 'resident', 'inference', 'pending', 'state'}
        clean = {key: value for key, value in result.items() if key in allowed and
                 (type(value) is bool or isinstance(value, str) and len(value) <= 120)}
        with self._lock, _file_lock(self.path.with_suffix('.lock')):
            value = self._read()
            value['headless'] = {'session_id': session_id, **clean, 'review_required': value['review_required'],
                                 'heartbeat_epoch': time.time(), 'owner_pid': os.getpid()}
            self._write(value)

    @staticmethod
    def worker_resident(client):
        return _alive(client)


class GroupControlService:
    """Call apply on a worker thread, after the UI-thread local transition."""
    def __init__(self, store, remote_action=None):
        self.store, self.remote_action = store, remote_action
        self._serial = threading.Lock()

    def apply(self, request, local_result=None):
        action, revision = request['action'], request['revision']
        if action not in ACTIONS:
            raise ValueError('Unknown group action.')
        if local_result is not None:
            self.store.record_result(revision, 'pc', local_result)
        with self._serial:
            if self.store.status()['revision'] != revision:
                return {'superseded': True}
            try:
                if self.remote_action is None:
                    raise RuntimeError('Mini operator controls are not configured.')
                result = self.remote_action(action)
            except Exception as exc:
                result = {'ok': False, 'state': 'Control failed', 'error_type': _error_type(exc),
                          'reachable': None, 'pending': False}
            self.store.record_result(revision, 'mini', result)
        return self.store.status()


def _alive(worker):
    process = getattr(worker, '_process', None) or getattr(worker, 'process', None)
    return bool(process is not None and process.poll() is None)


def local_status(controller):
    workers = [getattr(controller, n, None) for n in
               ('native_agent', 'gemma_agent', 'speech', 'live_speech', 'asr', 'image_runtime')]
    busy = any(getattr(controller, n, None) is not None and getattr(controller, n).is_alive()
               for n in ('job', 'image_job'))
    idle = getattr(controller, 'idle', None)
    busy = busy or bool(idle and idle.working())
    mode = getattr(controller, '_group_mode', 'awake')
    device_thread = getattr(controller, '_group_device_thread', None)
    pending = busy or bool(device_thread and device_thread.is_alive())
    device_error = getattr(controller, '_group_device_error', None)
    return {'ok': not bool(device_error), 'error_type': device_error,
            'state': 'Microphone stop failed' if device_error else
                     'Finishing current step' if pending and mode != 'awake' else mode,
            'resident': any(_alive(w) for w in workers if w is not None), 'inference': busy,
            'reachable': True, 'pending': pending if mode != 'awake' else False,
            'model': str(controller.current().get('agent_model', ''))[:120]}


def resume_configured_idle(controller):
    """Start only the existing scheduler under explicit policy and awake mode."""
    if (getattr(controller, '_group_mode', 'awake') != 'awake'
            or getattr(controller, '_group_review_required', True) is not False
            or getattr(controller, '_closed', False)
            or getattr(controller, '_deactivation', None) is not None
            or getattr(controller, '_recovery', None) is not None):
        return False
    idle = getattr(controller, 'idle', None)
    if idle is None or getattr(idle, 'closed', False):
        return False
    if controller.current().get('reflection_enabled') is not True:
        idle.status_text = 'Idle activity is off'
        return False
    idle.update_policy()
    idle.start_scheduler()
    idle.status_text = 'Waiting for quiet time'
    return True


def apply_local_action(controller, action):
    """UI-thread admission/capture changes; model destruction is Stop-only.

    Stop returns a deferred deactivation marker: the Qt bridge calls the existing
    deactivate_harley method only after remote stop results are persisted.
    """
    if action not in ACTIONS:
        raise ValueError('Unknown group action.')
    prior = getattr(controller, '_group_mode', 'awake')
    controller._group_mode = ACTIONS[action]
    controller._group_review_required = getattr(controller, '_group_review_required', True) is not False
    if action == 'wake':
        for name in ('speech', 'live_speech', 'asr'):
            runtime = getattr(controller, name, None)
            if runtime is not None:
                runtime.preserve_on_cancel = False
        # A waived gate permits the already configured PC scheduler. A canceled
        # headless meeting is never replayed, and no new capability is installed.
        resume_configured_idle(controller)
        return dict(local_status(controller), state='Awake; review still required'
                    if controller._group_review_required else 'Awake; review not required')
    if prior == 'awake':
        controller._group_previous_live = bool(getattr(controller, 'live_active', False))
    for name in ('speech', 'live_speech', 'asr'):
        runtime = getattr(controller, name, None)
        if runtime is not None:
            runtime.preserve_on_cancel = action != 'stop'
    for name in ('cancel', 'image_cancel', 'active_speech_cancel'):
        event = getattr(controller, name, None)
        if event is not None:
            event.set()
    for name in ('native_agent', 'gemma_agent'):
        worker = getattr(controller, name, None)
        cancel = getattr(worker, 'cancel', None)
        if cancel:
            cancel()
    idle = getattr(controller, 'idle', None)
    if idle:
        idle.timer.stop()
        idle.interrupt('Operator group pause', clear_pending=True)
    for name in ('record_timer', 'live_timer', 'capture_timer', 'activation_timer'):
        timer = getattr(controller, name, None)
        if timer is not None:
            timer.stop()
    capture = getattr(controller, 'live_capture', None) or getattr(controller, '_group_pending_capture', None)
    controller._group_pending_capture = capture
    controller.live_capture = None
    recording = bool(getattr(controller, 'recording', False) or getattr(controller, '_group_recording_pending', False))
    controller._group_recording_pending = recording
    controller.recording = False
    controller._activation = None
    controller.set_live_session(False, cancel_active=False)
    controller.player.stop()
    if hasattr(controller, 'stop_desktop_control'):
        controller.stop_desktop_control('Operator group pause')
    def discard_capture():
        errors = []
        if recording:
            try:
                controller.recorder.stop()  # Discard, never finish_recording/ASR.
                controller._group_recording_pending = False
            except Exception as exc:
                errors.append(_error_type(exc))
        if capture is not None:
            try:
                capture.stop()
                controller._group_pending_capture = None
            except Exception as exc:
                errors.append(_error_type(exc))
        controller._group_device_error = errors[0] if errors else None
    previous_thread = getattr(controller, '_group_device_thread', None)
    if not previous_thread or not previous_thread.is_alive():
        thread = threading.Thread(target=discard_capture, name='Pandora group capture stop', daemon=True)
        controller._group_device_thread = thread
        thread.start()
    result = local_status(controller)
    if action == 'stop':
        result.update(state='Deactivation pending remote receipt', pending=True, deactivate_after_remote=True)
    return result


class MiniGroupAction:
    """Fixed operator configuration only; model text cannot reach argv or actions."""
    def __init__(self, config, root):
        from .collaboration_mailbox import CollaborationMailbox
        from .peer_planning import JSONCommandRemote
        self.config = dict(config)
        self.peer = config['peer_node_id']; self.local = config['local_node_id']
        self.peer_token = Path(config['peer_token_file']).read_text('utf8').strip()
        self.mailbox = CollaborationMailbox(Path(root) / 'group_mailbox.sqlite', self.local, {self.peer: self.peer_token})
        self.worker = JSONCommandRemote(config['remote_argv'])
        self.argv = config.get('control_argv')
        if not isinstance(self.argv, list) or not self.argv or not all(isinstance(s, str) and s for s in self.argv):
            raise ValueError('Fixed Mini operator control command is missing.')

    def __call__(self, action):
        from .collaboration_mailbox import CollaborationMailbox
        if action not in ACTIONS:
            raise ValueError('Unknown operator action.')
        request_id = str(uuid.uuid4())
        received = self.worker.request({'op': 'pause', 'request_id': request_id,
                                       'reason': 'Operator group control; current meeting paused.'})
        envelope = CollaborationMailbox.transport_envelope(received)
        if (envelope['request_id'] != request_id or envelope['sender_id'] != self.peer
                or envelope['recipient_id'] != self.local or envelope['kind'] != 'pause'):
            raise ValueError('Mini pause control envelope did not match.')
        self.mailbox.receive(envelope, token=self.peer_token)
        if self.worker.request({'op': 'ack', 'request_id': request_id}) is not True:
            raise RuntimeError('Mini pause receipt was not acknowledged.')
        result = subprocess.run(self.argv, input=json.dumps({'action': action}) + '\n',
            text=True, encoding='utf8', capture_output=True, timeout=30, check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if len(result.stdout) > 65536:
            raise RuntimeError('Operator control response is oversized.')
        data = json.loads(result.stdout)
        if result.returncode or not isinstance(data, dict) or data.get('ok') is not True:
            raise RuntimeError('Mini operator control did not complete.')
        execution_scope_ok = (data.get('execution_available') is False or
            data.get('execution_available') is True and data.get('sandbox_scope') == 'isolated_text_workspace')
        if data.get('operation') != action or not execution_scope_ok:
            raise ValueError('Mini control response did not match the request.')
        if data.get('mailbox_paused', data.get('review_paused')) is not True:
            raise ValueError('Mini meeting mailbox is not confirmed paused.')
        review_required = data.get('review_required', True)
        if type(review_required) is not bool:
            raise ValueError('Mini owner review policy is invalid.')
        if action in {'sleep', 'pause'} and data.get('resident') and data.get('process_state') not in {'T', 't'}:
            raise ValueError('Mini resident process suspension is not confirmed.')
        if action == 'stop' and any(data.get(key) is not False for key in ('resident', 'model_active', 'model_enabled')):
            raise ValueError('Mini model service stop is not confirmed.')
        return {'ok': True, 'state': ('Awake; review still required' if review_required else
                'Awake; workspace tools available' if data.get('execution_available') is True else 'Awake; planning tools only')
                if action == 'wake' else ACTIONS[action],
                'resident': data.get('resident'), 'inference': False if action in {'sleep', 'pause', 'stop'} else None,
                'compute_enabled': data.get('inference'), 'reachable': True, 'pending': False}


def configured_service(store, config_path=None):
    from .config import DATA
    path = Path(config_path or DATA / 'collaboration/pc_config.json')
    try:
        config = json.loads(path.read_text('utf8'))
        if config.get('collaboration_enabled', True) is not True:
            return GroupControlService(store, lambda action: {
                'ok': True, 'state': 'Disabled · local work only', 'pending': False,
                'reachable': False, 'resident': False, 'inference': False})
        if not config.get('control_argv'):
            config['control_argv'] = json.loads((path.parent / 'deployment/control_argv.json').read_text('utf8'))
        remote = MiniGroupAction(config, path.parent)
    except (OSError, ValueError, KeyError):
        remote = None
    return GroupControlService(store, remote)


class GroupControlWatcher:
    """Cancel a headless meeting without unloading, then retain ownership until Stop."""
    def __init__(self, store, cancel, client, remote, *, interval=.1, status_callback=None, operator_cancel=None):
        self.store, self.cancel, self.client, self.remote = store, cancel, client, remote
        self.interval = interval
        self.status_callback = status_callback
        self.interrupted = False
        self.retain_resident = False
        self.operator_cancel = operator_cancel
        self.last_mode = 'awake'
        self.errors = []
        self._done = threading.Event()
        self.thread = None

    def check(self):
        state = self.store.status()
        self.last_mode = state['mode']
        if state['mode'] == 'awake' and not (self.operator_cancel is not None and self.operator_cancel.is_set()):
            return
        first = not self.interrupted
        self.interrupted = True
        self.retain_resident |= state['mode'] != 'awake' and state.get('valid', False) and state.get('action') in {'sleep', 'pause'}
        self.cancel.set()
        if first:
            for owner, method, phase in ((self.client, 'cancel', 'local_cancel'),
                                          (self.remote, 'cancel_pending', 'transport_cancel')):
                callback = getattr(owner, method, None)
                if callback:
                    try:
                        callback()  # Only cooperative abort or owned SSH disconnect.
                    except Exception as exc:
                        self.errors.append({'phase': phase, 'type': _error_type(exc)})

    def start(self):
        self.check()
        def poll():
            published = 0
            while not self._done.wait(self.interval):
                self.check()
                if self.status_callback and time.monotonic() - published >= 2:
                    try:
                        self.status_callback()
                    except Exception as exc:
                        error = {'phase': 'headless_status', 'type': _error_type(exc)}
                        if error not in self.errors:
                            self.errors.append(error)
                    published = time.monotonic()
        self.thread = threading.Thread(target=poll, name='Pandora operator control watch', daemon=True)
        self.thread.start()
        return self

    def require_awake(self):
        self.check()
        if self.interrupted:
            raise InterruptedError('Operator paused the meeting; no automatic continuation.')

    def hold_until_stop(self):
        if not self.retain_resident:
            return
        while not self._done.wait(self.interval):
            self.check()
            if self.last_mode == 'stopped':
                return

    def close(self):
        self._done.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(1)
