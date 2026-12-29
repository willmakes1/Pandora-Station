"""Isolated rehearsal through declared adapters and verified public replay.

This module never copies engine objects, serializes hidden state, inspects game
code, or invokes a model. A factory must create a separate environment using its
public configuration; accepted actions reconstruct the requested checkpoint.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import threading
import uuid


class RehearsalError(RuntimeError):
    """A branch could not be established or is no longer usable."""


class RehearsalCancelled(RehearsalError):
    """Cancellation stopped an isolated branch without advancing the live one."""


class ReplayMismatch(RehearsalError):
    """Public replay diverged; the checkpoint is not certified."""


_IDENTITY_FIELDS = ('game_id', 'base_id', 'game_version', 'version', 'seed',
                    'fingerprint', 'environment_fingerprint', 'source_sha256',
                    'protocol_version')


def _public_frame(frame):
    if not isinstance(frame, Mapping):
        raise ValueError('A rehearsal frame must be a public observation object.')
    if (not isinstance(frame.get('frame_png'), bytes)
            or any(type(frame.get(key)) is not int or frame[key] <= 0 for key in ('width', 'height'))):
        raise ValueError('A rehearsal frame requires PNG bytes and positive dimensions.')
    return {key: frame[key] for key in ('frame_png', 'width', 'height')}


def public_checkpoint(state):
    """Copy only the model-visible frames and action schema from an observation."""
    if not isinstance(state, Mapping) or not isinstance(state.get('action_schema'), dict):
        raise ValueError('A rehearsal checkpoint requires a public action schema.')
    result = {'observation': _public_frame(state.get('observation')),
              'action_schema': deepcopy(state['action_schema'])}
    if 'observation_frames' in state:
        frames = state['observation_frames']
        if not isinstance(frames, (list, tuple)):
            raise ValueError('Public observation frames must be an ordered sequence.')
        result['observation_frames'] = [_public_frame(frame) for frame in frames]
    return result


def public_signature(state):
    """A compact exact signature of every public frame, schema, and identity.

Stable identity is used only for host-side replay validation. It is never part
of the model-visible checkpoint; evaluator metrics and other metadata are not
read or retained here.
"""
    public = public_checkpoint(state)

    def signature(frame):
        return {'sha256': hashlib.sha256(frame['frame_png']).hexdigest(),
                'width': frame['width'], 'height': frame['height']}

    result = {'observation': signature(public['observation']),
              'action_schema': public['action_schema']}
    if 'observation_frames' in public:
        result['observation_frames'] = [signature(frame) for frame in public['observation_frames']]
    identity = {key: deepcopy(state[key]) for key in _IDENTITY_FIELDS if key in state}
    metadata = state.get('adapter_metadata')
    if isinstance(metadata, Mapping):
        stable = {key: deepcopy(metadata[key]) for key in _IDENTITY_FIELDS if key in metadata}
        if stable:
            identity['adapter_metadata'] = stable
    result['identity'] = identity
    return result


def get_rehearsal_capabilities(environment, *, competition=False):
    """Read explicit adapter declarations; method presence alone grants nothing."""
    declaration = getattr(environment, 'rehearsal_capabilities', None)
    declaration = declaration() if callable(declaration) else declaration
    declaration = declaration if isinstance(declaration, Mapping) else {}
    result = {name: declaration.get(name) is True
              for name in ('isolated_copy', 'reset', 'replay', 'competition')}
    result['available'] = (all(result[name] for name in ('isolated_copy', 'reset', 'replay'))
                           and callable(getattr(environment, 'create_rehearsal_environment', None))
                           and (not competition or result['competition']))
    result['reason'] = str(declaration.get('reason') or (
        'This adapter does not declare isolated public replay support.' if not result['available'] else ''))
    if competition and not result['competition']:
        result['reason'] = 'The active competition protocol does not permit rehearsal branches.'
    return result


def _assert_signature(state, expected, position, *, identity=True):
    actual = public_signature(state)
    expected = deepcopy(expected)
    if not identity:
        actual.pop('identity', None)
        expected.pop('identity', None)
    if actual != expected:
        raise ReplayMismatch(f'Public rehearsal replay diverged at {position}; the branch was discarded.')


class ReplayRehearsal:
    """Create one isolated branch and replay only the accepted action journal.

Journal rows contain ``action`` and ``signature`` (from ``public_signature``).
The initial signature and each accepted result must match, including all frame
order and action schema changes. No later match can conceal an earlier mismatch.
"""
    def __init__(self, factory, initial_signature, accepted_journal, checkpoint_state,
                 *, cancel=None, live_environment=None):
        if not callable(factory):
            raise ValueError('Rehearsal requires an isolated environment factory.')
        if not isinstance(initial_signature, dict) or not isinstance(accepted_journal, (list, tuple)):
            raise ValueError('Rehearsal requires an initial signature and accepted action journal.')
        self.factory = factory
        self.initial_signature = deepcopy(initial_signature)
        self.journal = deepcopy(accepted_journal)
        self.checkpoint = public_checkpoint(checkpoint_state)
        self.cancel = cancel if cancel is not None else threading.Event()
        self.live_environment = live_environment
        self.branch_id = uuid.uuid4().hex
        self.branch = None
        self.close_error = None
        self._opened = False
        self.replayed_actions = 0
        self._owned_environment = None
        for row in self.journal:
            if (not isinstance(row, dict) or not isinstance(row.get('action'), dict)
                    or not isinstance(row.get('signature'), dict) or row.get('accepted', True) is not True):
                raise ValueError('Only accepted actions with public result signatures may be replayed.')

    def _check_cancelled(self):
        if self.cancel.is_set():
            raise RehearsalCancelled('The rehearsal branch was cancelled.')

    def open(self):
        if self._opened:
            raise RehearsalError('A rehearsal request can only open once.')
        self._opened = True
        environment = None
        try:
            self._check_cancelled()
            environment = self.factory()
            if environment is self.live_environment:
                environment = None  # Never close or reset the live environment.
                raise RehearsalError('The rehearsal factory returned the live environment.')
            self._owned_environment = environment
            if not all(callable(getattr(environment, name, None)) for name in ('reset', 'step', 'close')):
                raise RehearsalError('The rehearsal adapter lacks reset, step, or close support.')
            self._check_cancelled()
            state = environment.reset()
            self._check_cancelled()
            _assert_signature(state, self.initial_signature, 'initialization')
            from jsonschema import Draft202012Validator
            for index, row in enumerate(self.journal):
                self._check_cancelled()
                if state.get('terminal'):
                    raise ReplayMismatch('The rehearsal prefix reached a terminal state before its checkpoint.')
                if next(Draft202012Validator(state['action_schema']).iter_errors(row['action']), None):
                    raise ReplayMismatch('A replay action does not match its public action schema.')
                state = environment.step(deepcopy(row['action']),
                                         request_id=f'rehearsal:{self.branch_id}:replay:{index}')
                self.replayed_actions += 1
                self._check_cancelled()
                _assert_signature(state, row['signature'], f'accepted action {index + 1}')
            _assert_signature(state, public_signature(self.checkpoint), 'the requested checkpoint', identity=False)
            self._check_cancelled()
            self.branch = ReplayBranch(environment, state, self.branch_id,
                                       replayed_actions=len(self.journal), cancel=self.cancel)
            return self.branch
        except BaseException:
            if environment is not None:
                try:
                    environment.close()
                except Exception as exc:
                    self.close_error = str(exc)
            raise

    def interrupt(self):
        """Use an adapter's declared cancellation operation, never live state."""
        interrupt = getattr(self._owned_environment, 'cancel', None)
        if callable(interrupt):
            interrupt()

    def close(self):
        if self.branch is not None:
            self.branch.close()
            self.close_error = self.branch.close_error

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()


class ReplayBranch:
    """A private execution channel whose evidence always carries branch scope."""
    scope = 'rehearsal'

    def __init__(self, environment, state, branch_id, *, replayed_actions, cancel):
        self.environment = environment
        self.branch_id = branch_id
        self.replayed_actions = replayed_actions
        self.cancel = cancel
        self.close_error = None
        self._state = deepcopy(state)
        self._receipts = []
        self._requests = {}
        self._started = self._closed = False

    @property
    def receipts(self):
        return deepcopy(self._receipts)

    @property
    def accepted_actions(self):
        return len(self._receipts)

    def _check_available(self):
        if self._closed:
            raise RehearsalError('This rehearsal branch is closed.')
        if self.cancel.is_set():
            self.close()
            raise RehearsalCancelled('The rehearsal branch was cancelled.')

    def reset(self):
        """Initialize a VisualSession at the validated checkpoint exactly once."""
        self._check_available()
        if self._started:
            raise RehearsalError('A branch initializes once; choose a public reset action to reset it.')
        self._started = True
        return deepcopy(self._state)

    def observe(self):
        self._check_available()
        return deepcopy(self._state)

    def step(self, action, request_id):
        self._check_available()
        if not self._started:
            raise RehearsalError('Initialize this rehearsal branch before executing actions.')
        if not isinstance(request_id, str) or not request_id:
            raise ValueError('A rehearsal action requires a nonempty request ID.')
        if request_id in self._requests:
            previous = self._requests[request_id]
            if action != previous['action']:
                raise ValueError('A rehearsal request ID cannot select a different action.')
            return deepcopy(previous['state'])
        if self._state.get('terminal'):
            raise ValueError('This rehearsal branch has reached a terminal state.')
        from jsonschema import Draft202012Validator
        if not isinstance(action, dict) or next(
                Draft202012Validator(self._state['action_schema']).iter_errors(action), None):
            raise ValueError('A rehearsal action must match the current public action schema.')
        before = public_checkpoint(self._state)
        try:
            state = self.environment.step(deepcopy(action), request_id=f'rehearsal:{self.branch_id}:branch:{request_id}')
        except ValueError:
            # A protocol rejection has no effect; an explicit correction is safe.
            raise
        except BaseException:
            self.close()
            raise
        try:
            after = public_checkpoint(state)
            self._state = deepcopy(state)
            self._receipts.append({'scope': self.scope, 'branch_id': self.branch_id,
                                   'index': len(self._receipts), 'action': deepcopy(action),
                                   'before': before, 'after': after})
            self._requests[request_id] = {'action': deepcopy(action), 'state': deepcopy(state)}
            self._check_available()
            return deepcopy(state)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.environment.close()
        except Exception as exc:
            self.close_error = str(exc)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
