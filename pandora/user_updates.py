"""Durable user steering, addressed to one explicit chat turn or activity.

The application shares one inbox between its request and runner threads. Token
callbacks only consult ``pending``; disk writes happen when messages or their
status change. Included messages survive an interrupted runner so its successor
can restore them by ID. Nothing here selects or changes a message's target.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid

from .owned_trash import _clean


_STATUSES = {'queued', 'included', 'waiting', 'completed', 'dismissed'}
_RECORD_FIELDS = {'id', 'target', 'text', 'session_id', 'speaker_id',
                  'speaker_source', 'status', 'created_at', 'updated_at'}


def _text(value, name, *, required=False):
    if not isinstance(value, str) or required and not value.strip():
        raise ValueError(f'{name} must be valid text.')
    try:
        value.encode('utf-8')
    except UnicodeError as exc:
        raise ValueError(f'{name} must be valid text.') from exc
    return value


def _now():
    return datetime.now(timezone.utc).isoformat()


class UserUpdateInbox:
    """One process-local, thread-safe inbox rooted in the supplied data folder.

    ``waiting`` means the original target closed before consuming a message;
    it remains pending for that target alone. ``included`` means supplied to a
    runner, not successfully acted upon. Only ``complete_target`` acknowledges
    included messages as completed. Public records are independent snapshots.
    """

    def __init__(self, root, *, budget=None):
        self.root = _clean(Path(root) / 'user_updates', directory=True)
        self.path = _clean(self.root / 'inbox.json', directory=False)
        self._budget = budget
        self._lock = threading.RLock()
        self._state = {'schema_version': 1, 'closed_targets': [], 'records': []}
        if self.path.exists():
            self._state = self._load()
        self._refresh_pending()

    def _load(self):
        state = json.loads(_clean(self.path, directory=False).read_text('utf-8'))
        if (not isinstance(state, dict)
                or set(state) != {'schema_version', 'closed_targets', 'records'}
                or state['schema_version'] != 1
                or not isinstance(state['closed_targets'], list)
                or not isinstance(state['records'], list)):
            raise ValueError('Invalid user update inbox.')
        for target in state['closed_targets']:
            _text(target, 'Target', required=True)
        identifiers = set()
        for record in state['records']:
            if not isinstance(record, dict) or set(record) != _RECORD_FIELDS:
                raise ValueError('Invalid user update record.')
            for field, value in record.items():
                _text(value, field, required=field not in {
                    'session_id', 'speaker_id', 'speaker_source'})
            if record['status'] not in _STATUSES or record['id'] in identifiers:
                raise ValueError('Invalid user update status or duplicate ID.')
            identifiers.add(record['id'])
        return state

    def _refresh_pending(self):
        self._pending = {record['target'] for record in self._state['records']
                         if record['status'] in {'queued', 'waiting'}}

    def _commit(self, state):
        # Publish memory only after replacement succeeds: a failed save cannot
        # silently acknowledge, consume, or invent a durable message.
        targets = {record['target'] for record in state['records']}
        durable = dict(state, closed_targets=[target for target in state['closed_targets'] if target in targets])
        data = json.dumps(durable, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':')).encode('utf-8')
        reservation = self._budget.reserve(len(data)) if self._budget is not None else None
        written, before = False, 0
        temporary = None
        try:
            root = _clean(self.root, directory=True)
            root.mkdir(parents=True, exist_ok=True)
            _clean(root, directory=True)
            path = _clean(self.path, directory=False)
            before = path.stat().st_size if path.exists() else 0
            temporary = _clean(root / ('inbox.tmp-' + uuid.uuid4().hex), directory=False)
            with temporary.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            _clean(path, directory=False)
            os.replace(temporary, path)
            written = True
            self._state = state
            self._refresh_pending()
        finally:
            try:
                if temporary is not None and temporary.exists():
                    _clean(temporary, directory=False).unlink()
            finally:
                if reservation is not None:
                    self._budget.commit(reservation, max(0, len(data) - before) if written else 0)

    def enqueue(self, target, text, session_id='', speaker_id='', speaker_source=''):
        """Save exact user text and identity before reporting it queued."""
        fields = {'target': _text(target, 'Target', required=True),
                  'text': _text(text, 'Message', required=True),
                  'session_id': _text(session_id, 'Session ID'),
                  'speaker_id': _text(speaker_id, 'Speaker ID'),
                  'speaker_source': _text(speaker_source, 'Speaker source')}
        with self._lock:
            now = _now()
            record = dict(fields, id=uuid.uuid4().hex,
                          status='waiting' if target in self._state['closed_targets'] else 'queued',
                          created_at=now, updated_at=now)
            state = deepcopy(self._state)
            state['records'].append(record)
            self._commit(state)
            return deepcopy(record)

    def pending(self, target):
        """Cheap in-memory signal; safe to call for every generated token."""
        with self._lock:
            return target in self._pending

    def records(self, target=None):
        """Return retained history, including waiting and completed updates."""
        with self._lock:
            return deepcopy([record for record in self._state['records']
                             if target is None or record['target'] == target])

    def included(self, target):
        """Restore a runner's inputs; the caller tracks IDs already appended."""
        with self._lock:
            return deepcopy([record for record in self._state['records']
                             if record['target'] == target and record['status'] == 'included'])

    def included_by_ids(self, identifiers):
        """Resolve host-bound agenda provenance without retargeting an update."""
        identifiers = set(identifiers)
        with self._lock:
            return deepcopy([record for record in self._state['records']
                             if record['id'] in identifiers and record['status'] in {'included', 'completed'}])

    def include_pending(self, target):
        """Consume pending messages for this exact target, including on resume."""
        _text(target, 'Target', required=True)
        with self._lock:
            if target not in self._pending:
                return []
            state, changed, now = deepcopy(self._state), [], _now()
            for record in state['records']:
                if record['target'] == target and record['status'] in {'queued', 'waiting'}:
                    record.update(status='included', updated_at=now)
                    changed.append(record)
            self._commit(state)
            return deepcopy(changed)

    def mark_target_closed(self, target):
        """Keep unconsumed messages visibly waiting at their original target."""
        return self._close(target, complete=False)

    def complete_target(self, target):
        """Finish atomically only when no pending input needs another pass.

        False leaves all records and target state unchanged. An enqueue racing
        a successful finish is retained as waiting for that now-closed target.
        """
        _text(target, 'Target', required=True)
        with self._lock:
            if target in self._pending:
                return False
            self._close(target, complete=True)
            return True

    def dismiss(self, record_id):
        """Explicitly discard one outstanding input, retaining its history."""
        _text(record_id, 'Update ID', required=True)
        with self._lock:
            state = deepcopy(self._state)
            for record in state['records']:
                if record['id'] == record_id and record['status'] not in {'completed', 'dismissed'}:
                    record.update(status='dismissed', updated_at=_now())
                    self._commit(state)
                    return True
            return False

    def _close(self, target, *, complete):
        _text(target, 'Target', required=True)
        with self._lock:
            state, changed, now = deepcopy(self._state), [], _now()
            new_closure = target not in state['closed_targets']
            if new_closure:
                state['closed_targets'].append(target)
            for record in state['records']:
                if record['target'] != target:
                    continue
                status = ('waiting' if record['status'] == 'queued' else
                          'completed' if complete and record['status'] == 'included' else None)
                if status:
                    record.update(status=status, updated_at=now)
                    changed.append(record)
            if changed or new_closure and any(record['target'] == target for record in state['records']):
                self._commit(state)
            elif new_closure:
                # Ordinary turns with no updates do not create storage writes.
                # Keep their closure in RAM so a late enqueue still waits.
                self._state = state
            return deepcopy(changed)
