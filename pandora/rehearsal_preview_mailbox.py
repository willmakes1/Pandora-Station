"""Bounded latest branch frames between workers and the GUI notification loop.

The mailbox owns no Qt objects, disk output or model context. A successful offer
requests one readiness notification; subsequent offers replace each branch's
latest frame until the GUI takes them. Disabling drops pixels without duplicating a notification
already queued for this token.
"""
from copy import deepcopy
from collections import OrderedDict
import threading


class PreviewMailbox:
    def __init__(self, max_frames=8):
        if type(max_frames) is not int or not 1 <= max_frames <= 8:
            raise ValueError('Preview frame capacity must be an integer from 1 to 8.')
        self._max_frames = max_frames
        self._lock = threading.Lock()
        self._token = None
        self._enabled = False
        self._latest = OrderedDict()
        self._pending = False

    @staticmethod
    def _checked_enabled(enabled):
        if type(enabled) is not bool:
            raise ValueError('Preview enabled must be true or false.')
        return enabled

    def bind(self, token, enabled=True):
        """Begin a token's preview stream; None clears the active stream."""
        enabled = self._checked_enabled(enabled)
        with self._lock:
            self._token = token
            self._enabled = enabled and token is not None
            self._latest.clear()
            self._pending = False

    def set_enabled(self, enabled):
        enabled = self._checked_enabled(enabled)
        with self._lock:
            self._enabled = enabled and self._token is not None
            if not self._enabled:
                self._latest.clear()
            # A readiness notification may still be in Qt's queue. Keep that
            # obligation until take(), including across disable/re-enable.

    def offer(self, token, event):
        """Replace the latest snapshot; return whether to emit one notification."""
        with self._lock:
            if token is None or token != self._token or not self._enabled:
                return False
            # Metadata is detached from the worker. deepcopy reuses immutable
            # bytes, so PNG payloads are not copied into another byte buffer.
            request = event.get('request_id') or event.get('branch_id')
            key = (event.get('run_id'), event.get('episode_id'), request) if isinstance(request, str) else None
            self._latest[key] = deepcopy(event)
            self._latest.move_to_end(key)
            while len(self._latest) > self._max_frames:
                self._latest.popitem(last=False)
            if self._pending:
                return False
            self._pending = True
            return True

    def take(self, token):
        """Consume the matching token's latest event and notification obligation."""
        values = self.take_all(token)
        return values[-1] if values else None

    def take_all(self, token):
        """Drain at most one latest frame per branch under one Qt notification."""
        with self._lock:
            if token is None or token != self._token:
                return ()
            latest = tuple(self._latest.values())
            self._latest.clear()
            self._pending = False
            return latest

    def clear(self):
        """Release the frame and invalidate late notifications from this stream."""
        self.bind(None, enabled=False)
