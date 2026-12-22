"""Ephemeral local-model display feed. Never written to logs, chat, or memory.

The GUI polls a bounded mailbox rather than queuing one Qt signal per token.
Invisible views unsubscribe so unattended inference retains no preview text.
"""
from collections import deque
from threading import Lock


class GenerationStream:
    MAX_CHARACTERS = 32768
    MAX_CHUNKS = 256

    def __init__(self):
        self._lock = Lock()
        self._viewers = set()
        self._chunks = deque()
        self._characters = 0
        self._status = {}

    def watch(self, viewer, enabled):
        with self._lock:
            if enabled:
                self._viewers.add(viewer)
            else:
                self._viewers.discard(viewer)
            if not self._viewers:
                self._chunks.clear()
                self._characters = 0
                self._status.clear()

    def status(self, identifier, *, model='', phase='', state='running', activity='waiting', validation=None):
        with self._lock:
            if self._viewers:
                # Keep a rejection visible even if the next generation starts
                # before the GUI polls. Only host state can create this row.
                if state == 'failed' and not (self._status.get('generation_id') == identifier
                                              and self._status.get('state') == 'failed'):
                    notice = 'Generation failed'
                    if activity == 'validation':
                        notice = 'Action rejected' if phase in ('route', 'route_correction') else 'Output rejected'
                        if (phase in ('route', 'route_correction') and validation
                                and validation.get('protocol_mismatch') == 'empty_public_output'):
                            notice = 'No action returned'
                        if phase == 'arguments' and validation:
                            if validation.get('protocol_mismatch') == 'empty_public_output':
                                notice = 'No tool arguments returned'
                            elif validation.get('missing_fields'):
                                notice = 'Tool call rejected · missing fields'
                            elif validation.get('validator') == 'const':
                                notice = 'Tool call rejected · wrong selection'
                            else:
                                notice = 'Tool arguments rejected'
                    self._enqueue(identifier, 'system', notice)
                self._status = dict(generation_id=identifier, model=model, phase=phase,
                                    state=state, activity=activity)

    def append(self, identifier, channel, text):
        if channel not in ('reasoning', 'output') or not isinstance(text, str) or not text:
            return
        with self._lock:
            if self._viewers:
                self._enqueue(identifier, channel, text)

    def team_event(self, identifier, text, *, peer=False):
        """Host labels are separate from model text. Peer content can never choose its badge."""
        if isinstance(text, str) and text:
            with self._lock:
                if self._viewers:
                    self._enqueue(identifier, 'peer' if peer else 'team', text[:220])

    def _enqueue(self, identifier, channel, text):
        text = text[-self.MAX_CHARACTERS:]
        self._chunks.append((identifier, channel, text))
        self._characters += len(text)
        while self._characters > self.MAX_CHARACTERS or len(self._chunks) > self.MAX_CHUNKS:
            self._characters -= len(self._chunks.popleft()[2])

    def take(self):
        with self._lock:
            chunks, status = list(self._chunks), dict(self._status)
            self._chunks.clear()
            self._characters = 0
        return chunks, status


live_stream = GenerationStream()
