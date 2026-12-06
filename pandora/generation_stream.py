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

    def status(self, identifier, *, model='', phase='', state='running', activity='waiting'):
        with self._lock:
            if self._viewers:
                self._status = dict(generation_id=identifier, model=model, phase=phase,
                                    state=state, activity=activity)

    def append(self, identifier, channel, text):
        if not isinstance(text, str) or not text:
            return
        with self._lock:
            if not self._viewers:
                return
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
