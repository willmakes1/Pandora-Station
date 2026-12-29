"""Ephemeral local-model display feed. Never written to logs, chat, or memory.

The GUI polls a bounded mailbox rather than queuing one Qt signal per token.
Invisible views unsubscribe so unattended inference retains no preview text.
"""
from collections import OrderedDict, deque
import re
from threading import Lock


def generation_source_label(source):
    """Compact host-supplied role/model label, never inferred from model output."""
    model = source.get('model')
    model = ''.join(c for c in model if c.isprintable()).strip() if isinstance(model, str) else ''
    phase = source.get('phase', '')
    role = 'Vision' if phase == 'vision_observer' else 'Controller' if phase == 'fast_controller' else 'Reasoner'
    if not model:
        return role if phase in ('vision_observer', 'fast_controller') else ''
    key = model.rsplit('/', 1)[-1].removeprefix('ollama:')
    family = re.match(r'(qwen\d+(?:\.\d+)?|gemma\d+(?:\.\d+)?|lfm\d+(?:\.\d+)?|(?:nemotron-)?dory\d+(?:\.\d+)?)', key, re.I)
    if family:
        name = family.group(0).lower().removeprefix('nemotron-')
        name = {'lfm25': 'LFM2.5', 'qwen35': 'Qwen3.5', 'qwen36': 'Qwen3.6',
                'qwen38': 'Qwen3.8'}.get(name, name.replace('qwen', 'Qwen').replace('gemma', 'Gemma').replace('lfm', 'LFM').replace('dory', 'Dory'))
        size = re.search(r'(?:^|[-_])((?:e)?\d+(?:\.\d+)?[bm])(?:[-_]|$)', key, re.I)
        if size:
            name += ' ' + size.group(1).upper()
    else:
        name = key.replace('_', ' ').replace('-', ' ')
    return role + ' · ' + name


class GenerationStream:
    MAX_CHARACTERS = 32768
    MAX_CHUNKS = 256

    def __init__(self):
        self._lock = Lock()
        self._viewers = set()
        self._chunks = deque()
        self._characters = 0
        self._status = {}
        self._sources = OrderedDict()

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
                self._sources.clear()

    def status(self, identifier, *, model='', phase='', state='running', activity='waiting', validation=None,
               only_if_current=False, reasoning_controls=None):
        with self._lock:
            if only_if_current and self._status.get('generation_id') != identifier:
                return
            if self._viewers:
                source = {'model': model, 'phase': phase}
                # Validation arrives after the stream ends. Keep this request's
                # controls, but never carry them into another generation/model.
                controls = (self._sources.get(identifier, {}).get('reasoning_controls')
                            if reasoning_controls is None else reasoning_controls)
                if controls:
                    source['reasoning_controls'] = dict(controls)
                if self._sources.get(identifier) != source:
                    self._sources[identifier] = source
                    self._sources.move_to_end(identifier)
                    while len(self._sources) > self.MAX_CHUNKS:
                        self._sources.popitem(last=False)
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
                self._status = dict(generation_id=identifier, **source,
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
            if chunks:
                status['sources'] = {identifier: dict(self._sources[identifier])
                                     for identifier, _, _ in chunks if identifier in self._sources}
            self._chunks.clear()
            self._characters = 0
        return chunks, status


live_stream = GenerationStream()
