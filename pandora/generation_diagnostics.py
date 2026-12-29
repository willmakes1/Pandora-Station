"""Observed progress metrics, with a separate ephemeral local text display feed.

Progress events and persisted diagnostics still contain no reasoning text.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import math
import re
import threading
import time
import uuid

FAILURE_DIRECTORY = None  # Tests may isolate diagnostics; production uses user_data.
FAILURE_HISTORY_LIMIT = 32
FAILURE_HISTORY_BYTES = 64 * 1024
_FAILURE_LOCK = threading.Lock()
_PRIVATE_GENERATION = ContextVar('pandora_private_generation', default=False)


@contextmanager
def private_generation_scope():
    """A private file conversation never enters shared display/history sinks."""
    token = _PRIVATE_GENERATION.set(True)
    try:
        yield
    finally:
        _PRIVATE_GENERATION.reset(token)
_LABEL_FIELDS = ('generation_id', 'model', 'provider', 'phase', 'generation_pass', 'action',
                 'operation', 'state', 'finish_reason', 'exception_type', 'failure_category',
                 'agent_reasoning_budget_scope', 'agent_routine_reasoning_scope', 'agent_reasoning_effort',
                 'agent_argument_field', 'agent_argument_operation',
                 'generation_finish_reason')
_NUMBER_FIELDS = ('captured_at', 'elapsed_seconds', 'output_characters', 'reasoning_characters',
                  'context_capacity', 'prompt_tokens', 'output_tokens', 'tokens_per_second', 'context_remaining',
                  'agent_generation_seconds', 'agent_prompt_eval_seconds', 'agent_first_token_seconds',
                  'agent_reasoning_budget_tokens', 'agent_dory_loops', 'agent_requested_context', 'agent_native_context',
                  'agent_argument_max_characters', 'agent_argument_characters')


def validation_summary(detail, schema):
    """Keep diagnostic locations, never rejected values or free-form messages.

    Object keys not declared by the host schema become '*'. This matters for
    dictionary-valued fields whose keys may themselves contain private data.
    """
    from .structured_response import JSON_SYNTAX_ISSUES, JSON_TOKEN_KINDS, json_pointer
    fields, pending = set(), [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            properties = node.get('properties')
            if isinstance(properties, dict):
                fields.update(key for key in properties if isinstance(key, str)
                              and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,79}', key))
            pending.extend(value for value in node.values() if isinstance(value, (dict, list)))
        elif isinstance(node, list):
            pending.extend(value for value in node if isinstance(value, (dict, list)))
    def location(row):
        if not isinstance(row, dict):
            return {}
        result = {}
        for key, allowed in (
            ('category', {'invalid_json', 'schema_violation', 'incomplete', 'unknown'}),
            ('phase', {'parse', 'schema'}),
            ('syntax_issue', JSON_SYNTAX_ISSUES),
            ('token_kind', JSON_TOKEN_KINDS),
            ('protocol_mismatch', {'tool_markup_in_json_response', 'empty_public_output'}),
            ('validator', {'json', 'provider_schema', 'type', 'enum', 'const', 'required',
                           'additionalProperties', 'pattern', 'anyOf', 'oneOf', 'allOf', 'not',
                           'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum',
                           'minLength', 'maxLength', 'minItems', 'maxItems', 'uniqueItems',
                           'minProperties', 'maxProperties', 'dependentRequired', 'format'})):
            if isinstance(row.get(key), str) and row[key] in allowed:
                result[key] = row[key]
        path = row.get('path')
        if isinstance(path, list):
            result['path'] = [part if (type(part) is int and 0 <= part <= 1000000)
                             or (isinstance(part, str) and part in fields) else '*'
                             for part in path[:12]]
            if path and len(path) <= 12:
                result['pointer'] = json_pointer(result['path'])
        for key in ('line', 'column', 'offset'):
            if type(row.get(key)) is int and 0 <= row[key] <= 100000000:
                result[key] = row[key]
        validator = result.get('validator')
        if validator == 'required' and isinstance(row.get('missing_fields'), list):
            result['missing_fields'] = [k for k in row['missing_fields'][:8] if isinstance(k, str) and k in fields]
            if len(row['missing_fields']) > 8 or row.get('more_missing_fields') is True:
                result['more_missing_fields'] = True
        if validator == 'additionalProperties':
            # A declared name used at the wrong nesting level is useful.
            # An unknown key can itself be private, even if it looks like an identifier.
            for label in ('extra_fields', 'allowed_fields'):
                names = row.get(label)
                if isinstance(names, list):
                    result[label] = [k if isinstance(k, str) and k in fields else '*' for k in names[:12]]
                    if len(names) > 12 or row.get('more_' + label) is True:
                        result['more_' + label] = True
        if validator == 'type':
            types = ('object', 'array', 'string', 'number', 'integer', 'boolean', 'null')
            for label in ('expected_type', 'received_type'):
                kind = row.get(label)
                if kind in types or (label == 'expected_type' and isinstance(kind, list)
                                     and 0 < len(kind) <= len(types) and all(t in types for t in kind)):
                    result[label] = kind
        if validator in ('minLength', 'maxLength', 'minItems', 'maxItems', 'minimum', 'maximum',
                         'exclusiveMinimum', 'exclusiveMaximum'):
            limit = row.get('constraint')
            if type(limit) in (int, float) and abs(limit) <= 10**15:
                result['constraint'] = limit
            size = row.get('received_characters')
            if validator in ('minLength', 'maxLength') and type(size) is int and 0 <= size <= 100000000:
                result['received_characters'] = size
        return result
    result = location(detail)
    if isinstance(detail, dict) and isinstance(detail.get('errors'), list):
        result['errors'] = [location(row) for row in detail['errors'][:4] if isinstance(row, dict)]
        result['more_errors'] = len(detail['errors']) > 4 or detail.get('more_errors') is True
    return result


def _correction_instruction(detail):
    """Fixed guidance for a failed request. Its filtered receipt supplies the location."""
    if detail.get('category') == 'invalid_json':
        if detail.get('protocol_mismatch') == 'empty_public_output':
            return 'No public answer arrived. Supply a smaller complete object or choose another method.'
        if detail.get('syntax_issue') == 'extra_data':
            return 'Multiple outputs or trailing data rejected. Return a single object and stop at its closing brace.'
        return 'Return one complete JSON object. Use double quotes and omit prose and tool markup.'
    if detail.get('category') != 'schema_violation':
        return ''
    validator = detail.get('validator')
    if validator == 'additionalProperties':
        hidden = ' * hides an unknown key.' if '*' in (detail.get('extra_fields') or []) else ''
        return 'Check the nesting. Use only keys declared for this object.' + hidden
    if validator == 'required':
        return 'Supply the missing fields at this object using current evidence.'
    if validator == 'type':
        return 'Use the required JSON type at this location.'
    if validator in ('const', 'enum'):
        return 'Use an exact value permitted at this location by the selected schema.'
    if 'constraint' in detail:
        return 'Respect the indicated limit at this location.'
    return ''


def argument_feedback(detail):
    """Fit a schema-filtered receipt into the shared 480-character failure reason."""
    # Idle can be reading a previous version's saved receipt. Keep new
    # instructions host-authored, even if an old record has free-form fields.
    detail = _recheck_summary(detail)
    # Keep the primary error and as many distinct complete locations as fit.
    # Never slice a serialized diagnostic in the middle of a field name.
    primary = {k: v for k, v in detail.items() if k not in ('errors', 'more_errors')}
    rows = [row for row in detail.get('errors', []) if isinstance(row, dict) and
            any(primary.get(k) != v for k, v in row.items())]
    correction = _correction_instruction(primary)
    if correction:
        primary['correction'] = correction
    while True:
        packet = dict(primary, errors=rows) if rows else primary
        text = json.dumps(packet, separators=(',', ':'))
        if len(text) <= 480:
            return packet
        if rows:
            rows.pop()
        elif 'pointer' in primary and 'path' in primary:
            primary.pop('path')
        elif any(len(primary.get(k, [])) > 1 for k in ('allowed_fields', 'extra_fields', 'missing_fields')):
            key = max(('allowed_fields', 'extra_fields', 'missing_fields'), key=lambda k: len(primary.get(k, [])))
            primary[key] = primary[key][:-1]
            primary['more_' + key] = True
        elif 'correction' in primary:
            primary.pop('correction')
        else:
            return {k: v for k, v in primary.items() if k in ('category', 'validator', 'phase')}


def argument_rejection(error):
    """Use only this call's schema-filtered locations, never the rejected response."""
    # record_structured_result already matched these names against the exact
    # request schema. Filtering again against {} erases even required fields.
    detail = getattr(error, 'response_validation_summary', None)
    if not isinstance(detail, dict):
        detail = validation_summary(getattr(error, 'response_validation', None), {})
    if detail.get('protocol_mismatch') == 'empty_public_output':
        return 'No public tool arguments were returned. Supply a complete call or reconsider if available.'
    return json.dumps(argument_feedback(detail), separators=(',', ':'))


def record_structured_result(client, *, error=None, schema=None):
    """Finalize validation after the inner token stream has already completed.

    Reuse its generation ID so telemetry cannot misreport rejected output as a
    successful tool selection. This records facts only and never changes output.
    """
    try:
        accepted = error is None
        client.last_metrics['agent_structured_validation'] = 'accepted' if accepted else 'rejected'
        if error is not None:
            detail = validation_summary(getattr(error, 'response_validation', None), schema)
            error.response_validation_summary = detail
            from .routing_effort import rejected_selection
            error.rejected_selection = rejected_selection(
                getattr(client, 'generation_progress_context', None) or {}, detail)
            client.last_metrics['agent_response_validation_summary'] = detail
            client.last_metrics['agent_failure_stage'] = 'response_validation'
        if _PRIVATE_GENERATION.get():
            return
        saved = getattr(client, 'last_generation_snapshot', None)
        if not isinstance(saved, dict) or saved.get('generation_id') != getattr(client, 'last_generation_id', None):
            return
        snapshot = dict(saved)
        if error is not None:
            snapshot.update(state='failed', finish_reason='response_format')
            client.last_metrics['agent_generation_state'] = 'failed'
            client.last_metrics['agent_finish_reason'] = 'response_format'
            client.last_metrics['generation_finish_reason'] = saved.get('finish_reason')
            persist_failure(snapshot, client.last_metrics, provider=type(client).__name__,
                            recoverable=False, exception_type=type(error).__name__)
            from .generation_stream import live_stream
            live_stream.status(snapshot['generation_id'], model=snapshot.get('model'),
                               phase=snapshot.get('phase'), state='failed', activity='validation',
                               validation=detail)
            callback = getattr(client, 'generation_progress_callback', None)
            if callable(callback):
                try:
                    callback(snapshot)
                except Exception:
                    pass
        client.last_generation_snapshot = snapshot
        if getattr(client, 'generation_metrics_enabled', False):
            from .generation_metrics import persist_generation
            persist_generation(snapshot, client.last_metrics, provider=type(client).__name__)
    except Exception:
        # Diagnostics must neither accept invalid data nor replace its exception.
        pass


def _safe_failure(value):
    """An explicit scalar allowlist excludes prompts, output, error bodies and paths."""
    if not isinstance(value, dict):
        return {}
    result = {'version': 1}
    if value.get('agent_failure_stage') in ('template_transport', 'thinking_prefix_mismatch', 'vision_observer', 'reasoner', 'response_validation'):
        result['agent_failure_stage'] = value['agent_failure_stage']
    _validation_receipt(value, result)
    for key in _LABEL_FIELDS:
        item = value.get(key)
        if (isinstance(item, str) and re.fullmatch(r'[A-Za-z0-9_.:/@+\-]{1,160}', item)
                and not item.startswith('/') and re.match(r'^[A-Za-z]:', item) is None):
            result[key] = item
    for key in _NUMBER_FIELDS:
        item = value.get(key)
        if type(item) in (int, float) and math.isfinite(item) and item >= 0:
            result[key] = item
    for key in ('recoverable', 'agent_context_truncated'):
        if type(value.get(key)) is bool:
            result[key] = value[key]
    return result


def _validation_receipt(value, result):
    """Copy the bounded host-produced location receipt into operational logs."""
    state = value.get('agent_structured_validation')
    if state in ('accepted', 'rejected'):
        result['agent_structured_validation'] = state
    detail = value.get('agent_response_validation_summary', value.get('response_validation'))
    if isinstance(detail, dict):
        result['response_validation'] = _recheck_summary(detail)


def _recheck_summary(detail):
    # Revalidate the already-sanitized shape; no arbitrary nested payload fields.
    rows = [detail, *(detail.get('errors', []) if isinstance(detail.get('errors'), list) else [])]
    fields = set()
    for row in rows[:5]:
        if isinstance(row, dict):
            for key in ('path', 'missing_fields', 'allowed_fields', 'extra_fields'):
                # Only the filtered closed-object receipt carries displayable
                # misplaced keys. Raw validator errors still have schema_path.
                if key == 'extra_fields' and ('schema_path' in row or 'message' in row
                        or row.get('validator') != 'additionalProperties' or not isinstance(row.get('allowed_fields'), list)):
                    continue
                if isinstance(row.get(key), list):
                    fields.update(part for part in row[key][:12] if isinstance(part, str)
                                  and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_-]{0,79}', part))
    return validation_summary(detail, {'properties': dict.fromkeys(fields, {})})


def persist_failure(snapshot, metrics=None, *, provider=None, recoverable=None, exception_type=None):
    """Keep small operational failure receipts, independent of modification logging.

    This is not a conversation journal: only measured counts, model/phase labels
    and termination codes are retained. No recording occurs while tokens stream.
    """
    if _PRIVATE_GENERATION.get():
        return True
    from pathlib import Path
    from .config import DATA, atomic_json
    try:
        record = _safe_failure(dict(metrics or {}, **snapshot, provider=provider,
            recoverable=recoverable, exception_type=exception_type, captured_at=time.time()))
        identifier = record.get('generation_id', '')
        if re.fullmatch('[0-9a-f]{32}', identifier) is None:
            return False
        folder = Path(FAILURE_DIRECTORY) if FAILURE_DIRECTORY is not None else DATA
        latest, journal = folder / 'last_generation_failure.json', folder / 'generation_failures.json'
        with _FAILURE_LOCK:
            for path in (latest, journal):
                if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                    return False
                if path.exists() and path.stat().st_size > FAILURE_HISTORY_BYTES:
                    return False
            prior = []
            if journal.exists():
                try:
                    document = json.loads(journal.read_text(encoding='utf8'))
                    prior = document.get('failures', []) if isinstance(document, dict) else []
                except (ValueError, UnicodeError):
                    prior = []
            if not isinstance(prior, list):
                prior = []
            records = [_safe_failure(row) for row in prior[-FAILURE_HISTORY_LIMIT:]
                       if isinstance(row, dict) and row.get('generation_id') != identifier]
            records = [row for row in records if re.fullmatch('[0-9a-f]{32}', row.get('generation_id', ''))]
            records = (records + [record])[-FAILURE_HISTORY_LIMIT:]
            while len(json.dumps({'version': 1, 'failures': records}, indent=2).encode('utf8')) > FAILURE_HISTORY_BYTES:
                records.pop(0)
            atomic_json(latest, record)
            atomic_json(journal, {'version': 1, 'failures': records})
        return True
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError):
        # Unavailable disk must never mask the original model failure or retry it.
        return False


@contextmanager
def bind_progress(client, callback, phase, action=None, operation=None):
    """Scope a worker-thread callback to one route, argument, or reply stage."""
    previous_callback = getattr(client, 'generation_progress_callback', None)
    previous_context = getattr(client, 'generation_progress_context', None)
    client.generation_progress_callback = callback
    client.generation_progress_context = {'phase': phase, 'action': action, 'operation': operation}
    prior_identifier = getattr(client, 'last_generation_id', None)
    prior_metrics = dict(getattr(client, 'last_metrics', {}) or {})
    started = time.monotonic()
    options = getattr(client, 'sampling', None) or getattr(client, 'options', {})
    initial = {'generation_id': uuid.uuid4().hex, 'model': getattr(client, 'model_id', None),
               'phase': phase, 'action': action,
               'operation': operation, 'state': 'running', 'elapsed_seconds': 0,
               'context_capacity': options.get('context_size') if isinstance(options, dict) else None}
    def publish(value):
        if not _PRIVATE_GENERATION.get():
            from .generation_stream import live_stream
            live_stream.status(value['generation_id'], model=value.get('model') or '', phase=phase,
                               state=value['state'], activity='waiting',
                               only_if_current=value['state'] != 'running')
        if callable(callback):
            try:
                callback(value)
            except Exception:
                pass
    publish(initial)
    error = None
    try:
        yield
    except BaseException as exc:
        error = exc
        raise
    finally:
        # Native/older clients still show elapsed stage progress even without
        # per-token telemetry. Do not overwrite a tracked provider's result.
        if getattr(client, 'last_generation_id', None) == prior_identifier:
            final = dict(initial, elapsed_seconds=time.monotonic() - started,
                         state='failed' if error else 'complete',
                         finish_reason=getattr(error, 'finish_reason', type(error).__name__ if error else 'stage complete'))
            metrics = getattr(client, 'last_metrics', {})
            if metrics == prior_metrics:
                metrics = {}  # A pre-inference failure must not inherit earlier counts.
            for source, target in (('agent_output_tokens', 'output_tokens'), ('agent_prompt_tokens', 'prompt_tokens')):
                if type(metrics.get(source)) is int:
                    final[target] = metrics[source]
            publish(final)
            if isinstance(error, Exception):
                final['model'] = getattr(client, 'model_id', None)
                persist_failure(final, metrics, provider=type(client).__name__,
                    recoverable=getattr(error, 'recoverable', None), exception_type=type(error).__name__)
        client.generation_progress_callback = previous_callback
        client.generation_progress_context = previous_context


class GenerationTracker:
    """Keep outward output separate from metrics; counts are never guessed tokens."""
    def __init__(self, client, model, cancel=None):
        self.client = client
        self.model = model
        self.started = time.monotonic()
        self.identifier = uuid.uuid4().hex
        self.parts = []
        self.characters = 0
        self.reasoning_characters = 0
        self.activity = 'waiting'
        self._progress_lock = threading.RLock()
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = None
        self.state = 'running'
        self.reason = None
        self._failure_persisted = False
        self.private = _PRIVATE_GENERATION.get()
        self.last_notification = -math.inf
        self.context = dict(getattr(client, 'generation_progress_context', None) or {})
        self.reasoning_controls = {}
        from .generation_repetition import SourceRepetitionGuard
        self.repetition = SourceRepetitionGuard(self.context)
        self.cancel = cancel
        self.callback = None if self.private else getattr(client, 'generation_progress_callback', None)
        self.publish(force=True)

    @property
    def text(self):
        return ''.join(self.parts)

    def request_controls(self, payload):
        """Capture actual controls once, after provider-specific request building."""
        from .reasoning_labels import request_reasoning_controls
        self.reasoning_controls = request_reasoning_controls(payload, self.client.last_metrics)
        if self.reasoning_controls:
            self.client.last_metrics['agent_request_controls'] = dict(self.reasoning_controls)
        self.publish(force=True)

    def accept(self, text):
        if not isinstance(text, str) or not text:
            return
        from .generation_stream import live_stream
        if not self.private:
            live_stream.append(self.identifier, 'output', text)
        self.parts.append(text)
        self.characters += len(text)
        self.activity = 'output'
        repetition = self.repetition.feed(text, self.cancel)
        if repetition:
            self.client.last_metrics.update(repetition)
            raise self.failure(
                'Source generation repeated the same executable statements without progress '
                f"({repetition['agent_repetition_cycles']} exact cycles, "
                f"{repetition['agent_repetition_repeated_lines']} lines). "
                'The partial draft is incomplete; select a smaller complete step.',
                'repetitive_output', recoverable=True)
        self.publish()

    def observe_reasoning(self, characters, *, text=None):
        """Count reasoning; optional local text goes only to the bounded visual feed."""
        if type(characters) is not int or characters < 0:
            raise ValueError('Reasoning progress requires a nonnegative character count.')
        with self._progress_lock:
            if self.state != 'running':
                return
            if text and not self.private:
                from .generation_stream import live_stream
                live_stream.append(self.identifier, 'reasoning', text)
            self.reasoning_characters += characters
            self.activity = 'reasoning'
            self.publish()

    def heartbeat(self):
        with self._progress_lock:
            if self.state == 'running' and not (self.cancel is not None and self.cancel.is_set()):
                self.publish()

    def start_heartbeat(self):
        """Report elapsed waiting time even while HTTP/prefill has no deltas."""
        if not callable(self.callback) or self._heartbeat_thread is not None:
            return
        def pulse():
            while not self._heartbeat_stop.wait(1.0):
                if self.cancel is not None and self.cancel.is_set():
                    return
                self.heartbeat()
        self._heartbeat_thread = threading.Thread(target=pulse, name='generation-progress', daemon=True)
        try:
            self._heartbeat_thread.start()
        except RuntimeError:
            self.client.last_metrics['agent_progress_notification_failed'] = True

    def metrics(self):
        metrics = self.client.last_metrics
        metrics.update(getattr(self.client, 'generation_runtime_metrics', {}))
        sampling = getattr(self.client, 'sampling', None) or getattr(self.client, 'options', {})
        metrics.update(agent_output_characters=self.characters,
                       agent_reasoning_characters=self.reasoning_characters,
                       agent_context_capacity=sampling.get('context_size'),
                       agent_generation_state=self.state)
        if self.reason is not None:
            metrics['agent_finish_reason'] = self.reason
        return metrics

    def snapshot(self):
        metrics = self.metrics()
        snapshot = {'generation_id': self.identifier, 'model': self.model,
                    'phase': self.context.get('phase', 'generation'),
                    'generation_pass': self.context.get('generation_pass'),
                    'task_id': self.context.get('task_id'),
                    'action': self.context.get('action'), 'operation': self.context.get('operation'),
                    'state': self.state, 'elapsed_seconds': time.monotonic() - self.started,
                    'output_characters': self.characters,
                    'reasoning_characters': self.reasoning_characters, 'activity': self.activity,
                    'context_capacity': metrics.get('agent_context_capacity'),
                    'finish_reason': self.reason}
        if self.reasoning_controls:
            snapshot['reasoning_controls'] = dict(self.reasoning_controls)
        if self.context.get('argument_recovery') is True:
            snapshot['argument_recovery'] = True
        for source, target in (('agent_prompt_tokens', 'prompt_tokens'),
                               ('agent_output_tokens', 'output_tokens'),
                               ('agent_tokens_per_second', 'tokens_per_second')):
            value = metrics.get(source)
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                snapshot[target] = value
        if all(type(snapshot.get(key)) is int for key in ('context_capacity', 'prompt_tokens', 'output_tokens')):
            snapshot['context_remaining'] = max(0, snapshot['context_capacity'] - snapshot['prompt_tokens'] - snapshot['output_tokens'])
        return snapshot

    def publish(self, *, force=False):
        with self._progress_lock:
            self.metrics()
            if self.private:
                return
            from .generation_stream import live_stream
            live_stream.status(self.identifier, model=self.model, phase=self.context.get('phase', 'generation'),
                               state=self.state, activity=self.activity,
                               reasoning_controls=self.reasoning_controls)
            now = time.monotonic()
            if not callable(self.callback) or (not force and now - self.last_notification < .25):
                return
            self.last_notification = now
            try:
                self.callback(self.snapshot())
            except Exception:
                # A display callback cannot fail or retry inference/tool work.
                self.client.last_metrics['agent_progress_notification_failed'] = True

    def failure(self, message, reason, *, recoverable=False):
        from .conversation import LocalGenerationError
        self.state, self.reason = 'failed', reason
        self.client.last_metrics['agent_total_seconds'] = time.monotonic() - self.started
        self.publish(force=True)
        self.record_failure(recoverable=recoverable, exception_type='LocalGenerationError')
        return LocalGenerationError(message, finish_reason=reason, partial_text=self.text,
                                    metrics=dict(self.metrics()), recoverable=recoverable)

    def record_failure(self, *, reason=None, recoverable=None, exception_type=None):
        if self.private:
            return
        if self._failure_persisted:
            return
        self.state = 'failed'
        self.reason = reason or self.reason or self.client.last_metrics.get('agent_finish_reason') or 'unknown'
        self._failure_persisted = persist_failure(self.snapshot(), self.metrics(),
            provider=type(self.client).__name__, recoverable=recoverable, exception_type=exception_type)
        if not self._failure_persisted:
            self.client.last_metrics['agent_failure_diagnostic_unavailable'] = True

    def finish(self, state, reason=None):
        self._heartbeat_stop.set()
        with self._progress_lock:
            self.state = state
            self.reason = reason or self.reason or self.client.last_metrics.get('agent_finish_reason') or ('stop' if state == 'complete' else state)
            self.client.last_generation_text = '' if self.private else self.text
            self.client.last_generation_id = self.identifier
            self.client.last_generation_snapshot = None if self.private else self.snapshot()
            self.publish(force=True)

            if not self.private and getattr(self.client, 'generation_metrics_enabled', False):
                from .generation_metrics import persist_generation
                if not persist_generation(self.snapshot(), self.metrics(), provider=type(self.client).__name__):
                    self.client.last_metrics['agent_metrics_record_unavailable'] = True


def tracked_generation(method):
    """Wrap the local providers' common (model, messages, cancel) stream shape."""
    @wraps(method)
    def observed(client, model, messages, cancel, *args, **kwargs):
        from .conversation import LocalGenerationError, LocalServiceError
        client.last_metrics = {}
        client.last_generation_text = ''
        client.last_generation_snapshot = None
        if cancel.is_set():
            return
        previous = getattr(client, '_generation_tracker', None)
        tracker = GenerationTracker(client, model, cancel)
        client._generation_tracker = tracker
        tracker.start_heartbeat()
        state = 'complete'
        upstream = None
        try:
            upstream = method(client, model, messages, cancel, *args, **kwargs)
            for chunk in upstream:
                if cancel.is_set():
                    return
                tracker.accept(chunk)
                if cancel.is_set():
                    return
                yield chunk
        except LocalGenerationError as exc:
            state = 'failed'
            tracker.record_failure(reason=exc.finish_reason, recoverable=exc.recoverable,
                                   exception_type=type(exc).__name__)
            raise
        except LocalServiceError as exc:
            state = 'failed'
            raise tracker.failure(str(exc), 'service_error') from exc
        except GeneratorExit:
            state = 'closed'
            raise
        except Exception as exc:
            state = 'failed'
            tracker.record_failure(reason='provider_error', exception_type=type(exc).__name__)
            raise
        finally:
            # A guard failure happens outside the provider's yield. Close it
            # explicitly now so HTTP contexts/native request cancellation run
            # immediately, rather than waiting for generator collection.
            close = getattr(upstream, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception:
                    client.last_metrics['agent_upstream_close_failed'] = True
            if cancel.is_set():
                state = 'cancelled'
            tracker.finish(state)
            client._generation_tracker = previous
    return observed


def progress_text(progress, elapsed_seconds=None):
    """A compact user-facing status with explicit unknown token counts."""
    phase = {'route': 'Choosing a tool', 'arguments': 'Preparing tool', 'reply': 'Replying',
             'idle_planning': 'Self-assessment', 'idle_goal_assessment': 'Reviewing goals',
             'idle_agenda_decision': 'Choose tool + inputs',
             'idle_agenda_arguments': 'Preparing agenda step', 'idle_capability_planning': 'Planning a capability',
             'idle_read_continuation': 'Choosing whether to read the next saved page',
             'visual_decision': 'Choosing next action', 'fast_controller': 'Fast controller',
             'vision_observer': 'Reading image',
             'generation': 'Generating', 'execution': 'Running tool'}.get(progress.get('phase'), 'Working')
    if progress.get('argument_recovery') is True:
        phase = 'Correcting tool input'
    if progress.get('generation_pass') == 'advisory':
        phase += ' advice'
    activity = progress.get('activity')
    if progress.get('state') == 'running' and activity in {'waiting', 'reasoning'}:
        phase = ('Waiting for model' if activity == 'waiting' else 'Thinking') + ' · ' + phase.lower()
    operation = progress.get('operation') or progress.get('action')
    if isinstance(operation, str) and operation:
        phase += ' · ' + operation.replace('_', ' ')[:80]
    elapsed = progress.get('elapsed_seconds', 0) if elapsed_seconds is None else elapsed_seconds
    parts = [phase, f'{max(0, float(elapsed)):.0f}s']
    model = progress.get('model')
    if isinstance(model, str) and model:
        parts.append(model[:80])
    if type(progress.get('reasoning_characters')) is int and progress['reasoning_characters'] > 0:
        parts.append(f"{progress['reasoning_characters']:,} reasoning chars")
    if type(progress.get('output_tokens')) is int:
        parts.append(f"{progress['output_tokens']:,} tokens")
    elif type(progress.get('output_characters')) is int:
        parts.append(f"{progress['output_characters']:,} chars · tokens pending")
    if type(progress.get('context_capacity')) is int:
        parts.append(f"context capacity {progress['context_capacity']:,} tokens")
    if progress.get('state') != 'running':
        parts.append(str(progress.get('finish_reason') or progress.get('state') or 'Stopped')[:80])
    return ' · '.join(parts)
