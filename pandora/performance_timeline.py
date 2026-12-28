"""Small, content-free operational receipts. Never alter an action or its result."""
from collections import deque
from contextvars import ContextVar
from contextlib import closing
from functools import wraps
from statistics import median
from threading import Lock
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import time
import uuid

DIRECTORY = None
DETAIL_LIMIT = 10000
_IN_SEQUENCE = ContextVar('pandora_timing_in_sequence', default=False)
_METRICS = ('seconds', 'load_seconds', 'prefill_seconds', 'generation_seconds',
            'wait_seconds', 'prompt_tokens', 'output_tokens', 'reused_tokens')


def _label(value):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:/@+\-]{1,160}', value) and not value.startswith('/') and not re.match(r'^[A-Za-z]:', value) else ''


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _path(directory=None):
    from .config import DATA
    return Path(directory if directory is not None else DIRECTORY if DIRECTORY is not None else DATA) / 'performance.sqlite'


def record(event, *, directory=None):
    """Idempotent generation updates keep a later schema rejection in the totals.

    Detail is bounded; compact daily/task totals survive detail rotation. No
    prompts, arguments, filenames, error messages or generated content are kept.
    All diagnostic failures are isolated from the operation being measured.
    """
    try:
        key = _label(event.get('id'))
        if not key or event.get('kind') not in {'generation', 'tool'}:
            return False
        row = {k: _label(event.get(k)) for k in ('id', 'kind', 'task_id', 'model', 'provider', 'phase', 'operation', 'state')}
        row['at'] = _number(event.get('at')) or time.time()
        for field in _METRICS:
            number = _number(event.get(field))
            if number is not None:
                row[field] = number
        for field in ('validation_failed', 'container', 'replayed', 'sequence_step', 'passed'):
            if type(event.get(field)) is bool:
                row[field] = event[field]
        mode = event.get('mode')
        if mode and _known_mode(row['operation'], mode):
            row['mode'] = mode
        if re.fullmatch('[0-9a-f]{64}', str(event.get('inspection_key', ''))):
            row['inspection_key'] = event['inspection_key']
        path = _path(directory)
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=.25)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, at REAL, task TEXT, data TEXT NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS events_time ON events(at)')
            db.execute('CREATE TABLE IF NOT EXISTS totals (bucket TEXT PRIMARY KEY, data TEXT NOT NULL)')
            db.execute('BEGIN IMMEDIATE')
            prior = db.execute('SELECT data FROM events WHERE id=?', (key,)).fetchone()
            old = json.loads(prior[0]) if prior else None
            # Keep the original completion time on post-stream validation updates.
            if old:
                row['at'] = old['at']
            for item, sign in ((old, -1), (row, 1)):
                if item is None or item.get('container'):
                    continue
                bucket = json.dumps([time.strftime('%Y-%m-%d', time.gmtime(item['at'])), item['task_id'],
                                     item['kind'], item['model'], item['provider']], separators=(',', ':'))
                saved = db.execute('SELECT data FROM totals WHERE bucket=?', (bucket,)).fetchone()
                total = json.loads(saved[0]) if saved else {'count': 0, 'failed': 0, 'validation_failed': 0}
                total['count'] += sign
                total['failed'] += sign * int(item.get('state') in {'failed', 'rejected'})
                total['validation_failed'] += sign * int(item.get('validation_failed', False))
                for metric in _METRICS:
                    if metric in item:
                        total[metric] = total.get(metric, 0) + sign * item[metric]
                        total[metric + '_samples'] = total.get(metric + '_samples', 0) + sign
                db.execute('INSERT OR REPLACE INTO totals VALUES (?,?)', (bucket, json.dumps(total)))
            db.execute('INSERT OR REPLACE INTO events VALUES (?,?,?,?)', (key, row['at'], row['task_id'], json.dumps(row)))
            db.execute('DELETE FROM events WHERE id IN (SELECT id FROM events ORDER BY at DESC LIMIT -1 OFFSET ?)', (DETAIL_LIMIT,))
        return True
    except Exception:
        return False


def record_generation(row, *, directory=None):
    event = {k: row.get(k) for k in ('task_id', 'model', 'provider', 'phase', 'operation', 'state')}
    event.update(id='gen_' + row['generation_id'], kind='generation', at=row.get('captured_at'),
                 validation_failed=row.get('agent_structured_validation') == 'rejected')
    for target, source in {'seconds': 'elapsed_seconds', 'load_seconds': 'agent_worker_load_seconds',
        'prefill_seconds': 'agent_prompt_eval_seconds', 'generation_seconds': 'agent_generation_seconds',
        'wait_seconds': 'agent_server_lease_wait_seconds', 'prompt_tokens': 'prompt_tokens',
        'output_tokens': 'output_tokens', 'reused_tokens': 'agent_reused_prefix_tokens'}.items():
        if source in row:
            event[target] = row[source]
    return record(event, directory=directory)


def _compare_length(history, event):
    """On-demand only. Length is descriptive and cannot establish repetition."""
    if (event.get('state') != 'complete' or event.get('validation_failed') or event.get('replayed')
            or not event.get('model') or not event.get('provider') or not event.get('phase')):
        return
    prompt, output = _number(event.get('prompt_tokens')), _number(event.get('output_tokens'))
    if not prompt or not output:
        return
    scope = tuple(event.get(k) for k in ('model', 'provider', 'phase', 'operation', 'task_id'))
    if scope not in history:
        history[scope] = deque(maxlen=16)
    recent = history[scope]
    # A small routing response growing a few words is uninteresting. Compare
    # substantial outputs with similarly sized inputs, excluding this turn.
    result = None
    if output >= 4096 and len(recent) >= 5:
        prior = [n for p, n in recent if prompt / 2 <= p <= prompt * 2]
        if len(prior) >= 5:
            typical = median(prior)
            if output >= 4 * typical:
                result = dict(tokens=output, median=typical, samples=len(prior))
    recent.append((prompt, output))
    return result


def _analysis(events):
    """Separate measured execution, explicit checks and sequence wrappers."""
    stages, tools, seen, lengths = {}, {}, set(), {}
    info = dict(retained=len(events), generations=0, calls=0, failures=0, rejected=0, long_outputs={},
                checks=0, passed=0, inspections=0, repeats=0, sequence_steps=0,
                linked_calls=0, starts=0, sequence_requests=0, sequence_failures=0)
    for event in reversed(events):
        op, mode = event.get('operation'), event.get('mode')
        failed = event.get('state') in {'failed', 'rejected'}
        if event.get('container'):
            if op == 'action_sequence' and mode in {'start', 'continue'} and not event.get('replayed'):
                info['sequence_requests'] += 1
                info['starts'] += int(mode == 'start')
                info['sequence_failures'] += int(failed)
            continue
        generation = event['kind'] == 'generation'
        if generation:
            info['generations'] += 1
            key = event.get('phase') or op or 'generation'
            size = _compare_length(lengths, event)
            if size:
                info['long_outputs'][event['id']] = size
        else:
            info['calls'] += 1
            info['failures'] += int(failed)
            key = '.'.join(filter(None, (op or 'tool', mode)))
            if 'sequence_step' in event and not event.get('replayed'):
                info['linked_calls'] += 1
                info['sequence_steps'] += int(event['sequence_step'])
        group = (stages if generation else tools).setdefault(key, dict(
            key=key, count=0, failed=0, rejected=0, checks=0, passed=0,
            inspections=0, repeats=0, durations=[], seconds=0))
        group['count'] += 1
        group['failed'] += int(failed)
        if event.get('validation_failed'):
            group['rejected'] += 1
            info['rejected'] += 1
        if 'seconds' in event:
            group['durations'].append(event['seconds'])
            group['seconds'] += event['seconds']
        if generation or failed or event.get('replayed'):
            continue
        if 'passed' in event:
            for target in (group, info):
                target['checks'] += 1
                target['passed'] += int(event['passed'])
        if event.get('inspection_key'):
            signature = (event.get('task_id'), event['inspection_key'])
            for target in (group, info):
                target['inspections'] += 1
                target['repeats'] += int(signature in seen)
            seen.add(signature)
    for label, groups in (('phases', stages), ('tools', tools)):
        info[label] = sorted(groups.values(), key=lambda r: (-r['seconds'], -r['count'], r['key']))
        for group in info[label]:
            durations = group.pop('durations')
            group['samples'] = len(durations)
            group['median'] = median(durations) if durations else None
    return info


def snapshot(*, directory=None, task_id=None, limit=200, analyze=False):
    """Read local receipts on demand; never open the agent graph or run a model."""
    path = _path(directory)
    if not path.is_file() or path.is_symlink():
        empty = {'events': [], 'totals': [], 'tasks': [], 'content_recorded': False}
        if analyze:
            empty['analysis'] = _analysis([])
        return empty
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=.25)) as db:
        where, args = (' WHERE task=?', [task_id]) if task_id else ('', [])
        page = max(1, min(1000, int(limit)))
        db.execute('BEGIN')
        rows = db.execute('SELECT data FROM events' + where + ' ORDER BY at DESC LIMIT ?',
                          (*args, DETAIL_LIMIT if analyze else page)).fetchall()
        saved = db.execute('SELECT bucket,data FROM totals').fetchall()
    # Release the read lock before parsing, grouping or rendering receipts.
    retained = [json.loads(r[0]) for r in rows]
    events = retained[:page]
    totals = []
    tasks = set()
    for bucket, data in saved:
        day, task, kind, model, provider = json.loads(bucket)
        if task:
            tasks.add(task)
        if not task_id or task == task_id:
            totals.append(dict(json.loads(data), day=day, task_id=task, kind=kind, model=model, provider=provider))
    repeats = {}
    for event in events:
        if event.get('inspection_key'):
            key = (event['task_id'], event['inspection_key'])
            repeats[key] = repeats.get(key, 0) + 1
    result = {'events': events, 'totals': totals, 'tasks': sorted(tasks), 'content_recorded': False,
            'repeated_inspections': sum(max(0, n - 1) for n in repeats.values()),
            'note': 'Repeated inspection signatures are candidates for review, not proof of wasted work. Timings can overlap; do not sum load/prefill/decode into wall time.'}
    if analyze:
        result['analysis'] = _analysis(retained)
    return result


def _known_mode(op, mode):
    if op == 'action_sequence':
        return mode in ('start', 'status', 'continue', 'preview')
    if op == 'library':
        return mode in ('search', 'read', 'import', 'retract')
    from .operation_routes import PAYLOAD_MODE_ROUTES
    return isinstance(mode, str) and PAYLOAD_MODE_ROUTES.get(f'vm_{op}_{mode}') == (op, mode)


def _tool_metadata(event, params, result):
    """Keep only registered operation modes, boolean checks and opaque read signatures."""
    op = event['operation']
    mode = None
    if op in {'research', 'market_research', 'library', 'harness', 'project', 'action_sequence'}:
        try:
            payload = json.loads(params.get('payload', '{}'))
        except (ValueError, TypeError, RecursionError):
            payload = None
        if isinstance(payload, dict) and _known_mode(op, payload.get('mode')):
            mode = event['mode'] = payload['mode']
            params = dict(params, payload=payload)
            if op == 'harness':
                event['container'] = mode in {'run', 'continue'}
    if not isinstance(result, dict):
        return
    inner = result.get('result')
    inner = inner if isinstance(inner, dict) else {}
    if inner.get('replayed') is True or inner.get('deduplicated') is True:
        event['replayed'] = True
    if event['state'] == 'failed' or event['replayed']:
        return
    if op in {'verify_project', 'geometry_check', 'browser_test'} and type(result.get('passed')) is bool:
        event['passed'] = result['passed']
    elif op == 'research' and mode == 'verify':
        # A reproducible empty ranking is not a verified result.
        checks = (inner.get('inputs_current'), inner.get('arithmetic_reproducible'))
        count = (inner.get('coverage') or {}).get('ranked_count')
        if all(type(value) is bool for value in checks) and type(count) is int and count > 0:
            event['passed'] = all(checks)
    if (op in {'read', 'read_lines', 'inspect_artifact', 'blender_inspect', 'list', 'list_artifacts'}
            or op == 'project' and mode in {'list', 'inspect', 'logs', 'status'}
            or op == 'research' and mode in {'read', 'context'}
            or op == 'harness' and mode in {'list', 'brief', 'history', 'discover'}
            or op == 'library' and mode in {'read', 'search'}):
        pins = ('source_sha256', 'sha256', 'data_before', 'before_manifest', 'session_id', 'revision', 'workspace_revision')
        signature = [params, *[{k: row[k] for k in pins if k in row} for row in (result, inner)]]
        event['inspection_key'] = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()


class LiveToolStatus:
    """Transient per-controller clock. No arguments, receipts or worker-to-Qt calls."""

    def __init__(self):
        self._lock = Lock()
        self._active = {}
        self._step = None

    def begin(self, params, started, cancel):
        from .generation_diagnostics import _PRIVATE_GENERATION
        from .workspace_registry import WORKSPACE_REGISTRY
        op = params.get('operation') if isinstance(params, dict) else None
        if _PRIVATE_GENERATION.get() or not isinstance(op, str) or op not in WORKSPACE_REGISTRY:
            return None
        key = object()
        with self._lock:
            self._active[key] = (op, started, cancel)
        return key

    def end(self, key):
        with self._lock:
            self._active.pop(key, None)

    def elapsed(self, idle, now):
        # Poll from the existing GUI clock. Nested tools take precedence over
        # the parent sequence. Also cover background actions outside mini_task.
        activity = idle.activity if idle.phase == 'executing' else None
        if not activity or idle.cancel.is_set():
            self._step = None
        elif self._step is None or self._step[0] != activity.get('run_token'):
            self._step = (activity.get('run_token'), now)
        with self._lock:
            active = next(reversed(self._active.values()), None)
        if active:
            name, started, cancel = active
            if cancel is not None and cancel.is_set():
                return None
        elif self._step is not None:
            from .reflection import ALLOWED_ACTIONS
            name = (activity.get('plan') or {}).get('action')
            if name == 'mini_task' or not isinstance(name, str) or name not in ALLOWED_ACTIONS:
                return None
            started = self._step[1]
        else:
            return None
        seconds = int(now - started)
        if seconds >= 30:
            return name.replace('_', ' ').capitalize(), seconds


def tracked_tool(method):
    @wraps(method)
    def run(params, *args, **kwargs):
        started = time.monotonic()
        sequence_step = _IN_SEQUENCE.get()
        token = _IN_SEQUENCE.set(sequence_step or (isinstance(params, dict) and params.get('operation') == 'action_sequence'))
        result, failed = None, True
        task = ''
        clock_key = None
        try:
            controller = kwargs.get('controller')
            clock = getattr(controller, 'live_tools', None)
            if isinstance(clock, LiveToolStatus):
                try:
                    clock_key = clock.begin(params, started, kwargs.get('cancel'))
                except Exception:
                    pass  # Presentation must never prevent execution.
            active = getattr(getattr(controller, 'idle', None), 'activity', None)
            if isinstance(active, dict):
                task = active.get('harness_work_item_id') or active.get('harness_agenda_id') or ''
            memory = getattr(controller, 'memory', None)
            getter = getattr(type(memory), 'current_agenda', None)
            if not task and callable(getter):
                try:
                    task = getter(memory).get('id', '')
                except Exception:
                    pass
            result = method(params, *args, **kwargs)
            failed = isinstance(result, dict) and result.get('ok') is False
            return result
        finally:
            if clock_key is not None:
                clock.end(clock_key)
            _IN_SEQUENCE.reset(token)
            try:
                from .generation_diagnostics import _PRIVATE_GENERATION
                if not _PRIVATE_GENERATION.get():
                    op = params.get('operation') if isinstance(params, dict) else ''
                    from .workspace_registry import WORKSPACE_REGISTRY
                    if op not in WORKSPACE_REGISTRY:
                        op = 'invalid_operation'
                    event = {'id': 'tool_' + uuid.uuid4().hex, 'kind': 'tool', 'operation': op,
                             'task_id': task, 'at': time.time(), 'seconds': time.monotonic() - started,
                             'state': 'failed' if failed else 'complete',
                             'sequence_step': sequence_step, 'container': op in {'action_sequence', 'harness'},
                             'replayed': isinstance(result, dict) and result.get('replayed') is True}
                    _tool_metadata(event, params, result)
                    record(event)
            except Exception:
                pass
    return run
