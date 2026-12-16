"""Small, content-free operational receipts. Never alter an action or its result."""
from contextvars import ContextVar
from contextlib import closing
from functools import wraps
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
_DEPTH = ContextVar('pandora_tool_timing_depth', default=0)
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
        for field in ('validation_failed', 'container', 'replayed'):
            if type(event.get(field)) is bool:
                row[field] = event[field]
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


def snapshot(*, directory=None, task_id=None, limit=200):
    """Read local receipts on demand; never open the agent graph or run a model."""
    path = _path(directory)
    if not path.is_file() or path.is_symlink():
        return {'events': [], 'totals': [], 'tasks': [], 'content_recorded': False}
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=.25)) as db:
        where, args = (' WHERE task=?', [task_id]) if task_id else ('', [])
        events = [json.loads(r[0]) for r in db.execute('SELECT data FROM events' + where + ' ORDER BY at DESC LIMIT ?', (*args, max(1, min(1000, int(limit)))))]
        totals = []
        tasks = set()
        for bucket, data in db.execute('SELECT bucket,data FROM totals'):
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
    return {'events': events, 'totals': totals, 'tasks': sorted(tasks), 'content_recorded': False,
            'repeated_inspections': sum(max(0, n - 1) for n in repeats.values()),
            'note': 'Repeated inspection signatures are candidates for review, not proof of wasted work. Timings can overlap; do not sum load/prefill/decode into wall time.'}


def tracked_tool(method):
    @wraps(method)
    def run(params, *args, **kwargs):
        started = time.monotonic()
        token = _DEPTH.set(_DEPTH.get() + 1)
        result, failed = None, True
        task = ''
        try:
            controller = kwargs.get('controller')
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
            _DEPTH.reset(token)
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
                             'container': op in {'action_sequence', 'harness'},
                             'replayed': isinstance(result, dict) and result.get('replayed') is True}
                    if op in {'read', 'read_lines', 'inspect_artifact', 'blender_inspect', 'list', 'list_artifacts'} and isinstance(result, dict):
                        signature = [params, {k: result.get(k) for k in ('source_sha256', 'sha256', 'data_before', 'before_manifest', 'session_id')}]
                        event['inspection_key'] = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()
                    record(event)
            except Exception:
                pass
    return run
