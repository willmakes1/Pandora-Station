"""Small post-commit lifecycle mirror for the separate read-only site process.

No goals, conversations, model output or credentials are mirrored. Canonical
work remains in Kuzu. This index only prevents stale curation from reviving
archived work and records exact user-selected research deletion tombstones.
"""
from functools import wraps
import json
import logging
import threading

_LOCK = threading.RLock()


def _path(memory):
    from .owner_facts import catalog_root
    from .owned_trash import _clean
    return _clean(catalog_root(memory) / 'website_lifecycle.json', directory=False)


def _read(path):
    if not path.exists(): return {'version': 1, 'tasks': [], 'deleted': {}}
    if path.stat().st_size > 8 * 1024**2: raise ValueError('Website lifecycle index needs maintenance.')
    value = json.loads(path.read_text('utf8'))
    if not isinstance(value, dict) or value.get('version') != 1:
        raise ValueError('Unknown website lifecycle index.')
    return value


def mirror(memory):
    from .memory import _rows
    from .config import atomic_json
    with _LOCK:
        path = _path(memory)
        prior = _read(path)
        with memory._operation() as conn:
            tasks = []
            for result in _rows(conn, 'MATCH(w:WorkItem) RETURN w.payload AS payload'):
                row = json.loads(result['payload'])
                tasks.append({'id': row['id'], 'status': row['status'], 'project_id': row.get('project_id', ''),
                    'agenda_ids': sorted(set(filter(None, [row.get('agenda_id'),
                        *(row.get('work_provenance') or {}).get('agenda_ids', [])])))})
        value = dict(prior, tasks=sorted(tasks, key=lambda row: row['id']))
        if value != prior: atomic_json(path, value)


def refresh(memory):
    try:
        mirror(memory)
    except (OSError, ValueError, TypeError, RuntimeError):
        # A failed derived-page refresh cannot turn committed work into a
        # failed/replayed tool. Later successful changes retry the mirror.
        logging.getLogger(__name__).exception('Could not refresh website lifecycle index')


def after_work_change(function):
    """The wrapped method has exited its graph transaction before mirroring."""
    @wraps(function)
    def wrapped(memory, *args, **kwargs):
        result = function(memory, *args, **kwargs)
        refresh(memory)
        return result
    return wrapped


def mark_deleted(memory, projects):
    """Owner cleanup only: exact canonical IDs and captured source revisions."""
    from .config import atomic_json
    with _LOCK:
        path = _path(memory); value = _read(path)
        deleted = dict(value.get('deleted') or {})
        for row in projects:
            deleted['research-' + row['id']] = {'source_sha256': row.get('sha256', '')}
        atomic_json(path, dict(value, deleted=deleted))
