"""Operator-only saved-trial housekeeping; never accepts arbitrary delete paths."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .config import DATA

RUN_NAME = re.compile(r'\d{8}T\d{6}Z-[0-9a-f]{10}')
FINAL = {'complete', 'stopped', 'error'}


def _plain(path):
    """Reject symlinks and Windows junction/reparse ancestors, without following them."""
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Trial housekeeping refuses linked or reparse paths.')
    return path


def _root(root):
    path = Path(root) if root is not None else DATA/'visual_trials'/'runs'
    path = Path(os.path.abspath(path))
    _plain(path)
    if not path.is_dir():
        raise ValueError('Saved-trial root must be a real directory.')
    return path


def _json(path):
    if not path.exists() and not path.is_symlink():
        return {}
    _plain(path)
    if not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError('Trial metadata is not a bounded regular JSON file.')
    value = json.loads(path.read_text('utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Trial metadata must be an object.')
    return value


def _run(root, name):
    if not isinstance(name, str) or RUN_NAME.fullmatch(name) is None:
        raise ValueError('Choose a saved trial ID, not a path.')
    path = _plain(root/name)
    if path.parent != root or path.resolve().parent != root.resolve() or not path.is_dir():
        raise ValueError('Trial must be a direct real child of the saved-trial folder.')
    summary, progress = _json(path/'summary.json'), _json(path/'progress.json')
    status = summary.get('status') or progress.get('status') or 'unknown'
    active = status == 'running' or (status not in FINAL and progress.get('type') in {
        'started', 'observation', 'decision', 'paused', 'invalid_decision', 'episode_finished'})
    return path, summary, progress, status, active


def list_trial_sets(root=None):
    candidate = Path(root) if root is not None else DATA/'visual_trials'/'runs'
    if not candidate.exists() and not candidate.is_symlink():
        return []
    root = _root(candidate)
    rows = []
    for path in sorted(root.iterdir(), reverse=True):
        if RUN_NAME.fullmatch(path.name) is None:
            continue
        row = {'run_id':path.name, 'timestamp':path.name[:16], 'models':[], 'status':'unknown', 'attempts':0}
        try:
            _, summary, progress, status, active = _run(root, path.name)
            config, results = summary.get('config') or {}, summary.get('results') or []
            if not isinstance(config, dict) or not isinstance(results, list):
                raise ValueError('Trial summary has invalid configuration or results.')
            models = config.get('model_ids') or ([progress['model_id']] if progress.get('model_id') else [])
            if not isinstance(models, list) or not all(isinstance(value, str) for value in models):
                raise ValueError('Trial summary has invalid model identifiers.')
            row.update(status=status, models=models,
                       attempts=len(results), deletable=not active and status in FINAL,
                       reason='Only complete, stopped, or error trial sets can be deleted.' if active or status not in FINAL else '')
        except (OSError, ValueError) as exc:
            row.update(deletable=False, reason=str(exc), status='unreadable')
        rows.append(row)
    return rows


def _tree(path):
    files, directories = [], []
    def failed(error):
        raise error
    for folder, child_dirs, child_files in os.walk(path, followlinks=False, onerror=failed):
        current = _plain(Path(folder))
        directories.append(current.relative_to(path).as_posix())
        for name in child_dirs:
            _plain(current/name)
        for name in child_files:
            file = _plain(current/name)
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Only regular trial files may be removed.')
            files.append({'path':file.relative_to(path).as_posix(), 'bytes':info.st_size,
                          'mtime_ns':info.st_mtime_ns, 'inode':info.st_ino})
    return files, directories


def deletion_preview(run_ids, root=None):
    root = _root(root)
    if not isinstance(run_ids, (list, tuple)) or not run_ids:
        raise ValueError('Select at least one saved trial.')
    runs = []
    for name in dict.fromkeys(run_ids):
        path, _, _, status, active = _run(root, name)
        if active or status not in FINAL:
            raise ValueError(f'{name} is not a completed/stopped/error trial. Stop it before deletion.')
        files, directories = _tree(path)
        runs.append({'run_id':name, 'files':files, 'directories':directories})
    pointer = root.parent/'status.json'
    pointer_data = _json(pointer)
    delete_pointer = pointer_data.get('run_id') in {run['run_id'] for run in runs}
    pointer_bytes = pointer.stat().st_size if delete_pointer else 0
    contents = {'runs':runs, 'status_pointer':pointer_data if delete_pointer else None}
    digest = hashlib.sha256(json.dumps(contents, sort_keys=True).encode('utf-8')).hexdigest()
    return {'root':str(root), 'runs':runs, 'run_count':len(runs),
            'file_count':sum(len(run['files']) for run in runs) + int(delete_pointer),
            'bytes':sum(file['bytes'] for run in runs for file in run['files']) + pointer_bytes,
            'delete_status_pointer':delete_pointer, 'confirmation_sha256':digest}


def delete_trial_sets(run_ids, root=None, *, confirmation_sha256=None):
    plan = deletion_preview(run_ids, root)
    if confirmation_sha256 is not None and confirmation_sha256 != plan['confirmation_sha256']:
        raise ValueError('Saved trials changed after confirmation. Refresh and confirm the new file count.')
    root = _root(plan['root'])
    deleted = []
    for run in plan['runs']:
        path, _, _, _, active = _run(root, run['run_id'])
        if active:
            raise ValueError('Trial became active; deletion stopped.')
        for file in run['files']:
            target = _plain(path/file['path'])
            info = target.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_size != file['bytes']
                    or info.st_mtime_ns != file['mtime_ns'] or info.st_ino != file['inode']):
                raise ValueError('A trial file changed during deletion; remaining files were kept.')
            target.unlink()
        for relative in sorted(run['directories'], key=lambda value: len(Path(value).parts), reverse=True):
            _plain(path/relative).rmdir()
        deleted.append(run['run_id'])
    # Re-read the shared pointer: a newer run must never lose its status.
    pointer = root.parent/'status.json'
    if plan['delete_status_pointer'] and _json(pointer).get('run_id') in deleted:
        _plain(pointer).unlink()
    return {'deleted':deleted, 'file_count':plan['file_count'], 'bytes':plan['bytes']}
