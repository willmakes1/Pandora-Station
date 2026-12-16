"""Owner-selected research reset, using exact IDs and observed host provenance.

Shared chats, diagnostics, raw web cache and unowned VM files are deliberately
retained. They cannot safely be assigned to a project by matching its name.
"""
from __future__ import annotations

import json

from .owned_trash import _clean


def validate_selection(value):
    from .research_workspace import _id
    if not isinstance(value, list) or not value or len(value) > 2000:
        raise ValueError('Select at least one saved research workspace.')
    return sorted({_id(item) for item in value})


def research_choices(*, data_root=None):
    """Small local inventory for the owner dialog, without opening live Kuzu."""
    from .research_workspace import research_root, _load
    root = research_root(data_root=data_root)
    rows = []
    for path in sorted(root.glob('*.json')) if root.exists() else ():
        try:
            state = _load(_clean(path, directory=False))
            rows.append({'id': state['task']['id'], 'title': state['task']['title'],
                         'records': sum(len(value) for value in state['records'].values())})
        except (OSError, ValueError, KeyError, TypeError):
            # A corrupt/unknown file is never automatically selected for deletion.
            continue
    return rows


def _research_activity(row, task_ids):
    plan, result = row.get('plan') or {}, row.get('result') or {}
    params = plan.get('parameters') or {}
    if plan.get('action') != 'mini_task' or params.get('operation') not in {'research', 'market_research'}:
        return False
    try:
        request = json.loads(params.get('payload', ''))
    except (ValueError, TypeError):
        return False
    if not isinstance(request, dict):
        return False
    # Exact tool parameters, not names embedded in prose, identify the receipt.
    task = request.get('task') or {}
    requested = request.get('task_id') or (task.get('id') if isinstance(task, dict) else None)
    received = ((result.get('result') or {}).get('task_id')
                if isinstance(result, dict) and isinstance(result.get('result'), dict) else None)
    return requested in task_ids or received in task_ids


def _plan(memory, identifiers, root, conn):
    from .memory import _rows
    from .project_cleanup import _files, _fingerprint
    from .research_workspace import _path, _load, research_root
    selected = set(identifiers)
    folder = research_root(memory, root)
    tables = {row['name'] for row in _rows(conn, 'CALL show_tables() RETURN name')}
    projected = ({row['id']: row for row in _rows(conn,
        'MATCH(n:ResearchWorkspace) WHERE n.id IN $ids RETURN n.id AS id,n.title AS title,n.revision AS revision,n.sha256 AS sha256',
        {'ids': identifiers})} if 'ResearchWorkspace' in tables else {})
    files, summaries = [], []
    for identifier in identifiers:
        path = _path(folder, identifier)
        if not path.exists() and identifier in projected:
            # A previous partial cleanup may have removed the canonical file
            # before the graph transaction completed. Permit that exact retry.
            summaries.append(dict(projected[identifier], file_missing=True))
            continue
        state = _load(path)  # Missing/invalid selections fail before any deletion.
        found, _ = _files(root, path)
        files.extend(found)
        summaries.append({'id': identifier, 'title': state['task']['title'],
                          'revision': state['revision'], 'sha256': state['sha256']})
    activities = []
    for item in _rows(conn, 'MATCH(n:Activity) RETURN n.payload AS payload'):
        row = json.loads(item['payload'])
        if _research_activity(row, selected):
            activities.append(row)
    activity_ids = {row['id'] for row in activities}
    agenda_ids = {str(value) for row in activities for value in
                  (row.get('harness_agenda_id'), (row.get('context') or {}).get('working_agenda_id')) if value}
    work_ids = {row['harness_work_item_id'] for row in activities if row.get('harness_work_item_id')}
    link_path = _clean(root / 'research_workspace_links.json', directory=False)
    if link_path.exists():
        from .research_continuity import read_research_links
        link_state = read_research_links(memory)
        for binding in link_state.get('bindings', []):
            if binding.get('task_id') in selected:
                work_ids.update(key[5:] for key in binding.get('scope_keys', []) if key.startswith('work:'))
    tasks = []
    for item in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload'):
        row = json.loads(item['payload'])
        provenance = row.get('work_provenance') or {}
        if row['id'] in work_ids or agenda_ids.intersection([row.get('agenda_id'), *provenance.get('agenda_ids', [])]):
            tasks.append(row)
            agenda_ids.update(filter(None, [row.get('agenda_id'), *provenance.get('agenda_ids', [])]))
    ids = {'Activity': sorted(activity_ids)}
    for table in ('ActivityCheckpoint', 'Reflection'):
        ids[table] = [row['id'] for row in _rows(conn, f'MATCH(n:{table}) WHERE n.activity_id IN $ids RETURN n.id AS id',
                                                 {'ids': sorted(activity_ids)})] if activity_ids else []
    if 'ResearchWorkspace' in tables:
        ids['ResearchWorkspace'] = [row['id'] for row in _rows(conn,
            'MATCH(n:ResearchWorkspace) WHERE n.id IN $ids RETURN n.id AS id', {'ids': identifiers})]
    if 'ResearchRecord' in tables:
        ids['ResearchRecord'] = [row['id'] for row in _rows(conn,
            'MATCH(n:ResearchRecord) WHERE n.task_id IN $ids RETURN n.id AS id', {'ids': identifiers})]
    targets = sorted({'agenda:' + value for value in agenda_ids} |
                     {'activity:' + value for value in activity_ids})
    snapshot = {'root': str(root), 'task_ids': identifiers, 'files': files,
                'research': summaries, 'graph': {'ids': ids, 'counts': {k: len(v) for k, v in ids.items()}},
                'archive_tasks': tasks, 'dismiss_targets': targets}
    return dict(snapshot, plan_id=_fingerprint(snapshot), ready=True, blockers=[],
                file_count=len(files), bytes=sum(row['bytes'] for row in files), vm_delegated=False,
                diagnostics=['Shared conversations, diagnostic logs, raw web cache and VM files are retained. '
                    'Only exact research records are deleted; linked task cards are archived so earlier work is not resumed.'])


def preview_research_cleanup(memory, identifiers, *, data_root=None):
    from .project_cleanup import _root
    identifiers, root = validate_selection(identifiers), _root(memory, data_root)
    with memory._operation() as conn:
        return _plan(memory, identifiers, root, conn)


def execute_research_cleanup(memory, identifiers, confirmation, *, workers_stopped=False,
                             source='user', data_root=None, expected_plan_id=None):
    result = {'status': 'blocked', 'files': 0, 'bytes': 0, 'graph_changed': False,
              'skills_preserved': True, 'vm_delegated': False, 'errors': []}
    try:
        return _execute_research_cleanup(memory, identifiers, confirmation,
            workers_stopped=workers_stopped, source=source, data_root=data_root,
            expected_plan_id=expected_plan_id, result=result)
    except Exception as exc:
        if not result.get('_mutation_started'):
            raise
        # Files and Kuzu cannot commit atomically; never claim an all-or-nothing
        # wipe after a filesystem or graph-transaction failure.
        result.update(status='partial', graph_changed=None,
                      errors=[*result['errors'], 'Cleanup incomplete; review before retrying: ' + str(exc)])
        return result
    finally:
        result.pop('_mutation_started', None)


def _execute_research_cleanup(memory, identifiers, confirmation, *, workers_stopped,
                              source, data_root, expected_plan_id, result):
    from .project_cleanup import CONFIRMATION, _root, _website_maintenance
    if source != 'user' or confirmation != CONFIRMATION or workers_stopped is not True:
        raise ValueError('Research cleanup requires owner confirmation and stopped workers.')
    identifiers, root = validate_selection(identifiers), _root(memory, data_root)
    from .harness_store import _save, _revision
    from .memory import _rows, _now
    from .work_eligibility import hold_work
    from .research_continuity import remove_research_links
    removed = 0
    with _website_maintenance(root, True):
        with memory._operation(write=True) as conn:
            plan = _plan(memory, identifiers, root, conn)
            if expected_plan_id is not None and expected_plan_id != plan['plan_id']:
                raise ValueError('Research cleanup changed; review a fresh selection before deleting.')
            # Check every final absolute path before performing any unlink.
            for row in plan['files']:
                path = _clean(root / row['path'], directory=False)
                if not path.is_relative_to(root / 'research_workspaces'):
                    raise ValueError('Research cleanup cannot leave the saved research directory.')
                info = path.stat()
                if (info.st_size, info.st_mtime_ns, info.st_ino) != (row['bytes'], row['modified_ns'], row['inode']):
                    raise ValueError('Research file changed during cleanup.')
            # Retire targets first. A filesystem error must not leave wiped work
            # eligible to restart from old queue entries or archived requests.
            result['_mutation_started'] = True
            from .user_updates import UserUpdateInbox
            inbox = UserUpdateInbox(root)
            for row in inbox.records():
                if row['target'] in plan['dismiss_targets']:
                    inbox.dismiss(row['id'])
            for row in plan['archive_tasks']:
                row.update(status='archived', revision=row['revision'] + 1,
                           updated_at=_now(), source='user', last_editor='user')
                _save(conn, 'WorkItem', row); _revision(conn, 'WorkItem', row)
                hold_work(conn, row, reason='selected_research_cleanup')
                memory._detach_held_agenda(conn, row)
            try:
                for row in plan['files']:
                    _clean(root / row['path'], directory=False).unlink()
                    removed += 1
                    result['files'] = removed
                    result['bytes'] += row['bytes']
                remove_research_links(memory, identifiers)
                for table, values in plan['graph']['ids'].items():
                    if values:
                        _rows(conn, f'MATCH(n:{table}) WHERE n.id IN $ids DETACH DELETE n', {'ids': values})
                result.update(status='completed', graph_counts=plan['graph']['counts'], graph_changed=True)
            except (OSError, ValueError) as exc:
                result.update(status='partial', errors=[str(exc)], graph_changed=True)
            result.update(files=removed, diagnostics=plan['diagnostics'], plan_id=plan['plan_id'],
                          archived_task_ids=[row['id'] for row in plan['archive_tasks']])
        # Graph changes are committed before their read-only website mirror.
        # Keep exact tombstones even if deletion was partial, so old outbox
        # curation cannot revive a selected project after the maintenance lock.
        from .website_lifecycle import mark_deleted, mirror
        mark_deleted(memory, plan['research'])
        mirror(memory)
    try:
        storage = getattr(memory, '_checkpoint_storage', None)
        if storage is not None:
            scan = storage.scan_now()
            if not scan.get('known') or scan.get('stale'):
                raise RuntimeError('Storage inventory after cleanup is unavailable.')
        memory.checkpoint(force=True)
    except Exception as exc:
        result.update(status='partial', errors=[*result['errors'], 'Durable checkpoint failed: ' + str(exc)])
    return result
