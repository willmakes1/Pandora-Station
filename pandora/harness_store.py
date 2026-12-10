"""Versioned work items and workflow definitions in Pandora's own graph.

These records do not grant tool permissions. Execution and verification remain
separate records; saving a diagram never runs it.
"""
from copy import deepcopy
import json
import re
import uuid

HARNESS_SCHEMA = (
    'CREATE NODE TABLE IF NOT EXISTS WorkItem(id STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessWorkflow(id STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessRevision(id STRING, owner_id STRING, kind STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessRun(id STRING, payload STRING, PRIMARY KEY(id))',
)
STATUSES = ('queued', 'in_progress', 'paused', 'blocked', 'completed', 'archived')
_IDENT = re.compile(r'[A-Za-z0-9_-]{1,96}')


def identifier(value):
    if not isinstance(value, str) or not _IDENT.fullmatch(value):
        raise ValueError('Use an observed identifier containing letters, numbers, _ or -.')
    return value


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _load(conn, table, ident):
    from .memory import _rows
    rows = _rows(conn, f'MATCH(n:{table} {{id:$id}}) RETURN n.payload AS payload', {'id': ident})
    return json.loads(rows[0]['payload']) if rows else None


def _save(conn, table, value):
    from .memory import _rows
    _rows(conn, f'MERGE(n:{table} {{id:$id}}) SET n.payload=$payload',
          {'id': value['id'], 'payload': json.dumps(value, ensure_ascii=False, allow_nan=False)})


def _revision(conn, table, value):
    revision_id = f"{table}:{value['id']}:{value['revision']}"
    _save(conn, 'HarnessRevision', dict(value, id=revision_id,
                                      owner_id=value['id'], kind=table))
    from .memory import _rows
    _rows(conn, 'MATCH(n:HarnessRevision {id:$id}) SET n.owner_id=$owner,n.kind=$kind',
          {'id': revision_id, 'owner': value['id'], 'kind': table})


def purge_run_journals(memory):
    """Only the fixed owned workflow journal tree; callers have stopped workers."""
    from .owner_facts import catalog_root
    from .project_cleanup import _files
    from .owned_trash import _clean
    root = _clean(catalog_root(memory), directory=True)
    target = _clean(root / 'harness_runs', directory=True)
    files, folders = _files(root, target)
    for item in files:
        _clean(root / item['path'], directory=False).unlink()
    for name in sorted(folders, key=lambda value: len(value.split('/')), reverse=True):
        _clean(root / name, directory=True).rmdir()


def validate_workflow(value):
    """Validate topology and actual workspace contracts, without executing."""
    from .mini_task_contract import validate_mini_task
    value = _copy(value)
    if not isinstance(value, dict) or not isinstance(value.get('nodes'), list) or not isinstance(value.get('edges'), list):
        raise ValueError('A workflow needs nodes and edges arrays.')
    nodes = value['nodes']
    if not nodes:
        raise ValueError('Add at least one operation or checkpoint.')
    index = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise ValueError('Every workflow node must be an object.')
        nid = identifier(node.get('id'))
        if nid in index:
            raise ValueError(f'Duplicate node: {nid}')
        index[nid] = node
        kind = node.get('kind')
        if kind == 'operation':
            params = validate_mini_task(node.get('parameters'))
            if params['operation'] in {'harness', 'action_sequence'}:
                raise ValueError('Recursive harness/sequence nodes are not supported; connect ordinary operations.')
            node['parameters'] = params
        elif kind == 'branch':
            condition = node.get('condition', {})
            if not isinstance(condition, dict) or condition.get('operator') not in {'equals', 'not_equals', 'exists', 'truthy'}:
                raise ValueError(f'{nid}: choose a supported branch comparison.')
            pointer = condition.get('pointer', '')
            if not isinstance(pointer, str) or (pointer and not pointer.startswith('/')) or re.search(r'~(?![01])', pointer):
                raise ValueError(f'{nid}: use a JSON pointer such as /result/ok.')
            if condition['operator'] in {'equals', 'not_equals'} and 'value' not in condition:
                raise ValueError(f'{nid}: comparison needs an explicit value (null is allowed).')
        elif kind != 'checkpoint':
            raise ValueError(f'Unsupported executable node type: {kind}')
        position = node.get('position', [0, 0])
        if not isinstance(position, list) or len(position) != 2 or any(type(v) not in (float, int) for v in position):
            raise ValueError(f'{nid}: position must be two finite numbers.')
    start = value.get('start', nodes[0]['id'])
    if start not in index:
        raise ValueError('The entry node does not exist.')
    outgoing = {}
    for edge in value['edges']:
        if not isinstance(edge, dict) or edge.get('source') not in index or edge.get('target') not in index:
            raise ValueError('Every connection must join existing nodes.')
        port = edge.get('port', 'next')
        permitted = {'true', 'false'} if index[edge['source']]['kind'] == 'branch' else {'next'}
        if port not in permitted or (edge['source'], port) in outgoing:
            raise ValueError('Each output port accepts one connection; branches use true and false.')
        outgoing[edge['source'], port] = edge['target']
        edge['port'] = port
    for nid, node in index.items():
        if node['kind'] == 'branch':
            if any((nid, port) not in outgoing for port in ('true', 'false')):
                raise ValueError(f'{nid}: connect both true and false outputs.')
            if node['condition'].get('source') not in index or index[node['condition']['source']]['kind'] != 'operation':
                raise ValueError(f'{nid}: choose an operation whose saved receipt will be compared.')
    reachable, stack = set(), [start]
    while stack:
        nid = stack.pop()
        if nid in reachable:
            continue
        reachable.add(nid)
        stack.extend(target for (source, _), target in outgoing.items() if source == nid)
    if reachable != set(index):
        raise ValueError('Disconnected nodes: ' + ', '.join(sorted(set(index) - reachable)))
    # A cycle must include an explicit checkpoint so the GUI/model regains control.
    visiting, visited = set(), set()
    def cycle(nid):
        if index[nid]['kind'] == 'checkpoint' or nid in visited:
            return
        if nid in visiting:
            raise ValueError('A repeating path must include a checkpoint before continuing.')
        visiting.add(nid)
        for (source, _), target in outgoing.items():
            if source == nid:
                cycle(target)
        visiting.remove(nid); visited.add(nid)
    for nid in index:
        cycle(nid)
    value['start'] = start
    return value


class HarnessStoreMixin:
    def harness_records(self, kind='tasks', *, ident='', offset=0, limit=100):
        from .memory import _rows
        tables = {'tasks': 'WorkItem', 'workflows': 'HarnessWorkflow', 'runs': 'HarnessRun'}
        if kind not in tables:
            raise ValueError('Choose tasks, workflows or runs.')
        table = tables[kind]
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError('Use a nonnegative offset and a page size from 1 to 500.')
        if kind == 'runs':
            # Read-through durable receipts also expose runs newer than a RAM
            # checkpoint. Merely viewing the list never changes graph state.
            from .owner_facts import catalog_root
            from .workspace_sequences import _safe, _read
            with self._operation() as conn:
                records = [_load(conn, table, identifier(ident))] if ident else [json.loads(r['payload'])
                    for r in _rows(conn, f'MATCH(n:{table}) RETURN n.payload AS payload')]
            records = {row['id']: row for row in records if row}
            folder = _safe(catalog_root(self) / 'harness_runs')
            folders = [_safe(folder / ident)] if ident else list(folder.iterdir()) if folder.exists() else []
            for path in folders:
                if not _IDENT.fullmatch(path.name):
                    continue
                path = _safe(path / 'state.json')
                if not path.exists():
                    continue
                record = _read(path)
                if record.get('id') != path.parent.name:
                    raise ValueError('Workflow journal identity mismatch.')
                previous = records.get(record['id'])
                if previous and previous['revision'] > record['revision']:
                    raise ValueError('Workflow graph is ahead of its durable journal; inspect before continuing.')
                records[record['id']] = record
            rows = [records[key] for key in sorted(records)]
            return rows if ident else rows[offset:offset + limit]
        with self._operation() as conn:
            if ident:
                row = _load(conn, table, identifier(ident))
                return [row] if row else []
            rows = _rows(conn, f'MATCH(n:{table}) RETURN n.payload AS payload ORDER BY n.id SKIP {offset} LIMIT {limit}')
        return [json.loads(row['payload']) for row in rows]

    def save_work_item(self, fields, *, expected_revision=0, source='user'):
        from .memory import _now, _rows
        if source not in {'user', 'agent'} or not isinstance(fields, dict):
            raise ValueError('Invalid work-item source or fields.')
        allowed = {'id', 'title', 'goal', 'status', 'priority', 'dependencies', 'project_id', 'workflow_id', 'activity_ids', 'completion_note', 'owner_verified', 'agenda_id'}
        if set(fields) - allowed:
            raise ValueError('Unknown work-item fields: ' + ', '.join(sorted(set(fields) - allowed)))
        ident = identifier(fields.get('id', uuid.uuid4().hex))
        with self._operation(write=True) as conn:
            old = _load(conn, 'WorkItem', ident)
            if type(expected_revision) is not int or expected_revision != (old or {}).get('revision', 0):
                raise ValueError('This task changed; refresh before editing.')
            row = dict(old or {'id': ident, 'status': 'queued', 'priority': 0, 'dependencies': [], 'activity_ids': [], 'created_at': _now()}, **_copy(fields))
            if not isinstance(row.get('title'), str) or not row['title'].strip() or not isinstance(row.get('goal', ''), str):
                raise ValueError('Provide a title and text goal.')
            if row['status'] not in STATUSES or type(row['priority']) is not int:
                raise ValueError('Unknown status or invalid priority.')
            for key in ('dependencies', 'activity_ids'):
                if not isinstance(row[key], list) or any(not isinstance(v, str) for v in row[key]) or len(set(row[key])) != len(row[key]):
                    raise ValueError(f'{key} must be a list of identifiers.')
                for item in row[key]:
                    identifier(item)
            for key in ('project_id', 'workflow_id', 'agenda_id', 'completion_note'):
                if key in row and not isinstance(row[key], str):
                    raise ValueError(f'{key} must be text.')
            if 'owner_verified' in fields and type(fields['owner_verified']) is not bool:
                raise ValueError('owner_verified must be boolean.')
            if source == 'agent':
                row['owner_verified'] = False
            if row.get('workflow_id') and not _load(conn, 'HarnessWorkflow', identifier(row['workflow_id'])):
                raise ValueError('The selected workflow does not exist.')
            if source == 'agent' and row.get('agenda_id') and row.get('agenda_id') != (old or {}).get('agenda_id'):
                raise ValueError('Bind work with focus_task or update_agenda; agenda bindings cannot be claimed.')
            for dep in row['dependencies']:
                if dep == ident or not _load(conn, 'WorkItem', identifier(dep)):
                    raise ValueError('Dependencies must reference other existing tasks.')
            all_rows = [json.loads(r['payload']) for r in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload')]
            items = {r['id']: r for r in all_rows}; items[ident] = row
            seen, stack = set(), list(row['dependencies'])
            while stack:
                dep = stack.pop()
                if dep == ident:
                    raise ValueError('Task dependencies cannot form a cycle.')
                if dep not in seen:
                    seen.add(dep); stack.extend(items[dep].get('dependencies', []))
            if row['status'] == 'completed':
                if not row.get('completion_note', '').strip():
                    raise ValueError('Completion needs a note identifying the verification result.')
                if source == 'user':
                    if fields.get('owner_verified') is not True:
                        raise ValueError('Confirm that you reviewed the result, or archive unfinished work instead.')
                    row['verification_source'] = 'owner_review'
                else:
                    agenda = self.current_agenda()
                    if not row.get('agenda_id') or row['agenda_id'] != agenda.get('id') or not row['activity_ids']:
                        raise ValueError('Agent completion needs the current bound agenda and saved verification activity IDs.')
                    for aid in row['activity_ids']:
                        activity = _load(conn, 'Activity', identifier(aid))
                        if not activity or activity.get('status') != 'completed':
                            raise ValueError('Completion evidence must reference completed activities.')
                        bound = activity.get('harness_work_item_id') == ident
                        if not bound:
                            raise ValueError('Completion activity evidence must belong to this work item or its current agenda.')
                    from .project_verification import completion_guard
                    completion_guard(self)
                    row['owner_verified'] = False
                    row['verification_source'] = 'existing_completion_guard'
                if any(items[d]['status'] != 'completed' for d in row['dependencies']):
                    raise ValueError('Complete or remove outstanding dependencies first.')
            elif row['status'] != (old or {}).get('status') or any(key in fields for key in ('goal', 'workflow_id', 'dependencies')):
                row['owner_verified'] = False
            row.update(id=ident, revision=expected_revision + 1, updated_at=_now(), source=source)
            _save(conn, 'WorkItem', row); _revision(conn, 'WorkItem', row)
        return deepcopy(row)

    def harness_run_write(self, value, *, expected_revision=0):
        from .memory import _now
        ident = identifier(value.get('id'))
        with self._operation(write=True) as conn:
            old = _load(conn, 'HarnessRun', ident)
            if type(expected_revision) is not int or expected_revision != (old or {}).get('revision', 0):
                raise ValueError('This workflow run changed; refresh before continuing.')
            row = _copy(value) | {'revision': expected_revision + 1, 'updated_at': _now()}
            _save(conn, 'HarnessRun', row)
        return row

    def harness_restore_run(self, row):
        """Recover the small durable journal after a stale RAM graph snapshot."""
        identifier(row['id'])
        with self._operation(write=True) as conn:
            old = _load(conn, 'HarnessRun', row['id'])
            if old and old['revision'] > row['revision']:
                raise ValueError('Graph and workflow journal disagree; inspect instead of replaying.')
            if old and old['revision'] == row['revision'] and old != row:
                raise ValueError('Workflow journal content conflicts with its graph revision.')
            _save(conn, 'HarnessRun', row)
        return _copy(row)

    def harness_bind_activity(self, task_id, activity_id):
        """Host-only binding of an executed workflow child to its selected work."""
        if not task_id:
            return
        from .memory import _now
        with self._operation(write=True) as conn:
            task = _load(conn, 'WorkItem', identifier(task_id))
            activity = _load(conn, 'Activity', identifier(activity_id))
            if not task or not activity:
                raise ValueError('Task or saved execution evidence disappeared.')
            if activity.get('provenance') != 'host_observed_tool_receipt':
                raise ValueError('Only actual host execution receipts can bind workflow evidence.')
            activity['harness_work_item_id'] = task_id
            activity['harness_agenda_id'] = task.get('agenda_id', '')
            self._save_activity(conn, activity)
            if activity_id not in task['activity_ids']:
                task['activity_ids'].append(activity_id)
                task.update(revision=task['revision'] + 1, updated_at=_now())
                _save(conn, 'WorkItem', task); _revision(conn, 'WorkItem', task)

    def save_harness_workflow(self, fields, *, expected_revision=0, source='user'):
        from .memory import _now
        if source not in {'user', 'agent'} or not isinstance(fields, dict):
            raise ValueError('Unknown workflow author.')
        if set(fields) - {'id', 'title', 'description', 'graph'} or not isinstance(fields.get('description', ''), str):
            raise ValueError('Workflow fields are id, title, description and graph.')
        ident = identifier(fields.get('id', uuid.uuid4().hex))
        graph = validate_workflow(fields.get('graph'))
        if not isinstance(fields.get('title'), str) or not fields['title'].strip():
            raise ValueError('A workflow needs a title.')
        with self._operation(write=True) as conn:
            old = _load(conn, 'HarnessWorkflow', ident)
            if type(expected_revision) is not int or expected_revision != (old or {}).get('revision', 0):
                raise ValueError('This workflow changed; refresh before saving.')
            row = dict(id=ident, title=fields['title'], description=fields.get('description', ''), graph=graph,
                       revision=expected_revision + 1, source=source, updated_at=_now())
            _save(conn, 'HarnessWorkflow', row); _revision(conn, 'HarnessWorkflow', row)
        return deepcopy(row)

    def harness_work_queue(self):
        if self._graph is None and not self.path.exists() and not self._closed:
            return []
        rows = self.harness_all_records()
        by_id = {r['id']: r for r in rows}
        ready = [r for r in rows if r['status'] in {'queued', 'in_progress'} and all(by_id.get(d, {}).get('status') == 'completed' for d in r['dependencies'])]
        ready.sort(key=lambda r: (-r['priority'], r['created_at']))
        return [{'id': r['id'], 'revision': r['revision'], 'title': r['title'][:120], 'goal': r.get('goal', '')[:240],
                 'detail': {'section': 'work_items', 'id': r['id']},
                 'status': r['status'], 'workflow_id': r.get('workflow_id', ''), 'priority': r['priority']} for r in ready[:8]]

    def harness_all_records(self, kind='tasks'):
        rows, offset = [], 0
        while True:
            page = self.harness_records(kind, offset=offset, limit=500)
            rows.extend(page)
            if len(page) < 500:
                return rows
            offset += len(page)

    def _sync_agenda_work_item(self, conn, agenda, previous, *, disposition=None, focus_id=''):
        """One card per authored agenda, never guessed subtasks from prose."""
        from .memory import _rows, _now
        items = [json.loads(r['payload']) for r in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload')]
        old = next((r for r in items if r.get('agenda_id') == (previous or {}).get('id') and r['status'] not in {'completed', 'archived'}), None)
        selected = _load(conn, 'WorkItem', focus_id) if focus_id else old
        if old and (not agenda['text'].strip() or focus_id and old['id'] != focus_id):
            old.update(status='archived' if disposition == 'abandon' else 'paused', revision=old['revision'] + 1, updated_at=_now())
            _save(conn, 'WorkItem', old); _revision(conn, 'WorkItem', old)
        if not agenda['text'].strip():
            return
        row = dict(selected or {'id': uuid.uuid4().hex, 'priority': 0, 'dependencies': [], 'activity_ids': [], 'created_at': _now()})
        row.update(title=row.get('title') or agenda['text'].splitlines()[0][:120], goal=agenda['text'],
                   status='in_progress', agenda_id=agenda['id'], revision=row.get('revision', 0) + 1,
                   updated_at=_now(), source='agent' if agenda['source'] == 'reflection' else 'user', owner_verified=False)
        _save(conn, 'WorkItem', row); _revision(conn, 'WorkItem', row)
