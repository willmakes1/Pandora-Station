"""Versioned work items and workflow definitions in Pandora's own graph.

These records do not grant tool permissions. Execution and verification remain
separate records; saving a diagram never runs it.
"""
from copy import deepcopy
import json
import re
import uuid
from .website_lifecycle import after_work_change

HARNESS_SCHEMA = (
    'CREATE NODE TABLE IF NOT EXISTS WorkItem(id STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessWorkflow(id STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessRevision(id STRING, owner_id STRING, kind STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS HarnessRun(id STRING, payload STRING, PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS WorkEligibility(id STRING, payload STRING, PRIMARY KEY(id))',
)
STATUSES = ('queued', 'in_progress', 'paused', 'blocked', 'completed', 'archived')
WORKFLOW_LIFECYCLES = ('draft', 'active', 'archived')
MANAGERS = ('user', 'agent', 'shared')
ORIGINS = ('user', 'agent', 'imported', 'builtin', 'unknown')
_IDENT = re.compile(r'[A-Za-z0-9_-]{1,96}')


def identifier(value):
    if not isinstance(value, str) or not _IDENT.fullmatch(value):
        raise ValueError('Use an observed identifier containing letters, numbers, _ or -.')
    return value


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def record_metadata(row, *, workflow=False):
    """Read-only compatibility projection; a legacy last writer is not its creator."""
    value = _copy(row)
    value.setdefault('origin', 'unknown')
    value.setdefault('created_by', 'unknown')
    value.setdefault('last_editor', value.get('source', 'unknown'))
    value.setdefault('managed_by', 'user' if workflow else 'shared')
    if workflow:
        value.setdefault('lifecycle', 'active')
    return value


def assert_editable(row, source, *, workflow=False):
    if source not in {'user', 'agent'}:
        raise ValueError('Unknown harness author.')
    if source != 'agent' or not row:
        return
    if row.get('managed_by', 'user' if workflow else 'shared') == 'user':
        raise ValueError('This item is user-managed; choose shared work or fork the workflow.')


def _authored(old, source, fields, *, workflow=False, provenance=None):
    assert_editable(old, source, workflow=workflow)
    previous = record_metadata(old, workflow=workflow) if old else {}
    origin = provenance.get('origin', source) if isinstance(provenance, dict) else source
    default_manager = ('agent' if origin == 'agent' else 'user') if workflow else 'shared'
    previous_manager = previous.get('managed_by', default_manager)
    manager = fields.get('managed_by', previous_manager)
    if manager not in MANAGERS:
        raise ValueError('Managed by must be user, agent or shared.')
    if source == 'agent' and manager != previous_manager:
        if old or manager == 'user':
            raise ValueError('Only the user can change management of an existing item.')
    if provenance is not None:
        if old or not isinstance(provenance, dict) or set(provenance) - {'origin', 'package', 'forked_from'}:
            raise ValueError('Provenance is host-stamped only when creating a record.')
        if provenance.get('origin', source) not in ORIGINS:
            raise ValueError('Unknown provenance origin.')
        if 'package' in provenance and not isinstance(provenance['package'], dict):
            raise ValueError('Package provenance must be an object.')
        if 'forked_from' in provenance:
            parent = provenance['forked_from']
            if (not isinstance(parent, dict) or set(parent) != {'id', 'revision'}
                    or type(parent['revision']) is not int or parent['revision'] < 1):
                raise ValueError('Fork provenance needs a saved ID and revision.')
            identifier(parent['id'])
    metadata = {key: previous[key] for key in ('origin', 'created_by', 'package', 'forked_from') if key in previous}
    if not old:
        metadata.update(origin=source, created_by=source)
        metadata.update(_copy(provenance or {}))
    metadata.update(last_editor=source, managed_by=manager)
    return metadata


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


def _agenda_title(text):
    return text.splitlines()[0][:120] if text else ''


def _agenda_manages_title(conn, row):
    """Only generated labels follow agenda edits; authored titles stay authored."""
    if not row or not row.get('title'):
        return True
    if row.get('title_origin'):
        return row['title_origin'] == 'agenda'
    # Older cards kept their original generated title forever. Recognize them
    # from their own creation/history, not from similar text in other projects.
    first = _load(conn, 'HarnessRevision', f"WorkItem:{row['id']}:1")
    if (not first or not first.get('agenda_id')
            or first['agenda_id'] not in (first.get('work_provenance') or {}).get('agenda_ids', [])
            or first.get('title') != _agenda_title(first.get('goal', ''))
            or row['title'] != first['title']):
        return False
    from .memory import _rows
    history = _rows(conn, "MATCH(n:HarnessRevision {owner_id:$id,kind:'WorkItem'}) RETURN n.payload AS payload",
                    {'id': row['id']})
    return all(json.loads(item['payload']).get('title') == first['title'] for item in history)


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
    if 'resources' in value:
        from .workflow_portability import validate_resources
        value['resources'] = validate_resources(value['resources'])
    if 'phase' in value:
        from jsonschema import Draft202012Validator
        from .harness_phases import workflow_phase_schema
        error = next(Draft202012Validator(workflow_phase_schema()).iter_errors(value['phase']), None)
        if error:
            raise ValueError('Workflow phase: ' + error.message)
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
        if node['kind'] == 'operation':
            from .harness_bindings import validate_bindings
            validate_bindings(node, index)
        elif 'bindings' in node:
            raise ValueError(f'{nid}: only operation nodes accept bindings.')
        if node['kind'] == 'branch':
            if any((nid, port) not in outgoing for port in ('true', 'false')):
                raise ValueError(f'{nid}: connect both true and false outputs.')
            if node['condition'].get('source') not in index or index[node['condition']['source']]['kind'] != 'operation':
                raise ValueError(f'{nid}: choose an operation whose saved receipt will be compared.')
    children = {nid: [] for nid in index}
    for (source, _), target in outgoing.items():
        children[source].append(target)
    reachable, stack = set(), [start]
    while stack:
        nid = stack.pop()
        if nid in reachable:
            continue
        reachable.add(nid)
        stack.extend(children[nid])
    if reachable != set(index):
        raise ValueError('Disconnected nodes: ' + ', '.join(sorted(set(index) - reachable)))
    for nid, node in index.items():
        sources = {binding['node'] for binding in node.get('bindings', {}).values() if binding['source'] == 'receipt'}
        if node['kind'] == 'branch':
            sources.add(node['condition']['source'])
        # A consumer reachable with its producer removed could execute with no
        # receipt at all, potentially after other nodes have already written.
        for producer in sources:
            visited, pending = {producer}, [start]
            while pending:
                current = pending.pop()
                if current == nid:
                    raise ValueError(f'{nid}: receipt source {producer} must execute earlier on every path.')
                if current in visited:
                    continue
                visited.add(current)
                pending.extend(children[current])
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
    def harness_records(self, kind='tasks', *, ident='', offset=0, limit=100, include_phase=True):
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
                records = [row] if row else []
            else:
                rows = _rows(conn, f'MATCH(n:{table}) RETURN n.payload AS payload ORDER BY n.id SKIP {offset} LIMIT {limit}')
                records = [json.loads(row['payload']) for row in rows]
        records = [record_metadata(row, workflow=kind == 'workflows') for row in records]
        if kind == 'tasks' and include_phase:
            from .harness_phases import read_phase
            for row in records:
                phase = read_phase(self, row['id'])
                if phase:
                    row['phase_state'] = phase
        return records

    def harness_workflow_version(self, ident, revision):
        """Read an explicitly pinned saved revision without executing it."""
        identifier(ident)
        if type(revision) is not int or revision < 1:
            raise ValueError('Workflow revision must be a positive integer.')
        with self._operation() as conn:
            row = _load(conn, 'HarnessWorkflow', ident)
            if row and row['revision'] == revision:
                return record_metadata(row, workflow=True)
            row = _load(conn, 'HarnessRevision', f'HarnessWorkflow:{ident}:{revision}')
        if row:
            row = dict(row, id=ident)
            row.pop('owner_id', None); row.pop('kind', None)
        return record_metadata(row, workflow=True) if row else None

    @after_work_change
    def save_work_item(self, fields, *, expected_revision=0, source='user', restored_from=None, source_message_id=None):
        return self._save_work_item(fields, expected_revision=expected_revision, source=source,
                                    restored_from=restored_from, source_message_id=source_message_id)

    def patch_work_item(self, ident, *, expected_revision, changes=None, check_change=None, source='agent'):
        """Edit one brief or existing check. An identical patch returns the original revision."""
        # No status, project or agenda can change here. Avoid a second scan
        # of all tasks to rebuild the unchanged website lifecycle index.
        return self._save_work_item({'id': ident}, expected_revision=expected_revision, source=source,
                                    patch=(changes, check_change))

    def _save_work_item(self, fields, *, expected_revision, source, restored_from=None, source_message_id=None, patch=None):
        from .memory import _now, _rows
        from .work_eligibility import assert_work_eligible, hold_work, release_work
        if source not in ('user', 'agent') or not isinstance(fields, dict):
            raise ValueError('Invalid work-item source or fields.')
        allowed = {'id', 'title', 'goal', 'status', 'priority', 'dependencies', 'project_id', 'workflow_id', 'activity_ids', 'completion_note', 'owner_verified', 'agenda_id', 'managed_by', 'brief', 'checks'}
        if set(fields) - allowed:
            raise ValueError('Unknown work-item fields: ' + ', '.join(sorted(set(fields) - allowed)))
        ident = identifier(fields.get('id', uuid.uuid4().hex))
        with self._operation(write=True) as conn:
            old = _load(conn, 'WorkItem', ident)
            if patch is not None and not old:
                raise ValueError('Choose an existing task to patch.')
            if type(expected_revision) is not int or expected_revision != (old or {}).get('revision', 0):
                raise ValueError('This task changed; refresh before editing.')
            metadata = _authored(old, source, fields)
            if patch is not None:
                from .project_brief import patch_fields
                if old['status'] == 'completed':
                    raise ValueError('Reopen the completed task before patching it.')
                if source == 'agent':
                    assert_work_eligible(self, work_item_id=ident, conn=conn)
                fields = patch_fields(old, *patch)
            row = dict(old or {'id': ident, 'status': 'queued', 'priority': 0, 'dependencies': [], 'activity_ids': [], 'created_at': _now()}, **_copy(fields))
            if not isinstance(row.get('title'), str) or not row['title'].strip() or not isinstance(row.get('goal', ''), str):
                raise ValueError('Provide a title and text goal.')
            if not old or 'title' in fields and fields['title'] != old.get('title'):
                row['title_origin'] = 'explicit'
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
            from .project_brief import validate_fields, require_checks
            validate_fields(row, fields, old, source=source, lookup=lambda aid: _load(conn, 'Activity', aid),
                            restoring=restored_from is not None)
            if patch is not None and row == old:
                return old
            if source == 'agent':
                # Metadata edits are permitted, but cannot release an owner hold.
                if not old or row['status'] != old['status'] or row.get('project_id') != old.get('project_id'):
                    assert_work_eligible(self, work_item_id=ident, project_id=row.get('project_id', ''), conn=conn)
                elif old.get('status') in {'paused', 'archived'} and old.get('last_editor', old.get('source')) == 'user':
                    hold_work(conn, old)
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
                    require_checks(row, lambda aid: _load(conn, 'Activity', aid))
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
                    if row.get('checks') or 'checks' in fields:
                        completion_guard(self, checklist_task=row)
                    else:
                        completion_guard(self)
                    row['owner_verified'] = False
                    row['verification_source'] = 'existing_completion_guard'
                if any(items[d]['status'] != 'completed' for d in row['dependencies']):
                    raise ValueError('Complete or remove outstanding dependencies first.')
            elif row['status'] != (old or {}).get('status') or any(key in fields for key in ('goal', 'workflow_id', 'dependencies', 'checks')):
                row['owner_verified'] = False
                row.pop('verification_source', None)
            row.update(metadata)
            if source_message_id is not None:
                from .work_eligibility import bind_source_message
                bind_source_message(conn, row, source_message_id)
            row.update(id=ident, revision=expected_revision + 1, updated_at=_now(), source=source)
            if restored_from is not None:
                if type(restored_from) is not int or restored_from < 1:
                    raise ValueError('Restored revision must be a positive integer.')
                row['restored_from_revision'] = restored_from
                row.pop('output_plan', None)
            else:
                row.pop('restored_from_revision', None)
            _save(conn, 'WorkItem', row); _revision(conn, 'WorkItem', row)
            if source == 'user':
                if row['status'] in {'paused', 'archived'}:
                    hold_work(conn, row)
                    self._detach_held_agenda(conn, row)
                elif 'status' in fields or not old:
                    release_work(conn, row)
        return deepcopy(row)

    @after_work_change
    def save_output_plan(self, request, *, source='agent'):
        """Revise prerequisites on the active card without creating an agenda."""
        from .memory import _now
        from .work_eligibility import assert_work_eligible
        from .output_plan import apply_plan, describe
        if source not in {'user', 'agent'}:
            raise ValueError('Invalid plan author.')
        ident = identifier(request['id'])
        with self._operation(write=True) as conn:
            row = _load(conn, 'WorkItem', ident)
            if not row or request['expected_revision'] != row['revision']:
                raise ValueError('Task changed. Read its brief before revising the plan.')
            assert_editable(row, source)
            if row['status'] != 'in_progress':
                raise ValueError('Plan only on an active task.')
            if source == 'agent':
                assert_work_eligible(self, work_item_id=ident, conn=conn)
                if not row.get('agenda_id') or row['agenda_id'] != self.current_agenda().get('id'):
                    raise ValueError('Plan only on the current bound task.')
            apply_plan(row, request, lambda aid: _load(conn, 'Activity', identifier(aid)))
            row.update(_authored(row, source, {}))
            row.update(revision=row['revision'] + 1, updated_at=_now(), source=source, owner_verified=False)
            row.pop('verification_source', None)
            _save(conn, 'WorkItem', row)
            _revision(conn, 'WorkItem', row)
            return {'task_id': ident, 'revision': row['revision'], 'plan': describe(row)}

    def _plan_stamp(self, conn, row):
        """Cache derived metadata only, under the store lock. Revisions are immutable."""
        from .project_brief import plan_stamp
        cache = self.__dict__.setdefault('_plan_stamps', {})

        def revision(number):
            ident = f"WorkItem:{row['id']}:{number}"
            try:
                item = _load(conn, 'HarnessRevision', ident)
            except json.JSONDecodeError:
                return None
            if (isinstance(item, dict) and item.get('id') == ident and item.get('owner_id') == row['id']
                    and item.get('kind') == 'WorkItem' and type(item.get('revision')) is int and item['revision'] == number):
                return item

        stamp = plan_stamp(row, revision, cached=cache.get(row['id']))
        if row['id'] not in cache and len(cache) >= 64:
            cache.pop(next(iter(cache)))
        cache[row['id']] = row['revision'], row.get('updated_at'), stamp
        return stamp

    def work_brief(self, ident='', *, agenda_id='', compact=False):
        """Read the canonical task brief/checklist without creating work or files."""
        from .memory import _rows
        from .project_brief import projection
        if not ident and not agenda_id:
            return {}
        with self._operation() as conn:
            if ident:
                row = _load(conn, 'WorkItem', identifier(ident))
            else:
                identifier(agenda_id)
                candidates = [json.loads(item['payload']) for item in _rows(conn,
                    'MATCH(w:WorkItem) WHERE w.payload CONTAINS $agenda RETURN w.payload AS payload', {'agenda': agenda_id})]
                row = next((item for item in candidates if item.get('agenda_id') == agenda_id
                            and item.get('status') == 'in_progress'), None)
            if not row or compact and not (row.get('brief') or row.get('checks') or row.get('output_plan')):
                return {}
            value = projection(row, lambda aid: _load(conn, 'Activity', aid), compact=compact)
            if 'brief_author' in value and not value['brief_scope_changed']:
                value['brief_author'], value['brief_saved_at'] = self._plan_stamp(conn, row)
            return value

    def _detach_held_agenda(self, conn, row):
        """An owner-held card stops being the active agenda, retaining its lineage."""
        from .memory import _now, _rows
        current = _rows(conn, 'MATCH(a:AgendaRevision) RETURN a.id AS id,a.seq AS revision ORDER BY a.seq DESC LIMIT 1')
        if not current or current[0]['id'] != row.get('agenda_id'):
            return
        ident = uuid.uuid4().hex
        _rows(conn, "CREATE (:AgendaRevision {id:$id,text:'',source:'user',provenance:'user_preference',created_at:$now,seq:$seq,activity_id:''})",
              {'id': ident, 'now': _now(), 'seq': current[0]['revision'] + 1})
        _rows(conn, 'MATCH(a:AgendaRevision {id:$id}),(p:AgendaRevision {id:$previous}) CREATE(a)-[:PREVIOUS_AGENDA]->(p)',
              {'id': ident, 'previous': current[0]['id']})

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
            if task.get('output_plan'):
                task = _load(conn, 'WorkItem', task_id)
            if activity_id not in task['activity_ids']:
                task['activity_ids'].append(activity_id)
                task.update(revision=task['revision'] + 1, updated_at=_now())
                _save(conn, 'WorkItem', task); _revision(conn, 'WorkItem', task)

    def save_harness_workflow(self, fields, *, expected_revision=0, source='user', provenance=None, restored_from=None):
        from .memory import _now
        if source not in {'user', 'agent'} or not isinstance(fields, dict):
            raise ValueError('Unknown workflow author.')
        if set(fields) - {'id', 'title', 'description', 'graph', 'managed_by', 'lifecycle'}:
            raise ValueError('Workflow fields are id, title, description, graph, managed_by and lifecycle.')
        ident = identifier(fields.get('id', uuid.uuid4().hex))
        with self._operation(write=True) as conn:
            old = _load(conn, 'HarnessWorkflow', ident)
            if type(expected_revision) is not int or expected_revision != (old or {}).get('revision', 0):
                raise ValueError('This workflow changed; refresh before saving.')
            metadata = _authored(old, source, fields, workflow=True, provenance=provenance)
            row = dict(old or {'id': ident, 'description': '', 'lifecycle': 'active', 'created_at': _now()}, **_copy(fields))
            if not isinstance(row.get('title'), str) or not row['title'].strip():
                raise ValueError('A workflow needs a title.')
            if not isinstance(row.get('description'), str):
                raise ValueError('A workflow description must be text.')
            if row.get('lifecycle', 'active') not in WORKFLOW_LIFECYCLES:
                raise ValueError('Workflow lifecycle must be draft, active or archived.')
            row['graph'] = validate_workflow(row.get('graph'))
            row.setdefault('lifecycle', 'active')
            row.setdefault('created_at', row.get('updated_at', _now()))
            row.update(metadata)
            row.update(revision=expected_revision + 1, source=source, updated_at=_now())
            if restored_from is not None:
                if type(restored_from) is not int or restored_from < 1:
                    raise ValueError('Restored revision must be a positive integer.')
                row['restored_from_revision'] = restored_from
            else:
                row.pop('restored_from_revision', None)
            _save(conn, 'HarnessWorkflow', row); _revision(conn, 'HarnessWorkflow', row)
        return deepcopy(row)

    def harness_history(self, kind, ident, *, offset=0, limit=100):
        """Explicit revision lookup, kept out of routine planning context."""
        from .memory import _rows
        tables = {'tasks': 'WorkItem', 'workflows': 'HarnessWorkflow'}
        if kind not in tables:
            raise ValueError('History is available for tasks or workflows.')
        identifier(ident)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError('Use a nonnegative offset and a page size from 1 to 500.')
        with self._operation() as conn:
            rows = [json.loads(item['payload']) for item in _rows(conn,
                'MATCH(n:HarnessRevision {owner_id:$id,kind:$kind}) RETURN n.payload AS payload',
                {'id': ident, 'kind': tables[kind]})]
        rows.sort(key=lambda row: row['revision'])
        previous = {}
        for row in rows:
            row['id'] = ident
            row.pop('owner_id', None); row.pop('kind', None)
            changed = sorted(key for key in set(row) | set(previous)
                             if key not in {'id', 'revision', 'updated_at', 'source', 'last_editor'}
                             and row.get(key) != previous.get(key))
            previous = _copy(row)
            row.update(record_metadata(row, workflow=kind == 'workflows'))
            row['changed_fields'] = changed
        return list(reversed(rows))[offset:offset + limit]

    def fork_harness_workflow(self, ident, revision, *, source='user', title=None):
        """Copy an observed immutable definition without changing or executing it."""
        original = self.harness_workflow_version(ident, revision)
        if original is None:
            raise ValueError('The selected workflow revision does not exist.')
        return self.save_harness_workflow({
            'title': title if title is not None else original['title'] + ' (copy)',
            'description': original.get('description', ''), 'graph': original['graph'],
            'lifecycle': 'draft',
        }, source=source, provenance={'origin': source, 'forked_from': {'id': ident, 'revision': revision}})

    def restore_harness_revision(self, kind, ident, revision, *, expected_revision, source='user'):
        """Restore editable content as a new revision; never restore verification or run state."""
        if kind not in {'tasks', 'workflows'} or type(revision) is not int or revision < 1:
            raise ValueError('Choose a task or workflow and a positive saved revision.')
        identifier(ident)
        table = 'WorkItem' if kind == 'tasks' else 'HarnessWorkflow'
        with self._operation() as conn:
            current = _load(conn, table, ident)
            old = _load(conn, 'HarnessRevision', f'{table}:{ident}:{revision}')
        if not current or current['revision'] != expected_revision:
            raise ValueError('This item changed; refresh before restoring a revision.')
        if not old:
            raise ValueError('The selected saved revision does not exist.')
        assert_editable(current, source, workflow=kind == 'workflows')
        if kind == 'workflows':
            return self.save_harness_workflow({'id': ident, 'title': old['title'],
                'description': old.get('description', ''), 'graph': old['graph'], 'lifecycle': 'draft'},
                expected_revision=expected_revision, source=source, restored_from=revision)
        fields = {key: old[key] for key in ('title', 'goal', 'priority', 'dependencies', 'project_id', 'workflow_id') if key in old}
        # Missing optional fields in older revisions mean absent, not "merge
        # today's assessments back in". Normal save validation still prevents
        # agent restores from removing/redefining user-authored criteria.
        fields['brief'] = old.get('brief') or {}
        fields['checks'] = [dict(entry, assessment='pending', evidence_ids=[], note='') for entry in old.get('checks', [])]
        fields.update(id=ident, status='paused', activity_ids=[], completion_note='', owner_verified=False)
        return self.save_work_item(fields, expected_revision=expected_revision, source=source, restored_from=revision)

    def harness_check_agenda_management(self, conn, previous, *, focus_id='', source='user'):
        """Check before agenda writes so focusing or rewriting cannot bypass ownership."""
        from .memory import _rows
        if source == 'user':
            return
        from .work_eligibility import assert_work_eligible
        if focus_id:
            assert_editable(_load(conn, 'WorkItem', identifier(focus_id)), source)
            assert_work_eligible(self, work_item_id=focus_id, conn=conn)
        if previous:
            rows = [json.loads(r['payload']) for r in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload')]
            for row in rows:
                if row.get('agenda_id') == previous.get('id'):
                    assert_editable(row, source)
                    assert_work_eligible(self, work_item_id=row['id'], project_id=row.get('project_id', ''), conn=conn)

    def harness_work_queue(self):
        if self._graph is None and not self.path.exists() and not self._closed:
            return []
        rows = self.harness_all_records(include_phase=False)
        from .work_eligibility import _snapshot, assert_goal_eligible
        with self._operation() as conn:
            eligibility = _snapshot(conn)
        eligible = []
        for row in rows:
            try:
                assert_goal_eligible(dict(row, work_item_id=row['id']), eligibility)
            except ValueError:
                continue
            eligible.append(row)
        by_id = {r['id']: r for r in rows}
        ready = [r for r in eligible if r['status'] in {'queued', 'in_progress'} and r.get('managed_by', 'shared') != 'user'
                 and all(by_id.get(d, {}).get('status') == 'completed' for d in r['dependencies'])]
        ready.sort(key=lambda r: (-r['priority'], r['created_at']))
        return [{'id': r['id'], 'revision': r['revision'], 'title': r['title'][:120], 'goal': r.get('goal', '')[:240],
                 'detail': {'section': 'work_items', 'id': r['id']},
                 'status': r['status'], 'workflow_id': r.get('workflow_id', ''), 'priority': r['priority']} for r in ready[:8]]

    def harness_all_records(self, kind='tasks', *, include_phase=True):
        rows, offset = [], 0
        while True:
            page = self.harness_records(kind, offset=offset, limit=500, include_phase=include_phase)
            rows.extend(page)
            if len(page) < 500:
                return rows
            offset += len(page)

    def _sync_agenda_work_item(self, conn, agenda, previous, *, disposition=None, focus_id='', actor=None):
        """One card per authored agenda, never guessed subtasks from prose."""
        from .memory import _rows, _now
        from .work_eligibility import hold_work, release_work, assert_work_eligible, bind_accepted_request
        source = actor if actor is not None else 'agent' if agenda['source'] == 'reflection' else 'user'
        if source not in {'user', 'agent'}:
            raise ValueError('Unknown agenda editor.')
        items = [json.loads(r['payload']) for r in _rows(conn, 'MATCH(n:WorkItem) RETURN n.payload AS payload')]
        previous_id = (previous or {}).get('id')
        old = next((r for r in items if previous_id and r.get('agenda_id') == previous_id
                    and r['status'] not in {'completed', 'archived'}), None)
        selected = _load(conn, 'WorkItem', focus_id) if focus_id else old
        if source == 'agent' and selected:
            assert_work_eligible(self, work_item_id=selected['id'], project_id=selected.get('project_id', ''), conn=conn)
        if old and (not agenda['text'].strip() or focus_id and old['id'] != focus_id):
            old.update(record_metadata(old))
            old.update(status='archived' if disposition == 'abandon' else 'paused', revision=old['revision'] + 1, updated_at=_now(),
                       source=source, last_editor=source)
            _save(conn, 'WorkItem', old); _revision(conn, 'WorkItem', old)
            if source == 'user':
                hold_work(conn, old, reason='user_agenda_change')
        if not agenda['text'].strip():
            return
        row = dict(selected or {'id': uuid.uuid4().hex, 'priority': 0, 'dependencies': [], 'activity_ids': [], 'created_at': _now()})
        generated_title = _agenda_manages_title(conn, selected)
        row.update(_authored(selected, source, {}))
        provenance = dict(row.get('work_provenance') or {})
        provenance['agenda_ids'] = sorted(set(provenance.get('agenda_ids', [])) | {agenda['id']})
        row['work_provenance'] = provenance
        bind_accepted_request(conn, row, agenda.get('activity_id', ''))
        if source == 'agent':
            assert_work_eligible(self, work_item_id=row['id'], project_id=row.get('project_id', ''),
                                 source_refs=row['work_provenance'].get('source_message_ids', []), conn=conn)
        row.update(title=_agenda_title(agenda['text']) if generated_title else row['title'],
                   title_origin='agenda' if generated_title else 'explicit', goal=agenda['text'],
                   status='in_progress', agenda_id=agenda['id'], revision=row.get('revision', 0) + 1,
                   updated_at=_now(), source=source, owner_verified=False)
        row.pop('verification_source', None)
        _save(conn, 'WorkItem', row); _revision(conn, 'WorkItem', row)
        if source == 'user':
            release_work(conn, row)
