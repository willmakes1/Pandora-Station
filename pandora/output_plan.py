"""Small, task-local dependency plans. Nothing in a plan executes a tool.

Start at the desired result, expand only missing inputs, then follow the
reachable leaves. A receipt links an observation, never a claim of success.
"""
from copy import deepcopy
from graphlib import CycleError, TopologicalSorter

from .project_brief import goal_digest


def step_schema():
    name = {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_-]{0,63}$'}
    text = {'type': 'string', 'minLength': 1}
    return {'type': 'object', 'required': ['id'], 'additionalProperties': False,
            'properties': {
                'id': name, 'output': text,
                'needs': {'type': 'array', 'items': name, 'uniqueItems': True},
                'method': text, 'alternatives': {'type': 'array', 'items': text, 'uniqueItems': True},
                'activity_id': {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,96}$'},
                'artifact': text, 'reopen': {'type': 'boolean'}}}


def _order(root, nodes):
    """Drop abandoned branches after a method switch, retain shared inputs."""
    stack, edges, order = [(root, False)], {}, []
    while stack:
        key, visited = stack.pop()
        if visited:
            order.append(key)
            continue
        if key in edges:
            continue
        if key not in nodes:
            raise ValueError(f'Declare the missing step {key} with its output.')
        edges[key] = nodes[key]['needs']
        stack.append((key, True))
        stack.extend((dep, False) for dep in reversed(edges[key]))
    try:
        TopologicalSorter(edges).prepare()
    except CycleError as exc:
        raise ValueError('Circular prerequisites: ' + ' → '.join(exc.args[1])) from None
    return order


def _invalidate(plan, changed, *, at=0, reason='input changed'):
    """Only invalidate recorded work downstream. Never queue or run anything."""
    affected = set(changed)
    for key, node in plan['steps'].items():  # Stored in prerequisite order.
        if key in affected or affected.intersection(node['needs']):
            affected.add(key)
            old = node.pop('receipt', None)
            if old:
                node['review'] = reason if key in changed else 'input changed'
                node['after'] = max(at, old['at'], node.get('after', 0))
                node['previous'] = old['id']
    return affected


def _retain_stale_checks(plan, row, previous):
    """A second edit must not silently revive a check on an older version."""
    cited = {aid for check in row.get('checks', []) for aid in check.get('evidence_ids', [])}
    stale = set(previous.get('stale_checks', []))
    stale.update(node['previous'] for node in previous.get('steps', {}).values() if 'previous' in node)
    stale.update(node['receipt']['id'] for key, node in previous.get('steps', {}).items()
                 if key not in plan['steps'] and 'receipt' in node)
    if stale & cited:
        plan['stale_checks'] = sorted(stale & cited)
    else:
        plan.pop('stale_checks', None)


def _receipt(row, patch, lookup):
    from .deliverable_observations import observed_outputs
    from .project_brief import evidence_observation
    aid = patch['activity_id']
    activity = lookup(aid)
    if (not activity or activity.get('harness_work_item_id') != row['id']
            or activity.get('status') != 'completed'):
        raise ValueError('Use a completed activity from this task.')
    observed = observed_outputs(activity)
    paths = [path for path, version in observed.items() if version]
    path = patch.get('artifact')
    if not path and paths:
        # A save can report the individual file and a containing revision.
        files = [p for p in paths if p.startswith(('/work/', '/data/'))]
        if len(paths) == 1:
            path = paths[0]
        elif len(files) == 1 and all(p in files or p.startswith('project:') for p in paths):
            path = files[0]
        else:
            raise ValueError('Choose artifact from this receipt: ' + ', '.join(paths[:5]))
    result = {'id': aid, 'at': activity['updated_epoch']}
    if path:
        if not observed.get(path):
            raise ValueError('That output was not observed by this activity. Inspect the saved result first.')
        result.update(artifact=path, version=observed[path])
    elif not evidence_observation(activity, row['id'])['usable']:
        raise ValueError('Link an inspected result or a saved output with a recorded version.')
    return result


def apply_plan(row, request, lookup):
    """Apply one sparse revision, allowing dependencies in any declaration order."""
    scope = goal_digest(row)
    old = row.get('output_plan') or {}
    if old and old['scope'] != scope:
        if 'root' not in request:
            raise ValueError('Task goal changed. Declare a fresh root and its steps.')
        old = {}
    edits = request['steps']
    root = request.get('root') or old.get('root') or edits[0]['id']
    nodes = deepcopy(old.get('steps', {}))
    changed, patches = set(), {}
    for edit in edits:
        key = edit['id']
        if key in patches:
            raise ValueError('Specify each step only once: ' + key)
        if ('artifact' in edit and 'activity_id' not in edit) or (edit.get('reopen') and 'activity_id' in edit):
            raise ValueError('Use artifact with activity_id. Reopen and attach evidence separately.')
        patches[key] = edit
        node = nodes.setdefault(key, {'needs': []})
        for field in ('output', 'needs', 'method', 'alternatives'):
            if field in edit and edit[field] != node.get(field):
                if field != 'alternatives':
                    changed.add(key)
                node[field] = deepcopy(edit[field])
        if not node.get('output', '').strip():
            raise ValueError(f'New step {key} needs an output.')
        if edit.get('reopen'):
            changed.add(key)
    order = _order(root, nodes)
    unused = patches.keys() - set(order)
    if unused:
        raise ValueError('Connect these steps to the root via needs: ' + ', '.join(sorted(unused)))
    plan = {'root': root, 'scope': scope, 'steps': {key: nodes[key] for key in order}}
    _invalidate(plan, changed, reason='plan revised')
    for key, node in plan['steps'].items():
        edit = patches.get(key, {})
        if 'activity_id' not in edit:
            continue
        if any('receipt' not in nodes[dep] for dep in node['needs']):
            raise ValueError(f'Link missing prerequisites before {key}.')
        new = _receipt(row, edit, lookup)
        prior = node.get('receipt')
        if prior:
            if prior['id'] == new['id'] and prior.get('artifact') == new.get('artifact'):
                continue
            if new['at'] < prior['at']:
                raise ValueError(f'{key} has a more recent observation.')
            if not new.get('version') or any(prior.get(k) != new[k] for k in ('artifact', 'version')):
                _invalidate(plan, [key], at=new['at'])
        if (new['id'] == node.get('previous') or new['at'] < node.get('after', 0)
                or any(new['at'] < nodes[dep]['receipt']['at'] for dep in node['needs'])):
            raise ValueError(f'Recheck {key} after its latest inputs changed.')
        node['receipt'] = new
        node.pop('review', None)
    _retain_stale_checks(plan, row, old)
    row['output_plan'] = plan
    return plan


def refresh(plan, activity, *, task=None):
    """React to observed content changes only, not polls or unrelated file edits."""
    from .deliverable_observations import observed_outputs
    versioned = {key: n['receipt'] for key, n in plan['steps'].items()
                 if n.get('receipt', {}).get('artifact')}
    if not versioned:
        return False
    facts = observed_outputs(activity)
    at = activity.get('updated_epoch', 0)
    changed = [key for key, item in versioned.items() if at >= item['at']
               and item['id'] != activity['id'] and item['artifact'] in facts
               and facts[item['artifact']] != item['version']]
    if changed:
        if task is not None:
            _retain_stale_checks(plan, task, plan)
        _invalidate(plan, changed, at=at, reason='version changed')
    return bool(changed)


def record_change(conn, activity):
    """Index only a bound task's new observations, never poll a VM or scan activity history."""
    from .harness_store import _save, _revision
    from .memory import _rows, _now
    import json
    rows = _rows(conn, 'MATCH(w:WorkItem {id:$id}) WHERE w.payload CONTAINS $marker RETURN w.payload AS payload',
                 {'id': activity['harness_work_item_id'], 'marker': '"output_plan":'})
    if not rows:
        return
    row = json.loads(rows[0]['payload'])
    plan = row.get('output_plan')
    if not plan or row.get('status') != 'in_progress' or plan['scope'] != goal_digest(row):
        return
    if not refresh(plan, activity, task=row):
        return
    row.update(revision=row['revision'] + 1, updated_at=_now(), owner_verified=False)
    row.pop('verification_source', None)
    _save(conn, 'WorkItem', row)
    _revision(conn, 'WorkItem', row)


def _short(value, limit=104):
    return value if len(value) <= limit else value[:limit] + '…'


def describe(row, *, compact=True):
    plan = row.get('output_plan')
    if not plan:
        return {}
    if plan['scope'] != goal_digest(row):
        return {'scope_changed': True}
    nodes = plan['steps']
    ready = [k for k, n in nodes.items() if not n.get('receipt')
             and all('receipt' in nodes[dep] for dep in n['needs'])]
    packet = {'root': plan['root']}
    if ready:
        key = ready[0]
        step = nodes[key]
        focus = {'id': key, 'output': _short(step['output'])}
        if step.get('method'):
            focus['method'] = _short(step['method'])
        if step.get('review'):
            focus['review'] = step['review']
        if step['needs']:
            focus['inputs'] = {dep: nodes[dep]['receipt'].get('artifact') or nodes[dep]['receipt']['id']
                               for dep in step['needs'][:3]}
            if len(step['needs']) > 3:
                focus['more_inputs'] = len(step['needs']) - 3
        packet['next'] = focus
        if len(ready) > 1:
            packet['also_ready'] = ready[1:4]
        if step.get('alternatives'):
            packet['alternatives'] = [_short(v, 72) for v in step['alternatives'][:2]]
    else:
        packet['state'] = 'outputs linked; verify goal'
    if not compact:
        packet['steps'] = {}
        for key, node in nodes.items():
            item = {k: deepcopy(node[k]) for k in ('output', 'needs', 'method', 'alternatives', 'review') if k in node}
            item['state'] = 'linked' if 'receipt' in node else 'ready' if key in ready else 'waiting'
            if node.get('receipt'):
                item['activity_id'] = node['receipt']['id']
                if node['receipt'].get('artifact'):
                    item['artifact'] = node['receipt']['artifact']
            packet['steps'][key] = item
    return packet
