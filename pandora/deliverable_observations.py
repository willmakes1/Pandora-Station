"""Version facts from completed tool receipts, never from generated text.

The caller scopes Activities to one task. A key with an empty value means a
confirmed change without a new usable version, not an observed empty file.
These are freshness signals, never proof of quality or permission to run.
"""
import json
import re

from .project_contract import project_path, relative_path


_SHA = re.compile('[0-9a-f]{64}')
_ID = re.compile('[A-Za-z0-9][A-Za-z0-9_.-]{0,63}')
_EVIDENCE = frozenset((
    'verify_project', 'browser_test', 'geometry_check', 'slice_model', 'validate_gcode',
    'blender_edit', 'blender_inspect', 'blender_preview', 'document_build',
    'document_edit', 'document_render', 'document_inspect', 'document_calculate',
))


def _file(area, path):
    return f'/{area}/' + relative_path(path.removeprefix(f'/{area}/'))


def _add(out, key, digest):
    if isinstance(digest, str) and _SHA.fullmatch(digest):
        out[key] = digest


def _changed(out, path, version):
    """A file version cannot stand in for the containing tree's revision."""
    out[path] = version
    parent = path.rpartition('/')[0]
    while parent:
        out['project:' + parent] = ''
        parent = parent.rpartition('/')[0]


def _project(params, receipt):
    request = json.loads(params['payload'])
    mode, data = request['mode'], receipt['result']
    if (receipt.get('execution_scope') != 'isolated_vm_project' or data.get('ok') is not True
            or data.get('replayed') or data.get('error')):
        return {}
    out = {}
    if mode in ('observe', 'interact', 'test', 'replay'):
        frame = data.get('frame') or {}
        if frame and data.get('run', {}).get('run_id') == request['run_id']:
            _add(out, _file('data', frame['path']), frame.get('sha256'))
        return out
    if mode not in ('inspect', 'save', 'list', 'launch', 'apply'):
        return {}  # A running snapshot may be older than the saved source.
    tree = data['project']
    folder = project_path(tree['project_path'])
    if mode != 'apply' and folder != project_path(request.get('project_path', '')):
        return {}
    root = '/work' + ('/' + folder if folder else '')
    if mode in ('inspect', 'save'):
        item = data['file']
        if item['path'] != request['path']:
            return {}
        path = root + '/' + relative_path(item['path'])
        _add(out, path, item['sha256'])
        if not out or mode == 'inspect':
            return out
        if (data.get('source_edit') or {}).get('workspace_changed') is True:
            _changed(out, path, item['sha256'])
    else:
        for item in tree.get('files', []):
            _add(out, root + '/' + relative_path(item['path']), item['sha256'])
        if mode == 'apply' and data.get('applied') == request['paths']:
            for name in data['applied']:
                path = root + '/' + relative_path(name)
                _changed(out, path, out.get(path, ''))
        if mode == 'launch' and not (data.get('run') or {}).get('replayed'):
            for asset in (data.get('run') or {}).get('assets', []):
                _add(out, _file('data', asset['path']), asset['sha256'])
    _add(out, 'project:' + root, tree.get('revision'))
    return out


def _research(params, receipt):
    request = json.loads(params['payload'])
    data = receipt['result']
    if receipt['operation'] == 'market_research':
        if (request['mode'] != 'capture' or data.get('saved') is not True
                or receipt.get('execution_scope') != 'public_market_data_and_local_research_workspace'):
            return {}
        data = data['workspace']
    elif receipt.get('execution_scope') != 'local_research_workspace':
        return {}
    task = data['task_id']
    requested = request.get('task_id') or (request.get('task') or {}).get('id')
    if (not _ID.fullmatch(task) or task != requested or data.get('ok') is False
            or data.get('error')):
        return {}
    base = 'research:' + task
    out = {}

    def record(key, revision):
        if type(revision) is int and revision > 0:
            out[key] = f'rev:{revision}'

    def item(kind, name, rev):
        if name and kind and _ID.fullmatch(name) and _ID.fullmatch(kind):
            record(f'{base}/{kind}/{name}', rev)

    record(base, data.get('workspace_revision', data.get('revision')))
    # An explicitly requested historical revision is not a current record.
    if request['mode'] == 'read' and 'revision' in request:
        return out
    kind = data.get('record_kind', request.get('kind'))
    name = data.get('record_id')
    rev = data.get('record_revision')
    if data.get('ranking_id'):
        kind, name, rev = 'rankings', data['ranking_id'], data.get('ranking_revision')
    if request.get('id', name) == name and data.get('found') is not False:
        item(kind, name, rev)
    # Read only the host's current references, never embedded evidence text.
    if request['mode'] == 'context':
        for card in data.get('cards', []):
            ref = card['ref']
            item(ref['kind'], ref['id'], ref['revision'])
    elif request['mode'] == 'read' and 'id' not in request and data.get('kind') == request.get('kind'):
        for row in data.get('rows', []):
            item(data.get('kind'), row['id'], row['revision'])
    return out


def observed_outputs(activity) -> dict[str, str]:
    """Read only typed, named host observations. Ignore unsupported/partial shapes."""
    try:
        plan, receipt = activity['plan'], activity['result']
        params = plan['parameters']
        op = params['operation']
        if (activity.get('status') != 'completed' or plan.get('action') != 'mini_task'
                or receipt.get('operation') != op or receipt.get('ok') is not True
                or receipt.get('error') or receipt.get('failure') or receipt.get('replayed')):
            return {}
        if op == 'project':
            return _project(params, receipt)
        if op in ('research', 'market_research'):
            return _research(params, receipt)
        out = {}
        if op in ('read', 'read_lines', 'inspect_artifact', 'review_artifact'):
            area = 'work' if op in ('read', 'read_lines') else 'data'
            path = _file(area, receipt['path'])
            if path != _file(area, params['path']):
                return {}
            if area == 'work':
                _add(out, path, receipt.get('content_sha256'))
            elif op == 'review_artifact':
                _add(out, path, receipt['artifact']['sha256'])
            else:
                _add(out, path, receipt.get('sha256'))
        elif op == 'import_asset' and receipt.get('execution_scope') == 'mini_vm_asset_import':
            _add(out, _file('data', receipt['path']), receipt['sha256'])
        elif op == 'design_generate_mesh' and receipt.get('execution_scope') == 'local_project_design_history':
            data = receipt['result']
            for mesh in data.get('batch', [data]):
                for item in mesh['vm_files']:
                    _add(out, _file('data', item['path']), item['sha256'])
        elif op in _EVIDENCE:
            for item in receipt.get('evidence', []):
                if item.get('area') in ('work', 'data'):
                    _add(out, _file(item['area'], item['path']), item.get('sha256'))
        elif op in ('write', 'append', 'edit', 'replace_lines', 'delete', 'document_template',
                    'execute_code', 'replace_lines_and_run', 'run_script', 'run_blender', 'run_python'):
            # Only the delta is relevant. Unrelated workspace files are not inputs.
            before, after = receipt.get('before_manifest'), receipt.get('after_manifest')
            if isinstance(before, dict) and isinstance(after, dict):
                for name in before.keys() | after.keys():
                    if before.get(name) != after.get(name):
                        if name not in after and _SHA.fullmatch(before[name]):
                            _changed(out, _file('work', name), '')
                        elif name in after and _SHA.fullmatch(after[name]):
                            _changed(out, _file('work', name), after[name])
            edit = receipt.get('source_edit') or {}
            if edit.get('status') == 'committed' and edit.get('workspace_changed') is True:
                path = _file('work', receipt['path'])
                if path == _file('work', params['path']) and path not in out:
                    _changed(out, path, '')
                    _add(out, path, edit.get('content_sha256'))
            report = receipt.get('artifact_readback') or {}
            if (report.get('source') == 'pandora.workspace_execution'
                    and report.get('unchanged_during_readback') is True):
                for item in receipt.get('artifact_observations', []):
                    if item.get('ok') is True and item.get('artifact_origin') == 'persisted_data_readback':
                        _add(out, _file('data', item['path']), item.get('sha256'))
        return out
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return {}
