"""Owner-reviewed project examples over ordinary harness and workspace stores.

Selection defines the export boundary. Selected content is never privacy-scanned
or rewritten. Imports are inert reference packages, not restored live agendas.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import uuid

from .owner_facts import catalog_root
from .project_example_archive import _unlinked, _path


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _file(path, archive_path, *, area='host', name=None):
    path = _unlinked(Path(path).absolute())
    if not path.is_file():
        raise ValueError('Required project file is unavailable: ' + str(path))
    before = path.stat()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('A project file changed while being inspected; refresh.')
    _path(archive_path)
    return {'id': 'file:' + _hash([area, str(path), archive_path])[:24], 'name': name or archive_path,
            'area': area, 'path': str(path), 'source_path': str(path), 'archive_path': archive_path,
            'bytes': after.st_size, 'sha256': digest, 'mode': after.st_mode & 0o777, 'default_selected': True}


def _tree(path, prefix, *, area='host'):
    """Complete selected tree, including dotfiles; no name/content exclusions."""
    path = _unlinked(Path(path).absolute())
    if path.is_file():
        return [_file(path, prefix, area=area)]
    if not path.is_dir():
        raise ValueError('Required project folder is unavailable: ' + str(path))
    result = []
    for folder, directories, files in os.walk(path, followlinks=False):
        for name in directories + files:
            _unlinked(Path(folder) / name)
        for name in sorted(files):
            child = Path(folder) / name
            result.append(_file(child, prefix + '/' + child.relative_to(path).as_posix(), area=area))
    return sorted(result, key=lambda row: row['archive_path'])


def preview_extra_files(paths):
    """Explicit owner selections may be anywhere; their contents are unchanged."""
    result, seen = [], set()
    for value in paths:
        path = _unlinked(Path(value).absolute())
        if str(path) in seen:
            continue
        seen.add(str(path))
        # Distinct same-named selected folders retain distinct namespaces.
        prefix = 'files/attachments/' + _hash(str(path))[:12] + '/' + path.name
        result.extend(_tree(path, prefix, area='attachment'))
    return result


def preview_workspace_files(memory, paths):
    from .project_example_files import inventory_workspace
    packet = inventory_workspace(memory, paths=paths)
    return [dict(row, archive_path='files/vm/' + row['relative']) for row in packet['files']]


def project_choices(memory):
    result = [{'id': row['id'], 'title': row['title'], 'kind': 'project'}
              for row in memory.harness_all_records('tasks', include_phase=False)]
    result.extend({'id': 'workflow:' + row['id'], 'title': row['title'], 'kind': 'workflow'}
                  for row in memory.harness_all_records('workflows', include_phase=False))
    return result


def _project_records(memory, project_id):
    """Exact host IDs only; no topic/name matching or secret-field heuristics."""
    from .memory import _rows
    from .harness_store import _load
    workflow = project_id.startswith('workflow:')
    identifier = project_id.partition(':')[2] if workflow else project_id
    with memory._operation() as conn:
        selected = _load(conn, 'HarnessWorkflow' if workflow else 'WorkItem', identifier)
        if not selected:
            raise ValueError('Choose a saved project or workflow.')
        if workflow:
            return {'kind': 'workflow', 'selected': deepcopy(selected), 'tasks': [], 'activities': [], 'runs': []}
        tasks, pending, seen = [], [selected], set()
        while pending:
            task = pending.pop()
            if task['id'] in seen:
                continue
            seen.add(task['id']); tasks.append(task)
            for dependency in task.get('dependencies', []):
                other = _load(conn, 'WorkItem', dependency)
                if other is None:
                    raise ValueError('Required task dependency is unavailable: ' + dependency)
                pending.append(other)
        agenda_ids = {value for task in tasks for value in [task.get('agenda_id'),
            *(task.get('work_provenance') or {}).get('agenda_ids', [])] if value}
        activities = {}
        for ident in sorted(seen | agenda_ids):
            for row in _rows(conn, 'MATCH(n:Activity) WHERE n.payload CONTAINS $id RETURN n.payload AS payload', {'id': ident}):
                value = json.loads(row['payload'])
                if (value.get('harness_work_item_id') in seen or value.get('harness_agenda_id') in agenda_ids
                        or (value.get('context') or {}).get('working_agenda_id') in agenda_ids):
                    activities[value['id']] = value
        runs = [json.loads(row['payload']) for row in _rows(conn, 'MATCH(n:HarnessRun) RETURN n.payload AS payload')]
        runs = [row for row in runs if row.get('task_id') in seen]
    return {'kind': 'project', 'selected': deepcopy(selected), 'tasks': tasks,
            'activities': sorted(activities.values(), key=lambda row: row['id']), 'runs': runs}


_INPUT_KEYS = {'path', 'source_path', 'input_path', 'scene_input', 'scene_path', 'reference_path',
               'rig_path', 'script_path', 'project_path', 'source', 'file'}
_OUTPUT_KEYS = {'output_path', 'scene_output', 'artifact_path', 'render_path', 'manifest_path'}
_DATA_OPERATIONS = {'inspect_artifact', 'review_artifact', 'read_artifact', 'blender_inspect',
                    'blender_edit', 'blender_preview', 'blender_compare', 'list_artifacts'}


def _workspace_paths(value, *, include_outputs=False):
    """Read structured path fields, never interpret prose as filesystem scope."""
    result = set()
    def visit(item, *, project_payload=False):
        if isinstance(item, dict):
            if item.get('kind') == 'operation' and isinstance(item.get('bindings'), dict):
                # Input/receipt-bound placeholders are supplied by the recipient,
                # not missing export files. The saved definition remains intact.
                item = dict(item, parameters={k: v for k, v in item.get('parameters', {}).items()
                    if k not in item['bindings']})
            operation = item.get('operation')
            if operation in ('browser_action', 'browser_test'):
                from .project_contract import relative_path
                # Browser inputs use independent roots. Never include a browser
                # profile, session or the whole /work tree to recover one file.
                for name, area in (('controller', 'work'), ('replay', 'data')):
                    spec = item.get(name)
                    if isinstance(spec, dict) and isinstance(spec.get('path'), str) and spec['path']:
                        result.add('/' + area + '/' + relative_path(spec['path']))
                if operation == 'browser_test' and item.get('path') and 'area' not in item:
                    item = dict(item, area='work')
                if include_outputs and isinstance(item.get('test'), dict):
                    replay = item['test'].get('replay')
                    if isinstance(replay, dict) and isinstance(replay.get('path'), str):
                        result.add('/data/' + relative_path(replay['path']))
            # A root-level project still owns its explicitly named sources.
            # The enclosing directory is a shared workspace, not a project.
            if ((project_payload or operation == 'project' or 'project_path' in item)
                    and item.get('project_path', '') in ('', '/work', '/work/')):
                source = None
                if item.get('mode') in ('save', 'inspect'):
                    source = item.get('path')
                elif item.get('mode') == 'launch' and item.get('runtime') != 'editor':
                    from .project_preflight import DEFAULT_ENTRIES
                    runtime = item.get('runtime')
                    if isinstance(runtime, str):
                        source = ('CMakeLists.txt' if runtime == 'cmake' else
                                  item.get('entry', DEFAULT_ENTRIES.get(runtime)))
                if isinstance(source, str) and source and not source.startswith('/'):
                    result.add('/work/' + source)
            for key, child in item.items():
                if key == 'bindings': continue
                if key == 'artifact_paths' and isinstance(child, list):
                    for path in child:
                        if isinstance(path, str) and path:
                            result.add(path if path.startswith('/') else '/data/' + path)
                if key in _INPUT_KEYS | (_OUTPUT_KEYS if include_outputs else set()) and isinstance(child, str):
                    if child.startswith(('/work/', '/data/')) or child in ('/work', '/data'):
                        result.add(child)
                    elif key == 'project_path' and not child.startswith('/'):
                        result.add('/work' + ('/' + child if child else ''))
                    elif key == 'path' and operation in {'read', 'write', 'read_lines', 'replace_lines',
                            'replace_lines_and_run', 'run_python', 'run_blender', 'run_cad', 'execute_code'}:
                        result.add('/work/' + child)
                    elif key == 'path' and child and not child.startswith('/'):
                        area = item.get('area')
                        if area in ('work', 'data'):
                            result.add('/' + area + '/' + child)
                        elif operation in _DATA_OPERATIONS:
                            result.add('/data/' + child)
                    elif key in _OUTPUT_KEYS and child and not child.startswith('/'):
                        result.add('/data/' + child)
                if key == 'payload' and isinstance(child, (str, dict)):
                    try: visit(json.loads(child) if isinstance(child, str) else child, project_payload=operation == 'project')
                    except (ValueError, TypeError): pass
                elif isinstance(child, (dict, list)):
                    visit(child)
        elif isinstance(item, list):
            for child in item: visit(child)
    visit(value)
    return sorted(result)


def _dependency_roots(paths):
    """Bundle code directories so local modules/assets are not silently omitted."""
    roots = set()
    for value in paths:
        path = PurePosixPath(value)
        if (str(path.parent) not in ('/work', '/data') and
                path.suffix.lower() in {'.py', '.js', '.ts', '.cpp', '.c', '.h', '.hpp', '.gd', '.cs', '.godot', '.cmake'}):
            roots.add(str(path.parent))
        else:
            roots.add(value)
    return [value for value in sorted(roots)
            if not any(value.startswith(other.rstrip('/') + '/') for other in roots if value != other)]


def _owned_files(memory, records):
    root = _unlinked(catalog_root(memory).absolute())
    files, seen = [], set()
    def add(path):
        path = _unlinked(Path(path).absolute())
        if not path.is_relative_to(root):
            raise ValueError('An automatically discovered file leaves the agent project store.')
        if str(path) in seen: return
        seen.add(str(path))
        files.extend(_tree(path, 'files/host/' + path.relative_to(root).as_posix()))
    from .research_continuity import read_research_links
    scopes = {'work:' + task['id'] for task in records['tasks']}
    for binding in read_research_links(memory)['bindings']:
        if scopes.intersection(binding['scope_keys']):
            from .research_workspace import _path as research_path
            add(research_path(root/'research_workspaces', binding['task_id']))
    for task in records['tasks']:
        project = task.get('project_id')
        if project:
            from .design_history import DesignHistory
            folder = DesignHistory(root/'design_history')._path(project)
            if folder.exists(): add(folder)
    # Export actual saved draft files cited by this project's successful tools.
    for row in records['activities']:
        if row.get('status') != 'completed': continue
        plan, result = row.get('plan') or {}, row.get('result') or {}
        if plan.get('action') in {'write_draft', 'export_draft'}:
            identifiers = [result.get('id'), result.get('draft_id'), (plan.get('parameters') or {}).get('id')]
            for identifier in identifiers:
                if isinstance(identifier, str) and identifier.isalnum():
                    path = root/'draft_exports'/(identifier + '.txt')
                    if path.exists(): add(path)
    return files


def _virtual(name, value):
    content = _json(value).encode('utf-8')
    return {'id': 'record:' + name, 'name': name, 'area': 'record', 'path': name,
            'archive_path': 'files/records/' + name, 'bytes': len(content),
            'sha256': hashlib.sha256(content).hexdigest(), 'default_selected': True, '_content': content}


def export_inventory(memory, settings, project_id):
    from .project_example_definitions import inventory as definitions_inventory
    records = _project_records(memory, project_id)
    definitions = definitions_inventory(memory, settings)
    selected = records['selected']
    prompt = selected.get('goal', '')
    if records['kind'] == 'project' and selected.get('agenda_id'):
        owner = memory.agenda_owner_request(selected['agenda_id'])
        if owner: prompt = owner['text']
    if records['kind'] == 'workflow':
        prompt = selected.get('description') or selected['title']
    files = _owned_files(memory, records)
    files += [_virtual('project.json', records)]
    vm_paths = set()
    for row in records['activities']:
        if row.get('status') == 'completed' and (row.get('plan') or {}).get('action') == 'mini_task':
            params = (row['plan'].get('parameters') or {})
            if params.get('operation') not in {'tool_help', 'research', 'market_research', 'harness', 'cad_api', 'blender_api'}:
                vm_paths.update(_workspace_paths(params))
                vm_paths.update(_workspace_paths(row.get('result') or {}, include_outputs=True))
    # Design boards carry explicit artifact references alongside their local
    # image snapshots. Keep those saved geometry dependencies too.
    for row in files:
        if row['archive_path'].startswith('files/host/design_history/') and Path(row['path']).name == 'history.json':
            vm_paths.update(_workspace_paths(json.loads(Path(row['path']).read_text('utf8')), include_outputs=True))
    rows = []
    for row in definitions['items']:
        value = deepcopy(row)
        # Keep the shared capability library for dynamically selected tools.
        # Workflow-only export limits workflow definitions to the selected graph.
        value['default_selected'] = (row['kind'] != 'workflow' or records['kind'] != 'workflow'
            or row['value']['id'] == selected['id']) and row['eligible']
        rows.append(value)
        if value['default_selected'] and row['kind'] in {'workflow', 'skill'}:
            vm_paths.update(_workspace_paths(row['value']))
    # A list/status receipt may describe an entire volume. Only the user's
    # explicit Sandbox selection can include a complete /work or /data tree.
    broad = {path for path in vm_paths if str(PurePosixPath(path)) in ('/work', '/data')}
    vm_paths.difference_update(broad)
    problems = []
    if vm_paths:
        paths = _dependency_roots(vm_paths)
        try: files.extend(preview_workspace_files(memory, paths))
        except (OSError, ValueError, RuntimeError):
            # A missing dependency must be visible and explicitly omitted,
            # rather than dropping every valid file in the same inventory.
            for path in paths:
                try: files.extend(preview_workspace_files(memory, [path]))
                except (OSError, ValueError, RuntimeError) as exc:
                    message = 'Required workspace path is unavailable: ' + path + ': ' + str(exc)
                    problems.append(message)
                    files.append({'id': 'missing:' + _hash(path)[:24], 'name': 'Unavailable: ' + path,
                        'area': 'vm', 'path': path, 'archive_path': 'files/vm/' + path.lstrip('/'),
                        'bytes': 0, 'sha256': '0'*64, 'unavailable': message, 'default_selected': True})
    # Exact same file referenced several ways is exported once.
    unique = {}
    for row in files:
        name = row['archive_path']
        if name in unique and unique[name]['sha256'] != row['sha256']:
            raise ValueError('Conflicting project file paths; refresh.')
        unique[name] = row
    files = list(unique.values())
    operations = set()
    for row in records['activities']:
        params = (row.get('plan') or {}).get('parameters') or {}
        if (row.get('status') == 'completed' and (row.get('plan') or {}).get('action') == 'mini_task'
                and params.get('operation')):
            operations.add(params['operation'])
    from .workspace_registry import operation_schema
    contracts = {}
    for operation in sorted(operations):
        try: contracts[operation] = _hash(operation_schema(operation))
        except (KeyError, ValueError):
            # Historical failed guesses are evidence, not required host tools.
            continue
    requirements = {'workspace_operations': contracts}
    snapshot = _hash({'project': records, 'definitions': definitions['snapshot'],
        'files': [{k: row.get(k) for k in ('id', 'archive_path', 'bytes', 'sha256', 'mode')} for row in files], 'problems': problems})
    return {'snapshot': snapshot, 'project': records, 'project_id': project_id, 'name': selected['title'],
        'start_prompt': prompt, 'definitions': rows, 'definition_snapshot': definitions['snapshot'],
        'files': files, 'requirements': requirements, 'problems': problems,
        'workspace_roots_skipped': sorted(broad),
        'warnings': [*problems, 'Selected content is copied unchanged. Review before sharing.',
            'The shared capability library is included for tools selected dynamically. Optional omissions are recorded.',
            'An isolated copy is retained. Sandbox dependencies also restore to their original paths only when absent or byte-identical. Existing different files are never overwritten.']}


def export_example(memory, settings, destination, *, project_id, expected_snapshot, name, start_prompt,
                   definition_ids, file_ids, extra_files=(), reviewed=False, reviewed_inventory=None):
    if reviewed is not True: raise ValueError('Review the project contents before exporting.')
    # Metadata is the reviewed point-in-time snapshot. Continuing work need not
    # prevent export; selected file hashes and definition revisions still guard
    # the actual bytes copied below.
    packet = deepcopy(reviewed_inventory) if reviewed_inventory is not None else export_inventory(memory, settings, project_id)
    if packet['snapshot'] != expected_snapshot or packet['project_id'] != project_id:
        raise ValueError('The project changed since preview; refresh to capture its current state.')
    from .harness_packages import _selected
    chosen = _selected(packet['files'], file_ids)
    if any(row.get('unavailable') for row in chosen):
        raise ValueError('Resolve or explicitly deselect the unavailable files before exporting.')
    from .project_example_definitions import build_package
    definitions = build_package(memory, settings, definition_ids,
        expected_snapshot=packet['definition_snapshot'], reviewed=True)
    for item in extra_files:
        if isinstance(item, dict): chosen.append(deepcopy(item))
        else: chosen.extend(preview_extra_files([item]))
    unique = {}
    for row in chosen:
        previous = unique.get(row['archive_path'])
        if previous is not None and any(previous.get(k) != row.get(k) for k in ('sha256', 'bytes', 'mode')):
            raise ValueError('Different selected files use the same package path.')
        unique[row['archive_path']] = row
    chosen = list(unique.values())
    project = {'source': packet['project']['selected'], 'kind': packet['project']['kind'],
        'requirements': packet['requirements'], 'file_map': [
            {'archive_path': row['archive_path'], 'original_path': row['path'], 'area': row['area']} for row in chosen],
        'omitted_files': [row['archive_path'] for row in packet['files'] if row['id'] not in file_ids],
        'omitted_definitions': [row['id'] for row in packet['definitions'] if row['id'] not in definition_ids]}
    metadata = {'name': name, 'description': 'Reusable project example; start with your own prompt or adapt the included one.',
                'start_prompt': start_prompt, 'project': project, 'definitions': definitions}
    from .project_example_archive import write_archive
    with tempfile.TemporaryDirectory(prefix='pandora-example-export-') as staging:
        rows, vm = [], []
        for index, row in enumerate(chosen):
            if row['area'] == 'vm': vm.append(row); continue
            if '_content' in row:
                source = Path(staging)/str(index)
                source.write_bytes(row['_content'])
                row = dict(row, source_path=str(source))
            rows.append(row)
        if vm:
            from .project_example_files import stage_workspace_files
            rows.extend(stage_workspace_files(memory, vm, Path(staging)/'vm'))
        return write_archive(destination, metadata, rows)


def preview_import(memory, settings, path):
    from .harness_packages import legacy_harness_modes
    from .project_example_archive import inspect_archive
    from .project_example_definitions import preview_import as preview_definitions
    packet = inspect_archive(path)
    manifest = packet['manifest']
    if any(not row['archive_path'].startswith('files/') for row in manifest['files']):
        raise ValueError('Example files must remain inside the package files directory.')
    definitions = preview_definitions(memory, settings, manifest['definitions'])
    from .workspace_registry import operation_schema
    errors = []
    requirements = manifest['project'].get('requirements', {})
    if not isinstance(requirements, dict) or not isinstance(requirements.get('workspace_operations', {}), dict):
        raise ValueError('Malformed project capability requirements.')
    for name, expected in requirements.get('workspace_operations', {}).items():
        if not isinstance(name, str) or not isinstance(expected, str) or len(expected) != 64:
            raise ValueError('Malformed project tool requirement.')
        try:
            contract = operation_schema(name)
            if _hash(contract) != expected and not (name == 'harness' and legacy_harness_modes(contract, expected)):
                errors.append('Tool contract changed: ' + name)
        except (KeyError, ValueError): errors.append('Required tool is unavailable: ' + name)
    conflicts = [row['id'] for row in definitions['items'] if row.get('status') == 'conflict']
    return {'name': manifest['name'], 'start_prompt': manifest['start_prompt'], 'files': manifest['files'],
        'definitions': definitions['items'], 'requirements': {'project': manifest['project'].get('requirements', {}),
            'definitions': definitions['requirements']}, 'can_import': definitions['can_import'] and not errors,
        'definition_preview': definitions, 'conflicts': conflicts,
        'incompatible': definitions['incompatible'],
        'package_sha256': packet['package_sha256'], 'snapshot': definitions['snapshot'],
        'warnings': [*definitions['warnings'], *errors,
            'An isolated copy is retained. Original sandbox paths must be free or contain identical files. Import never resumes the source agenda.',
            'Definition copies do not relocate files. Different existing sandbox files block restoration; use a separate agent profile or resolve paths before importing.'],
        'definition_package_sha256': definitions['package_sha256'], 'manifest': manifest}


def import_example(memory, settings, path, *, expected_package_sha256, expected_snapshot,
                   reviewed=False, definition_ids=None, conflict_choices=None):
    if reviewed is not True: raise ValueError('Review the package before importing.')
    packet = preview_import(memory, settings, path)
    if packet['package_sha256'] != expected_package_sha256 or packet['snapshot'] != expected_snapshot:
        raise ValueError('The package or local definitions changed; review again.')
    if not packet['can_import']: raise ValueError('Resolve the package compatibility issues before importing.')
    from .harness_import_conflicts import resolve_selection
    # Resolve definitions/dependencies before extracting or restoring any files.
    resolve_selection(packet['definition_preview'], definition_ids, conflict_choices)
    root = _unlinked(catalog_root(memory)/'project_examples')
    root.mkdir(exist_ok=True, parents=True)
    identifier = str(uuid.uuid4())
    destination = root/identifier
    from .project_example_archive import extract_archive
    extract_archive(path, destination, expected_sha256=expected_package_sha256)
    receipt = {'status': 'staged', 'folder': str(destination), 'start_prompt': packet['start_prompt'],
               'package_sha256': expected_package_sha256, 'executed': False,
               'settings_applied': False, 'template_changes': [], 'policy_changes': {}, 'imported': []}
    try:
        from .project_example_files import install_workspace_files
        rows = [dict(row, relative=row['archive_path'].removeprefix('files/'),
                     path=row['archive_path'], source_path=str(destination/row['archive_path'])) for row in packet['files']]
        # Transfer the real manifest alongside its files so the agent can read
        # original paths, definitions and dependency receipts inside the VM.
        manifest_file = _file(destination/'manifest.json', 'manifest.json')
        rows.append(dict(manifest_file, relative='manifest.json'))
        receipt['workspace'] = install_workspace_files(memory, destination, rows, identifier=identifier)
        if receipt['workspace'].get('ok') is not True or receipt['workspace'].get('executed') is not False:
            raise RuntimeError('Workspace file installation was not confirmed; definitions were not imported.')
        from .project_example_files import restore_workspace_paths
        receipt['dependencies'] = restore_workspace_paths(memory, destination, rows, receipt['workspace']['root'])
        if receipt['dependencies'].get('ok') is not True or receipt['dependencies'].get('executed') is not False:
            raise RuntimeError('Dependency restoration was not confirmed; definitions were not imported.')
        from .project_example_definitions import import_package
        result = import_package(memory, settings, packet['manifest']['definitions'],
            expected_snapshot=expected_snapshot, expected_package_sha256=packet['definition_package_sha256'],
            reviewed=True, selected_ids=definition_ids, conflict_choices=conflict_choices)
        receipt.update(result)
        workspace = receipt.get('workspace') or {}
        location = workspace.get('root')
        receipt['suggested_prompt'] = packet['start_prompt'] + (('\n\nImported example files: ' + location
            + '. manifest.json lists the included files. Sandbox dependencies retain their original paths; host reference files are under this folder.'
            + ' Use my inputs for a new run; do not resume the source agenda.') if location else '')
        if receipt.get('id_mapping'):
            receipt['suggested_prompt'] += '\nImported definition IDs (use the new IDs): ' + json.dumps(receipt['id_mapping'], ensure_ascii=False)
    except Exception as exc:
        receipt.update(status='partial', errors=[str(exc)])
        if isinstance(getattr(exc, 'receipt', None), dict):
            receipt['workspace_restore'] = deepcopy(exc.receipt)
    (destination/'import-receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    return receipt
