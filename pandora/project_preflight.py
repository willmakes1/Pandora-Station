"""Static checks on one immutable launch manifest. Never open paths from source."""
from __future__ import annotations

import re

if __package__:
    from .project_contract import relative_path
else:  # trusted guest helper alongside project_runtime.py
    from project_contract import relative_path


DEFAULT_ENTRIES = {'web': 'index.html', 'python': 'main.py', 'pygame': 'main.py', 'node': 'index.js',
                   'godot': 'project.godot', 'cpp': 'main.cpp', 'cmake': 'app', 'editor': 'index.html'}
_MAX_MISSING = 4  # diagnostics per failure, never a limit on project size
LEGACY_STARTUP_NOTICE = 'scripts_present_no_main_scene_binding'
_RESOURCE = re.compile(r'"(\*?res://[^"\\]+)"\s*(?:;.*)?')
_ATTRIBUTE = re.compile(r'\s(path|uid)\s*=\s*"([^"\\]*)"')


def entry_for(payload):
    return payload.get('entry', DEFAULT_ENTRIES[payload['runtime']])


def _local(root, uri):
    if not uri.startswith('res://'):
        return None
    try:
        return relative_path(root + uri[6:])
    except ValueError:
        return None  # Leave unsupported paths and overrides to the runtime.


def _godot_dependencies(files, entry, available):
    """Only follow literal startup references. Never guess from script text."""
    root = entry.removesuffix('project.godot')
    if root + 'override.cfg' in available:
        return
    section, main = '', None
    for line in files[entry].lstrip('\ufeff').splitlines():
        line = line.strip()
        if line.startswith('['):
            section = line.partition(';')[0].strip()
            continue
        key, _, value = line.partition('=')
        key = key.strip()
        if section == '[application]' and key.startswith('run/main_scene.'):
            return  # A feature tag can select another entry.
        if section == '[application]' and key == 'run/main_scene':
            match = _RESOURCE.fullmatch(value.strip())
            main = _local(root, match[1]) if match else None
        elif section == '[autoload]' and key and not key.startswith((';', '#')):
            match = _RESOURCE.fullmatch(value.strip())
            path = _local(root, match[1].removeprefix('*')) if match else None
            if path:
                yield path, entry, 'autoload'
    if not main:
        return
    yield main, entry, 'main_scene'
    if main not in files or not main.endswith('.tscn'):
        return
    # Text scene headers can declare resources with a UID fallback. The engine
    # resolves those at import, so an absent path alone proves nothing there.
    for line in files[main].splitlines():
        line = line.strip()
        if line.startswith(('[node ', '[sub_resource ')):
            break
        if line.startswith('[ext_resource ') and line.endswith(']'):
            attributes = dict(_ATTRIBUTE.findall(line))
            if 'uid' not in attributes:
                path = _local(root, attributes.get('path', ''))
                if path:
                    yield path, main, 'resource'


def _bare_entry_scene(payload, files):
    """Nonblocking static observation. Never claim a script failed or change a launch."""
    if payload.get('runtime') != 'godot' or payload.get('args') or payload.get('assets'):
        return None
    entry = entry_for(payload)
    if entry not in files or entry.rsplit('/', 1)[-1] != 'project.godot':
        return None
    root = entry.removesuffix('project.godot')
    if not any(name.startswith(root) and name.endswith('.gd') for name in files):
        return None
    # Unknown entry, overrides, autoloads, embedded scripts, external scenes
    # and UID resolution all make a bare entry scene inconclusive.
    if '[autoload]' in files[entry] or '.gdextension' in files[entry]:
        return None
    main = next((path for path, _, kind in _godot_dependencies(files, entry, files)
                 if kind == 'main_scene'), None)
    if not main or main not in files or not main.endswith('.tscn'):
        return None
    scene = files[main].lstrip('\ufeff').strip()
    if (not scene.startswith('[gd_scene ') or '[node ' not in scene
            or re.search(r'\[(?:ext_resource|sub_resource)\b|\b(?:script|instance|instance_placeholder)\s*=', scene)):
        return None
    return main


def startup_fields(payload, files):
    """Keep the guest/UI wire identifier and the path checked in this build."""
    scene = _bare_entry_scene(payload, files)
    return {'startup_notice': LEGACY_STARTUP_NOTICE, 'startup_scene': scene} if scene else {}


def startup_notice(payload, files):
    """Compatibility for callers that only consume the notice identifier."""
    return startup_fields(payload, files).get('startup_notice')


def startup_observation(run):
    """Explain only facts proved by this launch check, including older receipts."""
    if run.get('runtime') != 'godot' or run.get('startup_notice') != LEGACY_STARTUP_NOTICE:
        return None
    facts = {'scope': 'static launch snapshot',
             'observed': ['run/main_scene configured', 'main scene file present', 'script files present'],
             'absent': ['direct script assignment inside the main scene'],
             'unknown': ['runtime behavior']}
    if 'startup_scene' in run:
        try:
            scene = relative_path(run['startup_scene'])
        except ValueError:
            return facts
        if scene.endswith('.tscn'):
            facts['scene'] = scene
    return facts


def project_result_for_prompt(data):
    """Project host metadata only. Preserve saved receipts, files and logs verbatim."""
    def project_run(run):
        if not isinstance(run, dict):
            return run
        projected = dict(run)
        if run.get('run_id'):
            projected.pop('created', None)
            if not run.get('max_seconds'):
                projected.pop('max_seconds', None)
        if run.get('startup_notice') != LEGACY_STARTUP_NOTICE:
            return projected
        facts = startup_observation(run)
        projected.pop('startup_notice')
        projected.pop('startup_scene', None)
        if facts:
            projected['startup_observation'] = facts
        return projected

    value = dict(data)
    # An inspected file carries its own identity. Do not let the incidental
    # inventory displace it. A list operation still presents the inventory.
    if isinstance(data.get('file'), dict) and isinstance(data['file'].get('content'), str):
        project = data.get('project')
        if isinstance(project, dict) and isinstance(project.get('files'), list) and len(project['files']) > 1:
            value['project'] = dict(project)
            value['project']['files_omitted'] = len(value['project'].pop('files'))
    if 'run' in value:
        value['run'] = project_run(value['run'])
        test = value.get('test')
        if isinstance(test, dict) and isinstance(test.get('frames'), list) and test.get('controller_sha256'):
            # Overlay data belongs in Visual Monitor. Keep the paths for on-demand review.
            value['test'] = dict(test, frames=[
                {k: frame[k] for k in ('step', 'path') if k in frame}
                for frame in test['frames'] if isinstance(frame, dict)])
    if isinstance(value.get('active_runs'), list):
        value['active_runs'] = [project_run(run) for run in value['active_runs']]
    return value


def check_launch(payload, files, project):
    """Return a bounded, revision-bound refusal or None. No run has started."""
    runtime = payload['runtime']
    if runtime == 'editor':
        return None
    entry = entry_for(payload)
    source = 'CMakeLists.txt' if runtime == 'cmake' else entry
    # A selected asset is copied into the same snapshot after hash verification.
    # Its bytes are never opened by this check.
    available = set(files).union(a['target'] for a in payload.get('assets', ()))
    absent = {}
    if source not in available:
        absent[source] = {'path': source, 'referenced_by': '', 'kind': 'entry'}
    elif (runtime == 'godot' and entry in files and entry.rsplit('/', 1)[-1] == 'project.godot'
          and not payload.get('args')):  # e.g. --script or a positional scene overrides main
        for path, owner, kind in _godot_dependencies(files, entry, available):
            if path not in available and path + '.remap' not in available:
                absent[path] = {'path': path, 'referenced_by': owner, 'kind': kind}
                if len(absent) == _MAX_MISSING:
                    break
    if not absent:
        return None
    first = next(iter(absent.values()))
    owner = first['referenced_by'] or 'the launch profile'
    return {'ok': False, 'error': 'project_preflight', 'code_executed': False,
            'message': f"Launch stopped before execution. {owner} requires missing file {first['path']}. "
                       'Provide the dependency or correct its reference before running again.',
            'project': {'project_path': project['project_path'], 'revision': project['revision']},
            'preflight': {'source': 'pandora.project_runtime', 'runtime': runtime,
                          'entry': entry, 'missing': list(absent.values())}}


def checked_missing(payload, data):
    """Only accept guest evidence matching this exact launch, never error text."""
    check, project = data.get('preflight'), data.get('project')
    if (payload.get('mode') != 'launch' or data.get('error') != 'project_preflight'
            or data.get('ok') is not False or data.get('code_executed') is not False or 'run' in data
            or not isinstance(check, dict) or check.get('source') != 'pandora.project_runtime'
            or check.get('runtime') != payload['runtime'] or check.get('entry') != entry_for(payload)
            or not isinstance(project, dict) or project.get('revision') != payload['expected_revision']
            or project.get('project_path') != payload['project_path']):
        return []
    missing = check.get('missing')
    if not isinstance(missing, list) or not 1 <= len(missing) <= _MAX_MISSING:
        return []
    targets = {asset['target'] for asset in payload.get('assets', ())}
    for item in missing:
        if not isinstance(item, dict) or set(item) != {'kind', 'path', 'referenced_by'}:
            return []
        try:
            relative_path(item['path'])
            relative_path(item['referenced_by'], root=item['kind'] == 'entry')
        except ValueError:
            return []
        if item['path'] in targets:
            return []
        if item['kind'] == 'entry':
            if item['referenced_by'] or item['path'] != ('CMakeLists.txt' if payload['runtime'] == 'cmake' else entry_for(payload)):
                return []
        elif payload['runtime'] != 'godot' or item['kind'] not in ('main_scene', 'resource', 'autoload'):
            return []
        elif item['kind'] != 'resource' and item['referenced_by'] != entry_for(payload):
            return []
    return missing
