"""GUI/operator-only bridge for clean-slate work in this PC's owned workspace.

Not an agent tool. No remote fallback, shell composition or model-authored code.
The fixed helper is passed over stdin, so it needs no guest deployment or restart.
"""
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import uuid

from .vm_cleanup_helper import relative


_BOOTSTRAP = (
    "import sys,json; p=json.load(sys.stdin); "
    "n={'__name__':'pandora_operator_cleanup'}; "
    "exec(compile(p['helper'],'pandora_operator_cleanup','exec'),n); "
    "print(json.dumps(n['operator_request'](p['request']),ensure_ascii=False))"
)


def _options(options):
    if not isinstance(options, dict): raise ValueError('Cleanup options must be a dictionary.')
    if any(type(options.get(key, default)) is not bool for key, default in (('vm_files', True), ('agent_skills', False))):
        raise ValueError('Workspace cleanup options must be booleans.')
    return options.get('vm_files', True), not options.get('agent_skills', False)


def _config(config_path):
    from .config import DATA
    from .owned_trash import _clean
    path = Path(config_path) if config_path is not None else DATA / 'local_vm/config.json'
    path = _clean(path, directory=False)
    if not path.is_file():
        raise ValueError('Local VM configuration is unavailable; Mini/Mac is never a cleanup fallback.')
    value = json.loads(path.read_text('utf8'))
    if (value.get('backend') not in {'wsl2', 'lima'} or value.get('location') != 'this_pc'
            or not isinstance(value.get('distro'), str)
            or re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', value['distro']) is None
            or value.get('executor_available') is not True):
        raise PermissionError('Workspace cleanup requires a verified local WSL2 or Lima workspace.')
    receipt_path = path.parent.parent / 'install/workspace.json'
    if value.get('backend') == 'lima' or receipt_path.exists() or value['distro'] != 'PandoraWorkspace':
        # New installers choose a unique distro. Its name alone is not proof
        # of ownership: require the matching application installation receipt.
        if path.name != 'config.json' or path.parent.name != 'local_vm':
            raise PermissionError('Workspace cleanup cannot identify its installation receipt.')
        receipt_path = _clean(receipt_path, directory=False)
        if not receipt_path.is_file():
            raise PermissionError('Workspace cleanup requires its installation receipt.')
        receipt = json.loads(receipt_path.read_text('utf8'))
        installation_matches = (isinstance(receipt.get('install_root'), str) and
            Path(receipt['install_root']).resolve() == path.parent.parent.parent.resolve())
        if receipt.get('profile_id') not in (None, 'legacy'):
            from .config import ROOT
            from .agent_profiles import ProfileStore
            try:
                profile = ProfileStore(ROOT).get(receipt['profile_id'])
                installation_matches = (Path(receipt.get('install_root', '')).resolve() == ROOT.resolve()
                    and Path(profile['data_root']).resolve() == path.parent.parent.resolve())
            except (OSError, ValueError, TypeError):
                installation_matches = False
        if (receipt.get('state') != 'verified' or receipt.get('distro') != value['distro']
                or (value.get('backend') == 'lima' and receipt.get('backend') != 'lima')
                or not installation_matches):
            raise PermissionError('Workspace receipt does not belong to this application.')
        instance = receipt.get('instance_id')
        if not isinstance(instance, str) or str(uuid.UUID(instance)) != instance:
            raise PermissionError('Workspace installation identity is invalid.')
        value = dict(value, _cleanup_install_instance=instance)
    return value


def _catalog(memory, data_root, keep_tools):
    from .owner_facts import catalog_root
    from .design_history import DesignHistory
    root = Path(data_root) if data_root is not None else catalog_root(memory)
    projects = [row['id'] for row in DesignHistory(root / 'design_history').list()]
    # Both are fixed existing agent project sites, not runtime directories.
    projects.extend(['harley-status', 'harley-site', 'website-outbox'])
    work, data, uncertain, reasons = set(), set(), False, []
    if keep_tools:
        try:
            skills = memory.list_skills(include_disabled=True, limit=200)
            if len(skills) == 200:
                uncertain = True
                reasons.append('Skill catalog reached its page limit; unknown tool dependencies are preserved.')
            def visit(value):
                nonlocal uncertain
                if isinstance(value, dict):
                    for key, child in value.items():
                        if isinstance(child, str) and key in {'path', 'scene_output', 'source_path', 'input_path', 'output_path'}:
                            # Retained workflows may read their former output on
                            # the next run. Preserve exact declared dependencies.
                            area = data if child.startswith('/data/') else work
                            name = child.removeprefix('/data/').removeprefix('/work/')
                            try: area.add(relative(name))
                            except ValueError: uncertain = True
                        elif key == 'code' and isinstance(child, str):
                            if re.search(r'\b(?:mini_task|run_python|run_script|run_blender|run_cad)\b', child):
                                # The executable tool itself lives in the graph.
                                # A generic caller-supplied project path is not a
                                # tool dependency and must not preserve all projects.
                                reasons.append('A retained tool accepts dynamic workspace paths. Its code is kept; '
                                    'deleted project inputs must be supplied again when using that tool.')
                                for literal in re.findall(r'''["'`]((?:/work/|/data/)?[A-Za-z0-9_./-]+\.(?:py|js|json|blend|glb|png|jpg|txt))["'`]''', child):
                                    area = data if literal.startswith('/data/') else work
                                    name = literal.removeprefix('/data/').removeprefix('/work/')
                                    try: area.add(relative(name))
                                    except ValueError: pass
                        visit(child)
                elif isinstance(value, list):
                    for child in value: visit(child)
            for skill in skills:
                full = memory.get_skill(skill['id'], skill['revision'])
                if not full:
                    uncertain = True
                else:
                    visit(full)
        except (AttributeError, OSError, ValueError, RuntimeError, KeyError):
            uncertain = True
            reasons.append('A retained skill could not be inspected; workspace dependencies are preserved.')
        if uncertain:
            reasons.append('Retained tools have unresolved/dynamic dependencies. Their workspace files are kept; '
                           'turn off Keep agent tools only if you want those tools and files removed too.')
    return {'project_roots': sorted(set(projects)), 'keep_tools': keep_tools,
            'preserve_work': sorted(work), 'preserve_data': sorted(data),
            'preserve_unknown_tool_dependencies': uncertain}, list(dict.fromkeys(reasons))


def _request(request, config_path=None):
    config = _config(config_path)
    request = dict(request)
    request.pop('install_instance_id', None)
    if config.get('_cleanup_install_instance'):
        request['install_instance_id'] = config['_cleanup_install_instance']
    from .workspace_backend import local_operator_argv
    argv = local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', _BOOTSTRAP])
    helper = Path(__file__).with_name('vm_cleanup_helper.py')
    if helper.is_symlink() or not helper.is_file(): raise ValueError('Fixed cleanup helper is unavailable.')
    payload = json.dumps({'helper': helper.read_text('utf8'), 'request': request}, ensure_ascii=True).encode('ascii')
    completed = subprocess.run(argv, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=False)
    if completed.returncode:
        raise RuntimeError('Local VM cleanup did not complete: ' + completed.stderr.decode('utf8', 'replace')[-800:])
    try:
        result = json.loads(completed.stdout)
    except ValueError:
        raise RuntimeError('Local VM returned no valid cleanup receipt.') from None
    if not isinstance(result, dict): raise RuntimeError('Invalid local cleanup receipt.')
    return result


def preview_vm_cleanup(memory, options, *, config_path=None, data_root=None):
    enabled, keep_tools = _options(options)
    if not enabled:
        return {'skipped': True, 'reason': 'Local VM files were not selected.', 'file_count': 0, 'bytes': 0}
    catalog, warnings = _catalog(memory, data_root, keep_tools)
    result = _request({'mode': 'preview', **catalog}, config_path)
    result.update(backend='local_pandora_workspace', warnings=warnings)
    return result


def execute_vm_cleanup(memory, options, confirmation, *, workers_stopped=False, source='user',
                       expected_plan_id=None, config_path=None, data_root=None):
    if confirmation != 'CONFIRM WIPE' or source != 'user' or workers_stopped is not True:
        raise PermissionError('VM cleanup requires explicit operator confirmation after workers stop.')
    enabled, keep_tools = _options(options)
    if not enabled:
        return {'ok': True, 'skipped': True, 'reason': 'Local VM files were not selected.'}
    if not isinstance(expected_plan_id, str) or re.fullmatch('[0-9a-f]{64}', expected_plan_id) is None:
        raise ValueError('Preview the exact local VM cleanup before confirming.')
    catalog, warnings = _catalog(memory, data_root, keep_tools)
    result = _request({'mode': 'execute', **catalog, 'source': source, 'confirmation': confirmation,
        'workers_stopped': workers_stopped, 'expected_plan_id': expected_plan_id}, config_path)
    result.update(backend='local_pandora_workspace', warnings=warnings)
    return result
