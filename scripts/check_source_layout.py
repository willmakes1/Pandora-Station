"""Check source installation entry points and local imports without app execution.

Uses only Python's standard library. No dependencies, model downloads, profile
initialization or personal-data scan takes place. --verify-build additionally
checks the reviewed build's hashes, before any files are edited for development.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


REQUIRED = (
    'main.py', 'requirements.txt', 'Pandora.cmd', 'Pandora.command',
    'pandora/config.py', 'pandora/agent_profiles.py', 'pandora/agent_archive.py',
    'pandora/profile_workspace.py', 'pandora/profile_workspace_restore.py',
    'scripts/local_workspace_entry.sh',
    'distribution/installer/manage.ps1', 'distribution/installer/macos.py',
    'distribution/installer/initialize_install.py', 'distribution/installer/profile_paths.py',
    'distribution/installer/setup_workspace.ps1', 'distribution/installer/setup_workspace_macos.py',
    'distribution/installer/setup_macos_creative.py', 'distribution/installer/acquire_software.py',
    'distribution/installer/workspace/provision.sh',
    'distribution/installer/workspace/software-manifest.json',
    'distribution/runtime_manifest.json', 'distribution/python_manifest.json',
)


def check(root, *, verify_build=False):
    root = Path(root).resolve(strict=True)
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    imports = []
    files = [root / 'main.py']
    for folder in ('pandora', 'native', 'scripts', 'tools', 'distribution/installer'):
        files.extend((root / folder).rglob('*.py'))
    for path in files:
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text('utf-8-sig'), filename=relative)
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                package = relative[:-3].replace('/', '.').split('.')[:-node.level] if node.level else []
                modules = ['.'.join(package + [node.module])]
            for module in modules:
                if module.split('.')[0] not in {'pandora', 'native', 'distribution'}:
                    continue
                target = root.joinpath(*module.split('.'))
                if not target.with_suffix('.py').is_file() and not target.is_dir():
                    imports.append({'file': relative, 'module': module, 'line': node.lineno})
    changed = []
    record_path = root / 'APPLICATION-SOURCE.json'
    build_record = json.loads(record_path.read_text('utf8')) if record_path.is_file() else {}
    unclassified = []
    if build_record:
        declared = {row['source'] for row in build_record.get('files', [])}
        excluded = build_record.get('excluded_runtime_sources', {})
        unclassified = sorted(path.relative_to(root).as_posix()
                              for folder in ('pandora', 'native') for path in (root / folder).rglob('*.py')
                              if '__pycache__' not in path.parts
                              and path.relative_to(root).as_posix() not in declared
                              and path.relative_to(root).as_posix() not in excluded)
    for origin, registries in build_record.get('dynamic_registries', {}).items():
        path = (root / origin).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError('Dynamic module registry escaped source checkout.')
        tree = ast.parse(path.read_text('utf-8-sig'))
        assignments = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                       for target in node.targets if isinstance(target, ast.Name)}
        for name, index in registries.items():
            for record in ast.literal_eval(assignments[name]).values():
                module = record[index]
                if not isinstance(module, str) or not module.isidentifier():
                    raise ValueError('Dynamic registry requires sibling module names.')
                if not (path.parent / (module + '.py')).is_file():
                    imports.append({'file': origin, 'module': module, 'registry': name})
    if verify_build:
        manifest = build_record
        if manifest.get('format') != 'pandora-application-source' or not manifest.get('passed'):
            raise ValueError('Missing successful application source parity record.')
        for row in manifest['files']:
            target = row['target']
            if not target.startswith('app/'):
                raise ValueError('Unexpected build record target.')
            path = root / target.removeprefix('app/')
            if not path.resolve().is_relative_to(root) or path.is_symlink():
                raise ValueError('Build record escapes source checkout.')
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                changed.append(target)
    return {'passed': not missing and not imports and not changed and not unclassified,
            'missing_setup_files': missing, 'missing_local_imports': imports,
            'unclassified_runtime_sources': unclassified,
            'changed_since_build': changed, 'app_modules_executed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--verify-build', action='store_true')
    args = parser.parse_args()
    result = check(args.root, verify_build=args.verify_build)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
