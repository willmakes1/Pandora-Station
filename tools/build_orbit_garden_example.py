"""Build a public starter through the real Project Example APIs, using isolated data.

No installed agent, model, VM, settings or agenda is opened or modified. Only the
file transport is emulated; graph validation, inventory, archive and import
preview use Pandora's real implementations. Run from the repository Python env.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'docs/examples/orbit-garden'
DESTINATION = ROOT / 'docs/examples/orbit-garden.pandora-project.zip'
WORKFLOW_ID = 'orbit_garden_preview_v1'
PROJECT_ID = 'orbit_garden_starter_v1'
SANDBOX_SOURCE = '/work/pandora-examples/orbit-garden'
SANDBOX_OUTPUT = '/data/orbit-garden'
SOURCE_FILES = ('index.html', 'style.css', 'garden.js', 'config.js', 'settings.json', 'build.py',
                'verify.py', 'run-inputs.json', 'START.txt', 'README.txt')
SESSION = '10000000-0000-4000-8000-000000000001'


def workflow():
    nodes = [
        {'id': 'build', 'title': 'Build the page', 'kind': 'operation', 'position': [0, 0],
         'parameters': {'operation': 'run_python', 'path': SANDBOX_SOURCE + '/build.py', 'args': [], 'timeout_seconds': 60},
         'bindings': {'args': {'source': 'inputs', 'pointer': '/build_args'}}},
        {'id': 'verify', 'title': 'Check saved files', 'kind': 'operation', 'position': [320, 0],
         'parameters': {'operation': 'run_python', 'path': SANDBOX_SOURCE + '/verify.py', 'timeout_seconds': 60}},
        {'id': 'preview', 'title': 'Open and test preview', 'kind': 'operation', 'position': [640, 0],
         'parameters': {'operation': 'browser_test', 'area': 'data', 'path': SANDBOX_OUTPUT + '/index.html',
                        'width': 1440, 'height': 1000,
                        'checks': [{'action': 'assert_visible', 'selector': '#scene[data-ready="true"]'},
                                   {'action': 'click', 'selector': '#pause'},
                                   {'action': 'click', 'selector': '#reset'},
                                   {'action': 'click', 'selector': '#pause'},
                                   {'action': 'assert_visible', 'selector': '#scene[data-ready="true"]'}]}},
        {'id': 'review', 'title': 'Review receipts and screenshot', 'kind': 'checkpoint', 'position': [960, 0]}
    ]
    return {'id': WORKFLOW_ID, 'title': 'Orbit Garden · build & preview', 'lifecycle': 'active',
            'description': 'Authored offline starter. Inputs: {"build_args":[]} or a list containing --palette and --title. Read receipts at the checkpoint; importing never runs it.',
            'graph': {'start': 'build', 'nodes': nodes,
                      'edges': [{'source': a['id'], 'target': b['id'], 'port': 'next'} for a, b in zip(nodes, nodes[1:])],
                      'resources': [{'path': SANDBOX_SOURCE, 'description': 'Offline source, settings and standard-library build/check scripts.'},
                                    {'path': SANDBOX_OUTPUT, 'description': 'Complete baseline preview, including its local CSS/JavaScript dependencies and check reports.'}],
                      'phase': {'id': 'create_preview', 'title': 'Build and inspect',
                                'guidance': 'Customize this supplied starter. Supply build_args as an array; keep the default output path unless revising all downstream paths. Read actual checks and preview before reporting completion. Preserve starter attribution.',
                                'completion_criteria': ['Build and file checks succeed.', 'Browser preview opens without errors.', 'Report saved output and distinguish the authored starter from your changes.']}}}


def load_script(filename):
    spec = importlib.util.spec_from_file_location('orbit_example_' + filename[:-3], SOURCE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_settings():
    from pandora.config import DEFAULTS
    # Built-in defaults only. This provider avoids inspection of cached model paths.
    return dict(DEFAULTS, agent_provider='ollama', agent_model='user-selected-local-model',
                agent_context=65536, agent_qwen4_mtp=False)


def fixture_transport(files):
    """Return a local-only inventory/staging pair with canonical sandbox names."""
    def inventory(memory, *, paths, **kwargs):
        rows = []
        for relative, source in files.items():
            path = '/' + relative
            if not any(path == root or path.startswith(root.rstrip('/') + '/') for root in paths):
                continue
            data = source.read_bytes()
            rows.append({'id': 'vm:' + relative, 'name': path, 'relative': relative, 'path': path,
                         'area': 'vm', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                         'mode': 0o644, 'session_id': SESSION, 'default_selected': True})
        for root in paths:
            if not any(row['path'] == root or row['path'].startswith(root.rstrip('/') + '/') for row in rows):
                raise ValueError('Demo has an undeclared/missing dependency: ' + root)
        return {'files': rows, 'session_id': SESSION}

    def stage(memory, rows, destination, **kwargs):
        staged = []
        for row in rows:
            target = Path(destination) / row['relative']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(files[row['relative']], target)
            staged.append(dict(row, source_path=str(target)))
        return staged
    return inventory, stage


def build(destination=DESTINATION):
    from pandora.memory import MemoryStore
    from pandora import harness_packages, project_examples, project_example_files
    from pandora.project_example_archive import inspect_archive
    from pandora.harness_runtime_manifest import runtime_tuning_manifest
    from pandora.harness_bindings import validate_run_inputs
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='pandora-orbit-example-') as temporary, ExitStack() as stack:
        root = Path(temporary)
        output = root / 'built'
        load_script('build.py').build(output)
        verification = load_script('verify.py').verify(output)
        files = {SANDBOX_SOURCE.lstrip('/') + '/' + name: SOURCE / name for name in SOURCE_FILES}
        files.update({SANDBOX_OUTPUT.lstrip('/') + '/' + path.name: path for path in output.iterdir() if path.is_file()})
        inventory, stage = fixture_transport(files)
        stack.enter_context(patch.object(project_example_files, 'inventory_workspace', inventory))
        stack.enter_context(patch.object(project_example_files, 'stage_workspace_files', stage))
        # Do not discover active profile prompt overrides or environment knobs.
        stack.enter_context(patch.object(harness_packages, '_templates', lambda: {}))
        stack.enter_context(patch('pandora.harness_runtime_manifest.runtime_tuning_manifest',
                                 lambda settings: runtime_tuning_manifest(settings, env={})))
        memory = MemoryStore(root / 'source/memory.kuzu', owned_data_root=root / 'source', buffer_pool_mib=64, ram_mode=False)
        target = MemoryStore(root / 'target/memory.kuzu', owned_data_root=root / 'target', buffer_pool_mib=64, ram_mode=False)
        stack.callback(memory.close)
        stack.callback(target.close)
        settings = fixture_settings()
        definition = workflow()
        memory.save_harness_workflow(definition)
        validate_run_inputs(definition['graph'], {'build_args': []})
        validate_run_inputs(definition['graph'], {'build_args': ['--palette', 'ember', '--title', 'Ember Atlas']})
        prompt = (SOURCE / 'START.txt').read_text(encoding='utf-8').strip()
        memory.save_work_item({'id': PROJECT_ID, 'title': 'Orbit Garden starter', 'goal': prompt, 'workflow_id': WORKFLOW_ID})
        packet = project_examples.export_inventory(memory, settings, PROJECT_ID)
        if packet['problems']:
            raise ValueError(packet['problems'])
        candidate = root / 'orbit-garden.pandora-project.zip'
        receipt = project_examples.export_example(memory, settings, candidate,
            project_id=PROJECT_ID, expected_snapshot=packet['snapshot'], name='Orbit Garden · offline creative starter',
            start_prompt=prompt, definition_ids=['workflow:' + WORKFLOW_ID],
            file_ids=[row['id'] for row in packet['files']], reviewed=True, reviewed_inventory=packet)
        archive = inspect_archive(candidate)
        preview = project_examples.preview_import(target, settings, candidate)
        if not preview['can_import']:
            raise ValueError(preview.get('warnings'))
        if len(preview['definitions']) != 1 or preview['definitions'][0]['id'] != 'workflow:' + WORKFLOW_ID:
            raise ValueError('Starter unexpectedly contains unrelated definitions or settings.')
        # A temporary DB's host path must never become public package metadata.
        encoded = json.dumps(archive['manifest'], ensure_ascii=False)
        if str(root) in encoded or str(ROOT) in encoded:
            raise ValueError('Package leaked a build-machine path.')
        shutil.copyfile(candidate, destination)
        return {'path': str(destination), 'bytes': destination.stat().st_size,
                'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
                'files': len(archive['manifest']['files']), 'workflow_id': WORKFLOW_ID,
                'archive_valid': True, 'import_preview_valid': True,
                'source_and_output_checks': verification, 'model_run': False, 'live_profile_touched': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    print(json.dumps(build(parser.parse_args().output), indent=2))
