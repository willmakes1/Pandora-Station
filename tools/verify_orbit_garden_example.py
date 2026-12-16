"""Verify the authored starter using real imports and isolated temporary storage.

Only the sandbox file transport is emulated. This checks archive integrity,
definition compatibility, inert import and exact restored bytes; it does not
claim to exercise a real VM, run the workflow or load an AI model.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from unittest.mock import patch
import uuid
import zipfile

from build_orbit_garden_example import DESTINATION, WORKFLOW_ID, fixture_settings


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def _inside(root, relative):
    parts = PurePosixPath(relative).parts
    require(bool(parts) and not PurePosixPath(relative).is_absolute()
            and all(part not in ('', '.', '..') for part in parts), 'Unsafe fixture path')
    target = root.joinpath(*parts).resolve()
    require(target.is_relative_to(root.resolve()), 'Fixture path escaped its temporary root')
    return target


class FileTransport:
    """Map sandbox absolute paths to files beneath one disposable directory."""

    def __init__(self, root):
        self.root = root.resolve()
        self.calls = []

    def install(self, memory, root, rows, *, identifier, **kwargs):
        require(str(uuid.UUID(identifier)) == identifier, 'Invalid import identifier')
        self.calls.append('install')
        location = '/data/project-examples/' + identifier
        paths = {}
        for row in rows:
            target = _inside(self.root, location.lstrip('/') + '/' + row['relative'])
            source = Path(row['source_path'])
            require(source.resolve().is_relative_to(Path(root).resolve()), 'Source escaped staged package')
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists(), 'Isolated package unexpectedly already exists')
            shutil.copyfile(source, target)
            paths[row['relative']] = location + '/' + row['relative']
        return {'ok': True, 'files': len(rows), 'executed': False, 'root': location, 'paths': paths}

    def restore(self, memory, root, rows, imported_root, **kwargs):
        require(imported_root.startswith('/data/project-examples/'), 'Missing isolated import root')
        self.calls.append('restore')
        restored, paths = [], {}
        for row in rows:
            name = row['archive_path']
            if not name.startswith(('files/vm/work/', 'files/vm/data/')):
                continue
            relative = name.removeprefix('files/vm/')
            target = _inside(self.root, relative)
            source = Path(row['source_path'])
            require(source.resolve().is_relative_to(Path(root).resolve()), 'Source escaped staged package')
            data = source.read_bytes()
            require(len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'],
                    'Staged dependency checksum mismatch')
            if target.exists():
                require(target.read_bytes() == data, 'Conflicting dependency must not be overwritten')
                status = 'identical'
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                status = 'created'
            path = '/' + relative
            restored.append({'path': path, 'status': status})
            paths[path] = path
        return {'ok': True, 'files': len(restored), 'executed': False, 'restored': restored, 'paths': paths}


def verify(path=DESTINATION):
    from pandora.memory import MemoryStore
    from pandora import harness_packages, project_examples, project_example_files
    from pandora.harness_runtime_manifest import runtime_tuning_manifest

    path = Path(path).resolve()
    with tempfile.TemporaryDirectory(prefix='pandora-orbit-import-check-') as temporary, ExitStack() as stack:
        root = Path(temporary)
        transport = FileTransport(root / 'sandbox')
        stack.enter_context(patch.object(project_example_files, 'install_workspace_files', transport.install))
        stack.enter_context(patch.object(project_example_files, 'restore_workspace_paths', transport.restore))
        stack.enter_context(patch.object(harness_packages, '_templates', lambda: {}))
        stack.enter_context(patch('pandora.harness_runtime_manifest.runtime_tuning_manifest',
                                 lambda settings: runtime_tuning_manifest(settings, env={})))
        memory = MemoryStore(root / 'target/memory.kuzu', owned_data_root=root / 'target',
                             buffer_pool_mib=64, ram_mode=False)
        stack.callback(memory.close)
        settings = fixture_settings()
        initial_settings = deepcopy(settings)
        preview = project_examples.preview_import(memory, settings, path)
        require(preview['can_import'], 'Import preview rejected the starter: ' + repr(preview['warnings']))
        require([row['id'] for row in preview['definitions']] == ['workflow:' + WORKFLOW_ID],
                'Unexpected definitions or settings in starter')
        receipt = project_examples.import_example(memory, settings, path,
            expected_package_sha256=preview['package_sha256'], expected_snapshot=preview['snapshot'], reviewed=True)
        require(receipt['status'] == 'imported', 'Import failed: ' + repr(receipt.get('errors')))
        require(receipt['executed'] is False and receipt['settings_applied'] is False,
                'Import must remain inert')
        require(settings == initial_settings and not receipt['policy_changes'] and not receipt['template_changes'],
                'Import changed unrelated settings')
        require(not memory.current_agenda()['text'] and not memory.harness_records('tasks')
                and not memory.harness_records('runs') and not memory.list_activities(),
                'Import created work or started an agenda')
        workflow = memory.harness_records('workflows', ident=WORKFLOW_ID)[0]
        require(workflow['origin'] == 'imported' and workflow['managed_by'] == 'user',
                'Workflow ownership or provenance was not preserved')
        require(transport.calls == ['install', 'restore'], 'Unexpected transport calls')
        expected_dependencies = 0
        with zipfile.ZipFile(path) as archive:
            for row in preview['files']:
                expected = archive.read(row['archive_path'])
                staged = Path(receipt['folder']) / row['archive_path']
                isolated = _inside(transport.root, receipt['workspace']['root'].lstrip('/') + '/'
                                   + row['archive_path'].removeprefix('files/'))
                require(staged.read_bytes() == expected and isolated.read_bytes() == expected,
                        'Imported bytes differ from archive: ' + row['archive_path'])
                if row['archive_path'].startswith(('files/vm/work/', 'files/vm/data/')):
                    restored = _inside(transport.root, row['archive_path'].removeprefix('files/vm/'))
                    require(restored.read_bytes() == expected, 'Original-path dependency changed')
                    expected_dependencies += 1
            copied_manifest = _inside(transport.root, receipt['workspace']['root'].lstrip('/') + '/manifest.json')
            require(json.loads(copied_manifest.read_text('utf-8')) == json.loads(archive.read('manifest.json')),
                    'Manifest inventory was altered')
        require(json.loads((Path(receipt['folder']) / 'import-receipt.json').read_text('utf-8')) == receipt,
                'Saved import receipt differs from result')

        # A changed same-ID local workflow must be rejected before any file writes.
        memory.save_harness_workflow({'id': WORKFLOW_ID, 'title': 'Existing locally edited workflow'},
                                     expected_revision=workflow['revision'], source='user')
        local = memory.harness_records('workflows', ident=WORKFLOW_ID)[0]
        conflict = project_examples.preview_import(memory, settings, path)
        require(conflict['can_import'] and 'workflow:' + WORKFLOW_ID in conflict['conflicts'], 'Conflicting workflow was not offered for explicit review')
        calls_before = list(transport.calls)
        folders_before = sorted(p.name for p in (root / 'target/project_examples').iterdir())
        try:
            project_examples.import_example(memory, settings, path,
                expected_package_sha256=conflict['package_sha256'], expected_snapshot=conflict['snapshot'], reviewed=True)
        except ValueError as exc:
            require('Resolve the conflict' in str(exc), 'Conflict failed for an unexpected reason')
        else:
            raise AssertionError('Conflicting import should fail')
        require(transport.calls == calls_before, 'Conflicting import wrote workspace files')
        require(sorted(p.name for p in (root / 'target/project_examples').iterdir()) == folders_before,
                'Conflicting import staged another project')
        require(memory.harness_records('workflows', ident=WORKFLOW_ID)[0] == local,
                'Conflicting import overwrote local workflow')
        return {'status': 'passed', 'archive_sha256': preview['package_sha256'],
                'package_files_verified': len(preview['files']), 'sandbox_paths_verified': expected_dependencies,
                'definitions_imported': len(receipt['imported']), 'workflow_managed_by': 'user',
                'agenda_started': False, 'code_executed': False, 'settings_changed': False,
                'same_id_conflict_rejected_before_writes': True,
                'transport': 'temporary local filesystem; real VM not tested'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', nargs='?', type=Path, default=DESTINATION)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
