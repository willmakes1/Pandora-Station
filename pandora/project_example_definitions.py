"""Explicitly reviewed definitions for complete project examples.

Unlike a public Harness-only package, project contents are not privacy-scanned.
Canonical schemas, capability compatibility, conflicts and execution boundaries
still apply. Reviewed copies remap only validated IDs/pinned references; source
text, arbitrary code and file payloads are never rewritten.
"""
from copy import deepcopy
import hashlib
import json

from . import harness_packages as harness

FORMAT = 'pandora-project-definitions'
VERSION = 1
NOTICE = ('Selected content is unchanged and is not scanned for private data. '
          'Review before sharing. Imports never execute code or grant permissions; '
          'new skills start disabled and existing definitions are not overwritten. '
          'Reviewed copies may remap definition IDs and typed skill references; original source hashes are retained.')


def inventory(memory, settings):
    value = harness.inventory(memory, settings, scan_content=False)
    value['warnings'] = [NOTICE]
    return value


def build_package(memory, settings, selection, *, expected_snapshot, reviewed=False, minimum_context=None):
    if reviewed is not True:
        raise ValueError('Review the selected project definitions before exporting.')
    current = inventory(memory, settings)
    if current['snapshot'] != expected_snapshot:
        raise ValueError('The selected definitions changed; refresh the preview.')
    chosen = harness._selected(current['items'], selection)
    if any(not row['eligible'] for row in chosen):
        raise ValueError('A selected definition has an incompatible source template.')
    entries = [{key: deepcopy(row[key]) for key in
        ('id', 'kind', 'name', 'source_revision', 'content_sha256', 'value')} for row in chosen]
    templates = harness._templates()
    for entry in entries:
        harness._validate_entry(entry, settings, templates, scan_content=False)
    requirements = harness._requirements(entries)
    if minimum_context is not None:
        if type(minimum_context) is not int or not 1024 <= minimum_context <= 262144:
            raise ValueError('Minimum context must be 1024–262144 tokens.')
        requirements['minimum_context'] = minimum_context
    from . import __version__
    from .harness_runtime_manifest import runtime_tuning_manifest
    package = {'format': FORMAT, 'format_version': VERSION, 'host_version': __version__,
        'requirements': requirements, 'items': entries,
        'runtime_tuning': runtime_tuning_manifest(settings), 'notice': NOTICE}
    package['content_sha256'] = harness._hash(package)
    return package


def _checked(package):
    expected = {'format', 'format_version', 'host_version', 'requirements', 'items', 'notice', 'runtime_tuning', 'content_sha256'}
    if (not isinstance(package, dict) or set(package) != expected or package.get('format') != FORMAT
            or type(package.get('format_version')) is not int or package['format_version'] != VERSION):
        raise ValueError('Unsupported project definition package.')
    if (not isinstance(package['items'], list) or not isinstance(package['requirements'], dict)
            or not isinstance(package['host_version'], str) or not isinstance(package['runtime_tuning'], dict)
            or not isinstance(package['notice'], str)):
        raise ValueError('Malformed project definition metadata.')
    digest = harness._hash({k: v for k, v in package.items() if k != 'content_sha256'})
    if package['content_sha256'] != digest:
        raise ValueError('Project definitions changed since export.')
    return hashlib.sha256(harness._json(package).encode('utf8')).hexdigest()


def preview_import(memory, settings, package):
    digest = _checked(package)
    preview = harness._preview_package(memory, settings, package, digest, scan_content=False)
    preview['warnings'] = [NOTICE, *preview['context']['warnings']]
    # A project bundle defaults to its complete definition set. Conflicts must
    # be explicitly resolved/deselected, not dropped by a Harness-only default.
    preview['default_selection'] = [row['id'] for row in preview['items'] if row['status'] != 'incompatible']
    return preview


def import_package(memory, settings, package, *, expected_snapshot, expected_package_sha256,
                   reviewed=False, selected_ids=None, conflict_choices=None):
    if reviewed is not True:
        raise ValueError('Review project definitions and proposed changes before importing.')
    with memory._operation():
        preview = preview_import(memory, settings, package)
        if preview['snapshot'] != expected_snapshot or preview['package_sha256'] != expected_package_sha256:
            raise ValueError('The package or local harness changed; review it again.')
        if not preview['can_import']:
            raise ValueError('Project definition compatibility checks failed.')
        return harness._apply_import_selection(memory, settings, preview, selected_ids, conflict_choices, scan_content=False)
