"""Resolve pinned official Orca profile inheritance, preserving every source hash."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath

RUNTIME = Path('/opt/pandora-slicer')
KINDS = {'machine', 'filament', 'process'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class ProfileLibrary:
    def __init__(self, root=None):
        self.root = Path(root or RUNTIME / 'profiles').resolve()
        self.rows = {}
        self.names = {}
        for path in sorted(self.root.rglob('*.json')):
            relative = path.relative_to(self.root).as_posix()
            parts = PurePosixPath(relative).parts
            if len(parts) < 3 or parts[1] not in KINDS:
                continue
            value = json.loads(path.read_text('utf-8-sig'))
            if value.get('type') not in KINDS or not value.get('name'):
                continue
            self.rows[relative] = value
            self.names.setdefault((parts[0], value['type'], value['name']), []).append(relative)

    def _reference(self, parent, name):
        vendor, kind = PurePosixPath(parent).parts[:2]
        candidates = self.names.get((vendor, kind, name), [])
        if not candidates:
            candidates = [key for (v, k, n), keys in self.names.items()
                          if k == kind and n == name for key in keys]
        if len(candidates) != 1:
            raise ValueError(f'Profile inheritance is missing or ambiguous: {name}')
        return candidates[0]

    def resolve(self, identifier, kind=None, stack=()):
        if identifier not in self.rows:
            raise ValueError('Select an exact profile ID returned by slicer_profiles')
        if identifier in stack or len(stack) > 32:
            raise ValueError('Cyclic or excessive profile inheritance')
        value = self.rows[identifier]
        if kind is not None and value['type'] != kind:
            raise ValueError(f'Expected {kind} profile')
        merged, sources = {}, []
        references = []
        if value.get('inherits'):
            references.append(value['inherits'])
        included = value.get('include', [])
        references.extend([included] if isinstance(included, str) else included)
        for name in references:
            resolved, provenance = self.resolve(self._reference(identifier, name), value['type'], (*stack, identifier))
            merged.update(resolved)
            sources.extend(provenance)
        merged.update(value)
        merged['inherits'] = ''
        merged.pop('include', None)
        path = self.root / identifier
        sources.append({'id': identifier, 'sha256': sha256(path)})
        return merged, list({item['id']: item for item in sources}.values())

    def list(self, *, kind=None, query='', machine=None, offset=0, limit=30):
        if kind is not None and kind not in KINDS:
            raise ValueError('Unknown profile kind')
        machine_name = None
        if machine:
            machine_value, _ = self.resolve(machine, 'machine')
            machine_name = machine_value['name']
        rows = []
        for identifier, raw in self.rows.items():
            if raw.get('instantiation') not in ('true', True) or (kind and raw['type'] != kind):
                continue
            if query.casefold() not in (identifier + ' ' + raw['name']).casefold():
                continue
            value = None
            if machine_name:
                try:
                    value, _ = self.resolve(identifier)
                except ValueError:
                    continue
                if raw['type'] != 'machine' and machine_name not in value.get('compatible_printers', []):
                    continue
            row = {'id': identifier, 'name': raw['name'], 'kind': raw['type'], 'vendor': identifier.split('/')[0]}
            if value or raw['type'] == 'machine':
                value = value or raw
                row.update({key: value[key] for key in ('nozzle_diameter', 'printer_model', 'filament_type', 'filament_vendor') if key in value})
            rows.append(row)
        end = min(len(rows), offset + limit)
        return {'profiles': rows[offset:end], 'total': len(rows), 'offset': offset,
                'next_offset': end if end < len(rows) else None,
                'compatibility_filter': 'explicit compatible_printers membership' if machine else None,
                'note': 'Pinned slicer presets, not proof of installed nozzle, filament inventory or calibrated results.'}

    def selected(self, params):
        values, sources = {}, {}
        for kind in ('machine', 'filament', 'process'):
            identifier = params[kind + '_profile']
            value, provenance = self.resolve(identifier, kind)
            if value.get('instantiation') not in ('true', True):
                raise ValueError('An inheritance base cannot be selected as a runnable profile')
            values[kind], sources[kind] = value, provenance
        machine = values['machine']
        nozzles = machine.get('nozzle_diameter', [])
        if len(nozzles) != 1:
            raise ValueError('This slicing workflow currently supports one nozzle/extruder')
        nozzle = float(nozzles[0])
        if 'nozzle_mm' not in params or abs(float(params['nozzle_mm']) - nozzle) > 1e-7:
            raise ValueError('Explicit nozzle_mm must match the selected machine profile')
        for kind in ('filament', 'process'):
            compatible = values[kind].get('compatible_printers', [])
            if machine['name'] not in compatible:
                raise ValueError(f'{kind} profile does not explicitly list the exact machine/nozzle; choose a compatible preset')
        return values, sources
