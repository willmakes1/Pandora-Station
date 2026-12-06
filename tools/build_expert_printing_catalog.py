"""Build a reproducible, coverage-selected catalog from pinned Orca profiles.

Reads local source JSON only. Never opens Kuzu, fetches models or runs G-code.
The selected presets are evidence of slicer recommendations, not measurements.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pandora.expert_library import import_library, validate_package

COMMIT = '40c05129f566f3aef354ef4f9a6b3761fc678365'
TAG = 'v2.5.3'
ARCHIVE_SHA256 = 'e4e0d4701ef2cdbeca1a03140bb5b58fcc3c2b5161eb4304a6cea123f60b64c3'
RETRIEVED = '2026-12-02'
PRINTERS = {
    'BBL': ['Bambu Lab A1', 'Bambu Lab A1 mini', 'Bambu Lab P1P', 'Bambu Lab P1S', 'Bambu Lab X1 Carbon', 'Bambu Lab X1E'],
    'Prusa': ['Prusa MK4S', 'Prusa MK4', 'Prusa MK3S', 'Prusa MINI', 'Prusa XL', 'Prusa CORE One'],
    'Creality': ['Creality Ender-3 V2', 'Creality Ender-3 S1', 'Creality Ender-3 V3 SE', 'Creality Ender-3 V3 KE', 'Creality K1', 'Creality K1 Max', 'Creality K1C'],
    'Elegoo': ['Elegoo Neptune 3 Pro', 'Elegoo Neptune 4', 'Elegoo Neptune 4 Pro', 'Elegoo Centauri Carbon'],
    'Anycubic': ['Anycubic Kobra 2', 'Anycubic Kobra 3'],
    'Qidi': ['Qidi Q1 Pro'],
}
FILAMENTS = {
    'Bambu': ['Bambu ' + name for name in ['ABS', 'ABS-GF', 'ASA', 'ASA-Aero', 'ASA-CF', 'PA-CF', 'PA6-CF', 'PA6-GF', 'PAHT-CF', 'PC', 'PC FR', 'PET-CF', 'PETG Basic', 'PETG HF', 'PETG-CF', 'PLA Aero', 'PLA Basic', 'PLA Matte', 'PLA Tough+', 'PLA-CF', 'PPA-CF', 'PVA', 'Support For PLA-PETG', 'TPU 85A', 'TPU 95A', 'TPU for AMS']],
    'Polymaker': ['Fiberon PA12-CF', 'Fiberon PA6-CF', 'Fiberon PA6-GF', 'Fiberon PA612-CF', 'Fiberon PET-CF', 'Fiberon PETG-ESD', 'Fiberon PETG-rCF', 'Panchroma CoPE', 'Panchroma PLA', 'Panchroma PLA Matte', 'Panchroma PLA Silk', 'Panchroma PLA Glow', 'PolyLite ABS', 'PolyLite ASA', 'PolyLite PETG', 'PolyLite PLA', 'PolyLite PLA Pro', 'Polymaker HT-PLA', 'Polymaker HT-PLA-GF', 'PolyTerra PLA'],
    'Elegoo': ['Elegoo ' + name for name in ['ABS', 'ASA', 'ASA-CF', 'PAHT-CF', 'PC', 'PC-FR', 'PET-CF', 'PETG', 'PETG HF', 'PETG PRO', 'PETG-CF', 'PETG-GF', 'PLA', 'PLA PRO', 'PLA-CF', 'PLA+', 'Rapid PETG', 'Rapid PLA+', 'Rapid TPU 95A', 'TPU 95A']],
    'Overture': ['Overture ' + name for name in ['ABS Basic', 'Air PLA', 'ASA', 'Easy PLA', 'Matte PLA', 'PLA', 'PLA Pro', 'Silk PLA', 'Super PLA+', 'TPU']],
    'eSUN': ['eSUN ' + name for name in ['ePLA-LW', 'PETG', 'PLA-Basic', 'PLA-Marble', 'PLA-Matte', 'PLA+']],
    'SUNLU': ['SUNLU ' + name for name in ['Marble PLA', 'PETG', 'PLA Matte', 'PLA+', 'PLA+ 2.0', 'Silk PLA+', 'Wood PLA']],
    '3D-Fuel': ['3D-Fuel ' + name for name in ['PET CF', 'Pro PCTG', 'Pro PCTG ESD', 'Pro PCTG-CF', 'Pro PCTG-GF', 'Pro PETG', 'Pro PETG Refuel', 'Standard PLA', 'Standard PLA Refuel', 'Tough Pro PLA', 'Tough Pro Refuel']],
}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def slug(value):
    text = re.sub('[^a-z0-9]+', '-', value.casefold()).strip('-')
    return text[:52] + '-' + hashlib.sha256(value.encode()).hexdigest()[:8]


class Profiles:
    def __init__(self, root):
        self.root = Path(root)
        self.index = None
        if self.root.is_file():
            self.index = json.loads(self.root.read_text('utf-8-sig'))
            self.root = self.root.parent / 'source-profiles'
        self.scopes = {}
        self.raw = {}

    def scope(self, vendor, kind):
        key = (vendor, kind)
        if key not in self.scopes:
            records = {}
            entries = ((self.root / name, base64.b64decode(raw)) for name, raw in self.index.items()
                       if name.startswith(vendor + '/' + kind + '/')) if self.index is not None else (
                       (path, path.read_bytes()) for path in sorted((self.root / vendor / kind).rglob('*.json')))
            for path, raw in entries:
                try:
                    value = json.loads(raw.decode('utf-8-sig'))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(value, dict) or not value.get('name'): continue
                name = value['name']
                if name in records and records[name][1] != value:
                    raise ValueError('Conflicting profile names within vendor: ' + name)
                records[name] = (path, value)
                self.raw[path] = raw
            self.scopes[key] = records
        return self.scopes[key]

    def resolve(self, vendor, kind, name, active=()):
        if name in active: raise ValueError('Profile inheritance cycle: ' + name)
        scope = self.scope(vendor, kind)
        if name not in scope: raise ValueError(f'Missing {vendor}/{kind} parent: {name}')
        path, value = scope[name]
        parent = value.get('inherits')
        resolved, chain, includes = self.resolve(vendor, kind, parent, active + (name,)) if parent else ({}, [], [])
        resolved = dict(resolved, **value)
        chain = chain + [path]
        # Retain include templates separately. Do not claim custom G-code has
        # executed or flatten its template substitutions into hardware limits.
        for include in value.get('include', []):
            if include not in scope: raise ValueError('Missing include template: ' + include)
            target = scope[include][0]
            if target not in includes: includes = includes + [target]
        return resolved, chain, includes

    def source(self, path):
        relative = path.relative_to(self.root).as_posix()
        raw = self.raw[path]
        return {'id': 'src-' + hashlib.sha256(relative.encode()).hexdigest()[:20],
                'title': relative, 'kind': 'code', 'publisher': 'OrcaSlicer project profile contributors',
                'url': f'https://github.com/OrcaSlicer/OrcaSlicer/blob/{COMMIT}/resources/profiles/' + quote(relative, safe='/'),
                'retrieved_at': RETRIEVED, 'locator': f'{TAG}; commit {COMMIT}; resources/profiles/{relative}',
                'sha256': hashlib.sha256(raw).hexdigest(), 'excerpt': raw.decode('utf-8-sig')}


def build(root):
    profiles = Profiles(root)
    assert sum(map(len, PRINTERS.values())) == 26
    assert sum(map(len, FILAMENTS.values())) == 100
    packages = []
    for category, selections in [('printers', PRINTERS), ('filaments', FILAMENTS)]:
        sources = {}; cards = []
        for brand, names in selections.items():
            vendor, kind = (brand, 'machine') if category == 'printers' else ('OrcaFilamentLibrary', 'filament')
            scope = profiles.scope(vendor, kind)
            for name in names:
                if category == 'printers':
                    choices = [candidate for candidate in (name + ' 0.4 nozzle', name + ' (0.4 nozzle)') if candidate in scope]
                    if len(choices) != 1: raise ValueError('Ambiguous/missing 0.4 mm profile for ' + name)
                    selected = choices[0]
                else:
                    selected = name + ' @System'
                    if selected not in scope:
                        matches = [candidate for candidate, (path, _) in scope.items()
                                   if candidate.casefold() == selected.casefold() or path.stem.casefold() == selected.casefold()]
                        if len(matches) != 1: raise ValueError('Ambiguous/missing product-line profile: ' + selected)
                        selected = matches[0]
                resolved, chain, includes = profiles.resolve(vendor, kind, selected)
                source_ids = []
                for path in list(dict.fromkeys(chain + includes)):
                    source = profiles.source(path)
                    sources[source['id']] = source
                    source_ids.append(source['id'])
                if len(source_ids) > 64: raise ValueError('Too many cited source files for ' + name)
                material = resolved.get('filament_type', []) if category == 'filaments' else []
                if not isinstance(material, list): material = [str(material)]
                applicability = {'catalog_type': category[:-1], 'brand': brand,
                    'profile_name': selected, 'source_tag': TAG, 'source_commit': COMMIT,
                    'scope': 'OrcaSlicer profile recommendations; not manufacturer specifications or independently measured properties',
                    'selection': 'coverage-based, not a sales/popularity ranking',
                    'formulation_identity': 'named branded product line; distinct chemistry is not asserted'}
                if category == 'printers': applicability['nozzle_variant_mm'] = 0.4
                else: applicability['material_families'] = material
                body = {'meaning': applicability['scope'], 'selection_method': applicability['selection'],
                        'original_profile_source_id': source_ids[len(chain)-1],
                        'inheritance_chain_base_to_leaf': [p.relative_to(profiles.root).as_posix() for p in chain],
                        'resolved_inheritance': resolved,
                        'include_template_sources': [profiles.source(p)['id'] for p in includes],
                        'resolution_notes': 'Parent JSON objects are merged base-to-leaf. Includes and G-code are retained as separate source files; template execution, conditional expressions, calibration and physical capabilities have not been validated.',
                        'hardware_limits_and_measured_properties': 'Not established by this preset. Verify the actual printer, installed nozzle, material manufacturer TDS and an observed calibration before use.'}
                if category == 'printers':
                    headline = {k: resolved[k] for k in ('printer_model', 'printer_structure', 'printable_area', 'printable_height', 'nozzle_diameter', 'nozzle_type', 'gcode_flavor') if k in resolved}
                else:
                    headline = {k: resolved[k] for k in ('filament_vendor', 'filament_type', 'filament_diameter', 'nozzle_temperature', 'nozzle_temperature_initial_layer', 'hot_plate_temp', 'filament_max_volumetric_speed', 'filament_density') if k in resolved}
                summary = f'{name}: pinned {TAG} {"0.4 mm printer" if category == "printers" else "branded material"} preset. These are slicer recommendations, not validated hardware limits or measured material properties. ' + json.dumps(headline, separators=(',', ':'))
                if len(summary) > 1600: summary = summary[:1550] + ' Full inherited settings are in the card.'
                cards.append({'id': slug(name), 'title': name, 'kind': 'specification', 'domains': ['3d_printing'],
                              'tags': [category[:-1], 'OrcaSlicer', brand, *material], 'summary': summary,
                              'content': dump(body), 'source_ids': source_ids, 'status': 'sourced', 'applicability': applicability})
        package = {'schema_version': 1, 'library': {'id': 'orca-' + category, 'name': 'Printer presets' if category == 'printers' else 'Branded filament presets',
                   'description': f'Coverage-selected {len(cards)} distinct {category} from OrcaSlicer {TAG} commit {COMMIT}. Not a sales ranking. Profile recommendations are not manufacturer hardware specifications or measured material TDS values. Original source JSON, inheritance and include source references are retained.',
                   'domains': ['3d_printing']}, 'sources': list(sources.values()), 'cards': cards, 'evidence': []}
        packages.append(validate_package(package, actor='user'))
    return packages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--install-data', type=Path)
    args = parser.parse_args()
    packages = build(args.profiles)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'source_commit': COMMIT, 'tag': TAG, 'provided_source_archive_sha256': ARCHIVE_SHA256,
              'retrieved_at': RETRIEVED, 'selection': 'intentional brand/material coverage; no popularity/sales claim',
              'packages': []}
    for package in packages:
        path = args.output / (package['library']['id'] + '.json')
        path.write_text(dump(package) + '\n', encoding='utf8')
        row = {'id': package['library']['id'], 'cards': len(package['cards']), 'sources': len(package['sources']),
               'brands': dict(Counter(c['applicability']['brand'] for c in package['cards'])),
               'package_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size,
               'max_source_chars': max(len(s['excerpt']) for s in package['sources']),
               'max_card_chars': max(len(c['content']) for c in package['cards'])}
        if args.install_data:
            row['import'] = import_library(package, data_root=args.install_data, actor='user')
        report['packages'].append(row)
    (args.output / 'catalog-build-report.json').write_text(dump(report) + '\n', encoding='utf8')
    print(dump(report))


if __name__ == '__main__':
    main()
