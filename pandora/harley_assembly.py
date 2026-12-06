"""Build and export real multi-part CadQuery assemblies from declared instances.

Run in the CAD sandbox. Part shapes use local millimeter coordinates. This helper
does not select product geometry, materials or calibrated manufacturing allowances.
"""
import csv
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import shutil

import cadquery as cq
import harley_cad as cad
from assembly_design import inspect_plan


def place(shape, instance, *, exploded=False):
    """Copy/transform geometry: extrinsic X, Y, Z rotations, then translation."""
    result = cad.shape(shape)
    for axis, angle in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), instance['rotation_deg']):
        if angle:
            result = result.rotate((0, 0, 0), axis, angle)
    position = instance['position_mm']
    if exploded:
        position = [a+b for a, b in zip(position, instance['explode_mm'])]
    return result.translate(tuple(position))


def bundle(directory, parts, plan, *, source=None, mesh_tolerance_mm=.05, overlap_tolerance_mm3=1e-6):
    """Export actual parts/assembly, BOM, exploded SVG and checks beneath /data.

    Assembly STEP contains positioned separate solids. Per-part STEP/STL retain
    local coordinates for printing. The plan JSON preserves identities/transforms.
    Both declaration and actual geometry failures raise after saving checks.json.
    """
    checked = inspect_plan(plan)
    plan = checked['plan']
    if set(parts) != {row['id'] for row in plan['parts']}:
        raise ValueError('Supply exactly one real shape for each declared part ID.')
    if 'assembly' in parts:
        raise ValueError('The part ID assembly is reserved for the composed STEP file.')
    # OCCT meshing/export caches can otherwise change caller-owned BRep bounds.
    # Work with independent topology for both placement and per-part exports.
    parts = {name: cad.shape(part).copy() for name, part in parts.items()}
    if not isinstance(overlap_tolerance_mm3, (int, float)) or isinstance(overlap_tolerance_mm3, bool) or not 0 <= overlap_tolerance_mm3 <= .01:
        raise ValueError('Numerical overlap tolerance must be finite and between 0 and .01 mm3.')
    # Validate the complete shape set before any export replaces an older file.
    measured = {name: cad.report(shape) for name, shape in parts.items()}
    failures = [name+': invalid solid geometry' for name, report in measured.items() if not report['ok']]
    failures.extend(row['id']+': declared tolerance stack fails' for row in checked['declared_dimension_checks'] if not row['passed'])
    for row in plan['parts']:
        if row['process'] == 'fdm' and not measured[row['id']].get('print_envelope', {}).get('fits_axis_aligned'):
            failures.append(row['id']+': does not fit the configured FDM build envelope')
    if failures:
        checked.update(passed=False, errors=failures, part_geometry=measured)
        Path(cad.output(f'{directory}/checks.json')).write_text(json.dumps(checked, indent=2), 'utf8')
        raise ValueError('; '.join(failures))
    instances = {row['id']: place(parts[row['part']], row) for row in plan['instances']}
    allowed, separations = {}, {}
    for row in plan['interfaces']:
        pair = tuple(sorted(row['instances']))
        allowed[pair] = max(allowed.get(pair, 0), row['allowed_overlap_mm3'])
        if 'max_separation_mm' in row:
            separations[pair] = min(separations.get(pair, float('inf')), row['max_separation_mm'])
    overlaps = []
    for a, b in itertools.combinations(instances, 2):
        volume = instances[a].intersect(instances[b]).Volume()
        distance = instances[a].distance(instances[b])
        pair = tuple(sorted((a, b)))
        permitted, separation = allowed.get(pair, 0), separations.get(pair)
        overlaps.append({'instances': [a, b], 'intersection_mm3': volume, 'allowed_overlap_mm3': permitted,
                         'minimum_distance_mm': distance, 'max_separation_mm': separation,
                         'passed': volume <= permitted+overlap_tolerance_mm3 and (separation is None or distance <= separation+1e-7)})
    if any(not row['passed'] for row in overlaps):
        checked.update(passed=False, errors=['Unexpected component intersections or separation'], part_geometry=measured, intersections=overlaps)
        Path(cad.output(f'{directory}/checks.json')).write_text(json.dumps(checked, indent=2), 'utf8')
        raise ValueError('Unexpected component intersections or separation; inspect placements and interfaces.')
    assembly = cq.Compound.makeCompound(list(instances.values()))
    # Existing helper performs each real STEP roundtrip and emits local previews.
    with redirect_stdout(io.StringIO()):
        exported = cad.bundle(directory, assembly, source=source, parts=parts, mesh_tolerance_mm=mesh_tolerance_mm)
    path = Path(cad.output(f'{directory}/assembly.step'))
    cq.exporters.export(assembly, str(path), exportType='STEP')
    assembled = cad.inspect(assembly)
    roundtrip = cad.report(cq.importers.importStep(str(path)), expected_dimensions=assembled['dimensions_mm'],
                          expected_volume=assembled['volume_mm3'], expected_solids=assembled['solids'])
    if not roundtrip['ok']:
        raise ValueError('Assembly STEP roundtrip failed.')
    exploded = cq.Compound.makeCompound([place(parts[row['part']], row, exploded=True) for row in plan['instances']])
    exploded_path = Path(cad.output(f'{directory}/exploded.svg'))
    cq.exporters.export(exploded, str(exploded_path), exportType='SVG', opt={'width': 1100, 'height': 760, 'projectionDir': (1, -1.6, 1.15), 'showHidden': False})
    plan_path = Path(cad.output(f'{directory}/assembly.json'))
    plan_path.write_text(json.dumps(plan, indent=2), 'utf8')
    bom_path = Path(cad.output(f'{directory}/bom.csv'))
    with bom_path.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'quantity', 'material', 'process', 'notes'])
        writer.writeheader()
        writer.writerows({**row, 'notes': row.get('notes', '')} for row in plan['parts'])
    instructions = [plan['name'], 'Units: mm; component placements are in assembly.json.', '']
    for number, step in enumerate(plan['steps'], 1):
        instructions.extend([f'{number}. {step["instruction"]}', '   Install: '+', '.join(step['install']), '   Connect: '+', '.join(step['connect'])])
    instructions.extend(['', 'Physical prototype checks still required:', *('- '+text for text in plan['physical_tests'])])
    instruction_path = Path(cad.output(f'{directory}/assembly.txt'))
    instruction_path.write_text('\n'.join(instructions)+'\n', 'utf8')
    extra = [path, exploded_path, plan_path, bom_path, instruction_path]
    for module in ('harley_assembly.py', 'assembly_design.py'):
        target = Path(cad.output(f'{directory}/{module}'))
        original = Path(__file__).with_name(module)
        if target.resolve() != original.resolve():
            shutil.copyfile(original, target)
        extra.append(target)
    exported['artifacts'].extend({'path': str(p.relative_to(cad._OUTPUT_ROOT.resolve())).replace('\\', '/'),
                                 'bytes': p.stat().st_size, 'sha256': cad._hash(p)} for p in extra)
    exported.update(assembly=checked, assembly_geometry=assembled, assembly_step_roundtrip=roundtrip,
                    intersections=overlaps, allowed_overlap_is_declared=True, physical_assembly_verified=False,
                    assembly_scope='Actual component solids, transforms, intersection volumes, whole-part minimum distances and STEP roundtrips checked. '
                    'Interfaces and tolerances are declared dimensions, not extracted feature measurements. '
                    'Resin/purchased component manufacturing, insertion paths, joint strength and physical fit remain unverified.')
    Path(cad.output(f'{directory}/checks.json')).write_text(json.dumps(exported, indent=2), 'utf8')
    print('HARLEY_ASSEMBLY_REPORT '+json.dumps(exported, separators=(',', ':')))
    return exported
