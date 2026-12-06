"""Native CadQuery/OCCT solid modeling and verified CAD delivery in the configured local VM.

Use run_python. The operator installs dependencies read-only; scripts retain the
full cadquery API. All construction lengths here are millimeters. STEP preserves
the solid geometry; editable feature parameters remain in the Python source.
"""
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import re
import shutil

import cadquery as cq
from print_workshop import check_print_envelope

_OUTPUT_ROOT = Path('/data')


def output(name):
    root = _OUTPUT_ROOT.resolve()
    path = (root/name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Choose an artifact path inside /data')
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def shape(model):
    if isinstance(model, cq.Workplane):
        values = model.vals()
        if not values or any(not isinstance(value, cq.Shape) for value in values):
            raise ValueError('Workplane must contain CAD shapes')
        return values[0] if len(values) == 1 else cq.Compound.makeCompound(values)
    if not isinstance(model, cq.Shape):
        raise TypeError('Expected a CadQuery Workplane or Shape')
    return model


def inspect(model):
    item = shape(model)
    solids = item.Solids()
    if not solids:
        return {'valid': False, 'solids': 0, 'error': 'No solid geometry; a sketch, wire or open shell is not a CAD solid'}
    bbox = item.BoundingBox()
    return {'valid': bool(item.isValid() and all(s.isValid() for s in solids)),
            'solids': len(solids), 'faces': len(item.Faces()), 'edges': len(item.Edges()),
            'dimensions_mm': [bbox.xlen, bbox.ylen, bbox.zlen],
            'bounds_mm': {'min': [bbox.xmin, bbox.ymin, bbox.zmin], 'max': [bbox.xmax, bbox.ymax, bbox.zmax]},
            'volume_mm3': item.Volume(), 'surface_area_mm2': item.Area()}


def report(model, expected_dimensions=None, expected_volume=None, expected_solids=None, margin_mm=None):
    """Measure a Workplane/Shape and return a dictionary; does not export files.

    expected_dimensions is (x, y, z) in mm; expected_volume is in mm3.
    expected_solids is an integer count. The result includes ok/errors,
    dimensions_mm, volume_mm3, solids and print_envelope. Geometric validity
    and an envelope fit do not prove physical fit, strength or print success.
    """
    result = inspect(model)
    errors = []
    if not result['valid']:
        errors.append(result.get('error', 'OCCT solid validity check failed'))
    if result['solids']:
        values = [*result['dimensions_mm'], result['volume_mm3'], result['surface_area_mm2']]
        if any(not math.isfinite(value) or value <= 0 for value in values):
            errors.append('Non-finite or non-positive dimensions, volume or area')
        if expected_dimensions is not None and (len(expected_dimensions) != 3 or
                any(not math.isclose(a, b, abs_tol=1e-5, rel_tol=1e-7) for a, b in zip(result['dimensions_mm'], expected_dimensions))):
            errors.append('Measured dimensions do not match the design requirement')
        if expected_volume is not None and not math.isclose(result['volume_mm3'], expected_volume, abs_tol=1e-5, rel_tol=1e-7):
            errors.append('Measured solid volume does not match the analytic requirement')
        result['print_envelope'] = check_print_envelope(result['dimensions_mm'], margin_mm=margin_mm)
    if expected_solids is not None and result['solids'] != expected_solids:
        errors.append(f'Expected {expected_solids} solids, found {result["solids"]}')
    result.update(ok=not errors, errors=errors, representation='OCCT boundary-representation solid',
                  cadquery=cq.__version__, physical_print_verified=False,
                  limits='Geometric validity and dimensional fit do not prove minimum wall thickness, fit, strength, supports or successful printing.')
    return result


def split_grid(model, maximum_mm=None, margin_mm=None):
    """Actually cut a large solid into printable bounding boxes, retaining assembly coordinates.

    This creates flat mating faces, not calibrated joints/fasteners. Model those
    explicitly for the assembly and check them again. No material is removed at
    the mathematical seams; the sum of returned volumes must match the source.
    """
    item = shape(model)
    measured = report(item, margin_mm=margin_mm)
    if not measured['ok']:
        raise ValueError('; '.join(measured['errors']))
    maximum = maximum_mm or measured['print_envelope']['planning_usable_mm']
    if len(maximum) != 3 or any(not math.isfinite(v) or v <= 0 for v in maximum):
        raise ValueError('Maximum part bounds need three positive millimeter lengths')
    dimensions = measured['dimensions_mm']
    minimum = measured['bounds_mm']['min']
    counts = [max(1, math.ceil(length/limit)) for length, limit in zip(dimensions, maximum)]
    step = [length/count for length, count in zip(dimensions, counts)]
    parts = {}
    for indices in itertools.product(*(range(count) for count in counts)):
        origin = [low+index*size for low, index, size in zip(minimum, indices, step)]
        cutter = cq.Solid.makeBox(*step, cq.Vector(*origin))
        cut = item.intersect(cutter)
        if cut.Solids() and cut.Volume() > 1e-8:
            name = 'part_'+'_'.join(f'{index+1:02}' for index in indices)
            parts[name] = cut
    if not math.isclose(sum(part.Volume() for part in parts.values()), item.Volume(), rel_tol=1e-6, abs_tol=1e-5):
        raise ValueError('Split pieces do not preserve the source volume; inspect the Boolean cuts')
    return parts


def _hash(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bundle(directory, model, source=None, parts=None, expected_dimensions=None,
           expected_volume=None, margin_mm=None, mesh_tolerance_mm=.05):
    """Export an existing Workplane/Shape to a directory beneath /data.

    Writes true STEP, STL, SVG, checks.json and local index.html. Optional
    source is a saved Python path copied as design.py. Optional parts maps
    names to shapes; expected_dimensions is (x, y, z) in mm and
    expected_volume is in mm3. Returns a report dictionary with ok, parts,
    artifacts (paths/bytes/SHA256), envelope and STEP re-import checks.
    Raises on invalid geometry or failed measurement/STEP roundtrip checks.
    Does not design geometry or establish physical printability.
    """
    result = report(model, expected_dimensions, expected_volume, margin_mm=margin_mm)
    if not result['ok']:
        Path(output(f'{directory}/checks.json')).write_text(json.dumps(result, indent=2), 'utf8')
        raise ValueError('; '.join(result['errors']))
    parts = {'part': model} if parts is None else dict(parts)
    if not parts:
        raise ValueError('At least one named part is required')
    artifacts, component_reports = [], {}
    for name, part in parts.items():
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name):
            raise ValueError('Part names need simple letters, numbers, underscore or hyphen')
        checked = report(part, margin_mm=margin_mm)
        if not checked['ok']:
            raise ValueError(f'{name}: '+ '; '.join(checked['errors']))
        component_reports[name] = checked
        step_path, stl_path = output(f'{directory}/{name}.step'), output(f'{directory}/{name}.stl')
        cq.exporters.export(shape(part), step_path, exportType='STEP')
        cq.exporters.export(shape(part), stl_path, exportType='STL', tolerance=mesh_tolerance_mm, angularTolerance=.1)
        imported = cq.importers.importStep(step_path)
        roundtrip = report(imported, checked['dimensions_mm'], checked['volume_mm3'], checked['solids'], margin_mm)
        checked['step_roundtrip'] = roundtrip
        if not roundtrip['ok']:
            raise ValueError(f'{name}: exported STEP did not preserve valid solids/dimensions/volume')
        artifacts.extend([step_path, stl_path])
    svg_path = output(f'{directory}/preview.svg')
    cq.exporters.export(shape(model), svg_path, exportType='SVG', opt={
        'width': 1100, 'height': 760, 'projectionDir': (1, -1.6, 1.15),
        'showHidden': False, 'strokeWidth': .8, 'strokeColor': (35, 75, 83)})
    artifacts.append(svg_path)
    for filename in ('harley_cad.py', 'print_workshop.py'):
        source_path, destination = Path(__file__).with_name(filename), Path(output(f'{directory}/{filename}'))
        if source_path.resolve() != destination.resolve():
            shutil.copyfile(source_path, destination)
        artifacts.append(str(destination))
    if source:
        destination = Path(output(f'{directory}/design.py'))
        if Path(source).resolve() != destination.resolve():
            shutil.copyfile(source, destination)
        artifacts.append(str(destination))
    result['parts'] = component_reports
    result['all_parts_fit_axis_aligned'] = all(row['print_envelope']['fits_axis_aligned'] for row in component_reports.values())
    result['assembly_notes'] = 'Part coordinates preserve assembly placement. Grid splits have flat seams; design joinery, clearances and fasteners before physical assembly.'
    result['editable_parameters'] = 'Python source; STEP preserves the native solid geometry but not the construction feature history.'
    result['mesh_tolerance_mm'] = mesh_tolerance_mm
    links = ''.join(f'<li><a href="{html.escape(Path(path).name)}">{html.escape(Path(path).name)}</a></li>' for path in artifacts)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Parametric CAD study</title><style>body{max-width:1100px;margin:auto;padding:36px;background:#edf0e8;'
            'color:#193c42;font:17px/1.6 system-ui}h1{font:52px Georgia,serif}img{width:100%;background:white}'
            'a{color:#205f6c}ul{columns:2}p{max-width:850px}</style><h1>Parametric CAD study</h1>'
            '<p>Native solid geometry with measured dimensions and a verified STEP round trip.</p>'
            '<img src="preview.svg" alt="Projected CAD geometry"><ul>'+links+
            '<li><a href="checks.json">Geometry and print-envelope checks</a></li></ul>'
            f'<p>Per-part dimensional envelope: {"fits an axis-aligned orientation" if result["all_parts_fit_axis_aligned"] else "split or orientation review required"}.</p>'
            '<p>STEP contains a boundary-representation solid. Edit construction parameters in Python. '
            'STL is a mesh with millimeter coordinates. These checks do not certify fit, strength or printability. '
            'Confirm supports, brim and tolerances in the slicer and a physical prototype. Split parts need designed joinery.</p></html>')
    page_path = output(f'{directory}/index.html')
    Path(page_path).write_text(page, 'utf8')
    artifacts.append(page_path)
    result['artifacts'] = [{'path': Path(path).relative_to(_OUTPUT_ROOT.resolve()).as_posix(),
                            'bytes': Path(path).stat().st_size, 'sha256': _hash(path)} for path in artifacts]
    Path(output(f'{directory}/checks.json')).write_text(json.dumps(result, indent=2), 'utf8')
    print('HARLEY_CAD_REPORT '+json.dumps(result, separators=(',', ':')))
    return result


def recipe_source(width=80, depth=50, thickness=8, hole_diameter=6, edge=10, corner_radius=3, directory='mounting_plate'):
    parameters = dict(width=width, depth=depth, thickness=thickness, hole_diameter=hole_diameter,
                      edge=edge, corner_radius=corner_radius, directory=directory)
    return '''import math
import cadquery as cq
import harley_cad as h
P = '''+repr(parameters)+'''
w,d,t,hole,edge,r=(P[k] for k in ('width','depth','thickness','hole_diameter','edge','corner_radius'))
if min(w,d,t,hole)>0 and hole/2<edge and 2*edge+hole<min(w,d) and 0<=r<min(edge-hole/2,t):
    part=cq.Workplane('XY').box(w,d,t,centered=(True,True,False))
else:
    raise ValueError('Dimensions, hole spacing or corner radius do not fit')
if r:
    part=part.edges('|Z').fillet(r)
centers=[(x*(w/2-edge),y*(d/2-edge)) for x in (-1,1) for y in (-1,1)]
part=part.faces('>Z').workplane().pushPoints(centers).hole(hole)
expected=(w*d-(4-math.pi)*r*r-4*math.pi*(hole/2)**2)*t
h.bundle(P['directory'],part,source=__file__,expected_dimensions=(w,d,t),expected_volume=expected)
'''


def recipe(**parameters):
    source = recipe_source(**parameters)
    path = output(f'{parameters.get("directory", "mounting_plate")}/design.py')
    Path(path).write_text(source, 'utf8')
    exec(compile(source, path, 'exec'), {'__name__': '__main__', '__file__': path})
    return json.loads(Path(path).with_name('checks.json').read_text('utf8'))
