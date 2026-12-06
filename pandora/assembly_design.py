"""Declarative assembly checks; declared dimensions are never measured geometry."""
from collections import Counter
from copy import deepcopy
import math
import re


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]{0,79}', value):
        raise ValueError('Assembly IDs use 1–80 letters, numbers, underscores or hyphens, starting with a letter.')
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or '\x00' in value:
        raise ValueError(name + ' must be nonempty text.')
    return value


def _number(value, name, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(name + ' must be a finite number.')
    if minimum is not None and value < minimum:
        raise ValueError(name + ' is below its allowed minimum.')
    return float(value)


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(name + ' needs three numbers.')
    return [_number(v, name) for v in value]


def _rows(value, required, optional=()):
    if not isinstance(value, list):
        raise ValueError('Assembly collections must be lists.')
    seen = set()
    for row in value:
        if not isinstance(row, dict) or not set(required) <= set(row) <= set(required) | set(optional):
            raise ValueError('Assembly record fields do not match its documented contract.')
        name = _identifier(row['id'])
        if name in seen:
            raise ValueError('Duplicate assembly record ID: ' + name)
        seen.add(name)
    return value


def validate_plan(value):
    """Return a normalized plan; reject inconsistent BOM, references and order.

    Units are millimeters and rotations are extrinsic X then Y then Z degrees.
    Clearance ranges describe total linear/diametral gaps, not per-side gaps.
    """
    required = {'name', 'parts', 'instances', 'interfaces', 'steps'}
    if not isinstance(value, dict) or not required <= set(value) <= required | {'physical_tests'}:
        raise ValueError('Assembly plan needs name, parts, instances, interfaces and steps.')
    plan = deepcopy(value)
    _identifier(plan['name'])
    parts = _rows(plan['parts'], ('id', 'material', 'process', 'quantity'), ('notes',))
    if not parts:
        raise ValueError('Assembly needs at least one part definition.')
    for part in parts:
        _text(part['material'], 'Material')
        if not isinstance(part['process'], str) or part['process'] not in {'fdm', 'resin', 'purchased'}:
            raise ValueError('Part process must be fdm, resin or purchased.')
        if type(part['quantity']) is not int or part['quantity'] < 1:
            raise ValueError('Part quantity must be a positive integer.')
        if 'notes' in part:
            _text(part['notes'], 'Part notes')
    by_part = {p['id']: p for p in parts}
    instances = _rows(plan['instances'], ('id', 'part', 'position_mm'), ('rotation_deg', 'explode_mm'))
    for instance in instances:
        if not isinstance(instance['part'], str) or instance['part'] not in by_part:
            raise ValueError('Instance names an undefined part.')
        instance['position_mm'] = _vector(instance['position_mm'], 'position_mm')
        for name in ('rotation_deg', 'explode_mm'):
            instance[name] = _vector(instance.get(name, [0, 0, 0]), name)
    quantities = Counter(i['part'] for i in instances)
    if quantities != Counter({p['id']: p['quantity'] for p in parts}):
        raise ValueError('BOM quantities must exactly match named component instances.')
    by_instance = {i['id']: i for i in instances}
    interfaces = _rows(plan['interfaces'], ('id', 'instances', 'method'),
        ('male_mm', 'female_mm', 'male_tolerance_mm', 'female_tolerance_mm', 'clearance_range_mm', 'allowed_overlap_mm3', 'max_separation_mm', 'notes'))
    dimensional = {'male_mm', 'female_mm', 'male_tolerance_mm', 'female_tolerance_mm', 'clearance_range_mm'}
    for interface in interfaces:
        pair = interface['instances']
        if (not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(i, str) or i not in by_instance for i in pair)
                or pair[0] == pair[1]):
            raise ValueError('Each interface connects two distinct observed instance IDs.')
        if not isinstance(interface['method'], str) or interface['method'] not in {'clearance_fit', 'interference_fit', 'fastener', 'adhesive', 'contact'}:
            raise ValueError('Unknown assembly joining method.')
        supplied = dimensional & interface.keys()
        if (supplied and supplied != dimensional) or (interface['method'] in {'clearance_fit', 'interference_fit'} and supplied != dimensional):
            raise ValueError('Dimensional interfaces require both nominal sizes, both tolerances and clearance_range_mm.')
        if supplied:
            for size in ('male', 'female'):
                nominal = _number(interface[size+'_mm'], size+'_mm', minimum=0)
                tolerance = _number(interface[size+'_tolerance_mm'], size+'_tolerance_mm', minimum=0)
                if nominal <= tolerance:
                    raise ValueError('Nominal interface dimensions must exceed their tolerance.')
                interface[size+'_mm'], interface[size+'_tolerance_mm'] = nominal, tolerance
            allowed = interface['clearance_range_mm']
            if not isinstance(allowed, (list, tuple)) or len(allowed) != 2:
                raise ValueError('clearance_range_mm needs minimum and maximum total gap.')
            allowed = [_number(x, 'clearance_range_mm') for x in allowed]
            if allowed[0] > allowed[1]:
                raise ValueError('Clearance minimum exceeds maximum.')
            if interface['method'] == 'clearance_fit' and allowed[0] < 0:
                raise ValueError('A clearance fit cannot require negative clearance.')
            if interface['method'] == 'interference_fit' and allowed[1] > 0:
                raise ValueError('An interference fit cannot require positive clearance.')
            interface['clearance_range_mm'] = allowed
        interface['allowed_overlap_mm3'] = _number(interface.get('allowed_overlap_mm3', 0), 'allowed_overlap_mm3', minimum=0)
        if 'max_separation_mm' in interface:
            interface['max_separation_mm'] = _number(interface['max_separation_mm'], 'max_separation_mm', minimum=0)
        if 'notes' in interface:
            _text(interface['notes'], 'Interface notes')
    by_interface = {i['id']: i for i in interfaces}
    steps = _rows(plan['steps'], ('id', 'instruction', 'install', 'connect'))
    installed, connected = set(), set()
    for step in steps:
        _text(step['instruction'], 'Assembly instruction')
        for field, available in (('install', by_instance), ('connect', by_interface)):
            ids = step[field]
            if (not isinstance(ids, list) or any(not isinstance(i, str) or i not in available for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError('Assembly step refers to duplicate or undefined '+field+' IDs.')
        if installed & set(step['install']) or connected & set(step['connect']):
            raise ValueError('Each instance is installed and each interface connected exactly once.')
        installed.update(step['install'])
        for identity in step['connect']:
            if not set(by_interface[identity]['instances']) <= installed:
                raise ValueError('Install both components before connecting their interface.')
        connected.update(step['connect'])
    if installed != by_instance.keys() or connected != by_interface.keys():
        raise ValueError('Assembly steps must install every instance and connect every declared interface.')
    physical = plan.setdefault('physical_tests', [])
    if not isinstance(physical, list):
        raise ValueError('physical_tests must be a list of intended checks, never completed evidence.')
    for test in physical:
        _text(test, 'Physical test plan')
    return plan


def inspect_plan(value):
    """Check declared tolerance stacks; these are not measured feature dimensions."""
    plan = validate_plan(value)
    checks = []
    for row in plan['interfaces']:
        if 'male_mm' not in row:
            continue
        nominal = row['female_mm'] - row['male_mm']
        uncertainty = row['female_tolerance_mm'] + row['male_tolerance_mm']
        worst = [nominal-uncertainty, nominal+uncertainty]
        limits = row['clearance_range_mm']
        checks.append({'id': row['id'], 'nominal_gap_mm': nominal, 'worst_case_gap_mm': worst,
                       'required_gap_mm': limits, 'passed': worst[0] >= limits[0]-1e-9 and worst[1] <= limits[1]+1e-9})
    return {'plan': plan, 'declared_dimension_checks': checks, 'passed': all(c['passed'] for c in checks),
            'bom': deepcopy(plan['parts']), 'instances': len(plan['instances']), 'steps': len(plan['steps']),
            'interface_dimensions_measured': False, 'physical_assembly_verified': False,
            'limits': 'Checks declaration consistency, component counts, assembly order and arithmetic tolerance bounds. '
                      'Does not establish actual mating geometry, insertion paths, material properties, physical fit or strength.'}
