"""Inspectable geometry and whole-cell fabrication helpers for Blender.

Distances use scene coordinate units; reports include metres per coordinate unit.
Repeated objects share mesh data until explicitly exported/edited. No helper welds,
unions, clips or repairs a supplied cell, and no synthetic cell substitutes for an
operator's missing asset. Geometry evidence never certifies a physical joint.
"""
from array import array
import hashlib
import json
import math
import uuid

import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

SELECTION_KEY = 'pandora_selections'
CELL_KEY = 'pandora_cell'
PHYSICAL_LIMIT = ('Wire, fused, interlocking and heat-welded joints require a physical coupon with the '
                  'actual material, tool, temperature and process. Iron compatibility, strength, '
                  'flexibility, skin safety and durability are unverified.')


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e9:
        raise ValueError('Expected a finite number within +/-1e9.')
    return value


def vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('Expected three coordinates.')
    return Vector(tuple(finite(v) for v in value))


def geometry_hash(obj):
    """Hash editable mesh coordinates/topology or all curve control data."""
    if obj.type == 'MESH':
        data = obj.data
        coords = array('f', [0.]) * (len(data.vertices) * 3)
        data.vertices.foreach_get('co', coords)
        corners = array('i', [0]) * len(data.loops)
        data.loops.foreach_get('vertex_index', corners)
        sizes = array('i', [0]) * len(data.polygons)
        data.polygons.foreach_get('loop_total', sizes)
        edges = array('i', [0]) * (len(data.edges) * 2)
        data.edges.foreach_get('vertices', edges)
        digest = hashlib.sha256(coords.tobytes())
        digest.update(corners.tobytes()); digest.update(sizes.tobytes()); digest.update(edges.tobytes())
        return digest.hexdigest()
    if obj.type in {'CURVE', 'SURFACE'}:
        return hashlib.sha256(json.dumps(curve_description(obj, include_points=True),
            sort_keys=True, allow_nan=False).encode()).hexdigest()
    raise ValueError('Expected editable mesh or curve geometry.')


def curve_description(obj, include_points=False, offset=0, limit=32):
    rows = []
    count = 0
    points = []
    for si, spline in enumerate(obj.data.splines):
        controls = spline.bezier_points if spline.type == 'BEZIER' else spline.points
        rows.append({'index': si, 'type': spline.type, 'points': len(controls),
                     'closed': spline.use_cyclic_u, 'resolution': spline.resolution_u,
                     'order_u': spline.order_u, 'order_v': spline.order_v})
        for pi, point in enumerate(controls):
            if include_points or offset <= count < offset + limit:
                row = {'spline_index': si, 'index': pi, 'co': list(point.co),
                       'radius': point.radius, 'tilt': point.tilt}
                if spline.type == 'BEZIER':
                    row.update(handle_left=list(point.handle_left), handle_right=list(point.handle_right),
                        handle_left_type=point.handle_left_type, handle_right_type=point.handle_right_type)
                points.append(row)
            count += 1
    return {'dimensions': obj.data.dimensions, 'bevel_depth': obj.data.bevel_depth,
            'resolution': obj.data.resolution_u, 'splines': rows, 'control_count': count,
            'points': points, 'point_offset': offset,
            'next_point_offset': offset + len(points) if not include_points and offset + len(points) < count else None}


def edit_curve_points(obj, expected_geometry_sha256, points):
    if obj.type not in {'CURVE', 'SURFACE'} or geometry_hash(obj) != expected_geometry_sha256:
        raise ValueError('Curve geometry changed; inspect this revision before editing controls.')
    if obj.data.shape_keys is not None:
        raise ValueError('Shape-key curves require coordinated explicit Python edits.')
    if not isinstance(points, list) or not 1 <= len(points) <= 256:
        raise ValueError('Supply 1..256 explicit control edits.')
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    seen = set()
    for row in points:
        required = {'spline_index', 'index'}
        allowed = required | {'co', 'radius', 'tilt', 'handle_left', 'handle_right', 'handle_left_type', 'handle_right_type'}
        if not isinstance(row, dict) or not required < set(row) <= allowed:
            raise ValueError('A curve edit needs a spline/index and explicit point or handle fields.')
        si, pi = row['spline_index'], row['index']
        if type(si) is not int or not 0 <= si < len(obj.data.splines):
            raise ValueError('Unknown spline index.')
        spline = obj.data.splines[si]
        controls = spline.bezier_points if spline.type == 'BEZIER' else spline.points
        if type(pi) is not int or not 0 <= pi < len(controls) or (si, pi) in seen:
            raise ValueError('Unknown or duplicate curve control index.')
        seen.add((si, pi)); point = controls[pi]
        for side in ('left', 'right'):
            field = 'handle_' + side + '_type'
            if field in row:
                if spline.type != 'BEZIER' or row[field] not in {'FREE', 'VECTOR', 'ALIGNED', 'AUTO'}:
                    raise ValueError('Unsupported Bezier handle type.')
                setattr(point, field, row[field])
        if 'co' in row:
            expected = 3 if spline.type == 'BEZIER' else 4
            if not isinstance(row['co'], list) or len(row['co']) != expected:
                raise ValueError('Bezier coordinates need XYZ; NURBS/POLY controls need XYZW.')
            point.co = [finite(v) for v in row['co']]
        for field in ('radius', 'tilt'):
            if field in row:
                value = finite(row[field])
                if field == 'radius' and value < 0:
                    raise ValueError('Control radius cannot be negative.')
                setattr(point, field, value)
        for side in ('left', 'right'):
            field = 'handle_' + side
            if field in row:
                if spline.type != 'BEZIER' or getattr(point, field + '_type') not in {'FREE', 'ALIGNED'}:
                    raise ValueError('Explicit handles need FREE or ALIGNED mode in the same edit or saved curve.')
                setattr(point, field, vector(row[field]))
    obj.data.update_tag()
    return geometry_hash(obj) != expected_geometry_sha256


def selections(obj):
    raw = obj.get(SELECTION_KEY, '{}')
    if not isinstance(raw, str) or len(raw) > 262144:
        raise ValueError('Invalid stored selections.')
    value = json.loads(raw)
    if not isinstance(value, dict) or len(value) > 32:
        raise ValueError('Invalid stored selections.')
    return value


def selection_summary(obj):
    current = geometry_hash(obj)
    return [{'name': name, 'domain': row['domain'], 'count': len(row['indices']),
             'geometry_sha256': row['geometry_sha256'], 'stale': row['geometry_sha256'] != current}
            for name, row in selections(obj).items()]


def resolve_selection(obj, selector):
    """Resolve explicit indices, local/world bounds, face normals or boundary edges."""
    if obj.type != 'MESH' or not isinstance(selector, dict):
        raise ValueError('Selections need mesh geometry and an explicit selector.')
    domain, mode = selector.get('domain'), selector.get('mode')
    if domain not in {'VERT', 'EDGE', 'FACE'}:
        raise ValueError('Selection domain is VERT, EDGE or FACE.')
    source = {'VERT': obj.data.vertices, 'EDGE': obj.data.edges, 'FACE': obj.data.polygons}[domain]
    common = {'domain', 'mode', 'expected_count'}
    modes = {'indices': {'indices'}, 'bounds': {'minimum', 'maximum', 'space'},
             'normal': {'direction', 'minimum_dot', 'space'}, 'boundary': set()}
    if mode not in modes or not common - {'expected_count'} <= set(selector) or set(selector) - common != modes[mode]:
        raise ValueError('Unsupported selector fields.')
    if mode == 'indices':
        result = selector['indices']
        if not isinstance(result, list) or any(type(i) is not int or not 0 <= i < len(source) for i in result):
            raise ValueError('Selection contains an invalid element index.')
        if len(set(result)) != len(result):
            raise ValueError('Selection indices must be unique.')
    elif mode == 'boundary':
        if domain != 'EDGE':
            raise ValueError('Boundary selection uses EDGE domain.')
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data); bm.edges.ensure_lookup_table(); bm.edges.index_update()
            result = [edge.index for edge in bm.edges if edge.is_boundary]
        finally:
            bm.free()
    else:
        space = selector['space']
        if space not in {'LOCAL', 'WORLD'}:
            raise ValueError('Specify LOCAL or WORLD coordinates.')
        if mode == 'bounds':
            low, high = vector(selector['minimum']), vector(selector['maximum'])
            if any(a > b for a, b in zip(low, high)):
                raise ValueError('Selection bounds are reversed.')
            result = []
            for item in source:
                coords = ([item.co] if domain == 'VERT' else [obj.data.vertices[i].co for i in item.vertices])
                coords = [obj.matrix_world @ co if space == 'WORLD' else co for co in coords]
                # Whole elements must lie inside; no accidental partly selected face.
                if all(all(low[i] <= co[i] <= high[i] for i in range(3)) for co in coords):
                    result.append(item.index)
        else:
            if domain != 'FACE':
                raise ValueError('Normal selection uses FACE domain.')
            direction = vector(selector['direction'])
            threshold = finite(selector['minimum_dot'])
            if direction.length < 1e-9 or not -1 <= threshold <= 1:
                raise ValueError('Normal direction must be nonzero and minimum_dot within -1..1.')
            direction.normalize()
            normal_matrix = obj.matrix_world.to_3x3().inverted().transposed()
            result = [face.index for face in source if
                      (normal_matrix @ face.normal if space == 'WORLD' else face.normal).normalized().dot(direction) >= threshold]
    if not 1 <= len(result) <= 8192:
        raise ValueError('Selection must contain 1..8192 elements; narrow it explicitly.')
    expected = selector.get('expected_count')
    if expected is not None and (type(expected) is not int or expected != len(result)):
        raise ValueError(f'Selection matched {len(result)} elements instead of expected_count={expected}.')
    return {'domain': domain, 'indices': sorted(result), 'geometry_sha256': geometry_hash(obj)}


def save_selection(obj, name, selector, expected_geometry_sha256):
    if not isinstance(name, str) or not 1 <= len(name) <= 80 or any(ord(c) < 32 for c in name):
        raise ValueError('Selection name must be printable text up to80 characters.')
    if geometry_hash(obj) != expected_geometry_sha256:
        raise ValueError('Selection geometry changed; inspect the current revision.')
    rows = selections(obj); selected = resolve_selection(obj, selector)
    if rows.get(name) == selected:
        return False
    rows[name] = selected
    if len(rows) > 32:
        raise ValueError('At most 32 named selections per object.')
    obj[SELECTION_KEY] = json.dumps(rows, sort_keys=True, allow_nan=False)
    return True


def topology_edit(obj, selection, expected_geometry_sha256, action, options):
    if obj.type != 'MESH' or obj.data.shape_keys is not None:
        raise ValueError('Topology edits require a static mesh without shape keys.')
    if geometry_hash(obj) != expected_geometry_sha256:
        raise ValueError('Geometry changed; inspect and select the current revision.')
    row = selections(obj).get(selection)
    if not row or row['geometry_sha256'] != expected_geometry_sha256:
        raise ValueError('Named selection is missing or stale; regenerate it on this geometry.')
    contracts = {'translate': ('VERT', {'offset'}), 'extrude_faces': ('FACE', {'offset'}),
                 'inset_faces': ('FACE', {'thickness', 'depth'}), 'delete_faces': ('FACE', set()),
                 'subdivide_edges': ('EDGE', {'cuts'}), 'bevel_edges': ('EDGE', {'width', 'segments'}),
                 'merge_vertices': ('VERT', {'distance'})}
    if action not in contracts or row['domain'] != contracts[action][0] or not isinstance(options, dict) or set(options) != contracts[action][1]:
        raise ValueError('Topology operation does not match its selection domain/options.')
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        seq = {'VERT': bm.verts, 'EDGE': bm.edges, 'FACE': bm.faces}[row['domain']]
        seq.ensure_lookup_table()
        elements = [seq[i] for i in row['indices']]
        if action == 'translate':
            bmesh.ops.translate(bm, verts=elements, vec=vector(options['offset']))
        elif action == 'extrude_faces':
            offset = vector(options['offset'])
            if offset.length < 1e-9:
                raise ValueError('Extrusion offset must be nonzero.')
            result = bmesh.ops.extrude_face_region(bm, geom=elements, use_keep_orig=False)
            bmesh.ops.translate(bm, verts=[v for v in result['geom'] if isinstance(v, bmesh.types.BMVert)], vec=offset)
        elif action == 'inset_faces':
            thickness, depth = finite(options['thickness']), finite(options['depth'])
            if thickness <= 0:
                raise ValueError('Inset thickness must be positive.')
            bmesh.ops.inset_region(bm, faces=elements, thickness=thickness, depth=depth, use_even_offset=True)
        elif action == 'delete_faces':
            bmesh.ops.delete(bm, geom=elements, context='FACES')
        elif action == 'subdivide_edges':
            cuts = options['cuts']
            if type(cuts) is not int or not 1 <= cuts <= 32:
                raise ValueError('Subdivide cuts must be1..32.')
            bmesh.ops.subdivide_edges(bm, edges=elements, cuts=cuts, use_grid_fill=True)
        elif action == 'bevel_edges':
            width, segments = finite(options['width']), options['segments']
            if width <= 0 or type(segments) is not int or not 1 <= segments <= 16:
                raise ValueError('Bevel needs positive width and1..16 segments.')
            bmesh.ops.bevel(bm, geom=elements, offset=width, segments=segments, affect='EDGES', clamp_overlap=True)
        else:
            distance = finite(options['distance'])
            if distance <= 0:
                raise ValueError('Merge distance must be positive.')
            bmesh.ops.remove_doubles(bm, verts=elements, dist=distance)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data); obj.data.update()
    finally:
        bm.free()
    return geometry_hash(obj) != expected_geometry_sha256


def _instance_mesh(source):
    """Freeze evaluated modifiers/shape keys once; static sources stay data-linked."""
    if source.modifiers or source.data.shape_keys is not None:
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(source.evaluated_get(graph), depsgraph=graph)
    return source.data


def _copy_instance(source, name, matrix, mesh_data=None):
    obj = source.copy()  # linked mesh data, independent object and modifier stack
    obj.name = name
    if mesh_data is not None:
        obj.data = mesh_data
        obj.modifiers.clear()
    obj.animation_data_clear()
    obj.constraints.clear()
    for key in ('pandora_object_id', SELECTION_KEY):
        if key in obj:
            del obj[key]
    obj.parent = None
    obj.matrix_world = matrix
    bpy.context.collection.objects.link(obj)
    return obj


def pattern(source, mode, count, *, step=(0, 0, 0), axis=(0, 0, 1), origin=(0, 0, 0), angle=360, name='Pattern'):
    """Create count-1 linked copies; source is the first member. Angle is degrees.

    Radial patterns divide the requested total angle into count equal steps.
    No join/union occurs. Returned objects include the original first member.
    """
    if source.type != 'MESH' or type(count) is not int or not 2 <= count <= 512:
        raise ValueError('Pattern requires a mesh and count2..512.')
    if mode not in {'LINEAR', 'RADIAL'}:
        raise ValueError('Pattern mode is LINEAR or RADIAL.')
    step, axis, origin = vector(step), vector(axis), vector(origin)
    angle = finite(angle)
    if mode == 'LINEAR' and step.length < 1e-9 or mode == 'RADIAL' and (axis.length < 1e-9 or not angle):
        raise ValueError('Pattern displacement/rotation must be nonzero.')
    result = [source]
    data = _instance_mesh(source)
    for i in range(1, count):
        transform = (Matrix.Translation(step * i) if mode == 'LINEAR' else
                     Matrix.Translation(origin) @ Matrix.Rotation(math.radians(angle) * i / count, 4, axis) @ Matrix.Translation(-origin))
        result.append(_copy_instance(source, f'{name}_{i:04d}', transform @ source.matrix_world, data))
    return result


def repeat_cell(cell, counts, basis_u, basis_v, *, stagger=0, name='Cell', interfaces=None):
    """Repeat an actual supplied cell as linked mesh instances on a two-vector lattice.

    counts=(columns,rows), basis vectors and stagger are explicit scene units.
    interfaces is optional authored metadata {name: local XYZ}; it does not prove
    mechanical connectivity. The source remains unchanged and is not in the result.
    """
    if cell.type != 'MESH' or not cell.data.vertices or not cell.data.polygons:
        raise ValueError('Supply the actual cell mesh; no placeholder geometry is generated.')
    if not isinstance(counts, (list, tuple)) or len(counts) != 2 or any(type(n) is not int or not 1 <= n <= 4096 for n in counts) or math.prod(counts) > 4096:
        raise ValueError('counts needs two positive integers, at most4096 cells total.')
    u, v = vector(basis_u), vector(basis_v)
    if u.cross(v).length <= 1e-9:
        raise ValueError('Lattice basis vectors must be independent.')
    stagger = finite(stagger)
    interfaces = interfaces or {}
    if not isinstance(interfaces, dict) or len(interfaces) > 32:
        raise ValueError('At most32 named interface anchors.')
    anchors = {str(key): list(vector(value)) for key, value in interfaces.items()}
    source_hash = geometry_hash(cell)
    lineage = {'path': cell.get('harley_mesh_source_path'), 'sha256': cell.get('harley_mesh_source_sha256')}
    data = _instance_mesh(cell)
    objects = []
    group = uuid.uuid4().hex
    for row in range(counts[1]):
        for col in range(counts[0]):
            index = len(objects)
            offset = u * (col + (stagger if row % 2 else 0)) + v * row
            obj = _copy_instance(cell, f'{name}_{col:03d}_{row:03d}', Matrix.Translation(offset) @ cell.matrix_world, data)
            obj[CELL_KEY] = json.dumps({'group': group, 'index': index, 'column': col, 'row': row,
                'source_name': cell.name, 'source_geometry_sha256': source_hash, 'source_file': lineage, 'interfaces': anchors})
            objects.append(obj)
    return {'objects': objects, 'report': {'source': cell.name, 'source_geometry_sha256': source_hash, 'source_file': lineage,
        'cells': len(objects), 'counts': list(counts), 'basis_u': list(u), 'basis_v': list(v),
        'stagger': stagger, 'unit_scale_meters': bpy.context.scene.unit_settings.scale_length,
        'source_matrix_world': [list(row) for row in cell.matrix_world],
        'linked_mesh_instances': True, 'cell_geometry_preserved': True, 'overlaps_preserved': True,
        'source_modifiers_evaluated': data is not cell.data,
        'joining_applied': False, 'physical_validation': PHYSICAL_LIMIT}}


def _world_geometry(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    try:
        return ([evaluated.matrix_world @ v.co for v in data.vertices],
                [tuple(face.vertices) for face in data.polygons],
                [tuple(edge.vertices) for edge in data.edges])
    finally:
        evaluated.to_mesh_clear()


def _bounds(points):
    if not points:
        raise ValueError('Empty geometry has no fabrication bounds.')
    return (Vector(tuple(min(v[i] for v in points) for i in range(3))),
            Vector(tuple(max(v[i] for v in points) for i in range(3))))


def _connection_rows(objects, connections):
    rows = []
    if not isinstance(connections, (list, tuple)) or len(connections) > 16384:
        raise ValueError('Connections must be an explicit list, at most16384.')
    for connection in connections:
        if not isinstance(connection, dict) or set(connection) != {'a', 'b', 'anchor_a', 'anchor_b'}:
            raise ValueError('A connection needs a,b cell indices and anchor_a,anchor_b local XYZ.')
        a, b = connection['a'], connection['b']
        if any(type(i) is not int or not 0 <= i < len(objects) for i in (a, b)) or a == b:
            raise ValueError('Connection cell indices are invalid.')
        pa, pb = objects[a].matrix_world @ vector(connection['anchor_a']), objects[b].matrix_world @ vector(connection['anchor_b'])
        rows.append(dict(connection, distance=(pa-pb).length, position_a=list(pa), position_b=list(pb)))
    return rows


def panelize_cells(cells, max_dimensions, *, connections=(), name='Panel'):
    """Partition whole cells into dimension-bounded groups without clipping/welding.

    Retains design placement. It does not rotate/pack panels on a printer bed.
    Cross-panel authored interfaces are reported for reassembly/coupon testing.
    """
    cells = list(cells)
    if not 1 <= len(cells) <= 4096 or len({o.as_pointer() for o in cells}) != len(cells):
        raise ValueError('Supply1..4096 distinct cell objects.')
    maximum = vector(max_dimensions)
    if any(x <= 0 for x in maximum):
        raise ValueError('Panel dimensions must be positive.')
    connections = _connection_rows(cells, connections)
    bins = []
    membership = {}
    for index, obj in enumerate(cells):
        low, high = _bounds(_world_geometry(obj)[0])
        if any(high[i]-low[i] > maximum[i]+1e-6 for i in range(3)):
            raise ValueError(f'Cell {index} exceeds the panel envelope; it was not cut or scaled.')
        chosen = None
        for pi, panel in enumerate(bins):
            nlow = Vector(tuple(min(low[i], panel['low'][i]) for i in range(3)))
            nhigh = Vector(tuple(max(high[i], panel['high'][i]) for i in range(3)))
            if all(nhigh[i]-nlow[i] <= maximum[i]+1e-6 for i in range(3)):
                chosen = pi; panel['low'], panel['high'] = nlow, nhigh; break
        if chosen is None:
            chosen = len(bins); bins.append({'low': low, 'high': high, 'indices': []})
        bins[chosen]['indices'].append(index); membership[index] = chosen
    panels = [{'name': f'{name}_{i:03d}', 'cell_indices': panel['indices'],
        'objects': [cells[j] for j in panel['indices']], 'minimum': list(panel['low']),
        'maximum': list(panel['high']), 'dimensions': list(panel['high']-panel['low'])}
        for i, panel in enumerate(bins)]
    seams = [dict(row, panel_a=membership[row['a']], panel_b=membership[row['b']])
             for row in connections if membership[row['a']] != membership[row['b']]]
    return {'panels': panels, 'report': {'cells': len(cells), 'panel_count': len(panels),
        'maximum_dimensions': list(maximum), 'unit_scale_meters': bpy.context.scene.unit_settings.scale_length,
        'whole_cells_preserved': True, 'cells_cut': 0, 'joining_applied': False,
        'authored_connections': len(connections), 'cross_panel_interfaces': seams,
        'interfaces_inferred': False, 'packing_verified': False, 'physical_validation': PHYSICAL_LIMIT}}


def panel_mesh(panel, name=None):
    """Materialize a panel for export, concatenating evaluated cells without welding."""
    objects = panel['objects']
    vertices, faces = [], []
    for obj in objects:
        points, polygons, _ = _world_geometry(obj)
        faces.extend(tuple(i+len(vertices) for i in face) for face in polygons)
        vertices.extend(points)
    data = bpy.data.meshes.new(name or panel['name'])
    data.from_pydata(vertices, [], faces); data.update()
    result = bpy.data.objects.new(name or panel['name'], data)
    bpy.context.collection.objects.link(result)
    result['pandora_panel'] = json.dumps({'cell_indices': panel['cell_indices'], 'welded': False,
        'unit_scale_meters': bpy.context.scene.unit_settings.scale_length, 'physical_validation': PHYSICAL_LIMIT})
    return result


def map_cells(cells, target, *, direction=(0, 0, -1), up=(0, 0, 1), max_distance=1000,
              offset=0, minimum_clearance=0, connections=(), name='Mapped'):
    """Rigidly map each cell centre to a ray-hit surface, preserving every cell edge.

    Ray origins are cell bounding-box centres. Move the lattice above the surface
    first. This is rigid placement, not garment simulation or vertex deformation.
    Reports vertex-to-surface signed distance and authored anchor gap changes;
    these samples do not establish global collision-free geometry or fit.
    """
    cells = list(cells)
    if not 1 <= len(cells) <= 4096:
        raise ValueError('Supply1..4096 cell objects.')
    direction, up = vector(direction), vector(up)
    distance, offset, clearance = finite(max_distance), finite(offset), finite(minimum_clearance)
    if direction.length < 1e-9 or up.length < 1e-9 or distance <= 0:
        raise ValueError('Mapping needs nonzero direction/up and positive max_distance.')
    direction.normalize(); up.normalize()
    target_points, target_faces, _ = _world_geometry(target)
    tree = BVHTree.FromPolygons(target_points, target_faces)
    initial_connections = _connection_rows(cells, connections)
    planned, minimum, failures = [], None, 0
    for index, obj in enumerate(cells):
        points, _, edges = _world_geometry(obj)
        low, high = _bounds(points); centre = (low+high)*.5
        hit, normal, _, _ = tree.ray_cast(centre, direction, distance)
        if hit is None:
            raise ValueError(f'Cell {index} misses target; no mapped cells were created.')
        rotation = up.rotation_difference(normal).to_matrix().to_4x4()
        transform = Matrix.Translation(hit + normal*offset) @ rotation @ Matrix.Translation(-centre)
        mapped = [transform @ point for point in points]
        # Rigid transforms preserve lengths; measure actual floating-point residual.
        ratios = [(mapped[a]-mapped[b]).length/(points[a]-points[b]).length for a, b in edges
                  if (points[a]-points[b]).length > 1e-9]
        for point in mapped:
            nearest, n, _, _ = tree.find_nearest(point)
            if nearest is not None:
                signed = (point-nearest).dot(n)
                minimum = signed if minimum is None else min(minimum, signed)
                failures += signed < clearance-1e-6
        planned.append((obj, transform @ obj.matrix_world, min(ratios, default=1), max(ratios, default=1)))
    objects = [_copy_instance(obj, f'{name}_{i:04d}', matrix, _instance_mesh(obj)) for i, (obj, matrix, _, _) in enumerate(planned)]
    final_connections = _connection_rows(objects, connections)
    gaps = [dict(after, original_distance=before['distance'], distance_change=after['distance']-before['distance'])
            for before, after in zip(initial_connections, final_connections)]
    return {'objects': objects, 'report': {'mode': 'rigid_cells', 'cells': len(objects),
        'unit_scale_meters': bpy.context.scene.unit_settings.scale_length,
        'minimum_edge_length_ratio': min(row[2] for row in planned), 'maximum_edge_length_ratio': max(row[3] for row in planned),
        'sampled_minimum_signed_clearance': minimum, 'requested_clearance': clearance,
        'vertices_below_clearance': failures, 'interface_gaps': gaps, 'joining_applied': False,
        'collision_verified': False, 'physical_validation': PHYSICAL_LIMIT}}
