"""Fixed Blender scene inspection and small saved-revision edits inside /data.

This is an ergonomic adapter, not the sandbox boundary. It executes no supplied
Python. Inspections never save; edits publish a new file only after readback.
"""
from array import array
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
import uuid

import bpy
import harley_geometry as geometry

PREFIX = 'PANDORA_BLENDER_SCENE='
DATA_ROOT = Path('/data')
ID_KEY = 'pandora_object_id'
_OBJECT_IDS = {}


def assembly_inputs():
    """Read bounded scene-authored lineage; the outside executor checks bytes."""
    raw = bpy.context.scene.get('pandora_assembly_inputs')
    if raw is None:
        return None
    if not isinstance(raw, str) or len(raw) > 65536:
        return {'status': 'invalid', 'note': 'Invalid assembly lineage metadata.'}
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return {'status': 'invalid', 'note': 'Invalid assembly lineage metadata.'}
    if (not isinstance(value, dict) or value.get('source') != 'pandora.assembly' or value.get('version') != 1
            or not isinstance(value.get('parts'), list) or len(value['parts']) > 64):
        return {'status': 'invalid', 'note': 'Invalid assembly lineage metadata.'}
    return value


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def data_path(value):
    if (not isinstance(value, str) or not 1 <= len(value) <= 4096 or '\\' in value
            or ':' in value or any(ord(c) < 32 for c in value)
            or any(part in {'', '.', '..'} for part in value.split('/'))
            or PurePosixPath(value).is_absolute() or not value.lower().endswith('.blend')):
        raise ValueError('Choose a relative /data .blend path without traversal.')
    root = DATA_ROOT.resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Scene path escapes /data.')
    return path


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > 1e9:
        raise ValueError('Numeric changes must be finite numbers within +/-1e9.')
    return value


def _vector(value, length=3):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f'Expected exactly {length} numeric components.')
    return [_number(item) for item in value]


def _equal(first, second):
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(_equal(a, b) for a, b in zip(first, second))
    if type(first) in (float, int) and type(second) in (float, int):
        return math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-7)
    return first == second


def _ids(source_sha):
    """Assign repeatable IDs in memory; they persist only in an edited revision."""
    _OBJECT_IDS.clear()
    indexed, assigned = {}, 0
    for obj in sorted(bpy.context.scene.objects, key=lambda item: item.name):
        identifier = obj.get(ID_KEY)
        if identifier is None:
            origin = obj.library.filepath if obj.library is not None else source_sha
            identifier = uuid.uuid5(uuid.NAMESPACE_URL, origin + ':' + obj.name).hex
            # Linked library objects are inspectable but remain read-only.
            if obj.library is None:
                obj[ID_KEY] = identifier
            assigned += 1
        if not isinstance(identifier, str) or re.fullmatch('[0-9a-f]{32}', identifier) is None:
            raise ValueError(f'Invalid saved object ID on {obj.name!r}.')
        if identifier in indexed:
            raise ValueError('Duplicate object IDs are ambiguous; repair IDs explicitly with Blender Python.')
        _OBJECT_IDS[obj.as_pointer()] = identifier
        indexed[identifier] = obj
    return indexed, assigned


def open_scene(path, expected_sha256=None):
    source = data_path(path)
    if not source.is_file():
        raise ValueError('The saved .blend scene does not exist.')
    digest = file_hash(source)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Saved scene hash changed; inspect the current scene before editing.')
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    if file_hash(source) != digest:
        raise ValueError('Scene changed while opening; no edit was saved.')
    indexed, assigned = _ids(digest)
    return source, digest, indexed, assigned


def _resolve_object(identifier, indexed, refs, path, digest):
    """Resolve an explicit short handle only against this already-open saved scene."""
    if isinstance(identifier, str) and identifier in indexed:
        return identifier
    if isinstance(identifier, str) and re.fullmatch(r'o(?:0|[1-9][0-9]*)', identifier) and identifier in refs:
        return refs[identifier]
    retry = dict(operation='blender_inspect', path=path, detail='summary', limit=100)
    raise ValueError('Unknown object_id in this saved scene (sha256='+digest+'). '
        'Copy current object_id or object_ref (oN); names, bare list indices and file hashes are not object references. '
        'Handles and unpersisted IDs can change across revisions. Read '+json.dumps(retry, separators=(',', ':')))


def _rna_properties(modifier):
    fields = {}
    for prop in modifier.bl_rna.properties:
        if (prop.is_readonly or prop.identifier in {'rna_type', 'name', 'type'}
                or prop.type not in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM'}
                or (getattr(prop, 'is_array', False) and prop.array_length > 4)
                or (getattr(prop, 'is_array', False) and prop.type not in {'INT', 'FLOAT'})
                or getattr(prop, 'is_enum_flag', False)):
            continue
        try:
            raw = getattr(modifier, prop.identifier)
            value = list(raw) if getattr(prop, 'is_array', False) else raw
            if isinstance(value, float) and not math.isfinite(value):
                continue
            row = {'value': value, 'type': prop.type}
            if prop.type in {'INT', 'FLOAT'}:
                row.update(minimum=prop.hard_min, maximum=prop.hard_max)
            if prop.type == 'ENUM':
                row['choices'] = [item.identifier for item in prop.enum_items][:64]
            fields[prop.identifier] = row
        except (AttributeError, TypeError, ValueError):
            continue
    return fields


def _principled(mat):
    if mat is None or not mat.use_nodes:
        return None
    nodes = [node for node in mat.node_tree.nodes if node.type == 'BSDF_PRINCIPLED']
    return nodes[0] if len(nodes) == 1 else None


def _socket_bounds(socket):
    """Use the installed default-value RNA contract, not subtype attributes.

    NodeSocketFloatFactor in Blender4.3 lacks socket.min_value/max_value even
    though its writable default_value RNA property provides those bounds.
    """
    prop = socket.bl_rna.properties.get('default_value')
    if prop is None or prop.type != 'FLOAT':
        raise ValueError('Material input has no numeric default-value RNA contract.')
    return prop.hard_min, prop.hard_max


def _material(slot):
    mat = slot.material
    row = {'name': mat.name if mat else None, 'link': slot.link, 'inputs': {}}
    node = _principled(mat)
    if node is None:
        row['editable'] = False
        return row
    row['editable'] = True
    for socket in node.inputs:
        if socket.type not in {'VALUE', 'RGBA'} or not hasattr(socket, 'default_value'):
            continue
        value = socket.default_value
        minimum, maximum = _socket_bounds(socket) if socket.type == 'VALUE' else (0, 1)
        row['inputs'][socket.name] = {'value': list(value) if socket.type == 'RGBA' else value,
            'type': socket.type, 'linked': socket.is_linked,
            'minimum': minimum, 'maximum': maximum}
    return row


def _mesh_hash(obj):
    if obj.type != 'MESH':
        return None
    return geometry.geometry_hash(obj)


def summarize_object(obj):
    """Cheap index row: no mesh hashing, RNA enumeration or material-node inspection."""
    row = {'object_id': _OBJECT_IDS.get(obj.as_pointer(), obj.get(ID_KEY)), 'name': obj.name, 'type': obj.type,
           'dimensions': [round(value, 6) for value in obj.dimensions], 'hidden_render': obj.hide_render,
           'modifier_count': len(obj.modifiers), 'material_count': len(obj.material_slots)}
    if obj.type == 'MESH':
        row['mesh'] = {'vertices': len(obj.data.vertices), 'edges': len(obj.data.edges), 'faces': len(obj.data.polygons)}
    elif obj.type in {'CURVE', 'SURFACE'}:
        row['curve'] = {'splines': len(obj.data.splines)}
    return row


def describe_object(obj):
    row = {'object_id': _OBJECT_IDS.get(obj.as_pointer(), obj.get(ID_KEY)), 'name': obj.name, 'type': obj.type,
        'parent_id': _OBJECT_IDS.get(obj.parent.as_pointer(), obj.parent.get(ID_KEY)) if obj.parent else None,
        'parent_name': obj.parent.name if obj.parent else None,
        'linked_library': obj.library is not None,
        'location': list(obj.location), 'rotation_euler': list(obj.rotation_euler),
        'rotation_mode': obj.rotation_mode, 'scale': list(obj.scale),
        'dimensions': list(obj.dimensions), 'hidden_render': obj.hide_render,
        'role': str(obj.get('harley_role', ''))[:160],
        'modifiers': [{'name': mod.name, 'type': mod.type, 'properties': _rna_properties(mod),
                       'object_id': _OBJECT_IDS.get(mod.object.as_pointer(), mod.object.get(ID_KEY))
                       if hasattr(mod, 'object') and mod.object is not None else None}
                      for mod in list(obj.modifiers)[:16]],
        'modifiers_omitted': max(0, len(obj.modifiers)-16),
        'materials': [_material(slot) for slot in list(obj.material_slots)[:8]],
        'materials_omitted': max(0, len(obj.material_slots)-8)}
    if obj.type == 'CAMERA':
        # Fixed scalar datablock metadata only. Summary indexes remain unchanged.
        row['camera'] = {key: getattr(obj.data, key) for key in (
            'type', 'lens', 'sensor_width', 'sensor_height', 'sensor_fit',
            'ortho_scale', 'clip_start', 'clip_end', 'shift_x', 'shift_y')}
    if obj.type == 'MESH':
        row['mesh'] = {'vertices': len(obj.data.vertices), 'edges': len(obj.data.edges),
            'faces': len(obj.data.polygons), 'geometry_sha256': _mesh_hash(obj),
            'shape_keys': obj.data.shape_keys is not None, 'shared_users': obj.data.users}
        row['selections'] = geometry.selection_summary(obj)
    if obj.type in {'CURVE', 'SURFACE'}:
        description = geometry.curve_description(obj, limit=0)
        description.pop('points')
        row['curve'] = dict(description, geometry_sha256=geometry.geometry_hash(obj), shared_users=obj.data.users)
    for key, label in ((geometry.CELL_KEY, 'fabric_cell'), ('pandora_panel', 'fabric_panel')):
        raw = obj.get(key)
        if isinstance(raw, str) and len(raw) <= 32768:
            try:
                value = json.loads(raw)
                if isinstance(value, dict):
                    row[label] = {'source': 'scene_authored_metadata', 'value': value}
            except (ValueError, RecursionError):
                pass
    return row


def _values(value):
    if not isinstance(value, dict) or not 1 <= len(value) <= 16:
        raise ValueError('Each values mapping needs 1..16 fields.')
    return value


def _transform(obj, edit):
    values = _values(edit['values'])
    if set(values) - {'name', 'location', 'rotation_euler', 'scale'}:
        raise ValueError('Transform supports name, location, rotation_euler and scale only.')
    old = {}
    for field, value in values.items():
        if field == 'name':
            if (not isinstance(value, str) or not 1 <= len(value) <= 128
                    or any(ord(c) < 32 for c in value)):
                raise ValueError('Object name must be printable text up to128 characters.')
            other = bpy.data.objects.get(value)
            if other is not None and other is not obj:
                raise ValueError('Requested object name is already in use.')
        else:
            value = _vector(value)
            if field == 'scale' and min(value) <= 0:
                raise ValueError('Scale components must be positive.')
            if field == 'rotation_euler' and obj.rotation_mode in {'QUATERNION', 'AXIS_ANGLE'}:
                raise ValueError('This object does not use Euler rotation; use Blender Python explicitly.')
        current = getattr(obj, field)
        old[field] = current if field == 'name' else list(current)
        setattr(obj, field, value)
        actual = getattr(obj, field)
        if not _equal(value, actual if field == 'name' else list(actual)):
            raise ValueError('Transform readback did not match the requested value.')
    return any(not _equal(old[key], values[key]) for key in values)


def _modifier_edit(obj, edit):
    mod = obj.modifiers.get(edit['modifier'])
    if mod is None:
        raise ValueError('Choose an existing modifier name from inspection; blender_edit changes modifiers the object '
                         'already has. To add one, run a script with scene_output, for example '
                         "harley_blender.modifier(obj, 'SUBSURF', levels=2).")
    allowed = _rna_properties(mod)
    changed = False
    for field, value in _values(edit['values']).items():
        if field not in allowed:
            raise ValueError('Modifier property is not a writable scalar/short-array field: ' + field)
        contract = allowed[field]
        if contract['type'] == 'BOOLEAN':
            if type(value) is not bool: raise ValueError('Modifier Boolean needs true/false.')
        elif contract['type'] == 'ENUM':
            if value not in contract['choices']: raise ValueError('Unsupported modifier enum choice.')
        else:
            items = _vector(value, len(contract['value'])) if isinstance(contract['value'], list) else [_number(value)]
            if any(not contract['minimum'] <= item <= contract['maximum'] for item in items):
                raise ValueError('Modifier value exceeds its installed RNA range.')
            if contract['type'] == 'INT' and any(type(item) is not int for item in items):
                raise ValueError('Integer modifier properties require integer values.')
        changed |= not _equal(contract['value'], value)
        setattr(mod, field, value)
        actual = getattr(mod, field)
        if not _equal(value, list(actual) if isinstance(value, list) else actual):
            raise ValueError('Modifier readback did not match the requested value.')
    return changed


def _material_edit(obj, edit):
    index = edit['slot']
    if type(index) is not int or not 0 <= index < min(64, len(obj.material_slots)):
        raise ValueError('Choose an existing material slot.')
    slot = obj.material_slots[index]
    node = _principled(slot.material)
    if node is None:
        raise ValueError('Material needs exactly one Principled BSDF node for this adapter.')
    values = _values(edit['values'])
    changed = False
    for name, value in values.items():
        socket = node.inputs.get(name)
        if socket is None or socket.type not in {'VALUE', 'RGBA'} or socket.is_linked:
            raise ValueError('Choose an unlinked scalar/color Principled input from inspection.')
        if socket.type == 'RGBA':
            value = _vector(value, 4)
            if any(not 0 <= v <= 1 for v in value): raise ValueError('RGBA values must be in0..1.')
            old = list(socket.default_value)
        else:
            _number(value)
            minimum, maximum = _socket_bounds(socket)
            if not minimum <= value <= maximum:
                raise ValueError('Material value exceeds the installed input range.')
            old = socket.default_value
        changed |= not _equal(old, value)
    if not changed:
        return False
    # Object-linked copied material isolates the edit even when mesh data and
    # its data-linked material slots are shared by other objects.
    copied = slot.material.copy()
    slot.link = 'OBJECT'; slot.material = copied
    node = _principled(copied)
    for name, value in values.items():
        node.inputs[name].default_value = value
        actual = node.inputs[name].default_value
        if not _equal(value, list(actual) if isinstance(value, list) else actual):
            raise ValueError('Material readback did not match the requested value.')
    return True


def _vertices(obj, edit):
    indices, offset = edit['indices'], _vector(edit['offset'])
    if (obj.type != 'MESH' or obj.data.shape_keys is not None
            or not isinstance(indices, list) or not 1 <= len(indices) <= 2048
            or any(type(i) is not int or not 0 <= i < len(obj.data.vertices) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Vertex edit requires unique existing mesh indices,1..2048, without shape keys.')
    if not any(offset):
        return False
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    changed = False
    for index in indices:
        vertex = obj.data.vertices[index]
        previous = list(vertex.co)
        for axis in range(3): vertex.co[axis] += offset[axis]
        actual = list(vertex.co)
        changed |= previous != actual
        if not _equal([previous[axis]+offset[axis] for axis in range(3)], actual):
            raise ValueError('Vertex readback did not match the requested offset.')
    obj.data.update()
    return changed


_EDIT_FIELDS = {'transform': {'object_id', 'kind', 'values'},
                'modifier': {'object_id', 'kind', 'modifier', 'values'},
                'material': {'object_id', 'kind', 'slot', 'values'},
                'vertices': {'object_id', 'kind', 'indices', 'offset'},
                'curve_points': {'object_id', 'kind', 'expected_geometry_sha256', 'points'},
                'selection': {'object_id', 'kind', 'name', 'selector', 'expected_geometry_sha256'},
                'topology': {'object_id', 'kind', 'selection', 'expected_geometry_sha256', 'action', 'options'},
                'modifier_add': {'object_id', 'kind', 'name', 'modifier_type', 'values'},
                'modifier_remove': {'object_id', 'kind', 'modifier'},
                'modifier_reorder': {'object_id', 'kind', 'modifier', 'index'},
                'boolean': {'object_id', 'kind', 'cutter_id', 'operation', 'name'},
                'pattern': {'object_id', 'kind', 'mode', 'count', 'step', 'axis', 'origin', 'angle', 'name'}}


def _extended_edit(obj, edit, indexed):
    kind = edit['kind']
    if kind == 'curve_points':
        return geometry.edit_curve_points(obj, edit['expected_geometry_sha256'], edit['points']), []
    if kind == 'selection':
        return geometry.save_selection(obj, edit['name'], edit['selector'], edit['expected_geometry_sha256']), []
    if kind == 'topology':
        return geometry.topology_edit(obj, edit['selection'], edit['expected_geometry_sha256'], edit['action'], edit['options']), []
    if kind == 'pattern':
        created = geometry.pattern(obj, edit['mode'], edit['count'], step=edit['step'], axis=edit['axis'],
            origin=edit['origin'], angle=edit['angle'], name=edit['name'])[1:]
        return True, created
    if kind in {'modifier_add', 'boolean'}:
        name = edit['name']
        if not isinstance(name, str) or not 1 <= len(name) <= 128 or any(ord(c) < 32 for c in name) or obj.modifiers.get(name):
            raise ValueError('Choose a new printable modifier name, at most128 characters.')
        if obj.type != 'MESH':
            raise ValueError('Typed modifier construction requires a mesh.')
        if kind == 'boolean':
            cutter = indexed.get(edit['cutter_id'])
            if cutter is None or cutter is obj or cutter.type != 'MESH' or edit['operation'] not in {'DIFFERENCE', 'UNION', 'INTERSECT'}:
                raise ValueError('Boolean needs a different inspected mesh cutter and a supported operation.')
            mod = obj.modifiers.new(name, 'BOOLEAN')
            mod.operation, mod.solver, mod.object = edit['operation'], 'EXACT', cutter
            # Keep cutter and modifier editable; no implicit union or removal.
        else:
            if edit['modifier_type'] not in {'BEVEL', 'SUBSURF', 'SOLIDIFY', 'ARRAY', 'MIRROR', 'DECIMATE', 'REMESH', 'TRIANGULATE', 'SMOOTH', 'WELD'}:
                raise ValueError('Unsupported typed modifier; use installed Blender Python for others.')
            mod = obj.modifiers.new(name, edit['modifier_type'])
            _modifier_edit(obj, {'modifier': mod.name, 'values': edit['values']})
        return True, []
    mod = obj.modifiers.get(edit['modifier'])
    if mod is None:
        raise ValueError('Inspect the existing modifier name first.')
    if kind == 'modifier_remove':
        obj.modifiers.remove(mod)
        return True, []
    index = edit['index']
    if type(index) is not int or not 0 <= index < len(obj.modifiers):
        raise ValueError('Modifier stack index is out of range.')
    previous = list(obj.modifiers).index(mod)
    obj.modifiers.move(previous, index)
    return previous != index, []


def dispatch(request):
    if not isinstance(request, dict) or request.get('operation') not in {'blender_inspect', 'blender_edit'}:
        raise ValueError('Expected blender_inspect or blender_edit.')
    operation = request['operation']
    required = {'operation', 'path'}
    geometry_fields = {'vertex_offset', 'vertex_limit', 'point_offset', 'point_limit',
                       'element_domain', 'element_offset', 'element_limit'}
    allowed = required | {'offset', 'limit', 'detail', 'object_id', 'expected_sha256', 'source_path', 'source_sha256'} | geometry_fields
    if operation == 'blender_edit':
        required |= {'expected_sha256', 'output_path', 'edits'}
        allowed = required
        if not isinstance(request.get('expected_sha256'), str) or re.fullmatch('[0-9a-f]{64}', request['expected_sha256']) is None:
            raise ValueError('expected_sha256 must be the inspected scene SHA256.')
    if not required <= set(request) <= allowed:
        raise ValueError('Unexpected or missing fields for this Blender operation.')
    if ('source_path' in request) != ('source_sha256' in request):
        raise ValueError('Source geometry inspection requires source_path and source_sha256 together.')
    source, digest, indexed, assigned = open_scene(request['path'], request.get('expected_sha256'))
    refs = {'o'+str(i): _OBJECT_IDS[obj.as_pointer()]
            for i, obj in enumerate(sorted(indexed.values(), key=lambda obj: obj.name))}
    ref_by_id = {identifier: ref for ref, identifier in refs.items()}
    base = {'ok': True, 'operation': operation, 'source': 'pandora.blender_scene',
            'path': request['path'], 'source_sha256': digest, 'blender': bpy.app.version_string,
            'unit_scale_meters': bpy.context.scene.unit_settings.scale_length,
            'correctness_verified': False, 'scene_modified': False,
            'scope': 'Saved Blender observations only; not visual, geometry or printability acceptance.'}
    lineage = assembly_inputs()
    if lineage is not None:
        base['assembly_inputs'] = lineage
    if operation == 'blender_inspect':
        # Cheap scene-wide camera evidence is separate from paged object/material detail.
        # Fixed previews use temporary cameras and never repair the saved scene's camera.
        import harley_blender as h
        base['scene_identity'] = dict(h.scene_identity(), scene_path=request['path'], scene_sha256=digest)
        try:
            camera_status = h.camera_check()
        except (ValueError,RuntimeError,TypeError,ZeroDivisionError,ReferenceError) as exc:
            # A malformed camera must not prevent inspection of the geometry needed to repair it.
            camera_status = dict(fully_in_frame=False, camera_modified=False, objects=[],
                                 warnings=['Camera bounds could not be evaluated: '+str(exc)[:200]])
        base['camera_check'] = {key:camera_status.get(key) for key in (
            'camera','fully_in_frame','warnings','dimensions','camera_location','unit_scale_meters',
            'bounds_ndc','depth_range','clip_range','overflow','depth_clipped','camera_modified','scope')}
        base['camera_check'].update(objects_count=len(camera_status['objects']),
            remedy='For a quick palette check use blender_preview mode=material with a named view; '
                   'its camera is temporary. For a custom render explicitly use harley_blender.frame(objects) '
                   'or studio(objects), then camera_check(objects). Reuse a saved camera rig for matching views; '
                   'keep an intentional composition unchanged.')
        detail = request.get('detail', 'full' if 'object_id' in request else 'summary')
        if detail not in {'summary', 'full'}:
            raise ValueError('detail must be summary or full.')
        if detail == 'summary' and geometry_fields & set(request):
            raise ValueError('Geometry pagination needs detail=full; an object index has no vertex/topology pages.')
        offset, limit = request.get('offset', 0), request.get('limit', 100 if detail == 'summary' else 10)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('offset must be nonnegative; limit must be 1..100.')
        objects = sorted(indexed.values(), key=lambda obj: obj.name)
        identifier = request.get('object_id')
        if identifier is not None:
            requested_identifier = identifier
            identifier = _resolve_object(identifier, indexed, refs, request['path'], digest)
            base.update(requested_object_id=requested_identifier, resolved_object_id=identifier,
                        resolved_object_refs={requested_identifier: identifier} if requested_identifier in refs else {})
            # A by-ID page counts one object; also report the scene and this object's place in it.
            base.update(scene_total_objects=len(objects), object_index=objects.index(indexed[identifier]))
            objects = [indexed[identifier]]
        elif geometry_fields & set(request):
            raise ValueError('Geometry inspection requires an object_id.')
        vertex_offset, vertex_limit = request.get('vertex_offset', 0), request.get('vertex_limit', 32)
        if (type(vertex_offset) is not int or vertex_offset < 0 or type(vertex_limit) is not int
                or not 1 <= vertex_limit <= 64):
            raise ValueError('vertex_offset must be nonnegative; vertex_limit must be1..64.')
        for prefix in ('point', 'element'):
            start, count = request.get(prefix+'_offset', 0), request.get(prefix+'_limit', 32)
            if type(start) is not int or start < 0 or type(count) is not int or not 1 <= count <= 64:
                raise ValueError(prefix+' pagination needs nonnegative offset and limit1..64.')
        rows, length = [], 0
        for obj in objects[offset:offset+limit]:
            row = summarize_object(obj) if detail == 'summary' else describe_object(obj)
            row['object_ref'] = ref_by_id[row['object_id']]
            if detail == 'full' and identifier is not None and obj.type == 'MESH':
                vertices = list(obj.data.vertices[vertex_offset:vertex_offset+vertex_limit])
                row['vertices'] = [{'index': vertex.index, 'co': list(vertex.co)} for vertex in vertices]
                row['vertex_offset'] = vertex_offset
                row['next_vertex_offset'] = (vertex_offset+len(vertices)
                    if vertex_offset+len(vertices) < len(obj.data.vertices) else None)
                if 'element_domain' in request:
                    domain = request['element_domain']
                    if domain not in {'VERT', 'EDGE', 'FACE'}:
                        raise ValueError('Element domain must be VERT, EDGE or FACE.')
                    elements = {'VERT': obj.data.vertices, 'EDGE': obj.data.edges, 'FACE': obj.data.polygons}[domain]
                    start, count = request.get('element_offset', 0), request.get('element_limit', 32)
                    row['elements'] = [{'index': item.index, **({'co': list(item.co)} if domain == 'VERT'
                        else {'vertices': list(item.vertices)}), **({'normal': list(item.normal), 'center': list(item.center)}
                        if domain == 'FACE' else {})} for item in elements[start:start+count]]
                    row.update(element_domain=domain, element_offset=start,
                        next_element_offset=start+len(row['elements']) if start+len(row['elements']) < len(elements) else None)
            if detail == 'full' and identifier is not None and obj.type in {'CURVE', 'SURFACE'}:
                row['curve_controls'] = geometry.curve_description(obj,
                    offset=request.get('point_offset', 0), limit=request.get('point_limit', 32))
            size = len(json.dumps(row, allow_nan=False))
            if detail == 'full' and rows and length + size > 90000: break
            if size > 90000: raise ValueError('One object inspection exceeds the adapter evidence budget.')
            rows.append(row); length += size
        base.update(objects=rows, total_objects=len(objects), offset=offset,
                    next_offset=offset+len(rows) if offset+len(rows) < len(objects) else None,
                    ids_persisted_in_source=assigned == 0, detail=detail,
                    inspection_scope='object_index' if detail == 'summary' else 'object_details',
                    requested_limit=limit, returned_count=len(rows),
                    page_complete=len(rows) == len(objects[offset:offset+limit]),
                    inventory_complete=identifier is None and offset == 0 and len(rows) == len(objects),
                    detailed_object_ids=[row['object_id'] for row in rows] if detail == 'full' else [],
                    object_id_scope='Use object_id or short object_ref from this exact saved scene; handles and unpersisted IDs can change across revisions.')
        if 'source_path' in request:
            from source_geometry_check import inspect_source_geometry
            base['source_geometry'] = inspect_source_geometry(request, list(indexed.values()), digest, DATA_ROOT)
            if file_hash(source) != digest:
                raise ValueError('Saved scene changed during source geometry inspection.')
        return base
    output = data_path(request['output_path'])
    if output == source or output.exists():
        raise ValueError('Output must be a new .blend revision; input/existing files cannot be overwritten.')
    edits = request['edits']
    if not isinstance(edits, list) or not 1 <= len(edits) <= 16:
        raise ValueError('Supply1..16 targeted edits.')
    # Resolve against the immutable starting index before renames/patterns can
    # change sorted scene order. The source hash was checked before opening.
    normalized, resolved_refs = [], {}
    for edit in edits:
        if not isinstance(edit, dict) or edit.get('kind') not in _EDIT_FIELDS or set(edit) != _EDIT_FIELDS[edit['kind']]:
            raise ValueError('Unexpected fields in targeted edit.')
        edit = dict(edit)
        for key in ('object_id', 'cutter_id'):
            if key in edit:
                original = edit[key]
                edit[key] = _resolve_object(original, indexed, refs, request['path'], digest)
                if original in refs:
                    resolved_refs[original] = edit[key]
        normalized.append(edit)
    edits = normalized
    base['resolved_object_refs'] = resolved_refs
    before = {}; touched = set()
    for edit in edits:
        if not isinstance(edit, dict) or edit.get('kind') not in _EDIT_FIELDS or set(edit) != _EDIT_FIELDS[edit['kind']]:
            raise ValueError('Unexpected fields in targeted edit.')
        identifier = edit['object_id']
        if identifier not in indexed:
            raise ValueError('Unknown object_id; inspect this exact saved scene first.')
        obj = indexed[identifier]
        if obj.library is not None or obj.animation_data is not None:
            raise ValueError('Linked/animated objects need explicit Blender Python instead of this static edit adapter.')
        before.setdefault(identifier, describe_object(obj)); touched.add(identifier)
        handler = {'transform': _transform, 'modifier': _modifier_edit,
                   'material': _material_edit, 'vertices': _vertices}.get(edit['kind'])
        if handler:
            changed, created = handler(obj, edit), []
        else:
            changed, created = _extended_edit(obj, edit, indexed)
        for child in created:
            new_id = uuid.uuid4().hex
            child[ID_KEY] = new_id
            _OBJECT_IDS[child.as_pointer()] = new_id
            indexed[new_id] = child
            before[new_id] = None
            touched.add(new_id)
        if not changed:
            raise ValueError('This edit is a no-op; inspect current values before retrying.')
    bpy.context.view_layer.update()
    after = {identifier: describe_object(indexed[identifier]) for identifier in touched}
    if all(before[key] == after[key] for key in touched):
        raise ValueError('The edit batch has no net observed change.')
    changes = [{'object_id': identifier, 'before': before[identifier], 'after': after[identifier]}
               for identifier in sorted(touched)]
    if len(json.dumps(changes, allow_nan=False)) > 100000:
        raise ValueError('Edit readback exceeds the evidence budget; use a smaller object batch.')
    if file_hash(source) != digest:
        raise ValueError('Input changed during editing; no output was saved.')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name('.' + output.stem + '.' + uuid.uuid4().hex + '.blend')
    try:
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(temporary), check_existing=False)
        bpy.ops.wm.open_mainfile(filepath=str(temporary), load_ui=False, use_scripts=False)
        reloaded, _ = _ids(digest)
        actual = {identifier: describe_object(reloaded[identifier]) for identifier in touched}
        if actual != after:
            raise ValueError('Saved revision readback differs from the edited object observations.')
        if output.exists() or file_hash(source) != digest:
            raise ValueError('Input/output changed before revision publication.')
        # link creates atomically and refuses an existing destination; source
        # and revision share /data's filesystem. Never replace an existing file.
        result_hash = file_hash(temporary)
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    base.update(scene_modified=True, output_path=request['output_path'], output_sha256=result_hash,
        assigned_object_ids=assigned, input_preserved=True,
        changes=changes,
        note='New revision reopened and targeted observations read back. External asset availability, visual quality and manufacturing remain unverified.')
    return base


def main():
    request = {}
    try:
        arguments = sys.argv[sys.argv.index('--')+1:]
        if len(arguments) != 1:
            raise ValueError('Expected one JSON request argument after --.')
        request = json.loads(arguments[0])
        result = dispatch(request)
    except Exception as exc:
        print(PREFIX + json.dumps({'ok': False, 'operation': request.get('operation') if isinstance(request, dict) else None,
            'source': 'pandora.blender_scene', 'error': type(exc).__name__ + ': ' + str(exc),
            'scene_modified': False, 'correctness_verified': False}, allow_nan=False), flush=True)
        raise
    print(PREFIX + json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
