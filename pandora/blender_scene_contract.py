"""Typed saved-scene operations; this contract grants no execution permission."""
import math

OBJECT_REFERENCE = {'type': 'string', 'maxLength': 32,
                    'pattern': r'^(?:[0-9a-f]{32}|o(?:0|[1-9][0-9]*))$'}

OPERATIONS = {
    'blender_inspect': 'List a compact saved /data .blend object index (up to 100/page); supply an observed object_id for full modifier/material/geometry details. No scene write or design acceptance',
    'blender_edit': 'Apply precise typed edits to inspected object IDs at an expected .blend hash; save a new revision and return before/after readback; no quality or printability claim',
    'blender_preview': 'Render a cheap solid/wireframe preview of a saved .blend at its expected hash, with reusable camera metadata; no changes to the scene or geometry verification',
}

# Shared discovery text, not a prescribed task or an execution permission.
DISCOVERY_GUIDE = (
    ' Saved-scene tools: blender_inspect(path,offset?,limit?,detail?,object_id?,vertex_offset?,vertex_limit?) '
    'defaults to a compact object index (detail=summary, up to 100 objects/page). limit counts objects (1..100), '
    'vertex_limit counts vertices (1..64), not characters. Oversized positive page requests are paged at those maxima. '
    'The index has IDs/names/types/sizes/counts, not material settings or geometry hashes. '
    'Choose relevant objects from it: object_id automatically requests full detail and geometry pagination. '
    'Explicit detail=full permits legacy detailed pages, which may stop early at the evidence byte budget. '
    'Follow returned next_offset rather than assuming the requested count was returned. '
    'Inventory completion does not require inspecting every object in detail or imply verified geometry. '
    'Copy object_id from this exact saved scene: list indices/names and file sha256 are not IDs; '
    'unpersisted IDs can change when a script saves a new revision. '
    'Alternatively copy its short object_ref (o0, o1, ...) into object_id or Boolean cutter_id. '
    'Short handles are local to the listed scene revision, not persistent identity. Edits require its expected_sha256; '
    'inspection also accepts expected_sha256 to pin a read. Every resolved output retains canonical IDs. '
    'blender_edit(path,expected_sha256,output_path,edits) makes focused transform/modifier/material/vertex '
    'changes into a NEW .blend revision, preserving the source. Additional edit kinds: curve_points, selection, '
    'topology, modifier_add/remove/reorder, boolean and pattern. Inspect the schemas before use. Named selections '
    'and curve/topology edits require the observed geometry_sha256; selections become stale after geometry changes. '
    'Patterns retain linked mesh instances and intentional overlaps; no automatic union or welding. '
    'blender_inspect optionally accepts source_path (supplied /data STL) and source_sha256 together to '
    'measure actual unchanged cell reuse in the saved scene. Its source_geometry receipt includes coverage '
    'and unmatched geometry; source reuse alone is not complete fabric/design or printability proof. '
    'blender_preview(path,expected_sha256,output_path,view?,mode?,width?,height?,camera_rig_path?) '
    'saves a cheap solid/wireframe PNG and reusable camera sidecar; occupied preview names get a new revision suffix. '
    'Use the returned output paths. Previews do not verify quality or printability. '
    'Read exact JSON schemas with read_self section=tools id=<operation>; '
    'read_self section=workflows id=blender.precise_edits explains usage. '
    'For supported refinement of existing geometry, inspect the scene and prefer targeted edits before rewriting '
    'its generator. Full Blender Python remains available for construction and unsupported edits. '
    'run_blender/run_script/execute_code/replace_lines_and_run accept scene_output:new_data_relative_blend_path '
    'when the resolved runtime is Blender; after successful script completion the fixed runner saves and independently '
    'reopens that final scene. A PNG, STL or printed filename alone does not establish a saved .blend.')


def schema(operation):
    vector = {'type': 'array', 'minItems': 3, 'maxItems': 3, 'items': {'type': 'number'}}
    text = {'type': 'string', 'minLength': 1, 'maxLength': 256}
    fields = {'operation': {'type': 'string', 'enum': [operation]},
              'path': {'type': 'string', 'minLength': 1, 'maxLength': 4096},
              'expected_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$'},
              'output_path': {'type': 'string', 'minLength': 1, 'maxLength': 4096}}
    if operation == 'blender_inspect':
        fields = {key: fields[key] for key in ('operation', 'path', 'expected_sha256')}
        fields.update(offset={'type': 'integer', 'minimum': 0}, limit={'type': 'integer', 'minimum': 1, 'maximum': 100},
                      detail={'type': 'string', 'enum': ['summary', 'full'],
                              'description': 'Defaults to summary, or full when object_id is supplied. Summary is an object index, not a geometry/material inspection.'})
        fields.update(source_path={'type': 'string', 'minLength': 1, 'maxLength': 4096},
                      source_sha256={'type': 'string', 'pattern': '^[0-9a-f]{64}$'})
        fields.update(object_id=dict(OBJECT_REFERENCE),
            vertex_offset={'type': 'integer', 'minimum': 0}, vertex_limit={'type': 'integer', 'minimum': 1, 'maximum': 64},
            point_offset={'type': 'integer', 'minimum': 0}, point_limit={'type': 'integer', 'minimum': 1, 'maximum': 64},
            element_domain={'type': 'string', 'enum': ['VERT', 'EDGE', 'FACE']},
            element_offset={'type': 'integer', 'minimum': 0}, element_limit={'type': 'integer', 'minimum': 1, 'maximum': 64})
        required = ['operation', 'path']
    elif operation == 'blender_edit':
        def edit(kind, extra, required):
            return {'type': 'object', 'properties': {'object_id': dict(OBJECT_REFERENCE), 'kind': {'type': 'string', 'enum': [kind]}, **extra},
                    'required': ['object_id', 'kind', *required], 'additionalProperties': False}
        values = {'type': 'object', 'minProperties': 1, 'maxProperties': 16}
        digest = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
        indices = {'type': 'array', 'minItems': 1, 'maxItems': 8192,
                   'items': {'type': 'integer', 'minimum': 0}}
        selector = {'type': 'object', 'properties': {
            'domain': {'type': 'string', 'enum': ['VERT', 'EDGE', 'FACE']},
            'mode': {'type': 'string', 'enum': ['indices', 'bounds', 'normal', 'boundary']},
            'indices': indices, 'minimum': vector, 'maximum': vector, 'direction': vector,
            'minimum_dot': {'type': 'number', 'minimum': -1, 'maximum': 1},
            'space': {'type': 'string', 'enum': ['LOCAL', 'WORLD']},
            'expected_count': {'type': 'integer', 'minimum': 1, 'maximum': 8192}},
            'required': ['domain', 'mode'], 'additionalProperties': False}
        point = {'type': 'object', 'properties': {
            'spline_index': {'type': 'integer', 'minimum': 0}, 'index': {'type': 'integer', 'minimum': 0},
            'co': {'type': 'array', 'minItems': 3, 'maxItems': 4, 'items': {'type': 'number'}},
            'radius': {'type': 'number', 'minimum': 0}, 'tilt': {'type': 'number'},
            'handle_left': vector, 'handle_right': vector,
            'handle_left_type': {'type': 'string', 'enum': ['FREE', 'VECTOR', 'ALIGNED', 'AUTO']},
            'handle_right_type': {'type': 'string', 'enum': ['FREE', 'VECTOR', 'ALIGNED', 'AUTO']}},
            'required': ['spline_index', 'index'], 'additionalProperties': False}
        fields['edits'] = {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': {'anyOf': [
            edit('transform', {'values': {'type': 'object', 'properties': {'name': text, 'location': vector,
                'rotation_euler': vector, 'scale': vector}, 'minProperties': 1, 'additionalProperties': False}}, ['values']),
            edit('modifier', {'modifier': text, 'values': values}, ['modifier', 'values']),
            edit('material', {'slot': {'type': 'integer', 'minimum': 0, 'maximum': 63}, 'values': values}, ['slot', 'values']),
            edit('vertices', {'indices': {'type': 'array', 'minItems': 1, 'maxItems': 2048,
                'items': {'type': 'integer', 'minimum': 0}}, 'offset': vector}, ['indices', 'offset']),
            edit('curve_points', {'expected_geometry_sha256': digest,
                'points': {'type': 'array', 'minItems': 1, 'maxItems': 256, 'items': point}}, ['expected_geometry_sha256', 'points']),
            edit('selection', {'name': text, 'selector': selector, 'expected_geometry_sha256': digest},
                 ['name', 'selector', 'expected_geometry_sha256']),
            edit('topology', {'selection': text, 'expected_geometry_sha256': digest,
                'action': {'type': 'string', 'enum': ['translate', 'extrude_faces', 'inset_faces', 'delete_faces',
                                                    'subdivide_edges', 'bevel_edges', 'merge_vertices']},
                'options': {'type': 'object', 'properties': {'offset': vector, 'thickness': {'type': 'number'},
                    'depth': {'type': 'number'}, 'cuts': {'type': 'integer', 'minimum': 1, 'maximum': 32},
                    'width': {'type': 'number'}, 'segments': {'type': 'integer', 'minimum': 1, 'maximum': 16},
                    'distance': {'type': 'number'}}, 'additionalProperties': False}},
                 ['selection', 'expected_geometry_sha256', 'action', 'options']),
            edit('modifier_add', {'name': text, 'modifier_type': {'type': 'string', 'enum':
                ['BEVEL', 'SUBSURF', 'SOLIDIFY', 'ARRAY', 'MIRROR', 'DECIMATE', 'REMESH', 'TRIANGULATE', 'SMOOTH', 'WELD']},
                'values': values}, ['name', 'modifier_type', 'values']),
            edit('modifier_remove', {'modifier': text}, ['modifier']),
            edit('modifier_reorder', {'modifier': text, 'index': {'type': 'integer', 'minimum': 0}}, ['modifier', 'index']),
            edit('boolean', {'cutter_id': dict(OBJECT_REFERENCE),
                'operation': {'type': 'string', 'enum': ['DIFFERENCE', 'UNION', 'INTERSECT']},
                'name': text}, ['cutter_id', 'operation', 'name']),
            edit('pattern', {'mode': {'type': 'string', 'enum': ['LINEAR', 'RADIAL']},
                'count': {'type': 'integer', 'minimum': 2, 'maximum': 512}, 'step': vector,
                'axis': vector, 'origin': vector, 'angle': {'type': 'number'}, 'name': text},
                 ['mode', 'count', 'step', 'axis', 'origin', 'angle', 'name'])]}}
        required = ['operation', 'path', 'expected_sha256', 'output_path', 'edits']
    elif operation == 'blender_preview':
        fields.update(view={'type': 'string', 'enum': ['current', 'front', 'back', 'left', 'right', 'top', 'three_quarter']},
            mode={'type': 'string', 'enum': ['solid', 'wireframe', 'material']},
            width={'type': 'integer', 'minimum': 64, 'maximum': 1024},
            height={'type': 'integer', 'minimum': 64, 'maximum': 1024},
            camera_rig_path={'type': 'string', 'minLength': 1, 'maxLength': 4096})
        required = ['operation', 'path', 'expected_sha256', 'output_path']
    else:
        raise ValueError('Unknown Blender scene operation.')
    return {'type': 'object', 'properties': fields, 'required': required, 'additionalProperties': False,
            # Models naturally emit detail before limit. Canonical ordering
            # made that valid next key unreachable and pushed it into a string
            # slot instead. Host parsing still rejects duplicate/unknown keys.
            **({'x-pandora-any-order': True} if operation in {'blender_inspect', 'blender_preview'} else {})}


def validate(params):
    try:
        from .contract_validation import validate_contract
        from .mini_task_contract import relative_path
    except ImportError:
        from contract_validation import validate_contract
        from mini_task_contract import relative_path
    operation = params['operation']
    params = dict(params)
    if operation == 'blender_inspect':
        for name, maximum in (('limit', 100), ('vertex_limit', 64), ('point_limit', 64), ('element_limit', 64)):
            if type(params.get(name)) is int and params[name] > maximum:
                params[name] = maximum
    for name in ('path', 'output_path', 'camera_rig_path', 'source_path'):
        if name in params:
            path = params[name]
            if isinstance(path, str) and path.startswith('/data/'):
                path = path[6:]
            params[name] = relative_path(path)
    validate_contract(params, schema(operation))
    if ('source_path' in params) != ('source_sha256' in params):
        raise ValueError('Source geometry inspection requires source_path and source_sha256 together.')
    if 'source_path' in params and not params['source_path'].lower().endswith('.stl'):
        raise ValueError('Source geometry inspection currently supports a supplied STL.')
    if any(key in params for key in ('vertex_offset', 'vertex_limit', 'point_offset', 'point_limit',
                                     'element_domain', 'element_offset', 'element_limit')) and 'object_id' not in params:
        raise ValueError('Geometry pagination requires an inspected object_id.')
    if params.get('detail') == 'summary' and any(key in params for key in ('vertex_offset', 'vertex_limit',
            'point_offset', 'point_limit', 'element_domain', 'element_offset', 'element_limit')):
        raise ValueError('Geometry pagination requires detail=full; omit detail for an object_id inspection.')
    if not params['path'].lower().endswith('.blend'):
        raise ValueError('Blender scene operations need a saved .blend in /data.')
    if 'output_path' in params:
        suffix = '.blend' if operation == 'blender_edit' else '.png'
        if params['output_path'] == params['path'] or not params['output_path'].lower().endswith(suffix):
            raise ValueError('Choose a different output path ending in ' + suffix + '.')
    if 'camera_rig_path' in params and not params['camera_rig_path'].lower().endswith('.json'):
        raise ValueError('A reused preview camera must be a saved .json in /data.')
    for edit in params.get('edits', []):
        if 'indices' in edit and len(set(edit['indices'])) != len(edit['indices']):
            raise ValueError('Vertex indices must be unique.')
        values = edit.get('values', {})
        if len(values) > 16:
            raise ValueError('Each edit accepts at most 16 values.')
        for key, value in values.items():
            if not isinstance(key, str) or not 0 < len(key) <= 256 or any(ord(c) < 32 for c in key):
                raise ValueError('Use inspected property names.')
            if edit['kind'] == 'transform':
                continue
            if isinstance(value, list):
                if not 1 <= len(value) <= 16 or any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
                    raise ValueError('Property arrays contain only finite numbers, at most 16.')
                if edit['kind'] == 'material' and len(value) != 4:
                    raise ValueError('Material colors need four RGBA numbers.')
            elif type(value) in (int, float):
                if not math.isfinite(value): raise ValueError('Property numbers must be finite.')
            elif edit['kind'] not in {'modifier', 'modifier_add'} or not (type(value) is bool or isinstance(value, str) and len(value) <= 256):
                raise ValueError('Use an inspected scalar, enum or numeric array value.')
    return params
