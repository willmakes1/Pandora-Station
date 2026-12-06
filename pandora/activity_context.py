"""Selective context views of saved workspace results; originals remain readable.

No model inference or new storage. References select JSON data from the saved
Activity, never filesystem paths. Excerpts cannot establish complete inspection.
"""
from copy import deepcopy
import hashlib
import json
import re


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _pointer(path, key):
    return path + '/' + str(key).replace('~', '~0').replace('/', '~1')


def saved_field(activity_id, pointer, value):
    encoded = _encoded(value)
    return {'activity_id': activity_id, 'pointer': pointer,
            'sha256': hashlib.sha256(encoded.encode('utf8')).hexdigest(),
            'serialized_characters': len(encoded),
            'read': {'action': 'read_self', 'parameters': {
                'section': 'activities', 'id': activity_id, 'pointer': pointer}}}


def _outline(row, fields, activity_id, pointer):
    if not isinstance(row, dict):
        return {'details': saved_field(activity_id, pointer, row)}
    result = {k: deepcopy(row[k]) for k in fields if k in row}
    if len(_encoded(result)) > 3000:
        # Identity is always retained; larger values are independently readable.
        for key, value in list(result.items()):
            if len(_encoded(value)) > 1000:
                result[key] = {'details': saved_field(activity_id, _pointer(pointer, key), value)}
    result['details'] = saved_field(activity_id, pointer, row)
    result['details_included'] = False
    return result


def selective_workspace_context(call, projected, original):
    """Keep precise source reads intact, and page bulky execution/history data.

    Only already-persisted Activities can be referenced. This runs after the
    existing evidence presenter, not in the executor or saved result writer.
    """
    if call.get('action') != 'mini_task' or not isinstance(projected, dict):
        return projected
    identifier = original.get('activity_id') if isinstance(original, dict) else None
    if not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,140}', identifier):
        return projected
    params = call.get('parameters') or {}
    operation = params.get('operation')
    # Explicit reads deliver exactly the requested source/page. Do not replace
    # these with summaries or change their continuation cursors.
    if operation in {'read', 'read_lines', 'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api'}:
        return projected
    if len(_encoded(projected)) <= 12000:
        return projected
    value = deepcopy(projected.get('result', projected))
    stored = original.get('result', original)
    if not isinstance(value, dict) or not isinstance(stored, dict):
        return projected
    references = []

    def ref(pointer, data):
        item = saved_field(identifier, pointer, data)
        references.append(item)
        return item

    for key in ('stdout', 'stderr'):
        text = value.get(key)
        if not isinstance(text, str) or len(text) <= 6000:
            continue
        # Keep beginning AND terminal diagnostics; never imply this is the full
        # run output. Exact missing sections are available without rereading the
        # entire Activity or rerunning the script.
        value[key] = {'excerpt_only': True, 'characters': len(text),
                      'beginning': text[:1600], 'ending': text[-2400:],
                      'full_output': ref('/result/' + key, stored[key])}

    scene = value.get('scene_tool')
    saved_scene = stored.get('scene_tool')
    if (operation == 'blender_inspect' and not params.get('object_id') and isinstance(scene, dict)
            and isinstance(saved_scene, dict) and isinstance(scene.get('objects'), list)):
        objects = saved_scene.get('objects', [])
        if len(_encoded(objects)) > 8000:
            scene['objects'] = [_outline(row, ('object_id', 'name', 'type', 'editable', 'location',
                'rotation_euler', 'scale', 'dimensions', 'transform', 'topology', 'counts', 'mesh_sha256'),
                identifier, '/result/scene_tool/objects/' + str(index)) for index, row in enumerate(objects)]
            scene['object_details_paged'] = True
            ref('/result/scene_tool/objects', objects)

    board = value.get('result')
    saved_board = stored.get('result')
    if operation in {'design_list', 'design_create', 'design_update'} and isinstance(board, dict) and isinstance(saved_board, dict):
        images = saved_board.get('images')
        if isinstance(images, list) and len(_encoded(images)) > 6000:
            board['images'] = [_outline(row, ('id', 'kind', 'label', 'sha256', 'view', 'parent_id', 'created'),
                identifier, '/result/result/images/' + str(index)) for index, row in enumerate(images)]
            board['image_details_paged'] = True
            ref('/result/result/images', images)
        if isinstance(saved_board.get('requests'), dict) and len(_encoded(board.get('requests', {}))) > 4000:
            board['requests'] = {key: _outline(saved_board['requests'][key],
                ('status', 'image_id', 'error', 'component', 'created', 'updated'), identifier,
                _pointer('/result/result/requests', key)) for key in board.get('requests', {})
                if key in saved_board['requests']}
            ref('/result/result/requests', saved_board['requests'])
    if not references:
        return projected
    value['context_projection'] = {'kind': 'selective_saved_evidence', 'activity_id': identifier,
        'full_result': saved_field(identifier, '/result', stored),
        'paged_fields': references,
        'meaning': 'Selected context only. Omitted details remain in the saved Activity. '
                   'Use read_self activities with id and pointer; follow next_offset for that field. '
                   'Do not rerun an unchanged operation just to recover its output, or claim omitted details were inspected.'}
    return dict(projected, result=value) if 'result' in projected else value
