"""Selective context views of saved workspace results; originals remain readable.

No model inference or new storage. References select JSON data from the saved
Activity, never filesystem paths. Excerpts cannot establish complete inspection.
"""
from copy import deepcopy
import hashlib
import json
import re


AUTOMATIC_RESULT_CHARS = 12000
_SOURCE_OPERATIONS = {'read', 'read_lines', 'read_web', 'inspect_artifact',
                      'tool_help', 'blender_help', 'blender_api', 'cad_help', 'cad_api'}
_PAGE_MODES = {'project': ('inspect', 'logs'), 'library': ('read',), 'research': ('read', 'context')}


def project_page_field(data):
    """Identify a returned source/log page, excluding save receipts and inventories."""
    if not isinstance(data, dict) or data.get('ok') is not True:
        return None
    for key, parent in (('file', 'project'), ('logs', 'run')):
        page, owner = data.get(key), data.get(parent)
        if (not isinstance(page, dict) or not isinstance(owner, dict) or not isinstance(page.get('content'), str)
                or type(page.get('offset')) is not int or 'next_offset' not in page):
            continue
        if key == 'file' and page.get('path') and page.get('offset_unit') == 'characters':
            return key
        if key == 'logs' and owner.get('run_id'):
            return key
    return None


def explicit_source_read(call, result=None):
    """An explicit saved-data page must not be converted back into a pointer."""
    params = call.get('parameters') or {}
    operation = params.get('operation')
    if operation in _SOURCE_OPERATIONS:
        return True
    if operation not in _PAGE_MODES:
        return False
    payload = params.get('payload')
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (ValueError, TypeError):
            return False
    if payload is not None:
        return isinstance(payload, dict) and payload.get('mode') in _PAGE_MODES[operation]
    # Older saved observation wrappers contain the receipt, not the request.
    # Only recognize explicit read receipts, never raw fetch/capture results.
    value = result.get('result', result) if isinstance(result, dict) else {}
    if not isinstance(value, dict):
        return False
    if operation == 'project':
        return project_page_field(value.get('result', value)) is not None
    if operation == 'library':
        page = value.get('result', value)
        return (isinstance(page, dict) and page.get('found') is True and isinstance(page.get('content'), str)
                and {'offset', 'next_offset', 'full_content_chars', 'revision'} <= page.keys())
    for research in (value.get('research'), value.get('result'), value):
        if isinstance(research, dict) and (
                'content_offset' in research and 'record_revision' in research
                or 'cards' in research and 'coverage' in research and 'workspace_revision' in research
                or {'workspace_revision', 'kind', 'rows', 'total', 'offset', 'returned_count'} <= research.keys()
                or research.get('record_kind') == 'analyses' and 'record_revision' in research
                and 'read_request' in research and 'stale_reasons' in research):
            return True
    return False


def _automatic_budget():
    from .limits_policy import limit_value
    return limit_value('automatic_result_chars')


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


def saved_value_inventory(activity_id, pointer, value):
    """Describe exact saved data structurally, without inventing a text summary."""
    reference = saved_field(activity_id, pointer, value)
    reference.update(content_paged=True, content_included=False,
        value_type='object' if isinstance(value, dict) else 'array' if isinstance(value, list) else 'text')
    if isinstance(value, (dict, list)):
        reference['item_count'] = len(value)
    if isinstance(value, (dict, list)):
        reference['read']['parameters']['view'] = 'records'
    if isinstance(value, dict):
        fields, metadata = {}, {}
        for key, item in value.items():
            if len(fields) >= 12 or len(key) > 100:
                continue
            fields[key] = {'type': type(item).__name__}
            if isinstance(item, (dict, list)):
                fields[key]['item_count'] = len(item)
            elif len(_encoded(item)) <= 180 and len(_encoded(metadata)) < 800:
                metadata[key] = item
        reference.update(fields=fields, fields_complete=len(fields) == len(value))
        if metadata:
            reference['metadata'] = metadata
        from .saved_record_pages import collection_reads
        collections = collection_reads(value, {'section': 'activities', 'id': activity_id, 'pointer': pointer})
        if collections:
            reference['collections'] = collections
    reference['meaning'] = ('Saved data, not inspected contents. Read the Activity id and JSON pointer in read; '
        'collections gives direct record pages; next_read continues the same selection. '
        'Reuse the saved result instead of repeating its operation merely to recover output.')
    return reference


def compact_saved_tool_result(call, projected, original):
    """Page oversized non-source results only after their Activity was saved."""
    if call.get('action') != 'mini_task' or not isinstance(projected, dict) or not isinstance(original, dict):
        return projected
    identifier = original.get('activity_id')
    budget = _automatic_budget()
    if (not isinstance(identifier, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,140}', identifier)
            or explicit_source_read(call, original) or budget is None
            or len(_encoded(projected)) <= budget):
        return projected
    value, stored = projected.get('result', projected), original.get('result', original)
    if not isinstance(value, dict) or not isinstance(stored, dict):
        return projected
    value = dict(value)
    changed = False
    def page(item, pointer):
        if len(_encoded(item)) <= 2000:
            return item
        # Keep whole small paging/cache/query fields beside exact bulk reads.
        if isinstance(item, dict) and len(item) <= 16:
            fields = {key: page(child, _pointer(pointer, key)) for key, child in item.items()}
            if len(_encoded(fields)) <= 8000:
                return fields
        return saved_value_inventory(identifier, pointer, item)
    for key, item in value.items():
        if key in stored and item == stored[key] and len(_encoded(item)) > 2000:
            value[key] = page(stored[key], _pointer('/result', key))
            changed = True
    if len(_encoded(value)) > budget:
        value = saved_value_inventory(identifier, '/result', stored)
        changed = True
    if not changed:
        return projected
    value['automatic_context_projection'] = {'content_paged': True, 'activity_id': identifier,
        'read_saved': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier, 'pointer': '/result', 'view': 'records'}},
        'meaning': 'Whole values omitted from automatic context remain unchanged in the saved Activity; omitted data is not visible evidence.'}
    return dict(projected, result=value) if 'result' in projected else value


def compact_saved_observations(value):
    """Defend model-boundary context, including snapshots from before paging."""
    if isinstance(value, list):
        rows = [compact_saved_observations(row) for row in value]
        return rows if any(a is not b for a, b in zip(rows, value)) else value
    if not isinstance(value, dict):
        return value
    # A paused decision can already contain an older tool presentation. Only
    # translate a bound project envelope, never ordinary user JSON or output.
    outcome = value.get('activity_outcome')
    if (isinstance(outcome, dict) and outcome.get('scope') == 'isolated_vm_project'
            and outcome.get('operation') == 'project' and outcome.get('correctness_verified') is False
            and isinstance(outcome.get('run'), dict) and 'startup_notice' in outcome['run']):
        from .project_preflight import project_result_for_prompt
        value = dict(value, activity_outcome=project_result_for_prompt(outcome))
    stored = value.get('result')
    if (value.get('type') == 'untrusted_tool_result' and value.get('action') == 'mini_task'
            and value.get('activity_id') and isinstance(stored, dict)
            and stored.get('activity_id') == value['activity_id']):
        outcome, receipt = value.get('outcome'), stored.get('result')
        if (isinstance(outcome, dict) and isinstance(receipt, dict)
                and outcome.get('operation') == receipt.get('operation') == 'project'
                and receipt.get('actor') == 'harley-pc' and receipt.get('execution_scope') == 'isolated_vm_project'
                and isinstance(receipt.get('result'), dict)):
            from .project_preflight import project_result_for_prompt
            data = receipt['result']
            projected, details = project_result_for_prompt(outcome), project_result_for_prompt(data)
            if projected != outcome or details != data:
                value = dict(value, outcome=projected, result=dict(stored, result=dict(receipt, result=details)))
                stored = value['result']
    if isinstance(stored, dict) and isinstance(stored.get('operation'), str) and value.get('activity_id'):
        call = {'action': 'mini_task', 'parameters': {'operation': stored['operation']}}
        projected = compact_saved_tool_result(call, value, value)
        if projected is not value:
            return projected
    result = {key: compact_saved_observations(item) for key, item in value.items()}
    return result if any(result[key] is not item for key, item in value.items()) else value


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
    if explicit_source_read(call, original):
        return projected
    budget = _automatic_budget()
    if budget is None or len(_encoded(projected)) <= budget:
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
        return compact_saved_tool_result(call, projected, original)
    value['context_projection'] = {'kind': 'selective_saved_evidence', 'activity_id': identifier,
        'full_result': saved_field(identifier, '/result', stored),
        'paged_fields': references,
        'meaning': 'Selected context only. Omitted details remain in the saved Activity. '
                   'Use read_self activities with id and pointer; follow next_offset for that field. '
                   'Do not rerun an unchanged operation just to recover its output, or claim omitted details were inspected.'}
    selected = dict(projected, result=value) if 'result' in projected else value
    return compact_saved_tool_result(call, selected, original)
