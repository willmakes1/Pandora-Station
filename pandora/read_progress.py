"""Small coverage receipts for saved-history reads, without replaying their values."""
from copy import deepcopy
import hashlib
import json
import re


def history_read_observation(call, result):
    """Accept complete host-delivered row pages, including their final page."""
    from .self_inspection import validate_self_read
    if call.get('action') != 'read_self' or not isinstance(result, dict):
        return None
    try:
        params = validate_self_read(call.get('parameters') or {})
    except (ValueError, TypeError):
        return None
    pointer = params.get('pointer', '')
    rows, offset, total = result.get('rows'), result.get('offset'), result.get('total_rows')
    if (params['section'] != 'activities' or not params['id'] or params.get('view') != 'records'
            or not (pointer == '/result' or pointer.startswith('/result/'))
            or result.get('source') != 'pandora.own_memory.self_inspection'
            or result.get('record_provenance') != 'historical_activity_observation'
            or result.get('source_activity_status') != 'completed'
            or result.get('source_operation_ok') is False
            or result.get('id') != params['id'] or result.get('section') != 'activities'
            or result.get('pointer') != pointer or result.get('view') != 'records'
            or result.get('offset_unit') != 'rows' or result.get('selection_available') is not True
            or result.get('found') is not True or result.get('field_found') is not True
            or result.get('selected_kind') not in {'array', 'object'}
            or result.get('page_values_complete') is not True
            or not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) or 'value' not in row for row in rows)
            or type(offset) is not int or offset != params['offset']
            or type(total) is not int or not 0 <= offset < total
            or len(rows) > params['limit'] or result.get('fields') != params.get('fields')
            or any(row.get('record_truncated') for row in rows) and not params.get('fields')):
        return None
    end = offset + len(rows)
    following = end if end < total else None
    if (end > total or result.get('next_offset') != following
            or result.get('page_exhausted') is not (end == total)):
        return None
    for key in ('sha256', 'document_sha256'):
        if not isinstance(result.get(key), str) or not re.fullmatch('[a-f0-9]{64}', result[key]):
            return None
    selection = {'activity_id': params['id'], 'pointer': pointer,
                 'document_sha256': result['document_sha256'], 'selection_sha256': result['sha256']}
    if params.get('fields') is not None:
        selection['fields'] = deepcopy(params['fields'])
    return {'selection': selection, 'offset': offset, 'end': end, 'total': total}


def activity_in_scope(activity, work_item_ids=(), agenda_id=''):
    """Use host identities, not source prose or similar task titles."""
    work_ids = set(work_item_ids)
    if not work_ids and not agenda_id:
        return False
    work_id = activity.get('harness_work_item_id')
    if work_ids and work_id:
        return work_id in work_ids
    anchor = activity.get('harness_agenda_id') or (activity.get('context') or {}).get('working_agenda_id')
    return bool(agenda_id and anchor == agenda_id)


def page_delivery_eligible(activity):
    """A chain can consume a page privately. Its children are not model observations."""
    context = activity.get('context') or {}
    delivered = context.get('delivered_to_model', activity.get('delivered_to_model'))
    if delivered is False or context.get('origin') == 'action_sequence_step' and delivered is not True:
        return False
    result = activity.get('result') or {}
    if not isinstance(result, dict):
        return False
    # read_self uses "truncated" for an intact page with later rows.
    return (not (result.get('operation') == 'research' and result.get('truncated'))
            and result.get('visible_complete') is not False
            and not result.get('automatic_context_projection'))


def history_read_checkpoint(history, *, work_item_ids=(), agenda_id='', max_chars=2200):
    """Describe repetition in a bounded supplied history; never prohibit a recheck."""
    groups, operations, repeated = {}, 0, 0
    work_ids = set(work_item_ids)
    for activity in history:
        if activity.get('status') != 'completed' or not page_delivery_eligible(activity):
            continue
        if not activity_in_scope(activity, work_ids, agenda_id):
            continue
        observed = history_read_observation(activity.get('plan') or {}, activity.get('result') or {})
        if observed is None:
            continue
        operations += 1
        key = json.dumps([observed['selection'], observed['total']], sort_keys=True, separators=(',', ':'))
        group = groups.setdefault(key, {'selection': observed['selection'], 'total': observed['total'],
                                       'ranges': [], 'reads': 0, 'repeated_pages': 0})
        interval = [observed['offset'], observed['end']]
        if any(start <= interval[0] and interval[1] <= end for start, end in group['ranges']):
            group['repeated_pages'] += 1
            repeated += 1
        group['reads'] += 1
        merged = []
        for start, end in sorted([*group['ranges'], interval]):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        group['ranges'] = merged
    if not operations:
        return None
    result = {'source': 'saved_history_read_receipts', 'history_complete': False,
              'read_operations': operations, 'repeated_pages': repeated, 'selections': [],
              'omitted_selections': len(groups),
              'meaning': 'Delivered saved-history rows, not understanding or current truth. '
                         'Reuse findings; recheck when a specific fact or changed source requires it.'}
    for group in groups.values():
        selection = group['selection']
        row = {'activity_id': selection['activity_id'], 'pointer': selection['pointer'],
               'coverage_key': hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()[:16],
               'ranges': group['ranges'], 'total_rows': group['total'], 'reads': group['reads'],
               'repeated_pages': group['repeated_pages'],
               'covered_rows': sum(end - start for start, end in group['ranges'])}
        if 'fields' in selection:
            row['field_count'] = len(selection['fields'])
            if len(json.dumps(selection['fields'])) <= 220:
                row['fields'] = selection['fields']
        result['selections'].append(row)
        result['omitted_selections'] -= 1
        if len(json.dumps(result, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            result['selections'].pop()
            result['omitted_selections'] += 1
    return result
