"""Whole-record pages of saved JSON, with explicit pointers for omitted data."""
from __future__ import annotations

import hashlib
import json


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _addressable(pointer):
    return (len(pointer) <= 300 and pointer.count('/') <= 16
            and not any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in pointer))


def collection_reads(value, params, *, max_chars=1200):
    """A small structural index through wrappers, never content or a source fetch.

    Stop at arrays: their elements are paged by the existing exact-record reader.
    This does not choose relevant records, infer fields, or mark them inspected.
    """
    pending = [(value, params.get('pointer', ''), 0)]
    reads, visited = [], 0
    while pending and visited < 128 and len(reads) < 4:
        item, pointer, depth = pending.pop(0)
        visited += 1
        if not _addressable(pointer):
            continue
        if isinstance(item, list):
            entry = {'pointer': pointer, 'item_count': len(item), 'read': {
                'action': 'read_self', 'parameters': {'section': params['section'],
                    'id': params['id'], 'pointer': pointer, 'view': 'records', 'limit': 5}}}
            if len(_json(reads + [entry])) <= max_chars:
                reads.append(entry)
        elif isinstance(item, dict) and depth < 4:
            for key, child in item.items():
                if len(pending) + visited >= 128:
                    break
                if key != 'run_token' and isinstance(child, (dict, list)):
                    pending.append((child, pointer + '/' + str(key).replace('~', '~0').replace('/', '~1'), depth + 1))
    return reads


def record_page(value, base, metadata, params, *, budget=5500):
    """No inferred summaries, new fetches, or changes to the stored source."""
    pointer = params.get('pointer', '')
    fields = params.get('fields')
    kind = 'array' if isinstance(value, list) else 'object' if isinstance(value, dict) else 'scalar'
    entries = (list(enumerate(value)) if isinstance(value, list) else list(value.items())
               if isinstance(value, dict) else [(None, value)])
    source_rows = len(entries)
    if fields is not None and isinstance(value, dict):
        entries = [(name, value[name]) for name in fields if name in value]
    encoded = _json(value)
    result = dict(base, **metadata)
    result.update(view='records', offset_unit='rows', rows=[],
                  selected_kind=kind, total_rows=len(entries), values_included=True,
                  sha256=hashlib.sha256(encoded.encode('utf-8')).hexdigest(),
                  full_content_chars=len(encoded), source_complete=False,
                  omitted_values=False)
    if fields is not None:
        result['fields'] = fields
        if isinstance(value, dict):
            result['source_rows'] = source_rows
            result['missing_fields'] = [name for name in fields if name not in value]
    if isinstance(value, dict):
        # Respect an explicitly projected scope; don't suggest reads outside it.
        selected = {key: value[key] for key in fields if key in value} if fields is not None else value
        collections = collection_reads(selected, params)
        if collections:
            result['collections'] = collections
    # Save enough room for cursors/flags, even when the final row exactly fits.
    available = budget - len(_json(result)) - 650
    for key, item in entries[params['offset']:params['offset'] + params['limit']]:
        escaped = str(key).replace('~', '~0').replace('/', '~1') if key is not None else ''
        child_pointer = pointer + '/' + escaped if key is not None else pointer
        row = {'pointer': child_pointer, 'value': item, 'record_truncated': False}
        if fields is not None and isinstance(value, list) and isinstance(item, dict):
            row['value'] = {name: item[name] for name in fields if name in item}
            row['missing_fields'] = [name for name in fields if name not in item]
            row['record_truncated'] = set(row['value']) != set(item)
            row['fields_total'] = len(item)
        from .limits_policy import limit_mode
        row_budget = min(2800, available) if limit_mode('self_result_chars') == 'default' else available
        if len(_json(row)) > row_budget and isinstance(row['value'], dict):
            selected = row['value']
            row['value'] = {}
            row['record_truncated'] = True
            row['fields_total'] = len(item)
            row['omitted_fields'] = []
            # Preserve complete small values, never cut a quote or a condition.
            for name, child in selected.items():
                candidate = dict(row, value=dict(row['value'], **{name: child}))
                if len(_json(child)) <= 900 and len(_json(candidate)) <= row_budget - 500:
                    row['value'][name] = child
                elif len(_json(row['omitted_fields'] + [name])) <= 300:
                    row['omitted_fields'].append(name)
            row['omitted_field_names_complete'] = len(row['value']) + len(row['omitted_fields']) == len(item)
        if len(_json(row)) > row_budget:
            row = {'pointer': child_pointer, 'record_truncated': True,
                   'value_chars': len(_json(item)), 'value_kind': type(item).__name__}
        if row['record_truncated']:
            # Unusual source keys may exceed the reader's address contract;
            # retain a valid parent read rather than inventing a usable path.
            target = child_pointer
            if not _addressable(target):
                target = pointer
            row['read'] = {'action': 'read_self', 'parameters': {
                'section': params['section'], 'id': params['id'], 'pointer': target}}
            if isinstance(item, (dict, list)) and target == child_pointer:
                row['read']['parameters']['view'] = 'records'
        if len(_json(row)) > available:
            break
        result['rows'].append(row)
        available -= len(_json(row)) + 1
    consumed = len(result['rows'])
    end = params['offset'] + consumed
    more = end < len(entries)
    omitted = (source_rows != len(entries) or any(row['record_truncated'] for row in result['rows']))
    result.update(next_offset=end if more and consumed else None,
                  truncated=more or params['offset'] > 0 or omitted,
                  omitted_values=omitted,
                  source_complete=params['offset'] == 0 and not more and not omitted)
    if more and consumed:
        result['next_read'] = {'action': 'read_self', 'parameters': {
            **{key: params[key] for key in ('section', 'id', 'pointer', 'fields') if key in params},
            'view': 'records', 'offset': end, 'limit': params['limit']}}
    if more and not consumed:
        result['note'] = 'This row needs an exact pointer read; no rows were skipped.'
    return result
