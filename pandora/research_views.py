"""Compact, exact projections of saved candidate/source records; no judgments."""
from copy import deepcopy
import json
import re


DEFAULT_SOURCE_FIELDS = ('question', 'start_date', 'end_date', 'category', 'status',
                         'outcomes', 'sides', 'quotes')


def projection_schema():
    return {'type': 'array', 'minItems': 1, 'maxItems': 32, 'items': {
        'type': 'object', 'required': ['name', 'source', 'pointer'], 'additionalProperties': False,
        'properties': {
            'name': {'type': 'string', 'pattern': r'^[A-Za-z][A-Za-z0-9_-]{0,63}$'},
            'source': {'enum': ['candidate', 'evidence']},
            'pointer': {'type': 'string', 'maxLength': 512, 'pattern': r'^(?:/.*)?$'}}},
        'description': 'Exact JSON Pointer columns. Candidate pointers address its payload; evidence pointers address the saved source object at metadata.source_locator. Missing values remain missing, never inferred.'}


def _pointer(value, pointer):
    if not isinstance(pointer, str) or len(pointer) > 512 or pointer and not pointer.startswith('/'):
        raise ValueError('Projection pointers must be JSON Pointers.')
    if re.search(r'~(?![01])', pointer):
        raise ValueError('Invalid projection pointer escape.')
    for part in pointer.split('/')[1:] if pointer else ():
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict):
            value = value[part]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', part):
            value = value[int(part)]
        else:
            raise KeyError(pointer)
    return value


def _source_json(content):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate source field.')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite source value.')
    from .research_workspace import _json
    result = json.loads(content, object_pairs_hook=pairs, parse_constant=invalid)
    _json(result)  # Also rejects overflowed floating-point literals.
    return result


def candidate_page(state, request, *, now, memory=None, data_root=None, check=None):
    """Whole rows with exact source bindings and an explicit selection budget."""
    from jsonschema import Draft202012Validator
    from .research_workspace import _freshness, _json, _latest, _page, _receipt
    from .research_read_limits import record_page_schema, read_budget
    from .research_status import candidate_review_state, field_state
    columns = request.get('columns')
    if columns is not None:
        error = next(Draft202012Validator(projection_schema()).iter_errors(columns), None)
        if error is not None:
            raise ValueError('Research projection: ' + error.message)
        if len({column['name'] for column in columns}) != len(columns):
            raise ValueError('Projection column names must be unique.')
        for column in columns:
            try:
                _pointer({}, column['pointer'])
            except (KeyError, IndexError):
                pass
    else:
        columns = [{'name': key, 'source': 'evidence', 'pointer': '/' + key}
                   for key in DEFAULT_SOURCE_FIELDS]
    budget = read_budget(request, 'budget_chars', record_page_schema())
    offset, limit = request.get('offset', 0), request.get('limit', 20)
    selected = _page(sorted(state['records']['candidates']), offset, limit)
    decisions = {}
    visible = set(selected['rows'])
    from .research_observations import assessment_pins
    pins = assessment_pins(state, visible)
    for key, versions in state['records'].get('assessments', {}).items():
        decision = versions[-1]['payload']
        candidate = decision.get('candidate_id')
        if candidate in visible and decision.get('status') != 'superseded':
            decisions.setdefault(candidate, {})[key] = decision.get('status')
    result = dict(_receipt(state), workspace_revision=state['revision'], kind='candidates',
                  view='source', projection='source_linked_columns', offset=offset, limit=limit,
                  total=selected['total'], rows=[], sources={}, columns=columns,
                  meaning='Exact saved fields, not eligibility or forecasts. Review state is separate from eligibility. '
                          'field_states distinguishes absent, null, empty, unavailable, stale and omitted values; full records remain saved.')
    cache = {}
    checked = check or (lambda: None)

    def finish():
        consumed = len(result['rows'])
        end = min(offset + consumed, selected['total'])
        result.update(returned_count=consumed, next_offset=end if end < selected['total'] else None,
                      projection_complete=not any(row.get('projection_omitted') for row in result['rows']))
        if end < selected['total']:
            result['next_request'] = dict(request, offset=end, expected_revision=state['revision'])
        else:
            result.pop('next_request', None)

    finish()
    for identifier in selected['rows']:
        checked()
        record = _latest(state, 'candidates', identifier)
        value, metadata = record['payload'], record['payload'].get('metadata', {})
        source_id, locator = metadata.get('source_evidence_id'), metadata.get('source_locator', '')
        source = _latest(state, 'evidence', source_id) if isinstance(source_id, str) else None
        source_value, source_status = None, 'missing_source'
        source_key = None
        if source is not None:
            source_key = source_id + ':' + str(source['revision'])
            if source_key not in cache:
                try:
                    cache[source_key] = _source_json(source['payload'].get('content', ''))
                except (ValueError, TypeError, RecursionError):
                    cache[source_key] = None
            source_status = 'invalid_source_json' if cache[source_key] is None else 'available'
            if (metadata.get('source_sha256') and metadata['source_sha256'] != source['payload'].get('source_sha256')):
                source_status = 'source_binding_changed'
            if source_status == 'available':
                try:
                    source_value = _pointer(cache[source_key], locator)
                except (ValueError, KeyError, IndexError, TypeError):
                    source_status = 'missing_source_locator'
        row = {'id': identifier, 'revision': record['revision'], 'sha256': record['sha256'],
               'title': value['title'], 'eligibility': value.get('eligibility', 'unknown'),
               'stale_reasons': _freshness(state, record, now, memory=memory, data_root=data_root),
               'values': {}, 'projection_missing': [], 'source_status': source_status}
        source_stale = _freshness(state, source, now, memory=memory, data_root=data_root) if source else []
        current = decisions.get(identifier, {})
        if current:
            row['assessment_ids'] = sorted(current)[:8]
            row['assessment_pin'] = pins[identifier]
            if len(current) > 8:
                row['other_assessments'] = len(current) - 8
        row['review_state'] = candidate_review_state(value, source_status=source_status,
                                                     stale_reasons=row['stale_reasons'] + source_stale,
                                                     assessed=len(current) == 1 and 'assessed' in current.values())
        field_states = {}
        if source_key:
            row['source'] = {'ref': source_key, 'pointer': locator}
        for column in columns:
            try:
                if column['source'] == 'evidence' and source_status != 'available':
                    raise KeyError(column['pointer'])
                row['values'][column['name']] = deepcopy(_pointer(
                    value if column['source'] == 'candidate' else source_value, column['pointer']))
                state_label = field_state(row['values'][column['name']])
                if state_label:
                    field_states[column['name']] = state_label
            except (KeyError, IndexError, TypeError):
                # Default views name only present fields; explicit columns also
                # distinguish absence from a source's actual null/false/zero.
                if request.get('columns') is not None:
                    row['projection_missing'].append(column['name'])
                field_states[column['name']] = (
                    ('stale' if source_status == 'source_binding_changed' else 'unavailable')
                    if column['source'] == 'evidence' and source_status != 'available' else 'absent')
        if request.get('columns') is None:
            row['projection_missing'] = [column['name'] for column in columns if column['name'] not in row['values']]
        if field_states:
            row['field_states'] = field_states
        old_sources = dict(result['sources'])
        if source_key and source_key not in result['sources']:
            result['sources'][source_key] = dict(
                {'id': source_id, 'revision': source['revision'], 'sha256': source['sha256'],
                 'stale_reasons': source_stale},
                **{key: source['payload'][key] for key in ('source_url', 'source_sha256', 'observed_at', 'valid_until') if key in source['payload']})
        result['rows'].append(row)
        finish()
        if budget is not None and len(_json(result)) > budget:
            if len(result['rows']) > 1:
                result['rows'].pop(); result['sources'] = old_sources; finish()
                break
            # Never cut a string/array/object: replace whole oversized cells
            # with expansion metadata, preserving the exact selected columns.
            for name in sorted(row['values'], key=lambda key: len(_json(row['values'][key])), reverse=True):
                row.setdefault('projection_omitted', {})[name] = {'characters': len(_json(row['values'].pop(name)))}
                row.setdefault('field_states', {})[name] = 'omitted'
                finish()
                if len(_json(result)) <= budget:
                    break
            if len(_json(result)) > budget:
                result['rows'].pop(); result['sources'] = old_sources; finish()
                result['budget_note'] = 'The next row descriptor does not fit. Increase budget_chars or select fewer columns; no records were skipped.'
                break
    if budget is not None and len(_json(result)) > budget:
        raise ValueError('Projection envelope exceeds budget_chars; increase the budget or select fewer columns.')
    return result
