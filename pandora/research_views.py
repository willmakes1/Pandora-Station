"""Compact, exact projections of saved candidate/source records; no judgments."""
from copy import deepcopy
from itertools import islice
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


def _linked_source(source, metadata, cache):
    """Use the same binding and locator checks for previews and path discovery."""
    if source is None:
        return None, 'missing_source'
    key = (metadata['source_evidence_id'], source.get('revision'))
    if metadata.get('source_sha256') and metadata['source_sha256'] != source['payload'].get('source_sha256'):
        return None, 'source_binding_changed'
    if key not in cache:
        try:
            cache[key] = _source_json(source['payload'].get('content', ''))
        except (ValueError, TypeError, RecursionError):
            cache[key] = None
    if cache[key] is None:
        return None, 'invalid_source_json'
    try:
        return _pointer(cache[key], metadata.get('source_locator', '')), 'available'
    except (ValueError, KeyError, IndexError, TypeError):
        return None, 'missing_source_locator'


def field_paths(state, identifiers, requested=(), *, cache=None, matches_only=False):
    """Small sample of actual structural paths. Never copy values or rewrite a query."""
    from .research_workspace import _latest
    cache = {} if cache is None else cache
    paths = {'candidate': set(), 'evidence': set()}
    targets = {p for p in requested if re.fullmatch(r'/[\w .~:/@+-]{0,111}', p)}
    targets |= {p.removeprefix('/values') for p in targets if p.startswith('/values/')}
    leaves = {p.rsplit('/', 1)[-1] for p in targets}
    for identifier in islice(identifiers, 6):
        record = _latest(state, 'candidates', identifier)
        if not record:
            continue
        candidate = record['payload']
        metadata = candidate.get('metadata') or {}
        key = metadata.get('source_evidence_id')
        source = _latest(state, 'evidence', key) if isinstance(key, str) else None
        evidence, _ = _linked_source(source, metadata, cache)
        for root, obj in (('candidate', candidate), ('evidence', evidence)):
            # An exact requested key can be beyond the sample of a wide object.
            for path in targets - paths[root]:
                try:
                    _pointer(obj, path)
                except (KeyError, IndexError, ValueError, TypeError):
                    continue
                paths[root].add(path)
            if matches_only:
                continue
            # Breadth first, bounded even for deeply nested or very wide documents.
            pending = [('', obj)]
            for prefix, part in pending:
                if len(pending) >= 96:
                    break
                items = part.items() if isinstance(part, dict) else (
                    enumerate(part[:2]) if isinstance(part, list) else ())
                for name, child in islice(items, 64):
                    name = str(name)
                    if not re.fullmatch(r'[\w .~:/@+-]{1,64}', name):
                        continue
                    path = prefix + '/' + name.replace('~', '~0').replace('/', '~1')
                    if len(path) <= 112:
                        paths[root].add(path)
                        pending.append((path, child))
                    if len(pending) >= 96:
                        break
    def order(path):
        return (path not in targets, path.rsplit('/', 1)[-1] not in leaves, path.count('/'), path)
    result = {}
    for root, found in paths.items():
        selected = []
        for path in sorted(found, key=order):
            if len(json.dumps(selected + [path], ensure_ascii=False)) <= 210:
                selected.append(path)
            if len(selected) >= 9:
                break
        if selected:
            result[root] = selected
    return result


def _validate_columns(columns):
    from jsonschema import Draft202012Validator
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


def _project_fields(columns, candidate, evidence, source_status):
    """Borrow selected cells for reads. Copy only the values being returned."""
    from .research_status import field_state
    values, states = {}, {}
    for column in columns:
        name = column['name']
        if column['source'] == 'evidence' and source_status != 'available':
            states[name] = 'stale' if source_status == 'source_binding_changed' else 'unavailable'
            continue
        try:
            root = candidate if column['source'] == 'candidate' else evidence
            values[name] = _pointer(root, column['pointer'])
        except (KeyError, IndexError, TypeError):
            states[name] = 'absent'
        else:
            label = field_state(values[name])
            if label:
                states[name] = label
    return values, states


def explore_page(state, request, *, now, memory=None, data_root=None, check):
    """Count all selected records before paging groups. Never aggregate clipped previews."""
    from .data_exploration import explore_rows
    from .research_read_limits import record_page_schema, read_budget
    from .research_workspace import _freshness, _json, _latest, _page, _receipt
    columns = request['columns']
    _validate_columns(columns)
    budget = read_budget(request, 'budget_chars', record_page_schema())
    offset, limit = request.get('offset', 0), request.get('limit', 20)
    group_by = request.get('group_by', [])
    linked = any(column['source'] == 'evidence' for column in columns)
    cache, stale = {}, {}
    stale_count = 0

    def projected():
        nonlocal stale_count
        for index, identifier in enumerate(sorted(state['records']['candidates'])):
            if index % 64 == 0:
                check()
            candidate = _latest(state, 'candidates', identifier)['payload']
            evidence, status = None, None
            if linked:
                metadata = candidate.get('metadata') or {}
                key = metadata.get('source_evidence_id')
                source = _latest(state, 'evidence', key) if isinstance(key, str) else None
                evidence, status = _linked_source(source, metadata, cache)
                if status == 'available':
                    if key not in stale:
                        stale[key] = bool(_freshness(state, source, now, memory=memory, data_root=data_root))
                    stale_count += stale[key]
            yield identifier, *_project_fields(columns, candidate, evidence, status)

    summary = explore_rows(projected(), [column['name'] for column in columns],
                           filters=request.get('filters', ()), group_by=group_by)
    check()
    page = _page(summary.pop('rows'), offset, limit)
    result = dict(_receipt(state), **summary, workspace_revision=state['revision'], kind='candidates',
                  projection_complete=True,
                  view='explore', group_by=group_by, offset=offset, limit=limit, total=page['total'], rows=[],
                  meaning='Saved data only. field_states covers all scanned rows. distinct excludes null and missing '
                          'among matches. Pages count groups by frequency. Check sample_id for source details.')
    if stale_count:
        result['coverage']['scanned_with_stale_evidence'] = stale_count

    def finish():
        count = len(result['rows'])
        following = offset + count if offset + count < result['total'] else None
        result.update(returned_count=count, next_offset=following)
        if following is not None:
            result['next_request'] = dict(request, offset=following, expected_revision=state['revision'])
        else:
            result.pop('next_request', None)

    finish()
    for row in page['rows']:
        result['rows'].append(row)
        finish()
        if budget is not None and len(_json(result)) > budget:
            if len(result['rows']) > 1:
                result['rows'].pop()
                finish()
                break
            # Preserve the whole key or mark the omission and keep its exact lookup ID.
            row['values_omitted_chars'] = len(_json(row.pop('values')))
            result['projection_complete'] = False
            break
    if budget is not None and len(_json(result)) > budget:
        raise ValueError('Exploration exceeds budget_chars. Increase the budget or select fewer columns.')
    return deepcopy(result)


def candidate_page(state, request, *, now, memory=None, data_root=None, check=None):
    """Whole rows with exact source bindings and an explicit selection budget."""
    from .research_workspace import _freshness, _json, _latest, _page, _receipt
    from .research_read_limits import record_page_schema, read_budget
    from .research_status import candidate_review_state
    columns = request.get('columns')
    if columns is None:
        columns = [{'name': key, 'source': 'evidence', 'pointer': '/' + key}
                   for key in DEFAULT_SOURCE_FIELDS]
    else:
        _validate_columns(columns)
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
        source_value, source_status = _linked_source(source, metadata, cache)
        source_key = source_id + ':' + str(source['revision']) if source else None
        row = {'id': identifier, 'revision': record['revision'], 'sha256': record['sha256'],
               'title': value['title'], 'eligibility': value.get('eligibility', 'unknown'),
               'stale_reasons': _freshness(state, record, now, memory=memory, data_root=data_root),
               'source_status': source_status}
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
        if source_key:
            row['source'] = {'ref': source_key, 'pointer': locator}
        values, field_states = _project_fields(columns, value, source_value, source_status)
        row['values'] = deepcopy(values)
        row['projection_missing'] = [column['name'] for column in columns if column['name'] not in values]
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
    missing = {name for row in result['rows'] for name in row['projection_missing']}
    if result['rows'] and (missing if 'columns' in request else not offset):
        result['sample_paths_by_source'] = field_paths(
            state, (row['id'] for row in result['rows']),
            (col['pointer'] for col in columns if col['name'] in missing), cache=cache)
        if budget is not None and len(_json(result)) > budget:
            del result['sample_paths_by_source']  # Never displace a row or a cell.
    return result
