"""Checked saved-research read coverage, without selecting or judging findings."""
from copy import deepcopy
import json
import re


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _cursor(value, expected):
    return value is None if expected is None else type(value) is int and value == expected


def research_read_observation(call, observed, *, include_payload=True):
    """Bind a host research receipt to its exact validated read/selection.

    Coverage describes delivered data, not comprehension or factual accuracy.
    Source-supplied next calls are deliberately never inspected or followed.
    """
    from .research_tools import parse_request
    from .research_workspace import _json
    params = call.get('parameters') or {}
    if (call.get('action') != 'mini_task' or params.get('operation') != 'research'
            or set(params) != {'operation', 'payload'} or not isinstance(observed, dict)
            or observed.get('ok') is not True or observed.get('operation') != 'research'
            or observed.get('execution_scope') != 'local_research_workspace'):
        return None
    try:
        request = parse_request('research', params.get('payload'))
    except (ValueError, TypeError):
        return None
    result = observed.get('result')
    if (request.get('mode') not in {'read', 'context'} or not request.get('task_id')
            or not isinstance(result, dict) or result.get('ok') is False
            or result.get('task_id') != request['task_id'] or result.get('found') is False):
        return None
    revision = result.get('workspace_revision', result.get('revision'))
    if (not _integer(revision, 1) or 'expected_revision' in request and request['expected_revision'] != revision
            or 'revision' in result and result['revision'] != revision):
        return None
    if 'sha256' in result and not _sha(result['sha256']):
        return None
    coverage = {'mode': request['mode'], 'kind': request.get('kind'), 'next_offset': None}
    if request['mode'] == 'context':
        cards, diagnostics = result.get('cards'), result.get('diagnostics')
        supplied = result.get('coverage') or {}
        if not isinstance(cards, list) or not isinstance(diagnostics, list) or not isinstance(supplied, dict):
            return None
        selected, missing = supplied.get('selected_records'), supplied.get('diagnostics_not_in_packet')
        if (not _integer(selected) or not _integer(missing) or selected < len(cards)
                or supplied.get('returned_records') != len(cards)
                or supplied.get('records_not_in_packet') != selected - len(cards)):
            return None
        total = selected + len(diagnostics) + missing
        offset, count = request.get('offset', 0), len(cards) + len(diagnostics)
        end = min(offset, total) + count
        if count > request.get('limit', 8) or end > total:
            return None
        following = end if end < total else None
        if not _cursor(result.get('next_offset'), following):
            return None
        coverage.update(unit='context_entries', offset=offset, end=end, total=total,
                        returned=count, next_offset=following,
                        incomplete_cards=supplied.get('incomplete_cards', 0))
    elif 'id' in request:
        record_revision = result.get('record_revision')
        if (result.get('record_id') != request['id'] or not _integer(record_revision, 1)
                or 'revision' in request and request['revision'] != record_revision):
            return None
        coverage.update(id=request['id'], record_revision=record_revision)
        if request.get('view') == 'summary':
            # Analysis summaries can page several independent arrays together.
            # Keep their observation, but leave the next choice to normal planning.
            coverage.update(unit='analysis_summary')
        else:
            offset, total = result.get('content_offset'), result.get('full_content_chars')
            if (not _integer(offset) or not _integer(total) or not 0 <= offset <= total
                    or offset != request.get('content_offset', 0) or not _sha(result.get('record_sha256'))):
                return None
            complete = result.get('source_complete')
            if type(complete) is not bool:
                return None
            if complete:
                record = result.get('record')
                if (not isinstance(record, dict) or offset != 0 or record.get('revision') != record_revision
                        or record.get('sha256') != result['record_sha256']
                        or (record.get('payload') or {}).get('id') != request['id']):
                    return None
                try:
                    count = len(_json(record))
                except ValueError:
                    return None
                if count != total:
                    return None
            else:
                text = result.get('content')
                if not isinstance(text, str):
                    return None
                count = len(text)
            end = offset + count
            following = end if end < total else None
            if (end > total or not _cursor(result.get('next_content_offset'), following)
                    or 'content_limit' in request and count > request['content_limit']):
                return None
            coverage.update(unit='characters', offset=offset, end=end, total=total, returned=count,
                            next_offset=following, record_sha256=result['record_sha256'], source_complete=complete)
    elif request.get('kind'):
        rows, total = result.get('rows'), result.get('total')
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        if not isinstance(rows, list) or not _integer(total) or len(rows) > limit:
            return None
        exploring = request.get('view') == 'explore'
        if exploring:
            # A group page never counts as delivery of its underlying records.
            counts = result.get('coverage')
            if (result.get('view') != 'explore' or result.get('group_by') != request.get('group_by', [])
                    or not isinstance(counts, dict) or not _integer(counts.get('matched'))
                    or not _integer(counts.get('scanned')) or not total <= counts['matched'] <= counts['scanned']
                    or any(not isinstance(row, dict) or 'id' in row or not isinstance(row.get('sample_id'), str)
                           or not _integer(row.get('count'), 1) for row in rows)
                    or sum(row['count'] for row in rows) > counts['matched']):
                return None
        elif any(not isinstance(row, dict) or not isinstance(row.get('id'), str)
                 or not _integer(row.get('revision'), 1) or not _sha(row.get('sha256')) for row in rows):
            return None
        end = min(offset, total) + len(rows)
        following = end if end < total else None
        if (end > total or not _cursor(result.get('next_offset'), following)
                or any(key in result and result[key] != value for key, value in (
                    ('kind', request['kind']), ('offset', offset), ('limit', limit), ('returned_count', len(rows))))):
            return None
        coverage.update(unit='groups' if exploring else 'records', offset=offset, end=end, total=total,
                        returned=len(rows), next_offset=following)
    else:
        coverage.update(unit='workspace_summary')
    page = {'task_id': request['task_id'], 'workspace_revision': revision,
            'workspace_sha256': result.get('sha256'), 'coverage': coverage}
    if include_payload:
        return {'request': deepcopy(request), 'result': deepcopy(result), **page}
    return page


def next_research_read(observation):
    """Reconstruct a forward request from checked coverage, never source advice.

    Call only with research_read_observation's validated receipt. This returns
    an optional request; it neither executes a read nor decides it is needed.
    """
    from .research_tools import parse_request
    coverage = observation['coverage']
    following, offset = coverage.get('next_offset'), coverage.get('offset')
    if type(following) is not int or type(offset) is not int or following <= offset:
        return None
    request = dict(observation['request'], expected_revision=observation['workspace_revision'])
    if coverage['unit'] == 'characters':
        request.update(content_offset=following, revision=coverage['record_revision'])
    elif coverage['unit'] in {'records', 'groups', 'context_entries'}:
        request['offset'] = following
    else:
        return None
    try:
        return parse_request('research', json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    except (ValueError, TypeError):
        return None


def assessment_pins(state, visible=None):
    """Project the revision of the live decisions that contribute to each candidate row."""
    from .research_workspace import _hash
    decisions = {}
    for identifier, versions in state['records'].get('assessments', {}).items():
        record = versions[-1]
        payload = record['payload']
        candidate = payload.get('candidate_id')
        if payload.get('status') != 'superseded' and (visible is None or candidate in visible):
            decisions.setdefault(candidate, []).append((identifier, record['revision'], record['sha256']))
    return {candidate: _hash(sorted(pins)) for candidate, pins in decisions.items()}


def current_read_observation(observation, state):
    """Rebase coverage only when every delivered record/source is unchanged.

    An unrelated assessment must not erase a candidate-page inspection. Changed
    values, ordering, source pins and uncheckable projections remain invalidated.
    This does not establish freshness or truth of the saved data.
    """
    if observation['task_id'] != state.get('task', {}).get('id'):
        return None
    if (observation['workspace_revision'] > state['revision']
            or not _sha(observation.get('workspace_sha256')) or not _sha(state.get('sha256'))):
        return None
    same_revision = observation['workspace_revision'] == state['revision']
    if same_revision and observation['workspace_sha256'] != state['sha256']:
        return None
    request, result, coverage = (observation[key] for key in ('request', 'result', 'coverage'))
    if same_revision and coverage.get('unit') != 'records':
        return observation
    kind = request.get('kind')
    records = state['records'].get(kind, {})
    if coverage.get('unit') != 'records' or not kind or request.get('id'):
        return None
    rows = result.get('rows', [])
    identifiers = sorted(records)
    if (coverage.get('total') != len(identifiers)
            or [row['id'] for row in rows] != identifiers[coverage['offset']:coverage['end']]):
        return None
    for row in rows:
        saved = records[row['id']][-1]
        if row['sha256'] != saved['sha256'] or row['revision'] != saved['revision']:
            return None
    sources = result.get('sources', {})
    if not isinstance(sources, dict):
        return None
    for source in sources.values():
        if not isinstance(source, dict):
            return None
        revisions = state['records'].get('evidence', {}).get(source.get('id'), [])
        if (not revisions or source.get('sha256') != revisions[-1]['sha256']
                or source.get('revision') != revisions[-1]['revision']):
            return None
    if kind == 'candidates' and result.get('view') == 'source':
        # Every projected source must have a checked source record, even if its
        # request omitted the default view=source selector.
        pins = state.get('assessment_pins')
        if pins is None:
            pins = assessment_pins(state, {row['id'] for row in rows})
        for row in rows:
            if row.get('assessment_pin') != pins.get(row['id']):
                return None
            if not same_revision and row.get('source_status') != 'available':
                return None  # A formerly missing source may now exist.
            ref = (row.get('source') or {}).get('ref')
            if (ref or row.get('source_status') == 'available') and ref not in sources:
                return None
    if same_revision:
        return observation
    rebased = deepcopy(observation)
    rebased['observed_workspace_revision'] = observation['workspace_revision']
    rebased['workspace_revision'] = state['revision']
    rebased['workspace_sha256'] = state.get('sha256')
    if 'expected_revision' in rebased['request']:
        rebased['request']['expected_revision'] = state['revision']
    return rebased
