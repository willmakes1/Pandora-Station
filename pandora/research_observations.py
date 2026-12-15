"""Checked saved-research read coverage, without selecting or judging findings."""
from copy import deepcopy
import re


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _cursor(value, expected):
    return value is None if expected is None else type(value) is int and value == expected


def research_read_observation(call, observed):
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
        if (not isinstance(rows, list) or not _integer(total) or len(rows) > limit
                or any(not isinstance(row, dict) or not isinstance(row.get('id'), str)
                       or not _integer(row.get('revision'), 1) or not _sha(row.get('sha256')) for row in rows)):
            return None
        end = min(offset, total) + len(rows)
        following = end if end < total else None
        if (end > total or not _cursor(result.get('next_offset'), following)
                or any(key in result and result[key] != value for key, value in (
                    ('kind', request['kind']), ('offset', offset), ('limit', limit), ('returned_count', len(rows))))):
            return None
        coverage.update(unit='records', offset=offset, end=end, total=total,
                        returned=len(rows), next_offset=following)
    else:
        coverage.update(unit='workspace_summary')
    return {'request': deepcopy(request), 'result': deepcopy(result), 'task_id': request['task_id'],
            'workspace_revision': revision, 'workspace_sha256': result.get('sha256'), 'coverage': coverage}
