"""Versioned numbered-line reads and repairs; never execute source text."""
import hashlib

try:
    from .mini_task_contract import validate_mini_task
    from .workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS
except ImportError:
    from mini_task_contract import validate_mini_task
    from workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS


def source_sha256(source):
    return hashlib.sha256(source.encode('utf8')).hexdigest()


class SourceEditError(ValueError):
    def __init__(self, message, reason, source, *, line=None, **details):
        super().__init__(message)
        rows = source.splitlines(keepends=True)
        self.details = {'source': 'pandora.workspace_edits', 'status': 'rejected', 'reason': reason,
                        'content_sha256': source_sha256(source), 'total_lines': len(rows),
                        'workspace_changed': False, **details}
        if rows:
            anchor = min(max(1, line or 1), len(rows))
            self.details['context'] = [{'line': index+1, 'text': rows[index][:240],
                                       'truncated': len(rows[index]) > 240}
                                      for index in range(max(0, anchor-2), min(len(rows), anchor+1))]


def read_lines(source, request, *, read_chars=5000):
    if type(read_chars) is not int or read_chars < 0:
        raise ValueError('File read size is outside the supported range.')
    params = validate_mini_task({key: value for key, value in request.items()
                                if key not in {'session_id', 'request_id'}})
    if params['operation'] != 'read_lines':
        raise ValueError('Numbered source read requires read_lines.')
    rows = source.splitlines(keepends=True)
    start, limit = params.get('start_line', 1), params.get('limit', 80)
    if start > len(rows)+1:
        raise SourceEditError('Requested first line is beyond this source. Read its current line range.',
                              'line_range', source, line=start)
    selected, characters = [], 0
    for index in range(start-1, min(len(rows), start-1+limit)):
        row = rows[index]
        if read_chars and characters + len(row) > read_chars:
            if not selected:
                offset = sum(map(len, rows[:index]))
                raise SourceEditError('This source line exceeds a numbered page; use read with the supplied character offset.',
                    'line_too_long', source, line=start,
                    read={'action': 'mini_task', 'parameters': {'operation': 'read', 'path': params['path'],
                                                              'offset': offset, 'limit': read_chars}})
            break
        selected.append({'line': index+1, 'text': row})
        characters += len(row)
    end = start+len(selected)-1
    next_line = end+1 if end < len(rows) else None
    return {'source_kind': 'workspace_numbered_source', 'content_sha256': source_sha256(source),
            'start_line': start, 'end_line': end, 'total_lines': len(rows),
            'character_offset': sum(map(len, rows[:start-1])),
            'lines': selected, 'characters_read': characters, 'offset_unit': 'lines', 'page_character_limit': read_chars,
            'next_line': next_line, 'next_call': ({'action': 'mini_task', 'parameters': {
                'operation': 'read_lines', 'path': params['path'], 'start_line': next_line, 'limit': limit}}
                if next_line is not None else None)}


def require_changed(before, after, *, line=None):
    if before == after:
        raise SourceEditError('The proposed edit does not change the saved source; no mutation was committed.',
                              'unchanged_source', before, line=line)
    return after


def guard_source_edit(before, candidate, *, path, line=None, start_line=None, end_line=None, replacement=None):
    """Reject a known introduced source regression before any write or run."""
    try:
        from .workspace_source import source_edit_diagnostic
    except ImportError:
        from workspace_source import source_edit_diagnostic
    diagnostic = source_edit_diagnostic(path, before, candidate, start_line=start_line,
                                        end_line=end_line, replacement=replacement)
    if diagnostic is not None:
        anchor = start_line or line or diagnostic.get('line') or 1
        anchor = min(max(1, anchor), max(1, len(before.splitlines())))
        raise SourceEditError(diagnostic['message'] + ' No source was changed or executed.',
            diagnostic['reason'], before, line=anchor, candidate_sha256=source_sha256(candidate),
            source_diagnostic=diagnostic,
            read={'action': 'mini_task', 'parameters': {'operation': 'read_lines', 'path': path,
                  'start_line': max(1, anchor-3), 'limit': 80}})
    return candidate


def replace_lines(source, params):
    params = validate_mini_task({key: value for key, value in params.items()
                                if key not in {'session_id', 'request_id'}})
    if params['operation'] != 'replace_lines':
        raise ValueError('Numbered source replacement requires replace_lines.')
    start, end = params['start_line'], params['end_line']
    if source_sha256(source) != params['expected_sha256']:
        raise SourceEditError('Saved source changed after inspection; read its current numbered lines before editing.',
            'stale_source', source, line=start, expected_sha256=params['expected_sha256'])
    rows = source.splitlines(keepends=True)
    if start > len(rows) or end > len(rows):
        raise SourceEditError('The inclusive replacement range is outside the saved source.',
                              'line_range', source, line=start, start_line=start, end_line=end)
    replacement = params['replacement']
    # Preserve the boundary with the next untouched line. A missing final
    # newline in the replacement must not glue unrelated statements together.
    if replacement and end < len(rows) and not replacement.endswith(('\n', '\r')):
        last = rows[end-1]
        replacement += '\r\n' if last.endswith('\r\n') else '\r' if last.endswith('\r') else '\n'
    candidate = ''.join(rows[:start-1]) + replacement + ''.join(rows[end:])
    require_changed(source, candidate, line=start)
    return guard_source_edit(source, candidate, path=params['path'], start_line=start,
                             end_line=end, replacement=replacement)


def exact_edit(source, old, new, *, path=None):
    occurrences = source.count(old)
    if occurrences != 1:
        raise SourceEditError(f'Exact old text must occur once; found {occurrences}. Read numbered lines to repair an exact range.',
                              'match_count', source, occurrences=occurrences)
    line = source[:source.index(old)].count('\n')+1
    candidate = require_changed(source, source.replace(old, new, 1), line=line)
    return guard_source_edit(source, candidate, path=path, line=line)
