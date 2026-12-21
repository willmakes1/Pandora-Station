"""Turn guest output into source links. Never open a path outside the current manifest."""
from __future__ import annotations

import re

_ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
_LOCATION = re.compile(
    r'''(?:File\s+"(?P<py>[^"]+)",\s+line\s+(?P<pyn>\d{1,9})|'''
    r'''(?P<src>(?:res://|file://)?[\w./+@-]+\.[\w+]+):(?P<line>\d{1,9})(?::(?P<col>\d{1,9}))?)''')
_ERROR = re.compile(r'\b(?:\w*errors?|\w*exception|failed|failures?|fatal|panic|traceback|warnings?)\b|\[FAIL\]', re.I)
_ZERO_COUNT = re.compile(r'(?<![\w.])0\s+(?:failed|failures?|errors?|warnings?)\b', re.I)
_TEST = re.compile(r'^(?:test[_\s]|(?:ok|not ok) \d|\[?(?:PASS|FAIL|SKIP|PASSED|FAILED|SKIPPED)\b|'
                   r'.*::test_\w+|.*\b\d+ (?:passed|failed|skipped|tests? run)\b|Ran \d+ tests?\b)', re.I)

# Coarse labels for untrusted output. Never copy an arbitrary path, command
# or log excerpt into a reusable checkpoint or derive an edit from it.
_SIGNALS = (
    ('resource_open_error', re.compile(r'\b(?:cannot open file|no such file or directory|FileNotFoundError|ENOENT)\b', re.I)),
    ('dependency_error', re.compile(r'\b(?:ModuleNotFoundError|cannot find module|ImportError|missing dependency)\b', re.I)),
    ('syntax_error', re.compile(r'\b(?:SyntaxError|syntax error|parse error|parser error)\b', re.I)),
)


def failed_log_review(payload, page):
    """Describe a returned byte page, never certify what the model understood."""
    if not isinstance(page, dict) or not isinstance(page.get('content'), str):
        return None
    begin, end = page.get('offset'), page.get('next_offset')
    expired = page.get('truncated') is True
    if (type(begin) is not int or type(end) is not int or begin < 0
            or not 0 <= end - begin <= payload['limit']
            or begin != payload['offset'] and not (expired and begin > payload['offset'])
            or bool(end - begin) != bool(page['content'])):
        return None
    # Older VMs did not report has_more. A full page may be the final
    # one, so never require a read to establish EOF for those receipts.
    more = page.get('has_more')
    if more is True and end == begin or more is not None and type(more) is not bool:
        return None
    state = ('more_output' if more else 'end_unknown' if more is None and end - begin == payload['limit']
             else 'observed')
    review = {'state': state, 'offset': begin}
    if state != 'observed':
        review['next_offset'] = end
    if expired:
        review['earlier_output_expired'] = True
    for index, line in enumerate(page['content'].splitlines(), 1):
        for signal, match in _SIGNALS:
            if match.search(line[:2048]):
                review.update(signal=signal, page_line_1based=index, source='untrusted_log')
                return review
    return review


def source_location(line, manifest):
    match = _LOCATION.search(line[:2048])
    if not match:
        return None
    path = (match['src'] or match['py']).removeprefix('file://').removeprefix('res://')
    if path.startswith('./'):
        path = path[2:]
    if '..' in path.split('/') or '\\' in path:
        return None
    path = path.removeprefix('/work/')
    if not path or path not in manifest:
        return None
    return path, max(1, int(match['line'] or match['pyn'])), max(1, int(match['col'] or 1))


def output_rows(text, manifest):
    """Keep test observations separate from launch status and unsupported success guesses."""
    for raw in text.splitlines():
        line = _ANSI.sub('', raw[:2048]).strip()
        if not line:
            continue
        location = source_location(line, manifest)
        if _TEST.search(line):
            yield 'tests', line, location
        if _ERROR.search(_ZERO_COUNT.sub('', line)) or location and (line.startswith('File "') or 'res://' in line):
            yield 'problems', line, location


def read_run_logs(client, run_id, offset):
    """Drain an exited run even if its last output spans many transport pages."""
    from .project_contract import MAX_LOG_PAGE
    chunks = []
    truncated = False
    while True:
        result = client.logs(run_id, offset)
        run = result['run']
        if run.get('run_id') != run_id:
            raise ValueError('Run log identity changed.')
        page = result.get('logs') or {}
        begin = page.get('offset', offset)
        after = page.get('next_offset', begin)
        if after is None:
            after = begin
        if type(begin) is not int or type(after) is not int or begin < offset or after < begin:
            raise ValueError('The project log cursor moved backwards.')
        if page.get('truncated') or begin > offset:
            truncated = True
            chunks.append('\n[Earlier output expired in the VM]\n')
        chunks.append(page.get('content', ''))
        if run.get('state') in ('starting', 'running', 'building', 'launching') or after - begin < MAX_LOG_PAGE:
            return dict(result, logs={'content': ''.join(chunks), 'next_offset': after, 'truncated': truncated})
        offset = after
