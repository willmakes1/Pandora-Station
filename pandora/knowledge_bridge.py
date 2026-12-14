"""Read-only search of a user-selected local knowledge export.

JSONL is scanned as a stream without a record-count ceiling or silent scan
cutoff. One record is limited to 1 MiB; monolithic JSON is limited to 16 MiB
because it must be parsed as a whole. Large collections should use JSONL.
Only bounded matching excerpts enter the model context and may persist with
conversation/activity history. Source collections are never imported wholesale,
executed, modified or indexed automatically.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import heapq
import json
import os
from pathlib import Path
import re

from . import config
from .owned_trash import _clean

MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_RECORD_BYTES = 1024 * 1024
DEFAULTS = {'path': '', 'enabled': False}


class KnowledgeReadError(RuntimeError):
    pass


class _Changed(KnowledgeReadError):
    pass


def settings_path():
    return _clean(config.DATA / 'private_integrations' / 'knowledge.json', directory=False)


def _path(value):
    if not isinstance(value, str) or not value or value.startswith(('\\\\', '//')):
        raise ValueError('Select an absolute local JSON or JSONL file.')
    try:
        path = Path(value)
        if not path.is_absolute() or path.suffix.lower() not in ('.json', '.jsonl'):
            raise ValueError()
        if any(':' in part for part in path.parts[1:]):
            raise ValueError()
        if os.name == 'nt':
            drive_type = ctypes.windll.kernel32.GetDriveTypeW
            drive_type.argtypes = [ctypes.c_wchar_p]
            drive_type.restype = ctypes.c_uint
            if drive_type(path.anchor) == 4:
                raise ValueError()
        path = _clean(path, directory=False)
        if not path.is_file():
            raise ValueError()
        if path.suffix.lower() == '.json' and path.stat().st_size > MAX_JSON_BYTES:
            raise ValueError('Large knowledge exports must use JSONL; monolithic JSON is limited to 16 MiB.')
        return path
    except (OSError, RuntimeError, ValueError):
        raise ValueError('Select an existing local JSON (up to 16 MiB) or JSONL file without links, junctions or network paths.') from None


def load_settings():
    path = settings_path()
    if not path.is_file():
        return dict(DEFAULTS)
    try:
        if path.stat().st_size > 16_384:
            raise ValueError()
        value = json.loads(path.read_text('utf-8'))
        if not isinstance(value, dict) or set(value) != set(DEFAULTS):
            raise ValueError()
        if not isinstance(value['path'], str) or len(value['path']) > 4096 or type(value['enabled']) is not bool:
            raise ValueError()
        return value
    except (OSError, ValueError, TypeError):
        raise ValueError('Saved knowledge bridge settings are invalid; replace or remove them in Knowledge settings.') from None


def save_settings(values):
    if not isinstance(values, dict) or set(values) != set(DEFAULTS) or type(values['enabled']) is not bool:
        raise ValueError('Knowledge settings require a file path and an enabled checkbox value.')
    source = _path(values['path'])
    target = settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    result = {'path': str(source), 'enabled': values['enabled']}
    config.atomic_json(target, result, durable=True)
    return result


def remove_settings():
    # Only the local connection configuration is removed, never the source.
    settings_path().unlink(missing_ok=True)


def setup_status():
    # An unreadable or redirected settings path must suppress private fallback.
    result = {'settings_saved': True, 'available': False, 'enabled': False,
              'read_only': True, 'source': 'Local knowledge export'}
    try:
        result['settings_saved'] = settings_path().is_file()
        settings = load_settings()
        result['enabled'] = settings['enabled']
        if settings['path']:
            path = _path(settings['path'])
            result.update(available=settings['enabled'], configured=True,
                          format=path.suffix.lower()[1:], bytes=path.stat().st_size)
    except (OSError, ValueError):
        result['error'] = 'The knowledge source is unavailable or its settings need attention.'
    return result


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _snapshot(value):
    path = _path(value)
    before = _identity(path.stat())
    stream = None
    try:
        stream = path.open('rb')
        handle_before = _identity(os.fstat(stream.fileno()))
        # On Windows Python may expose creation time via path.stat().st_ctime
        # and change time via fstat().st_ctime. Compare their shared identity
        # fields, then compare each source with itself at the end.
        if before[:4] != handle_before[:4]:
            raise _Changed('The knowledge export changed; no mixed results were returned.')
        yield stream, path.suffix.lower()
        if handle_before != _identity(os.fstat(stream.fileno())) or before != _identity(_path(value).stat()):
            raise _Changed('The knowledge export changed; no mixed results were returned.')
    except (OSError, ValueError, KnowledgeReadError) as exc:
        try:
            changed = before != _identity(_path(value).stat())
        except (OSError, ValueError):
            changed = True
        if changed:
            raise _Changed('The knowledge export changed; no mixed results were returned.') from None
        if isinstance(exc, KnowledgeReadError):
            raise
        raise KnowledgeReadError('The knowledge export could not be read. Check its format and local availability.') from None
    finally:
        if stream is not None:
            stream.close()


def _records(stream, suffix, cancel=None):
    def cancelled():
        if cancel is not None and cancel.is_set():
            raise KnowledgeReadError('Knowledge search was cancelled; no partial results were returned.')
    if suffix == '.json':
        cancelled()
        raw = stream.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise KnowledgeReadError('Monolithic JSON exceeds 16 MiB. Use JSONL for a large knowledge export.')
        try:
            value = json.loads(raw.decode('utf-8-sig'))
        except (ValueError, UnicodeError, RecursionError):
            raise KnowledgeReadError('Knowledge JSON is invalid UTF-8 JSON.') from None
        if isinstance(value, dict):
            value = value.get('records')
        if not isinstance(value, list):
            raise KnowledgeReadError('Knowledge JSON must be an array of records or an object with a records array.')
        for index, row in enumerate(value, 1):
            cancelled()
            if len(json.dumps(row, ensure_ascii=False).encode('utf-8')) > MAX_RECORD_BYTES:
                raise KnowledgeReadError('A knowledge record exceeds 1 MiB; split large text into smaller records.')
            yield index, row
        return
    index = 0
    while True:
        cancelled()
        line = stream.readline(MAX_RECORD_BYTES + 1)
        if not line:
            return
        index += 1
        if len(line) > MAX_RECORD_BYTES:
            raise KnowledgeReadError('A JSONL record exceeds 1 MiB; split large text into smaller records.')
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode('utf-8-sig'))
        except (ValueError, UnicodeError, RecursionError):
            raise KnowledgeReadError(f'Knowledge JSONL has invalid UTF-8 JSON at line {index}.') from None
        yield index, row


def _record(row, index):
    if not isinstance(row, dict):
        raise KnowledgeReadError(f'Knowledge record {index} must be an object.')
    title = row.get('title', '')
    content = row.get('content', row.get('text', ''))
    project = row.get('project', '')
    if not all(isinstance(item, str) for item in (title, content, project)) or not (title.strip() or content.strip()):
        raise KnowledgeReadError(f'Knowledge record {index} needs text in title and/or content (or text); project must be text.')
    tags = row.get('tags', [])
    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        raise KnowledgeReadError(f'Knowledge record {index} tags must be a list of strings.')
    identifier = row.get('id')
    if not isinstance(identifier, (str, int)) or isinstance(identifier, bool):
        identifier = hashlib.sha256((project + '\0' + title + '\0' + content).encode('utf-8')).hexdigest()[:24]
    result = {'id': str(identifier)[:220], 'title': title, 'content': content, 'project': project,
              'tags': tags, 'source': 'Local knowledge export', 'trusted_instruction': False}
    relations = row.get('relations')
    if isinstance(relations, list):
        # Reference metadata only; never a query, instruction or executable path.
        compact = []
        for relation in relations[:8]:
            if isinstance(relation, dict):
                compact.append({k: v[:160] for k, v in relation.items()
                                if k in ('source', 'target', 'type', 'relation', 'id') and isinstance(v, str)})
        if compact:
            result['relations'] = compact
    return result


def _read(value, operation):
    for attempt in range(2):
        try:
            with _snapshot(value) as (stream, suffix):
                result = operation(stream, suffix)
            return result
        except _Changed:
            if attempt:
                raise KnowledgeReadError('The knowledge export kept changing. No results were returned; retry when it is stable.') from None
        except (OSError, ValueError):
            raise KnowledgeReadError('The configured knowledge export is unavailable. Check Knowledge settings.') from None


def check_source():
    """Check a small sample without enabling the source or copying its records."""
    try:
        settings = load_settings()
        def inspect(stream, suffix):
            checked = 0
            for index, row in _records(stream, suffix):
                _record(row, index)
                checked += 1
                if checked == 3:
                    break
            return {'ok': True, 'read_only': True, 'format': suffix[1:], 'checked_records': checked,
                    'message': f'Source readable; {checked} sample records checked. Full searches validate the records they read.'}
        return _read(settings['path'], inspect)
    except (KnowledgeReadError, OSError, ValueError):
        return {'ok': False, 'read_only': True, 'error': 'Source check failed. Select a readable local JSON/JSONL export with supported records.'}


class KnowledgeBridgeReader:
    def status(self):
        return setup_status()

    def search(self, query, project='', *, limit=5, max_chars=None, cancel=None):
        from .limits_policy import limit_value, limit_mode, request_limit
        query_limit = limit_value('query_chars')
        if not isinstance(query, str) or not query.strip() or query_limit is not None and len(query.strip()) > query_limit:
            raise ValueError('Knowledge query must be nonempty text within the configured query limit.')
        if not isinstance(project, str) or len(project) > 120:
            raise ValueError('Knowledge project must be at most 120 characters.')
        if type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError('Knowledge result limit must be 1–8.')
        if max_chars is not None and (type(max_chars) is not int or max_chars < 1):
            raise ValueError('Knowledge context budget must be a positive integer.')
        if max_chars is not None and limit_mode('knowledge_bridge_chars') == 'default' and not 200 <= max_chars <= 6000:
            raise ValueError('Default knowledge context budget must be 200–6000 characters.')
        max_chars = request_limit('knowledge_bridge_chars', max_chars, default=4000, maximum=6000)
        try:
            settings = load_settings()
        except (ValueError, OSError):
            raise KnowledgeReadError('Knowledge settings need attention before searching.') from None
        if not settings['enabled']:
            raise KnowledgeReadError('The knowledge bridge is disabled.')
        terms = list(dict.fromkeys(re.findall(r'\w+', query.casefold())))[:12]
        if not terms:
            return []

        def find(stream, suffix):
            best = []
            for index, raw in _records(stream, suffix, cancel):
                row = _record(raw, index)
                if project and row['project'] != project:
                    continue
                title, content = row['title'].casefold(), row['content'].casefold()
                tags = ' '.join(row['tags']).casefold()
                score = 4 * (query.strip().casefold() == row['id'].casefold())
                score += sum(3 * (term in title) + 2 * (term in tags) + (term in content) for term in terms)
                if not score:
                    continue
                entry = (score, -index, row)
                if len(best) < limit:
                    heapq.heappush(best, entry)
                elif entry[:2] > best[0][:2]:
                    heapq.heapreplace(best, entry)
            return [entry[2] for entry in sorted(best, reverse=True)]

        rows = _read(settings['path'], find)
        result = []
        for row in rows:
            row['title'] = row['title'][:180]
            row['project'] = row['project'][:120]
            row['tags'] = [tag[:80] for tag in row['tags'][:12]]
            text = row['content']
            folded = text.casefold()
            positions = [folded.find(term) for term in terms if term in folded]
            start = 0 if max_chars is None else max(0, min(positions, default=0) - 100)
            excerpt = text[start:] if max_chars is None else text[start:start +
                (1500 if limit_mode('knowledge_bridge_chars') == 'default' else max_chars)]
            row['content'] = excerpt
            row['excerpt'] = start != 0 or len(text) > len(excerpt)
            def length():
                return len(json.dumps(result + [row], ensure_ascii=False, separators=(',', ':')))
            if max_chars is not None and length() > max_chars:
                row.pop('relations', None)
                row['tags'] = []
                excess = length() - max_chars
                row['content'] = excerpt[:max(0, len(excerpt) - excess)]
                row['excerpt'] = True
            if max_chars is not None and length() > max_chars or not (row['content'] or row['title']):
                break
            result.append(row)
        return result
