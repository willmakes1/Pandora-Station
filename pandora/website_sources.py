"""Read-only, bounded projections of saved work for local project websites.

Never opens Kuzu, performs inference, executes code, or searches the network.
Only explicit publishing manifests and allowlisted canonical work fields are
rendered. Conversation logs, prompts, credentials and arbitrary VM files are
not sources. Presentation counts never imply eligibility or completed work.
"""
from __future__ import annotations

from copy import deepcopy
from contextlib import closing
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import sqlite3
from urllib.parse import urlsplit

MAX_MANIFEST_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_SOURCE_FILES = 256
MAX_TABLE_ROWS = 2000
_CACHE = {}
_CACHE_BYTES = 0
_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z')
_STATES = {'planned', 'in_progress', 'developing', 'review', 'completed', 'failed', 'parked', 'archived'}


def _text(value, default=''):
    return value if isinstance(value, str) else default


def _scalar(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return value if isinstance(value, float) and math.isfinite(value) else ''


def _stamp(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        try:
            return datetime.fromtimestamp(value, timezone.utc).isoformat()
        except (ValueError, OverflowError, OSError):
            return ''
    return _text(value)


def _safe_file(root, relative):
    root, relative = Path(root), Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Source path leaves its owned directory.')
    path = root / relative
    for entry in (root, *[root.joinpath(*relative.parts[:i]) for i in range(1, len(relative.parts)+1)]):
        if entry.is_symlink() or (hasattr(entry, 'is_junction') and entry.is_junction()):
            raise ValueError('Linked website sources are not supported.')
    path.resolve().relative_to(root.resolve())
    return path


def _read_json(root, relative, *, maximum=MAX_SOURCE_BYTES, loader=None):
    global _CACHE_BYTES
    path = _safe_file(root, relative)
    stat = path.stat()
    if not path.is_file() or stat.st_size > maximum:
        raise ValueError('Website source exceeds its read budget.')
    key = (str(path.absolute()), stat.st_mtime_ns, stat.st_size, loader is not None)
    if key not in _CACHE:
        value = loader(path) if loader else json.loads(path.read_text('utf8'))
        if stat.st_size > 64 * 1024 * 1024:
            return value
        if len(_CACHE) >= 128 or _CACHE_BYTES + stat.st_size > 64 * 1024 * 1024:
            _CACHE.clear()
            _CACHE_BYTES = 0
        _CACHE[key] = value
        _CACHE_BYTES += stat.st_size
    return deepcopy(_CACHE[key])


def _files(root, pattern):
    paths = sorted(Path(root).glob(pattern))
    return paths[:MAX_SOURCE_FILES], max(0, len(paths)-MAX_SOURCE_FILES)


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise ValueError('Artifact paths must be relative POSIX paths.')
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {'.', '..'} or p.startswith('.') for p in value.split('/')) or ':' in value:
        raise ValueError('Artifact paths must remain inside their workspace area.')
    return str(path)


def _table(value):
    if not isinstance(value, dict) or not isinstance(value.get('columns'), list) or not isinstance(value.get('rows'), list):
        raise ValueError('Website tables need columns and rows.')
    columns = []
    for column in value['columns']:
        if not isinstance(column, dict) or not _ID.fullmatch(_text(column.get('key'))):
            raise ValueError('Invalid table column key.')
        item = {'key': column['key'], 'label': _text(column.get('label'), column['key'])}
        if column.get('type') in {'number', 'text'}:
            item['type'] = column['type']
        columns.append(item)
    if not columns or len(columns) > 32:
        raise ValueError('Website tables support 1–32 columns.')
    rows = [{c['key']: _scalar(row.get(c['key'])) for c in columns}
            for row in value['rows'][:MAX_TABLE_ROWS] if isinstance(row, dict)]
    result = {'title': _text(value.get('title'), 'Saved data'), 'columns': columns, 'rows': rows}
    if isinstance(value.get('description'), str): result['description'] = value['description']
    if isinstance(value.get('note'), str): result['note'] = value['note']
    if len(value['rows']) > len(rows):
        result['note'] = f"Showing {len(rows)} of {len(value['rows'])} saved rows."
    return result


def _source_reference(value):
    if not isinstance(value, dict) or value.get('area') not in {'work', 'data'}:
        raise ValueError('Dataset sources must select work or data.')
    source = {'area': value['area'], 'path': _relative(value.get('path'))}
    format = value.get('format') or PurePosixPath(source['path']).suffix.lower().lstrip('.')
    if format not in {'csv', 'json'}:
        raise ValueError('Dataset sources must be CSV or JSON.')
    source['format'] = format
    pointer = value.get('pointer', '')
    if not isinstance(pointer, str) or pointer and not pointer.startswith('/') or re.search(r'~(?![01])', pointer):
        raise ValueError('Dataset pointer must be a JSON pointer.')
    if pointer and format != 'json': raise ValueError('Only JSON datasets accept a pointer.')
    source['pointer'] = pointer
    if 'sha256' in value:
        if not isinstance(value['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', value['sha256']):
            raise ValueError('Dataset sha256 must be a saved content hash.')
        source['sha256'] = value['sha256']
    return source


def parse_manifest(document, *, source='manifest'):
    """Project-content manifest. Unknown fields are never copied into output."""
    if not isinstance(document, dict) or document.get('schema_version') != 1:
        raise ValueError('Website manifest schema_version must be 1.')
    project = document.get('project')
    if not isinstance(project, dict) or not _ID.fullmatch(_text(project.get('id'))) or not _text(project.get('title')).strip():
        raise ValueError('Website manifest needs project.id and project.title.')
    status = project.get('status', 'in_progress')
    if status not in _STATES:
        raise ValueError('Unknown project display status.')
    result = {'id': project['id'], 'title': project['title'], 'summary': _text(project.get('summary')),
              'status': status, 'updated_at': _stamp(project.get('updated_at')), 'kind': _text(project.get('kind'), 'general'),
              'source': source, 'featured': project.get('featured') is True, 'artifacts': [], 'metrics': [],
              'tables': [], 'table_sources': [], 'notes': [], 'verification': {'ready': False, 'source': 'author',
                  'meaning': 'Authored project content; verification is not independently established.'}}
    result['_provided'] = list(project)
    for artifact in project.get('artifacts', []):
        if not isinstance(artifact, dict) or artifact.get('area') not in {'work', 'data'}:
            raise ValueError('Authored artifacts must select the work or data area.')
        item = {'area': artifact['area'], 'path': _relative(artifact.get('path')),
                'label': _text(artifact.get('label'), PurePosixPath(artifact['path']).name),
                'kind': _text(artifact.get('kind'), 'file'), 'verified': False}
        if isinstance(artifact.get('sha256'), str) and re.fullmatch('[0-9a-f]{64}', artifact['sha256']):
            item['sha256'] = artifact['sha256']
        if artifact.get('preview') is True:
            item['preview'] = True
        result['artifacts'].append(item)
    for metric in project.get('metrics', []):
        if isinstance(metric, dict) and isinstance(metric.get('label'), str):
            result['metrics'].append({'label': metric['label'], 'value': _scalar(metric.get('value')),
                                      'detail': _text(metric.get('detail'))})
    for table in project.get('tables', []):
        if isinstance(table, dict) and 'source' in table:
            value = _table(dict(table, rows=[]))
            value['source'] = _source_reference(table['source'])
            result['table_sources'].append(value)
        else:
            result['tables'].append(_table(table))
    result['notes'] = [note for note in project.get('notes', []) if isinstance(note, str)]
    if isinstance(project.get('verification'), dict):
        meaning = _text(project['verification'].get('meaning'))
        if meaning:
            result['verification']['author_statement'] = meaning
    domain = project.get('discovery_source')
    if isinstance(domain, str) and re.fullmatch(r'[a-zA-Z0-9.-]+', domain):
        result['discovery_source'] = domain.lower()
    reference = project.get('verification_ref')
    if isinstance(reference, dict) and _ID.fullmatch(_text(reference.get('agenda_id'))):
        result['verification_ref'] = {'agenda_id': reference['agenda_id']}
    return result


def _merge_project(projects, incoming):
    """A publishing manifest curates a canonical record without discarding it."""
    previous = projects.get(incoming['id'])
    if not previous:
        projects[incoming['id']] = incoming
        return
    provided = set(incoming.get('_provided', []))
    for key in ('title', 'summary', 'status', 'updated_at', 'kind', 'featured', 'discovery_source', 'verification_ref'):
        if key in provided and not (key == 'status' and previous.get('_lifecycle_authoritative')):
            previous[key] = incoming[key]
    for key in ('artifacts', 'metrics', 'tables', 'table_sources', 'notes'):
        for value in incoming.get(key, []):
            previous.setdefault(key, [])
            if value not in previous[key]:
                previous[key].append(value)
    previous['curation_source'] = incoming['source']


def _resolve_pointer(value, pointer):
    for part in pointer.split('/')[1:] if pointer else []:
        key = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list) and re.fullmatch('0|[1-9][0-9]*', key):
            value = value[int(key)]
        elif isinstance(value, dict):
            value = value[key]
        else:
            raise ValueError('Dataset pointer was not found.')
    return value


def _saved_views(project, vm_reader, cache):
    """Explicit file references only; no network, inference, or implicit scans."""
    def read(area, path):
        key = (area, path)
        if key not in cache:
            if vm_reader is None or not callable(getattr(vm_reader, 'read_file', None)):
                raise ValueError('Workspace source unavailable.')
            raw = vm_reader.read_file(area, path, MAX_SOURCE_BYTES)
            if not isinstance(raw, bytes) or len(raw) > MAX_SOURCE_BYTES:
                raise ValueError('Incomplete or oversized dataset.')
            if sum(len(value) for value in cache.values()) + len(raw) > 64 * 1024**2:
                raise ValueError('Website reference read budget reached.')
            cache[key] = raw
        return cache[key]
    for table in project.pop('table_sources', []):
        source = table['source']
        try:
            raw = read(source['area'], source['path'])
            digest = hashlib.sha256(raw).hexdigest()
            if source.get('sha256') and source['sha256'] != digest:
                raise ValueError('Source revision changed.')
            text = raw.decode('utf-8-sig')
            if source['format'] == 'csv':
                records, total = [], 0
                for record in csv.DictReader(StringIO(text)):
                    total += 1
                    if len(records) < MAX_TABLE_ROWS: records.append(record)
            else:
                records = _resolve_pointer(json.loads(text), source.get('pointer', ''))
            if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
                raise ValueError('Dataset must select an array of records.')
            if source['format'] == 'json': total = len(records)
            rows, invalid = [], 0
            for row in records[:MAX_TABLE_ROWS]:
                selected = {}
                for col in table['columns']:
                    value = row.get(col['key'])
                    if col.get('type') == 'number' and value is not None:
                        try:
                            if isinstance(value, bool) or isinstance(value, (dict, list)): raise ValueError()
                            value = float(value)
                            if not math.isfinite(value): raise ValueError()
                        except (ValueError, TypeError):
                            value = None; invalid += 1
                    selected[col['key']] = _scalar(value)
                rows.append(selected)
            projected = _table(dict(table, rows=rows))
            projected['source_sha256'] = digest
            projected['note'] = f'{len(rows)} of {total} saved rows · {invalid} unavailable numeric values. '
            projected['note'] += 'Saved data only; not a new analysis or verification.'
            project['tables'].append(projected)
        except (OSError, ValueError, TypeError, KeyError, IndexError, UnicodeError, RuntimeError, csv.Error):
            project['notes'].append('Dataset unavailable or changed: ' + table['title'] + '. Check its selected file and revision.')
    for artifact in project['artifacts']:
        if artifact.get('preview') is not True or artifact.get('area') not in {'work', 'data'}:
            continue
        if PurePosixPath(artifact['path']).suffix.lower() not in {'.py', '.txt', '.md', '.json', '.csv'}:
            continue
        try:
            raw = read(artifact['area'], artifact['path'])
            if artifact.get('sha256') and hashlib.sha256(raw).hexdigest() != artifact['sha256']:
                raise ValueError('Preview revision changed.')
            text = raw.decode('utf-8-sig')
            artifact['preview_text'] = text[:12000]
            artifact['preview_excerpt'] = len(text) > 12000
            artifact['preview_sha256'] = hashlib.sha256(raw).hexdigest()
        except (OSError, ValueError, UnicodeError, TypeError, RuntimeError):
            artifact['preview_unavailable'] = True


def _ledger_verification(root, project):
    reference = project.get('verification_ref')
    if not reference:
        return
    path = _safe_file(root, 'project_verification.sqlite')
    if not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=.2)) as db:
        db.execute('PRAGMA query_only=ON')
        row = db.execute('SELECT revision,verification FROM agenda WHERE id=?', (reference['agenda_id'],)).fetchone()
    if not row or not row[1]:
        return
    receipt = json.loads(row[1])
    if (receipt.get('workspace_revision') != row[0] or receipt.get('completion_verified') is not True
            or receipt.get('passed') is not True):
        return
    evidence = {(r.get('area', '').lstrip('/'), r.get('path')): r for r in receipt.get('evidence', [])
                if isinstance(r, dict) and re.fullmatch('[0-9a-f]{64}', _text(r.get('sha256')))}
    declared = [a for a in project['artifacts'] if a.get('area') in {'work', 'data'}]
    if not declared or any((a['area'], a['path']) not in evidence for a in declared):
        return
    for artifact in declared:
        proof = evidence[(artifact['area'], artifact['path'])]
        artifact.update(sha256=proof['sha256'], bytes=proof.get('bytes'), verified=True)
    project['verification'] = {'ready': True, 'source': 'project_verification_ledger',
        'agenda_id': reference['agenda_id'], 'revision': row[0],
        'meaning': _text(receipt.get('limits'), 'Only the declared files and referenced executed checks are covered.'),
        'requires_artifact_hash_check': True}


def _heads(state, kind):
    return [versions[-1]['payload'] for versions in state.get('records', {}).get(kind, {}).values() if versions]


def _research_project(root, path):
    from .research_workspace import MAX_FILE_BYTES, _load
    state = _read_json(root, path.relative_to(root), maximum=MAX_FILE_BYTES, loader=_load)
    task = state['task']
    counts = {kind: len(rows) for kind, rows in state['records'].items()}
    project = {'id': 'research-'+task['id'], 'title': task['title'], 'summary': 'Saved cited research records and numerical analysis.',
               '_canonical_source_sha256': state['sha256'],
               'status': 'in_progress', 'updated_at': state['updated_at'], 'kind': 'research',
               'source': 'saved_research_workspace', 'featured': False, 'artifacts': [], 'tables': [],
               'metrics': [{'label': kind.capitalize(), 'value': counts.get(kind, 0), 'detail': 'Saved records'}
                           for kind in ('candidates', 'evidence', 'assessments', 'rankings')],
               'notes': ['Saved estimates are not proven outcomes. No trading is performed by this website.'],
               'verification': {'ready': False, 'meaning': 'Saved records; no fresh completion receipt has been established.'}}
    candidates = _heads(state, 'candidates')
    if candidates:
        project['tables'].append(_table({'title': 'Candidate ledger', 'columns': [
            {'key': 'title', 'label': 'Candidate'}, {'key': 'outcome', 'label': 'Outcome'},
            {'key': 'eligibility', 'label': 'Eligibility'}, {'key': 'price', 'label': 'Saved price'}],
            'rows': [{'title': row['title'], 'outcome': row.get('outcome', ''),
                      'eligibility': row.get('eligibility', 'Unverified'), 'price': row.get('price', {}).get('value')}
                     for row in candidates]}))
    rankings = _heads(state, 'rankings')
    if rankings:
        latest = max(rankings, key=lambda r: r.get('as_of', ''))
        fields = [('rank', 'Rank'), ('title', 'Candidate'), ('outcome', 'Outcome'), ('probability', 'Estimate'),
                  ('probability_low', 'Low'), ('probability_high', 'High'), ('price', 'Price'),
                  ('expected_profit', 'Expected profit'), ('expected_value', 'Expected unit value')]
        if latest.get('rows'):
            project['tables'].append(_table({'title': 'Saved ranking · '+_text(latest.get('as_of')),
                'columns': [{'key': key, 'label': label} for key, label in fields if any(key in row for row in latest['rows'])],
                'rows': latest['rows']}))
        project['notes'].append(_text(latest.get('meaning'), 'Ranked values depend on supplied estimates.'))
    # Reports are intentionally published by research_workspace only after its
    # arithmetic/dependency check. Expose downloads, not raw assessment prose.
    reports, _ = _files(root, f'research_workspaces/{task["id"]}/artifacts/*.json')
    for report_path in reports:
        report = _read_json(root, report_path.relative_to(root))
        verification = report.get('verification', {})
        ranking = report.get('ranking', {})
        current = state['records']['rankings'].get(ranking.get('payload', {}).get('id'), [])
        if (verification.get('arithmetic_reproducible') is True and verification.get('inputs_current') is True
                and current and current[-1].get('sha256') == ranking.get('sha256') == verification.get('ranking_sha256')):
            from .research_workspace import _freshness
            stale = _freshness(state, ranking, datetime.now(timezone.utc), data_root=root, check_library=False)
            project['verification'] = {'ready': not stale, 'arithmetic_at_publication': True,
                'source': 'research_publish_receipt', 'meaning': 'Saved arithmetic receipt and local dependency freshness only. Forecast accuracy and external source/library changes are not certified.',
                'stale_reasons': stale, 'requires_artifact_hash_check': True}
            for artifact in (report_path, report_path.with_suffix('.csv')):
                try:
                    item = _safe_file(root, artifact.relative_to(root))
                    if item.is_file():
                        project['artifacts'].append({'area': 'host', 'path': artifact.relative_to(root).as_posix(),
                            'label': artifact.name, 'kind': 'document', 'verified': True,
                            'sha256': hashlib.sha256(item.read_bytes()).hexdigest()})
                except ValueError:
                    continue
    return project


def _design_project(root, path):
    board = _read_json(root, path.relative_to(root))
    if board.get('id') != path.parent.name:
        raise ValueError('Design identity mismatch.')
    status = board.get('status', 'developing')
    project = {'id': 'design-'+board['id'], 'title': _text(board.get('title'), board['id']),
               'summary': 'Saved design revisions and visual artifacts.', 'status': status if status in _STATES else 'developing',
               'updated_at': _stamp(board.get('updated')), 'kind': 'design', 'source': 'saved_design_history',
               'artifacts': [], 'metrics': [{'label': 'Saved images', 'value': len(board.get('images', [])), 'detail': 'Concepts and iterations'}],
               'tables': [], 'notes': ['Images and authored reviews do not independently verify geometry, fit or manufacture.'],
               'featured': False, 'verification': {'ready': False, 'meaning': 'Saved design history; completion not established.'}}
    images = board.get('images', [])
    images = sorted(images, key=lambda image: (image.get('id') == board.get('active_image_id'), image.get('sequence', 0)), reverse=True)
    for image in images[:12]:
        filename = image.get('reference_file') or image.get('file')
        if not isinstance(filename, str) or Path(filename).name != filename:
            continue
        relative = path.parent.relative_to(root) / filename
        candidate = _safe_file(root, relative)
        if candidate.is_file():
            project['artifacts'].append({'area': 'host', 'path': relative.as_posix(), 'kind': 'image',
                'label': _text(image.get('label'), _text(image.get('kind'), 'Design image')), 'verified': False,
                'sha256': image.get('reference_sha256') if image.get('reference_file') else image.get('sha256')})
    if len(images) > 12:
        project['notes'].append(f'Showing 12 of {len(images)} saved images, including the active image.')
    return project


def _public_discovery(root):
    """Metadata-only inventory. Never serialize fetched bodies/headers/query strings."""
    sources = {}
    files, omitted = _files(root, 'public_fetch_cache/*.json')
    for path in files:
        try:
            cached = _read_json(root, path.relative_to(root))
            response = cached.get('response', {})
            parsed = urlsplit(response.get('url', ''))
            if parsed.scheme not in {'https', 'http'} or not parsed.hostname or parsed.username or parsed.password or response.get('http_status') != 200:
                continue
            body = response.get('body')
            body = json.loads(body) if isinstance(body, str) else body
            records = body if isinstance(body, list) else next((body[k] for k in ('records', 'items', 'results', 'data', 'markets')
                        if isinstance(body, dict) and isinstance(body.get(k), list)), [])
            source = sources.setdefault(parsed.hostname.lower(), {'records': {}, 'record_times': {}, 'snapshots': 0, 'updated_at': ''})
            source['snapshots'] += 1
            source['updated_at'] = max(source['updated_at'], _text(response.get('fetched_at')))
            for record in records:
                if not isinstance(record, dict):
                    continue
                identifier = str(record.get('id') or hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest())
                safe = {'title': _text(record.get('question') or record.get('title') or record.get('name'), 'Untitled record'),
                        'candidate': _text(record.get('titleShort') or record.get('subtitle')),
                        'source_date': _text(record.get('endDate') or record.get('date')), 'review': 'Unverified'}
                observed = _text(response.get('fetched_at'))
                if observed >= source['record_times'].get(identifier, ''):
                    source['records'][identifier] = safe
                    source['record_times'][identifier] = observed
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return sources, omitted


def _attach_discovery(project, sources):
    source = sources.get(project.get('discovery_source'))
    if not source:
        return
    project['metrics'] = [m for m in project['metrics'] if m['label'] not in {'Raw records saved', 'Source snapshots'}]
    project['metrics'][:0] = [
        {'label': 'Raw records saved', 'value': len(source['records']), 'detail': 'Not eligibility or research completion'},
        {'label': 'Source snapshots', 'value': source['snapshots'], 'detail': 'Saved successful responses'}]
    project['updated_at'] = max(project['updated_at'], source['updated_at'])
    project['tables'].append(_table({'title': 'Saved discovery records · unverified', 'columns': [
        {'key': 'title', 'label': 'Source title'}, {'key': 'candidate', 'label': 'Candidate'},
        {'key': 'source_date', 'label': 'Source date'}, {'key': 'review', 'label': 'Review'}],
        'rows': list(source['records'].values())}))
    project['notes'].append('Source dates and raw counts are unverified metadata, not completed research or a ranking.')


def _apply_lifecycle(root, projects, source_status):
    """Join exact saved identities, never inferred topics or the live graph."""
    path = _safe_file(root, 'website_lifecycle.json')
    if not path.exists():
        return  # Old installations keep their existing presentation behavior.
    try:
        index = _read_json(root, 'website_lifecycle.json', maximum=8 * 1024**2)
        if index.get('version') != 1 or not isinstance(index.get('tasks'), list) or not isinstance(index.get('deleted'), dict):
            raise ValueError('Unknown lifecycle index.')
        bindings = {}
        links = _safe_file(root, 'research_workspace_links.json')
        if links.exists():
            links = _read_json(root, 'research_workspace_links.json', maximum=4 * 1024**2)
            for row in links['bindings']:
                for scope in row['scope_keys']:
                    if scope.startswith('work:'):
                        bindings.setdefault(scope[5:], set()).add('research-' + row['task_id'])
        design_links = {}
        ledger = _safe_file(root, 'project_verification.sqlite')
        if ledger.is_file():
            with closing(sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro', uri=True, timeout=.2)) as db:
                db.execute('PRAGMA query_only=ON')
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agenda_design'").fetchone():
                    for agenda_id, project_id in db.execute('SELECT agenda_id,project FROM agenda_design'):
                        design_links.setdefault(agenda_id, set()).add('design-' + project_id)
        states = {}
        for task in index['tasks']:
            targets = set(bindings.get(task['id'], ()))
            project_id = task.get('project_id')
            if project_id in projects:
                targets.add(project_id)
            elif project_id:
                # Raw project IDs require an unambiguous existing canonical match.
                matches = [key for key in ('research-'+project_id, 'design-'+project_id) if key in projects]
                if len(matches) == 1: targets.add(matches[0])
            for agenda_id in task.get('agenda_ids', []):
                targets.update(design_links.get(agenda_id, ()))
            for target in targets:
                states.setdefault(target, set()).add(task['status'])
        for key, project in projects.items():
            deleted = index['deleted'].get(key)
            if deleted is not None:
                current = project.get('_canonical_source_sha256')
                # A new canonical revision can intentionally reuse an ID. An
                # old manifest or a partially deleted unchanged source cannot.
                if not current or current == deleted.get('source_sha256'):
                    project['status'] = 'archived'
                    continue
            statuses = states.get(key)
            if not statuses or project['status'] in {'archived', 'parked'}:
                continue
            if statuses <= {'archived', 'paused'}:
                project['status'] = 'archived' if statuses == {'archived'} else 'parked'
            elif statuses <= {'completed', 'archived'}:
                project['status'] = 'completed'
            elif 'in_progress' in statuses:
                project['status'] = 'in_progress'
            elif 'blocked' in statuses:
                project['status'] = 'blocked'
            else:
                project['status'] = 'planned'
        source_status.append({'label': 'Project lifecycle', 'status': 'ready', 'detail': 'Saved task states applied.'})
    except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error):
        # Do not publish stale curation when the authoritative visibility index
        # is present but unreadable. This does not modify source work.
        projects.clear()
        source_status.append({'label': 'Project lifecycle', 'status': 'unavailable',
                              'detail': 'Project visibility could not be checked. Refresh after memory is ready.'})


def collect_snapshot(data_root, settings, vm_reader=None):
    """Return a data-only page projection; vm_reader is an optional read adapter.

    Adapter methods: list_entries(area, path) -> iterable of names or row dicts;
    read_json(area, path, max_bytes) -> dict; read_file(area,path,max_bytes) -> bytes.
    Reads fixed website-outbox and explicit bounded data/preview references only.
    Source failures are isolated, reported generically, and never expose paths
    or arbitrary exception text. Inputs and canonical files are never modified.
    """
    root = Path(data_root)
    snapshot = {'schema_version': 1, 'generated_at': datetime.now(timezone.utc).isoformat(),
                'agent_name': _text(settings.get('persona_name'), 'Agent'), 'projects': [], 'activity': [], 'source_status': []}
    projects, source_status = {}, snapshot['source_status']
    for pattern, converter, label in [('research_workspaces/*.json', _research_project, 'Saved research'),
                                      ('design_history/*/history.json', _design_project, 'Saved design history')]:
        files, omitted = _files(root, pattern)
        failed = 0
        for path in files:
            try:
                project = converter(root, path)
                # Keep hidden canonical records through the merge so an older
                # manifest cannot resurrect or relabel archived/parked work.
                project['_lifecycle_authoritative'] = project['source'] == 'saved_design_history'
                projects[project['id']] = project
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                failed += 1
        source_status.append({'label': label, 'status': 'warning' if failed or omitted else 'ready',
                              'detail': f'{len(files)-failed} sources read; {failed} unavailable; {omitted} beyond this scan.'})
    manifest_files, omitted = _files(root, 'website_outbox/*.json')
    failed = 0
    for path in manifest_files:
        try:
            project = parse_manifest(_read_json(root, path.relative_to(root), maximum=MAX_MANIFEST_BYTES), source='host_publishing_manifest')
            _merge_project(projects, project)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            failed += 1
    source_status.append({'label': 'Publishing manifests', 'status': 'warning' if failed or omitted else 'ready',
                          'detail': f'{len(manifest_files)-failed} read; {failed} unavailable; {omitted} beyond this scan.'})
    if vm_reader is not None:
        count, failed = 0, 0
        try:
            entries = vm_reader.list_entries('work', 'website-outbox')
            if isinstance(entries, dict):
                entries = entries.get('entries', [])
            for entry in list(entries)[:MAX_SOURCE_FILES]:
                name = entry if isinstance(entry, str) else entry.get('name', '')
                if not isinstance(name, str) or PurePosixPath(name).name != name or not name.endswith('.json'):
                    continue
                try:
                    project = parse_manifest(vm_reader.read_json('work', 'website-outbox/'+name, MAX_MANIFEST_BYTES), source='workspace_publishing_manifest')
                    _merge_project(projects, project)
                    count += 1
                except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
                    failed += 1
            source_status.append({'label': 'Workspace publishing manifests', 'status': 'warning' if failed else 'ready',
                                  'detail': f'{count} read; {failed} unavailable.'})
        except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
            source_status.append({'label': 'Workspace publishing manifests', 'status': 'unavailable',
                                  'detail': 'Workspace outbox is not available yet.'})
    _apply_lifecycle(root, projects, source_status)
    discovery, omitted = _public_discovery(root)
    source_status.append({'label': 'Saved web sources', 'status': 'warning' if omitted else 'ready',
                          'detail': f'{len(discovery)} hosts with cached responses; {omitted} files beyond this scan.'})
    reference_cache = {}
    for project in projects.values():
        if project['status'] in {'parked', 'archived'}:
            continue
        project.pop('_provided', None)
        project.pop('_lifecycle_authoritative', None)
        project.pop('_canonical_source_sha256', None)
        _saved_views(project, vm_reader, reference_cache)
        _attach_discovery(project, discovery)
        try:
            _ledger_verification(root, project)
        except (OSError, ValueError, TypeError, KeyError, sqlite3.Error):
            project['verification'] = {'ready': False, 'meaning': 'The referenced verification receipt is unavailable.'}
        snapshot['projects'].append(project)
    snapshot['projects'].sort(key=lambda p: (p.get('updated_at', ''), p['id']), reverse=True)
    return snapshot
