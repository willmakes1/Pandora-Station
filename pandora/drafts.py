"""Completed creator drafts and bounded, user-requested plain-text exports.

Activity results are the authoritative source. Public workflow drafts are saved
as terminal child records. Private journals stay excluded. No model path is accepted.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .owned_trash import _clean


def revision_fields(params, result):
    """Accept only matching, host-captured parent identity and content hash."""
    if not isinstance(params, dict) or not isinstance(result, dict): return None
    if 'revises' not in params:
        return {} if not {'revises', 'revises_sha256'} & set(result) else None
    parent = params['revises']; digest = result.get('revises_sha256')
    if (not isinstance(parent, str) or not re.fullmatch(r'[a-f0-9]{32}', parent) or
            result.get('revises') != parent or not isinstance(digest, str) or
            not re.fullmatch(r'[a-f0-9]{64}', digest)):
        return None
    return {'revises': parent, 'revises_sha256': digest}


def draft_revision_metadata(memory, params, *, cancel=None):
    """Snapshot an existing complete parent; never edit it or follow a chain."""
    if 'revises' not in params: return {}
    if cancel is not None and cancel.is_set(): raise RuntimeError('Draft revision cancelled.')
    parent = get_draft(memory, params['revises'])
    if parent is None: raise ValueError('Read an existing completed draft before revising it.')
    if cancel is not None and cancel.is_set(): raise RuntimeError('Draft revision cancelled.')
    return {'revises': parent['id'], 'revises_sha256': parent['sha256']}


def _draft(record):
    plan, result = record.get('plan') or {}, record.get('result') or {}
    action = plan.get('action')
    if record.get('status') != 'completed' or action not in {'write_draft', 'image_draft'} or not isinstance(result, dict):
        return None
    text = result.get('text' if action == 'write_draft' else 'prompt')
    title = result.get('title', 'Image prompt')
    if not isinstance(text, str) or not 1 <= len(text) <= 128 * 1024 * 1024 or not isinstance(title, str) or len(title) > 120:
        return None
    revision = revision_fields(plan.get('parameters') or {}, result)
    if revision is None or revision.get('revises') == record['id']: return None
    from .skill_output_drafts import source_fields
    source = source_fields(plan.get('parameters') or {}, result)
    if source is None: return None
    return {'id': record['id'], 'title': title, 'text': text, 'kind': action,
            'updated_at': record['updated_at'], 'provenance': 'assistant_generated_unverified',
            'stored_as': 'activity_result', 'published': False,
            'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), **revision, **source}


def get_draft(memory, identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r'[a-f0-9]{32}', identifier):
        return None
    record = memory.get_activity(identifier)
    return _draft(record) if record else None


def previous_draft(memory, identifier):
    current = get_draft(memory, identifier)
    parent = get_draft(memory, current.get('revises')) if current else None
    if parent is None or parent['sha256'] != current.get('revises_sha256'):
        raise ValueError('The previous draft is no longer available or its content changed.')
    return parent


def list_drafts(memory, *, query='', offset=0, limit=10):
    """Scan bounded completed-activity pages; filtered empty pages can continue."""
    from .memory import _rows
    if type(offset) is not int or not 0 <= offset <= 1_000_000 or type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('Invalid draft page.')
    from .limits_policy import limit_value
    maximum = limit_value("query_chars")
    if not isinstance(query, str) or maximum is not None and len(query) > maximum:
        raise ValueError('Draft search exceeds its configured query limit.')
    with memory._operation() as conn:
        candidates = _rows(conn, "MATCH (a:Activity {status:'completed'}) RETURN a.payload AS payload "
            f'ORDER BY a.updated_epoch DESC,a.id SKIP {offset} LIMIT {limit + 1}')
    rows = []
    for candidate in candidates[:limit]:
        draft = _draft(json.loads(candidate['payload']))
        if draft and (not query.strip() or query.strip().casefold() in (draft['title'] + '\n' + draft['text']).casefold()):
            rows.append(draft)
    more = len(candidates) > limit
    return {'rows': rows, 'next_offset': offset + limit if more else None,
            'offset_unit': 'candidate_completed_activity_rows', 'truncated': more}


def owned_root(memory):
    """An isolated graph without an explicit owner never inherits production IO."""
    from .config import DATA
    from .memory import MEMORY_PATH
    from .storage_budget import _network_path
    root = getattr(memory, '_owned_data_root', None)
    if root is None:
        if memory.path != MEMORY_PATH.resolve():
            return None
        root = DATA
    if _network_path(Path(root)):
        raise ValueError('Draft exports require a local owned directory.')
    return _clean(root, directory=True)


def export_folder(memory):
    root = owned_root(memory)
    if root is None:
        raise ValueError('This memory store has no owned export directory.')
    return _clean(root / 'draft_exports', directory=True)


def validate_export_request(params):
    if not isinstance(params, dict) or set(params) != {'id'} or not isinstance(params['id'], str) or not re.fullmatch(r'[a-f0-9]{32}', params['id']):
        raise ValueError('Draft export requires exactly an existing draft id (32 lowercase hexadecimal characters).')
    return dict(params)


def export_draft(memory, identifier, *, storage_budget=None, cancel=None):
    """Write exact UTF-8 text once, or reuse a byte-identical existing export.

    Hold the graph lock through file IO so cleanup cannot delete the source
    midway. Exclusive creation preserves edited files; all growth is accounted.
    """
    def check():
        if cancel is not None and cancel.is_set(): raise RuntimeError('Draft export cancelled before writing.')
    check()
    try: validate_export_request({'id': identifier})
    except ValueError as exc: raise ValueError('Select an existing completed draft.') from exc
    from .memory import _rows
    with memory._operation() as conn:
        check()
        records = _rows(conn, 'MATCH (a:Activity {id:$id}) RETURN a.payload AS payload', {'id': identifier})
        draft = _draft(json.loads(records[0]['payload'])) if records else None
        if draft is None:
            raise ValueError('Select an existing completed draft.')
        folder = export_folder(memory)
        path = _clean(folder / (draft['id'] + '.txt'), directory=False)
        encoded = draft['text'].encode('utf-8')
        reused = path.exists()
        if reused:
            if path.stat().st_size != len(encoded) or path.read_bytes() != encoded:
                raise ValueError('This export was changed outside Pandora; it will not be overwritten.')
        else:
            token = storage_budget.reserve(len(encoded)) if storage_budget is not None else None
            created = False
            growth = 0
            try:
                check()
                folder.mkdir(parents=True, exist_ok=True)
                _clean(folder, directory=True)
                check()
                with path.open('xb') as stream:
                    created = True
                    growth = len(encoded)  # Conservative even if write/close fails.
                    stream.write(encoded)
            except BaseException:
                if created:
                    try:
                        _clean(path, directory=False).unlink()
                        growth = 0
                    except (OSError, ValueError):
                        pass
                raise
            finally:
                if token is not None:
                    storage_budget.commit(token, growth)
        return {'id': draft['id'], 'path': str(path), 'bytes': len(encoded),
                'sha256': draft['sha256'], 'reused': reused, 'published': False,
                'format': 'text/plain; charset=utf-8', 'storage_scope': 'host',
                'read_saved': {'action': 'read_self', 'parameters': {'section': 'drafts', 'id': draft['id']}},
                'location_note': 'Host export, not a sandbox /work file. Read its saved draft by ID.'}


def draft_outcome(call, observed):
    """Typed host receipts, with no generated draft text used as instruction."""
    action = call.get('action'); params = call.get('parameters') or {}
    if action not in {'write_draft', 'export_draft'}: return None
    unavailable = {'status': 'draft_evidence_unavailable'}
    if not isinstance(observed, dict): return unavailable
    if action == 'write_draft':
        identifier = observed.get('activity_id')
        from .skill_output_drafts import source_fields
        source = source_fields(params,observed)
        text = observed.get('text')
        if (not isinstance(identifier, str) or not re.fullmatch(r'[a-f0-9]{32}', identifier) or
                observed.get('stored_as') != 'activity_result' or source is None or not isinstance(text,str) or
                not 1 <= len(text) <= 128 * 1024 * 1024 or (not source and text != params.get('text')) or observed.get('title') != params.get('title')):
            return unavailable
        revision = revision_fields(params, observed)
        if revision is None or revision.get('revises') == identifier: return unavailable
        return {'status': 'draft_saved', 'draft_id': identifier,
                'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(), **revision, **source}
    try: validate_export_request(params)
    except ValueError: return unavailable
    identifier = params['id']; path = observed.get('path')
    if (observed.get('id') != identifier or not isinstance(path, str) or len(path) > 2000 or
            Path(path).name != identifier + '.txt' or Path(path).parent.name != 'draft_exports' or
            not Path(path).is_absolute() or any(ord(c) < 32 for c in path) or
            type(observed.get('bytes')) is not int or not 1 <= observed['bytes'] <= 1048576 or
            type(observed.get('reused')) is not bool or observed.get('published') is not False or
            observed.get('format') != 'text/plain; charset=utf-8' or not isinstance(observed.get('sha256'), str) or
            not re.fullmatch(r'[a-f0-9]{64}', observed['sha256'])):
        return unavailable
    return {'status': 'draft_export_reused' if observed['reused'] else 'draft_exported',
            'draft_id': identifier, 'path': path, 'bytes': observed['bytes'], 'sha256': observed['sha256'],
            'storage_scope': 'host',
            'read_saved': {'action': 'read_self', 'parameters': {'section': 'drafts', 'id': identifier}}}


def saved_output_context(memory, *, agenda_id, history=(), max_chars=2200):
    """Exact task-scoped export receipts; no title-to-path guessing or disk IO."""
    from .research_continuity import research_scope
    keys = research_scope(memory, agenda_id=agenda_id)
    work = next((key[5:] for key in keys if key.startswith('work:')), None)
    if not work:
        return None
    rows, seen = [], set()
    for activity in history:
        if activity.get('status') != 'completed' or activity.get('harness_work_item_id') != work:
            continue
        plan, result = activity.get('plan') or {}, activity.get('result') or {}
        if not isinstance(result, dict):
            continue
        outcomes = []
        if plan.get('action') == 'export_draft':
            outcomes.append(draft_outcome(plan, result))
        elif plan.get('action') == 'run_skill':
            steps, completed = result.get('resolved_steps'), result.get('results')
            if not isinstance(steps, list) or not isinstance(completed, list):
                continue
            for index, entry in enumerate(completed):
                if (index >= len(steps) or not isinstance(entry, dict) or not isinstance(steps[index], dict)
                        or steps[index].get('action') != 'export_draft' or entry.get('action') != 'export_draft'):
                    continue
                saved = entry.get('exported_draft')
                if not isinstance(saved, dict) or saved.get('status') not in {'draft_exported', 'draft_export_reused'}:
                    continue
                params = steps[index].get('parameters') or {}
                if 'from_step' in params:
                    source = params['from_step']
                    if (type(source) is not int or not 0 <= source < index
                            or not isinstance(completed[source], dict)
                            or completed[source].get('draft_id') != saved.get('draft_id')):
                        continue
                elif params.get('id') != saved.get('draft_id'):
                    continue
                # Revalidate historical typed receipts, including those written
                # before explicit storage_scope/read_saved fields were added.
                outcome = draft_outcome({'action': 'export_draft', 'parameters': {'id': saved.get('draft_id')}},
                    dict(saved, id=saved.get('draft_id'), published=False,
                         reused=saved['status'] == 'draft_export_reused', format='text/plain; charset=utf-8'))
                outcomes.append(outcome)
        for outcome in outcomes:
            if not outcome or outcome.get('status') not in {'draft_exported', 'draft_export_reused'}:
                continue
            key = (outcome['draft_id'], outcome['path'], outcome['sha256'])
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(outcome, activity_id=activity['id'], historical=True))
    if not rows:
        return None
    value = {'source': 'host_saved_output_receipts', 'work_item_id': work, 'agenda_id': agenda_id,
             'history_complete': False, 'rows': [], 'omitted_outputs': len(rows),
             'meaning': 'Historical host export receipts, not a current file-existence check. '
                        'Use each read_saved draft ID; never turn its title or host path into a sandbox filename.'}
    for row in rows:
        value['rows'].append(row)
        value['omitted_outputs'] -= 1
        if len(json.dumps(value, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            value['rows'].pop()
            value['omitted_outputs'] += 1
    return value


def eligible_saved_outputs(memory, context):
    """A saved resume cannot inject outputs from a different or retired task."""
    outputs = context.get('saved_outputs')
    if outputs is None:
        return context
    if not isinstance(outputs, dict):
        return {key: value for key, value in context.items() if key != 'saved_outputs'}
    from .research_continuity import research_scope
    agenda = memory.current_agenda() or {}
    try:
        keys = research_scope(memory, agenda_id=agenda.get('id', '')) if agenda.get('id') else []
    except (ValueError, RuntimeError, OSError):
        keys = []
    if (outputs.get('source') == 'host_saved_output_receipts'
            and 'work:' + str(outputs.get('work_item_id', '')) in keys):
        return context
    return {key: value for key, value in context.items() if key != 'saved_outputs'}


def purge_draft_exports(memory):
    """Called only by explicit user memory cleanup/reset after writers drain."""
    from .data_cleanup import _tree_plan
    root = owned_root(memory)
    if root is None:
        return 0
    files, directories = _tree_plan(root, root / 'draft_exports')
    for path in files:
        _clean(path, directory=False).unlink()
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        _clean(path, directory=True).rmdir()
    return len(files)
