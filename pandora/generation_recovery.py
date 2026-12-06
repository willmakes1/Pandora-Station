"""Durable, unexecuted partial tool output and evidence-based reselection.

Recovered text is data only. It never becomes a tool call, VM file or completed
build, and no provider output is evaluated or repaired by the host.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time

from .conversation_tools import ConversationToolError
from .mini_task_contract import relative_path

SOURCE_OPERATIONS = frozenset({'write', 'append', 'edit', 'replace_lines',
                               'execute_code', 'replace_lines_and_run'})
PAGE_CHARS = 16_000
_CONTINUE = re.compile(r'\b(?:continue|resume|unfinished|pick up|carry on|keep going|previous task|last task)\b', re.I)


def digest(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


class IncompleteToolGeneration(ConversationToolError):
    def __init__(self, action, operation, raw_text, error):
        super().__init__(str(error))
        self.action, self.operation, self.raw_text = action, operation, raw_text
        self.finish_reason = str(getattr(error, 'finish_reason', 'incomplete'))
        self.metrics = dict(getattr(error, 'metrics', {}) or {})
        self.recoverable = bool(getattr(error, 'recoverable', False))


def _string(text, start):
    """Decode only complete JSON escapes; never invent missing closing bytes."""
    result, index = [], start + 1
    escapes = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}
    while index < len(text):
        char = text[index]
        if char == '"':
            return ''.join(result), index + 1, True
        if ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF:
            raise ValueError('Invalid JSON string character')
        if char != '\\':
            result.append(char); index += 1; continue
        if index + 1 == len(text): break
        escape = text[index + 1]
        if escape in escapes:
            result.append(escapes[escape]); index += 2; continue
        if escape != 'u': raise ValueError('Invalid JSON escape')
        if index + 6 > len(text): break
        code = int(text[index + 2:index + 6], 16)
        consumed = 6
        if 0xD800 <= code <= 0xDBFF:
            if index + 12 > len(text): break
            if text[index + 6:index + 8] != '\\u': raise ValueError('Unpaired surrogate')
            low = int(text[index + 8:index + 12], 16)
            if not 0xDC00 <= low <= 0xDFFF: raise ValueError('Unpaired surrogate')
            code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
            consumed = 12
        elif 0xDC00 <= code <= 0xDFFF:
            raise ValueError('Unpaired surrogate')
        result.append(chr(code)); index += consumed
    return ''.join(result), index, False


def partial_fields(raw, selected_operation=None):
    """Observe unambiguous string prefixes at exact JSON paths, without completion."""
    text = raw.lstrip()
    if not text.startswith('[tool]'): return {}
    text = text[len('[tool]'):].lstrip()
    fields = {}

    def white(index):
        while index < len(text) and text[index] in ' \t\r\n': index += 1
        return index

    def value(index, path, depth):
        if depth > 16: raise ValueError('JSON nesting exceeds discovery scope')
        index = white(index)
        if index == len(text): return index, False
        if text[index] == '"':
            item, end, complete = _string(text, index)
            fields[path] = (item, complete)
            return end, complete
        if text[index] == '{':
            keys = set(); index = white(index + 1)
            if index < len(text) and text[index] == '}': return index + 1, True
            while index < len(text):
                if text[index] != '"': raise ValueError('Expected object key')
                key, index, complete = _string(text, index)
                if not complete: return index, False
                if key in keys: raise ValueError('Duplicate object key')
                keys.add(key); index = white(index)
                if index == len(text): return index, False
                if text[index] != ':': raise ValueError('Expected key separator')
                index, complete = value(index + 1, (*path, key), depth + 1)
                if not complete: return index, False
                index = white(index)
                if index == len(text): return index, False
                if text[index] == '}': return index + 1, True
                if text[index] != ',': raise ValueError('Expected object separator')
                index = white(index + 1)
            return index, False
        # Arrays, numbers and other literals are not needed for source recovery.
        # Consume complete values only; an incomplete non-string ends discovery.
        try: _, end = json.JSONDecoder().raw_decode(text, index)
        except ValueError: return index, False
        return end, True

    try:
        end, complete = value(0, (), 0)
        if complete and text[end:].strip(): return {}
        if fields.get(('action',)) != ('mini_task', True): return {}
        operation, op_complete = fields.get(('parameters', 'operation'), (None, False))
        if not op_complete or operation not in SOURCE_OPERATIONS: return {}
        if selected_operation is not None and operation != selected_operation: return {}
        result = {'operation': operation}
        path, path_complete = fields.get(('parameters', 'path'), (None, False))
        if path_complete: result['path'] = relative_path(path)
        source = 'new' if operation == 'edit' else 'replacement' if operation in {'replace_lines', 'replace_lines_and_run'} else 'content'
        if ('parameters', source) in fields:
            content, complete = fields[('parameters', source)]
            result.update(source_field=source, code_prefix=content, field_complete=complete,
                          source_is_complete_file=False)
        return result
    except (ValueError, UnicodeError, RecursionError):
        return {}


class GenerationRecovery:
    """A changed draft title/text alone cannot reset failed build progress."""
    def __init__(self):
        self.failed_states = set()

    def repeated(self, failure, fields, evidence_revision):
        # A new filename alone is not productive progress. Module decomposition
        # must actually save or execute work before another failed generation.
        state = (failure.action, evidence_revision)
        repeated = state in self.failed_states
        self.failed_states.add(state)
        return repeated


def persist_generation_draft(dispatcher, failure, request, cancel):
    """Save complete received text in linked, pageable Activities under quota."""
    dispatcher._check(cancel)
    dispatcher._policy(cancel)
    raw = failure.raw_text
    raw.encode('utf8')  # Reject invalid Unicode instead of silently altering it.
    fields = partial_fields(raw, failure.operation)
    code = fields.get('code_prefix')
    speaker = dispatcher.speaker_id if isinstance(dispatcher.speaker_id, str) else ''
    request_sha256 = digest(request)
    payload_bytes = len(raw.encode('utf8')) + (len(code.encode('utf8')) if code is not None else 0)
    before = dispatcher.controller.idle._memory_size()
    page_count = ((len(raw) + PAGE_CHARS - 1) // PAGE_CHARS
                  + ((len(code) + PAGE_CHARS - 1) // PAGE_CHARS if code is not None else 0) + 1)
    reserved_bytes = 128 * 1024**2 + max(6 * payload_bytes, 128 * 1024 * page_count)
    reservation = dispatcher.storage.reserve(reserved_bytes)
    saved_pages = []
    try:
        with dispatcher.engine._lock:
            def save(payload, phase):
                dispatcher._check(cancel)
                row = dispatcher.memory.create_activity({'origin': 'conversation_generation',
                    'phase': phase, 'session_id': dispatcher.session_id,
                    'prompt_id': dispatcher.prompt_id, 'speaker_id': speaker,
                    'request_sha256': request_sha256}, now=time.time(), manual=True)
                saved = dispatcher.memory.transition_activity(row['id'], run_token=row['run_token'],
                    now=time.time(), status='failed', reason='Generated tool arguments were incomplete; no tool ran.',
                    result=payload)
                saved_pages.append(saved['id'])
                return saved['id']

            def pages(text, kind):
                previous, count = None, 0
                for offset in range(0, len(text), PAGE_CHARS):
                    content = text[offset:offset + PAGE_CHARS]
                    previous = save({'source': 'pandora.generation_draft', 'kind': kind,
                        'content': content, 'offset': offset, 'offset_unit': 'characters',
                        'chars': len(content), 'page_sha256': digest(content),
                        'previous_page': previous, 'complete_generation': False,
                        'executed': False, 'saved_to_vm': False}, 'generation_draft_page')
                    count += 1
                return {'characters': len(text), 'sha256': digest(text), 'page_count': count,
                    'last_page': previous, 'read_order': 'Follow previous_page, then order by offset.',
                    'read': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': previous}} if previous else None}

            raw_ref = pages(raw, 'raw_tool_arguments')
            code_ref = pages(code, 'decoded_source_prefix') if code is not None else None
            manifest = {'source': 'pandora.generation_draft', 'kind': 'manifest',
                'action': failure.action, 'operation': failure.operation,
                'finish_reason': failure.finish_reason, 'request_sha256': request_sha256, 'speaker_id': speaker,
                'reselection_allowed': failure.recoverable,
                'raw_arguments': raw_ref, 'source_prefix': code_ref,
                'source_fields': {key: val for key, val in fields.items() if key != 'code_prefix'},
                'complete_generation': False, 'executed': False, 'saved_to_vm': False,
                'provider_metrics': {key: val for key, val in failure.metrics.items()
                    if key.startswith('agent_') and type(val) in (str, int, float, bool) and len(str(val)) <= 500
                    and (type(val) is not float or math.isfinite(val))},
                'provenance': 'assistant_generated_unverified',
                'note': 'These are received draft bytes only. Reconstruct by page offsets; inspect and finish a complete file or small patch before submitting a new validated tool call.'}
            identifier = save(manifest, 'generation_draft_manifest')
        return {'id': identifier, 'manifest': manifest}
    finally:
        try: growth = max(0, dispatcher.controller.idle._memory_size() - before)
        except (ValueError, RuntimeError, OSError): growth = reserved_bytes
        dispatcher.storage.commit(reservation, max(growth, 128 * 1024 * max(1, len(saved_pages))))


def recovery_message(saved, failure):
    identifier, manifest = saved['id'], saved['manifest']
    read = {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}}
    summary = {'source': 'pandora.generation_draft', 'activity_id': identifier,
        'finish_reason': failure.finish_reason, 'raw_characters': manifest['raw_arguments']['characters'],
        'source_fields': manifest['source_fields'], 'read': read,
        'complete_generation': False, 'executed': False, 'saved_to_vm': False}
    note = ('No tool ran. Received partial source/arguments are saved for inspection, not installed in the VM. '
            'Choose a smaller complete module or targeted patch; read the saved draft to reuse its content. '
            'Do not replay the same stalled generation.')
    if failure.finish_reason == 'repetitive_output':
        note += (' Generation stopped because the source repeated identical executable statements many times. '
                 'Inspect the saved draft and express any intended repetition as a compact loop; '
                 'only a newly selected, complete tool call can execute.')
    receipt = {'type': 'completed_tool_observation', 'ok': False, 'activity_id': identifier,
        'call': {'action': failure.action, 'parameters': {'operation': failure.operation}},
        'failure_kind': 'generation_incomplete', 'generation_draft': summary,
        'outcome': {'status': 'generation_incomplete', 'correctness_verified': False},
        'note': note}
    return {'role': 'user', 'content': json.dumps(receipt, ensure_ascii=False),
            '_tool_receipt': receipt, '_observed_record_ids': [identifier]}


def historical_generation_draft_context(memory, request, *, speaker_id=''):
    """Discover earlier partials on resume; never present their code as installed."""
    if not isinstance(request, str) or not request.strip(): return None
    if not isinstance(speaker_id, str): speaker_id = ''
    if callable(getattr(memory, '_operation', None)):
        from .memory import _rows
        with memory._operation() as connection:
            rows = _rows(connection, "MATCH (a:Activity {status:'failed'}) WHERE a.payload CONTAINS $marker "
                "RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 32",
                {'marker': 'generation_draft_manifest'})
        records = [json.loads(row['payload']) for row in rows]
    else:
        records = memory.list_activities(status='failed', limit=32)
    drafts, seen = [], set()
    for record in records:
        context, value = record.get('context') or {}, record.get('result') or {}
        identifier = record.get('id')
        if (context.get('origin') != 'conversation_generation' or context.get('phase') != 'generation_draft_manifest'
                or record.get('status') != 'failed' or not isinstance(identifier, str)
                or re.fullmatch('[0-9a-f]{32}', identifier) is None
                or value.get('source') != 'pandora.generation_draft' or value.get('kind') != 'manifest'
                or value.get('action') != 'mini_task' or value.get('executed') is not False
                or value.get('saved_to_vm') is not False or value.get('complete_generation') is not False
                or value.get('speaker_id') != speaker_id or context.get('speaker_id') != speaker_id):
            continue
        request_hash = value.get('request_sha256')
        if (not isinstance(request_hash, str) or re.fullmatch('[0-9a-f]{64}', request_hash) is None
                or context.get('request_sha256') != request_hash or request_hash in seen):
            continue
        if request_hash != digest(request) and not _CONTINUE.search(request): continue
        seen.add(request_hash)
        drafts.append({'activity_id': identifier,
            'read': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}},
            'original_request_sha256': request_hash, 'operation': value.get('operation'),
            'finish_reason': str(value.get('finish_reason', 'incomplete'))[:80],
            'complete_generation': False, 'executed': False, 'saved_to_vm': False,
            'historical_observation': True, 'current_task_status_unknown': True})
        if len(drafts) == 3: break
    if not drafts: return None
    return {'source': 'pandora.generation_draft', 'historical_drafts': True, 'drafts': drafts,
        'note': 'These earlier incomplete tool drafts are saved data, not VM files, current work status, or permission. Later work may have replaced them. Read the manifest and linked pages if useful; inspect current workspace evidence before finishing a small complete module or patch.'}
