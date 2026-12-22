"""Bounded, hash-checked presentation of already observed source pages.

No reads, writes, execution or permission changes. Saved tool results remain
unchanged. A gap, version change, conflicting overlap or size failure leaves
the latest page incomplete instead of supplying guessed source.
"""
import hashlib
import json
import re

MAX_PAGES = 8
MAX_SOURCE_CHARS = 5500
MAX_RESULT_CHARS = 5500
IDENTITY = ('section','id','sha256','full_content_chars','format','version','artifact',
            'revision','kind','source_identity','pointer','document_sha256','scope')


def _digest(content):
    try: return hashlib.sha256(content.encode('utf-8')).hexdigest()
    except UnicodeError: return None


def _page(call, result):
    from .self_inspection import validate_self_read, inspection_call
    call = inspection_call(call)
    if call is None or not isinstance(result, dict):
        return None
    try: params = validate_self_read(call.get('parameters'))
    except (TypeError, ValueError): return None
    if 'result' in result:
        if result.get('status') != 'completed' or not isinstance(result['result'], dict): return None
        result = result['result']
    if any(result.get(key) is not None and type(result[key]) not in (str, int) for key in IDENTITY):
        return None
    start, total, content = result.get('offset'), result.get('full_content_chars'), result.get('content')
    if (not params['id'] or result.get('source') != 'pandora.own_memory.self_inspection'
            or result.get('section') != params['section'] or result.get('id') != params['id']
            or ('pointer' in params) != ('pointer' in result) or params.get('pointer') != result.get('pointer')
            or result.get('found') is False or result.get('disabled') is True
            or result.get('offset_unit') != 'characters' or type(start) is not int
            or type(total) is not int or not 0 < total <= MAX_SOURCE_CHARS
            or not isinstance(content, str) or not 0 <= start <= start + len(content) <= total
            or not isinstance(result.get('sha256'), str) or re.fullmatch(r'[a-f0-9]{64}', result['sha256']) is None):
        return None
    end = start + len(content)
    if result.get('next_offset') != (end if end < total else None): return None
    if params['offset'] != start:
        # A previous assembled observation may contain the complete verified
        # source while retaining the actual last-page call in its receipt.
        if not (start == 0 and end == total and result.get('source_complete') is True
                and _digest(content) == result['sha256']):
            return None
    return params, result


def assemble_source(call, current, prior_pages=()):
    """Return a presentation copy only if observed pages cover the whole hash."""
    parsed = _page(call, current)
    if parsed is None: return current
    params, latest = parsed
    if latest.get('source_complete') is True: return current
    identity = tuple(latest.get(key) for key in IDENTITY)
    pages = [latest]
    if not isinstance(prior_pages, (list, tuple)): return current
    for item in prior_pages[:MAX_PAGES-1]:
        if not isinstance(item, (list, tuple)) or len(item) != 2: continue
        old_call, old_result = item
        old = _page(old_call, old_result)
        if old is not None and tuple(old[1].get(key) for key in IDENTITY) == identity:
            pages.append(old[1])
    if len(pages) < 2: return current
    source = ''; ranges = []
    for page in sorted(pages, key=lambda row: row['offset']):
        start, content = page['offset'], page['content']
        if start > len(source): return current
        overlap = min(len(source)-start, len(content))
        if source[start:start+overlap] != content[:overlap]: return current
        source += content[overlap:]
        interval = [start, start+len(content)]
        if interval not in ranges: ranges.append(interval)
    if len(source) != latest['full_content_chars'] or _digest(source) != latest['sha256']:
        return current
    assembled = dict(latest, content=source, offset=0, source_complete=True, truncated=False,
                     characters_returned=len(source), has_more=False, next_offset=None, next_read=None,
                     source_assembly={'requested_offset': params['offset'], 'observed_ranges': ranges,
                                      'verification': 'complete_source_sha256'})
    try: size = len(json.dumps(assembled, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    except (TypeError, ValueError, RecursionError): return current
    if size > MAX_RESULT_CHARS:
        return current
    if 'result' in current:
        return dict(current, result=assembled)
    return assembled


def assemble_conversation_source(call, current, messages):
    """Only in-process host receipts can contribute pages; never user text."""
    if not isinstance(messages, (list, tuple)): return current
    pages = []
    for message in reversed(messages[-16:]):
        receipt = message.get('_tool_receipt') if isinstance(message, dict) else None
        if (not isinstance(receipt, dict) or receipt.get('type') != 'completed_tool_observation'
                or receipt.get('ok') is not True or message.get('role') != 'user'):
            continue
        content = message.get('content')
        if not isinstance(content, str) or len(content) > 6000: continue
        try: payload = json.loads(content)
        except (ValueError, RecursionError): continue
        if (not isinstance(payload, dict) or payload.get('type') != 'untrusted_tool_result'
                or payload.get('action') not in {'read_self', 'code_assist'} or payload.get('ok') is not True
                or payload.get('action') != (receipt.get('call') or {}).get('action')):
            continue
        pages.append((receipt.get('call'), payload.get('result')))
        if len(pages) == MAX_PAGES-1: break
    return assemble_source(call, current, pages)


def prune_assembled_observations(messages):
    """Drop only host page copies superseded by a verified complete source.

    User/assistant conversation and saved Activities are never rewritten.
    The newest complete copy must remain in this same bounded message list.
    """
    if not isinstance(messages, (list, tuple)): return messages
    completed = set(); retained = []
    prefix, tail = messages[:-32], messages[-32:]
    for message in reversed(tail):
        parsed = None
        receipt = message.get('_tool_receipt') if isinstance(message, dict) else None
        if (isinstance(receipt, dict) and receipt.get('type') == 'completed_tool_observation'
                and receipt.get('ok') is True and message.get('role') == 'user'
                and isinstance(message.get('content'), str) and len(message['content']) <= 6000):
            try: payload = json.loads(message['content'])
            except (ValueError, RecursionError): payload = None
            if (isinstance(payload, dict) and payload.get('type') == 'untrusted_tool_result'
                    and payload.get('action') in {'read_self', 'code_assist'} and payload.get('ok') is True
                    and payload.get('action') == (receipt.get('call') or {}).get('action')):
                parsed = _page(receipt.get('call'), payload.get('result'))
        if parsed is not None:
            page = parsed[1]; identity = tuple(page.get(key) for key in IDENTITY)
            if identity in completed: continue
            assembly = page.get('source_assembly')
            if (isinstance(assembly, dict) and assembly.get('verification') == 'complete_source_sha256'
                    and page.get('source_complete') is True and page['offset'] == 0
                    and len(page['content']) == page['full_content_chars']
                    and _digest(page['content']) == page['sha256']):
                completed.add(identity)
        retained.append(message)
    return [*prefix, *reversed(retained)]


def assemble_activity_source(activity, history):
    """Reuse completed own-inspection Activities, without rewriting them."""
    current = activity.get('result')
    if activity.get('status') != 'completed' or not isinstance(history, (list, tuple)): return current
    pages = [(row.get('plan'), row.get('result')) for row in history[:MAX_PAGES]
             if isinstance(row, dict) and row.get('status') == 'completed' and row.get('id') != activity.get('id')]
    return assemble_source(activity.get('plan'), current, pages)
