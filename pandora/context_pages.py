"""Page completed tool evidence into durable memory when the active window fills."""
import json

from .conversation_tools import ConversationContextError


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _reference(message):
    receipt = message.get('_tool_receipt')
    if not isinstance(receipt, dict) or receipt.get('type') != 'completed_tool_observation':
        return None
    identifier = receipt.get('activity_id')
    if not isinstance(identifier, str) or len(identifier) != 32:
        return None
    call = receipt.get('call') or {}
    params = call.get('parameters') or {}
    reference = {'activity_id': identifier, 'action': call.get('action'), 'ok': receipt.get('ok'),
                 'content_omitted': True, 'read': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}}}
    reference['parameters'] = {key: value for key, value in params.items()
                               if key in {'id', 'path', 'operation', 'revision', 'section', 'offset', 'pointer', 'view', 'limit'}
                               and type(value) in (str, int) and len(str(value)) <= 180}
    outcome = receipt.get('outcome') or {}
    reference['outcome'] = {key: value for key, value in outcome.items()
                             if key in {'status', 'exit_code', 'correctness_verified', 'saved_revision', 'skill_id'}
                             and type(value) in (str, int, bool) and len(str(value)) <= 180}
    # The checkpoint is an index, but preserve exact saved-data expansion and
    # source-page continuity rather than reducing every data read to "ran".
    for key in ('research', 'read_progress'):
        if isinstance(outcome.get(key), dict) and len(_encoded(outcome[key])) <= 4000:
            reference['outcome'][key] = outcome[key]
    if isinstance(params.get('fields'), list) and len(_encoded(params['fields'])) <= 1000:
        reference['parameters']['fields'] = params['fields']
    if isinstance(params.get('payload'), str) and len(params['payload']) <= 1200:
        reference['parameters']['payload'] = params['payload']
    handoff = receipt.get('task_handoff')
    if (isinstance(handoff, dict) and handoff.get('source') == 'pandora.host_task_handoff'
            and isinstance(handoff.get('activity_id'), str) and len(handoff['activity_id']) == 32
            and all(character in '0123456789abcdef' for character in handoff['activity_id'])
            and handoff.get('goal_completion_verified') is False):
        reference['task_handoff_read'] = {'action': 'read_self', 'parameters': {
            'section': 'activities', 'id': handoff['activity_id']}}
    return reference


def _page_message(identifier, count):
    read = {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}}
    return {'role': 'user', 'content': _encoded({'type': 'untrusted_saved_context_page',
            'checkpoint_id': identifier, 'archived_observations': count, 'content_omitted': True,
            'note': 'Older tool payloads are stored in this checkpoint. Read its activity index and the referenced activities for exact source or results before relying on their contents.',
            'read': read}),
            '_context_page': True, '_observed_record_ids': [identifier],
            '_tool_receipt': {'type': 'saved_context_checkpoint', 'ok': True, 'call': read,
                              'needs_followup': False, 'note': 'The host saved an index of older observations. Their full contents require retrieval.'}}


def page_tool_context(base, observations, settings, save_checkpoint, previous_checkpoint=None):
    """Keep original instructions/request and recent evidence, saving older receipts first."""
    from .conversation import bounded_messages, conversation_budget
    budget = conversation_budget(settings)
    base = [{key: value for key, value in row.items() if key != '_request_anchor'} for row in base]
    request = next((row for row in reversed(base) if row.get('role') == 'user'
                    and not isinstance(row.get('_tool_receipt'), dict)), None)
    if request is None:
        raise ConversationContextError('The original request is unavailable for context paging.')
    base = [row for row in base if row is not request] + [dict(request, _request_anchor=True)]
    required = [row for row in base if row.get('role') == 'system' or row.get('_request_anchor')]
    minimum = len(_encoded(required))
    available = budget['max_chars'] - minimum - 350
    def size(rows):
        return sum(len(row.get('content', '')) for row in rows)
    pressure = size(observations) > available or len(observations) > budget['max_turns'] - len(required)
    paged = 0
    if pressure and len(observations) > 2:
        archived, retained = [], []
        for row in observations[:-2]:
            reference = _reference(row)
            if reference is not None:
                archived.append(reference)
            elif row.get('_context_page') is not True:
                retained.append(row)
        if archived:
            # Each checkpoint stays below the Activity record limit. Chain extra
            # pages so an arbitrarily long turn never builds one giant record.
            for start in range(0, len(archived), 4):
                entries = archived[start:start+4]
                previous_checkpoint = save_checkpoint(request, entries, previous_checkpoint)
                if not isinstance(previous_checkpoint, str) or len(previous_checkpoint) != 32:
                    raise ConversationContextError('Context checkpoint was not saved.')
            paged = len(archived)
            observations = [_page_message(previous_checkpoint, paged), *retained, *observations[-2:]]
    remaining = budget['max_chars'] - size(observations) - 250
    if remaining < minimum:
        raise ConversationContextError('The original request and newest tool evidence exceed the active context. Older saved results remain available in Activities.')
    working_base = bounded_messages(base, max_chars=remaining,
        max_turns=max(2, budget['max_turns'] - len(observations)),
        allow_images=any(isinstance(row.get('content'), list) for row in base),
        preserve_cache_boundary=settings.get('agent_provider') == 'native_steering',
        preserve_tool_metadata=True)
    if not any(row.get('_request_anchor') for row in working_base):
        raise ConversationContextError('The original request cannot fit in the active context.')
    return [*working_base, *observations], observations, previous_checkpoint, paged
