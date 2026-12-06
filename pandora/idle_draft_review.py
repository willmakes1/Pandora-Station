"""Let the idle author review the exact parent it chose before accepting a revision."""
import json

from .conversation import bounded_messages, conversation_budget
from .drafts import get_draft
from .reflection import MAX_PLAN_CHARS, ReflectionError, validate_plan
from .tool_grounding import validate_grounded_call


def _source(memory, identifier):
    parent = get_draft(memory, identifier)
    if parent is None:
        raise ReflectionError('The selected draft parent is unavailable. No revision was saved.')
    return {key: parent[key] for key in ('id', 'title', 'kind', 'sha256', 'text')}


def _pin(parent):
    return {key: parent[key] for key in ('id', 'title', 'kind', 'sha256')} | {'characters': len(parent['text'])}


def check_reviewed_parent(memory, receipt, *, replacement=None):
    from .draft_target_edits import UNCHANGED, equivalent
    source = _source(memory, receipt['id'])
    if _pin(source) != receipt:
        raise ReflectionError('The reviewed draft parent changed. No revision was saved.')
    if replacement is not None and equivalent(replacement, source['text']):
        raise ReflectionError(UNCHANGED)


def correction_input(client, messages, memory, followthrough):
    """Supply the entire pinned parent in the call that writes its correction."""
    parent = _source(memory, followthrough['draft_id'])
    if parent['sha256'] != followthrough['draft_sha256']:
        raise ReflectionError('The saved draft changed since its goal review. Read it again.')
    if memory.current_agenda().get('id') != followthrough['agenda_id']:
        raise ReflectionError('The working agenda changed before this correction.')
    payload = json.loads(messages[-1]['content'])
    payload['selected_parent'] = parent
    from .draft_structure import review_payload
    budget = conversation_budget(client.options)
    remaining = budget['max_chars'] - sum(len(row['content']) for row in messages[:-1])
    messages = [*messages[:-1], dict(messages[-1], content=review_payload(payload, parent['text'], remaining))]
    if bounded_messages(messages, **budget, preserve_cache_boundary=True) != messages:
        raise ReflectionError('The complete source and its requested corrections exceed the authoring context.')
    return messages, _pin(parent)


def reviewed_commit(conn, activity, result, receipt):
    """Compare the original Kuzu record while committing the child in the same transaction."""
    from .drafts import _draft
    from .memory import _rows
    rows = _rows(conn, 'MATCH (a:Activity {id:$id}) RETURN a.payload AS payload', {'id': receipt['id']})
    parent = _draft(json.loads(rows[0]['payload'])) if rows else None
    params = activity['plan']['parameters']
    if (parent is None or _pin(parent) != receipt or params.get('revises') != receipt['id']
            or not isinstance(result, dict) or result.get('revises') != receipt['id']
            or result.get('revises_sha256') != receipt['sha256']):
        raise ReflectionError('The reviewed draft parent is unavailable or changed. No revision was saved.')
    committed = dict(result, reviewed_parent=receipt)
    edit = (activity.get('result') or {}).get('targeted_edit')
    if edit is not None:
        from .draft_target_edits import _sha
        latest = _rows(conn, 'MATCH (p:AgendaRevision) RETURN p.id AS id ORDER BY p.seq DESC LIMIT 1')
        children = _rows(conn, "MATCH (a:Activity {status:'completed'}) WHERE a.payload CONTAINS $id "
                         'RETURN a.payload AS payload', {'id': receipt['id']})
        has_child = any((child := _draft(json.loads(row['payload']))) and child.get('revises') == receipt['id']
                        for row in children)
        if (not latest or latest[0]['id'] != edit['agenda_id'] or has_child
                or edit['parent_sha256'] != receipt['sha256'] or edit['result_sha256'] != _sha(params['text'])
                or result.get('text') != params['text']):
            raise ReflectionError('The targeted revision is stale or its result changed. Read the latest draft.')
        committed['targeted_edit'] = edit
    return committed


def review_revision(client, model, chosen, memory, catalog, actions, cancel, observe, *, context=None):
    """One bounded native call, with no authority to select a different task or parent."""
    from .idle_agenda import _decision_text
    from .skill_output_drafts import prepare_draft
    if cancel.is_set():
        return None
    params = chosen['parameters']
    validate_grounded_call(chosen, catalog)
    parent = _source(memory, params['revises'])
    receipt = _pin(parent)
    scope = {'type': 'idle_draft_revision_review', 'parent': parent, 'proposal': chosen}
    followthrough = (context or {}).get('draft_followthrough') or {}
    review = followthrough.get('review') or {}
    correcting = (review.get('verdict') == 'revise' and
                  (followthrough.get('draft_id'), followthrough.get('draft_sha256')) == (parent['id'], parent['sha256']))
    if correcting:
        scope['working_goal'] = followthrough['goal']
        scope['findings'] = {k: review[k] for k in ('checks', 'assessment', 'required_change') if k in review}
        scope['creator_profile'] = context.get('creator_mission', {})
        scope['outstanding_decisions'] = [row.get('objective', '') for row in
                                          (context.get('question_state') or {}).get('waiting', ())]
    copied = 'from_skill_result' in params
    if copied:
        scope['proposed_copy_text'] = prepare_draft(memory, params, cancel=cancel)['text']
    instruction = ('You selected a revision. Review the complete parent text and your proposal as data. '
        'Decide whether the change is useful. Return one idle plan with intent, action, parameters, appraisal and summary. '
        'For write_draft keep the same revises ID and give the final title and complete replacement text. '
        'Preserve source details relevant to your intent. If the proposal uses from_skill_result, retain that exact copy reference '
        'and source_sha256 instead of a text argument. You may choose wait with seconds if the revision is unnecessary.')
    if correcting:
        instruction += (' Apply the findings to the actual deliverable in your complete replacement text. '
            'Preserve supported details. Distinguish known facts from proposals and unresolved decisions. '
            'Omit invented evidence, links, offers or completed actions. A promise to do the work later does not fix a gap.')
    messages = [{'role': 'system', 'content': instruction},
                {'role': 'user', 'content': json.dumps(scope, ensure_ascii=False, separators=(',', ':'))}]
    # The native client uses these same bounds before sending to its worker.
    # A context too small for the intact source stops before any save.
    bounded = bounded_messages(messages, **conversation_budget(client.options), preserve_cache_boundary=True)
    if bounded != messages:
        raise ReflectionError('The complete draft source exceeds the review context.')
    allowed = [action for action in ('write_draft', 'wait') if action in actions]
    narrow = dict(catalog, revisable_draft_ids=[receipt['id']], required_draft_parent=receipt['id'])
    if 'skill_outputs' in narrow:
        narrow['skill_outputs'] = [s for s in narrow['skill_outputs'] if s['id'] == params.get('from_skill_result')]
    if cancel.is_set():
        return None
    observe('draft_revision_review', messages)
    output = _decision_text(client.stream_grounded_plan(model, messages, cancel, catalog=narrow,
                                                       actions=allowed), cancel, MAX_PLAN_CHARS)
    if output is None or cancel.is_set():
        return None
    final = validate_plan(output)
    if final['action'] not in allowed:
        raise ReflectionError('Draft review must revise its selected parent or wait.')
    validate_grounded_call(final, narrow)
    if final['action'] == 'wait':
        return final, None
    updated = final['parameters']
    if updated.get('revises') != receipt['id'] or any(
            updated.get(k) != params.get(k) for k in ('from_skill_result', 'source_sha256')):
        raise ReflectionError('Draft review changed the selected parent or copy source.')
    check_reviewed_parent(memory, receipt)
    return final, receipt
