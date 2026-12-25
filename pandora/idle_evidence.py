"""Bounded presentation of the last inspection or tested candidate for reflection.

Original activity records remain unchanged. Proposed code is explicitly labeled
and is never installed or executed by this presentation function.
"""
from copy import deepcopy
import json


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def eligible_planning_context(memory, context):
    """Remove retired task injections before inference, including saved resumes.

    This only projects automatic context. Historical reads, knowledge, skills
    and their source records remain available through their ordinary tools.
    """
    from .drafts import eligible_saved_outputs
    context = eligible_saved_outputs(memory, context)
    from .work_eligibility import eligibility_context
    from .goal_review import _goal_candidate_context, review_context
    current = eligibility_context(memory)
    decision = context.get('decision_context')
    if decision and (context.get('work_eligibility') != current or
            decision.get('agenda_id') != memory.current_agenda().get('id')):
        context = dict(context)
        context.pop('decision_context')
    brief = context.get('project_brief') or {}
    execution = brief.get('code_execution') or {}
    review = brief.get('decision_review') or {}
    pending = context.get('decision_context') or {}
    has_readback = pending.get('prior_inspections') or pending.get('belief_review')
    projected_facts = (brief.get('previous_plan') or brief.get('output_review')
                       or (brief.get('checklist') or {}).get('observed'))
    if execution or review or has_readback or projected_facts:
        from .inspection_continuity import drop_purposes
        from .work_eligibility import assert_goal_eligible
        try:
            complete = (eligibility_context(memory, limit=None)
                if current.get('restricted_count', 0) > len(current.get('restricted_work', ())) else current)
            task = (execution or review or brief).get('task_id') or pending.get('work_item_id')
            assert_goal_eligible({'work_item_id': task}, complete)
            read_brief = getattr(memory, 'work_brief', None)
            saved_brief = None
            if callable(read_brief):
                saved_brief = read_brief(ident=task)
                if not saved_brief or saved_brief.get('status') != 'in_progress':
                    raise ValueError('Saved execution context is no longer active work.')
            reset = current.get('reset_at')
            if projected_facts or review or has_readback:
                from .work_eligibility import _before
                revision = (saved_brief or {}).get('revision')
                if (not saved_brief or brief.get('task_id') != task
                        or context.get('user_updates') or context.get('accepted_project_handoff')
                        or (context.get('question_state') or {}).get('parked_agenda_id')
                        or context.get('work_eligibility', {} if reset else current) != current
                        or context.get('working_agenda_id') and context['working_agenda_id'] != memory.current_agenda().get('id')
                        or projected_facts and brief.get('revision') != revision
                        or has_readback and (
                            pending.get('work_item_id') != task or pending.get('task_revision') != revision)
                        or review and (review.get('task_id') != task or review.get('revision') != revision
                                       or _before(review.get('observed_at', ''), reset))):
                    context = drop_purposes(context)
                    brief = context.get('project_brief') or {}
            if reset:
                from .work_eligibility import _before
                observations = list(execution.get('projects', ()))
                if execution.get('runtime_capabilities'):
                    observations.append(execution['runtime_capabilities'])
                if any(_before(row.get('observed_at', ''), reset) for row in observations):
                    raise ValueError('Saved execution context predates the user reset.')
        except ValueError:
            context = drop_purposes(context)
            brief = {k: v for k, v in (context.get('project_brief') or {}).items() if k != 'code_execution'}
            context = dict(context, project_brief=brief)
    if not current.get('reset_at') and not current.get('restricted_work'):
        return context
    state = context.get('goal_reconsideration') or {}
    agenda = memory.current_agenda()
    projected = dict(context, work_eligibility=current)
    if context.get('work_eligibility') != current or 'eligible_activity_ids' not in state:
        # Resume snapshots may predate a new hold/reset. Recheck host metadata,
        # rather than treating a saved prompt's allow-list as current authority.
        history = memory.list_activities(limit=64)
        from .decision_context import scoped_history
        history = scoped_history(agenda, history, brief)
        eligibility = (eligibility_context(memory, limit=None)
            if current.get('restricted_count', 0) > len(current.get('restricted_work', ())) else current)
        state = review_context(agenda, projected, history[:8], memory.goal_changes(),
                               candidate_history=history, eligibility=eligibility)
        projected['goal_reconsideration'] = state
    allowed = set(state['eligible_activity_ids'])
    projected = _goal_candidate_context(projected, state, agenda)
    for key in ('workspace_inspections', 'recent_activities', 'recent_reflections'):
        if key in projected:
            rows = [row for row in projected[key] if row.get('activity_id') in allowed]
            if rows:
                projected[key] = rows
            else:
                projected.pop(key)
    for key in ('inspection_result', 'last_plan_rejection', 'previous_rest', 'last_full_skill_read',
                'recent_skill_run', 'routine_read', 'accepted_project_handoff'):
        if key in projected and projected[key].get('activity_id') not in allowed:
            projected.pop(key)
    recovery = projected.get('design_recovery')
    if recovery:
        rows = [row for row in recovery.get('observations', ())
                if row.get('activity_ids') and all(identifier in allowed for identifier in row['activity_ids'])]
        if rows:
            projected['design_recovery'] = dict(recovery, observations=rows)
        else:
            projected.pop('design_recovery')
    for key in ('agenda_progress', 'referenced_task_handoffs'):
        value = projected.get(key)
        if value:
            projected[key] = dict(value)
            for field in ('records', 'source_reads', 'unchanged_saves'):
                if field in value:
                    projected[key][field] = [row for row in value[field] if row.get('activity_id') in allowed]
    visuals = projected.get('visual_projects')
    selected = (visuals or {}).get('current_project') or {}
    if selected:
        from .project_image_request import _named
        if not _named(agenda.get('text', ''), selected.get('id', '')):
            projected['visual_projects'] = {key: value for key, value in visuals.items() if key != 'current_project'}
    return projected


def scoped_resume_context(context, agenda):
    """Page prior chat and redundant inventories only in the planner's presentation."""
    from datetime import datetime
    result = dict(context)
    owner = context.get('owner_request') or {}
    if (agenda.get('source') == 'user' and agenda.get('id') and owner.get('id') == agenda['id']
            and agenda.get('text') and agenda.get('created_at') and owner.get('text_in') == 'current_goal'
            and not (context.get('question_state') or {}).get('parked_agenda_id')):
        messages = []
        for message in context.get('source_messages', ()):
            try:
                earlier = (datetime.fromisoformat(message['created_at'].replace('Z', '+00:00')) <
                           datetime.fromisoformat(agenda['created_at'].replace('Z', '+00:00')))
            except (AttributeError, KeyError, TypeError, ValueError):
                earlier = False
            if earlier and message.get('read_full') and message.get('id'):
                message = {k: v for k, v in message.items() if k not in ('content', 'truncated')}
                message.update(historical=True, content_paged=True)
            messages.append(message)
        if messages:
            result['source_messages'] = messages
    latest = (context.get('inspection_result') or {}).get('activity_id')
    receipts = []
    for row in context.get('workspace_receipts', ()):
        if row.get('ok') is True and row.get('activity_id') and row['activity_id'] != latest:
            row = dict(row)
            for key in ('saved_result', 'saved_request'):
                ref = row.get(key)
                if (isinstance(ref, dict) and ref.get('content_paged') is True and ref.get('read')
                        and ref.get('activity_id') == row['activity_id'] and not ref.get('content_included')):
                    row[key] = {k: v for k, v in ref.items()
                                if k not in ('fields', 'fields_complete', 'metadata', 'collections', 'meaning')}
        receipts.append(row)
    if receipts:
        result['workspace_receipts'] = receipts
    return result


def planning_evidence(context, *, compact=False):
    """Page older design inspections, retaining current facts and full read links."""
    from .working_record import compact_working_record
    from .activity_context import compact_saved_observations
    context = compact_saved_observations(context)
    project = (context.get('visual_projects', {}).get('current_project') or {}).get('id')
    if not project:
        return compact_working_record(context) if compact else context
    latest = (context.get('inspection_result') or {}).get('activity_id')
    rows = []
    for row in context.get('workspace_inspections', []):
        outcome = row.get('outcome') or {}
        if (row.get('activity_id') != latest and outcome.get('project') == project
                and outcome.get('operation') in {'design_list','design_review'} and row.get('read_saved')):
            rows.append({key:row[key] for key in ('activity_id','action','ok','outcome','read_saved','authority') if key in row}
                        | {'content_paged':True, 'historical_observation':True,
                           'note':'Older design inspection; current project metadata is in visual_projects. Read the saved activity for its complete content.'})
        elif row.get('activity_id') == latest and row == context.get('inspection_result'):
            rows.append({'activity_id':latest,'same_evidence_as':'context.inspection_result','read_saved':row.get('read_saved')})
        else:
            rows.append(row)
    value = dict(context, workspace_inspections=rows) if rows else context
    return compact_working_record(value) if compact else value


def argument_planning_evidence(data):
    """Page settled goal history only after the model chose its next action.

    This is a final inference presentation, never input to host validation or
    the goal assessor. The full current goal, latest tool content and diagnostics
    remain available. Older authored goals can still be read by their saved IDs.
    No excerpts, generated summaries, action replay or new reasoning policy.
    """
    context = data.get('context')
    step = data.get('self_chosen_step')
    if not isinstance(context, dict) or not isinstance(step, dict):
        return data
    if not step.get('action') or step['action'] in {'reply', 'update_agenda', 'ask_user'}:
        return data
    goal = context.get('goal_reconsideration')
    if (not isinstance(goal, dict) or goal.get('due') is not False
            or goal.get('continue_current_goal') is not True
            or (goal.get('assessment_anchor') or {}).get('source') != 'host_carried_goal_assessment'):
        return data
    value = deepcopy(goal)
    changed = False
    for row in value.get('recent_goal_changes', ()):
        if not isinstance(row, dict) or not row.get('id') or not row.get('read_full'):
            continue
        fields = [key for key in ('goal', 'previous_goal') if key in row]
        if fields:
            for key in fields:
                row.pop(key)
            row['content_paged'] = fields
            # These excerpt flags describe fields now stored in the saved record.
            if 'truncated_fields' in row:
                remaining = [key for key in row['truncated_fields'] if key not in fields]
                if remaining:
                    row['truncated_fields'] = remaining
                else:
                    row.pop('truncated_fields')
            changed = True
    current = value.get('current_goal')
    if current and current == data.get('agenda'):
        value['current_goal'] = {key: current[key] for key in ('id', 'revision') if key in current}
        value['current_goal']['same_evidence_as'] = 'agenda in this same message (complete current goal)'
        changed = True
    prior, anchor = value.get('prior_assessment'), value.get('assessment_anchor') or {}
    if prior and all(key in anchor and anchor[key] == item for key, item in prior.items()):
        value['prior_assessment'] = {'same_evidence_as': 'context.goal_reconsideration.assessment_anchor'}
        changed = True
    if not changed or _size(value) >= _size(goal):
        return data
    return dict(data, context=dict(context, goal_reconsideration=value))


def planner_skill_list(skills):
    return [{key: (str(row[key])[:160] if key in {'name', 'description'} else row[key])
             for key in ('id', 'revision', 'name', 'description') if key in row}
            for row in skills[:4] if isinstance(row, dict)]


def draft_planning_context(context):
    """Prepare the saved-work decision without duplicating its underlying read or tool catalog."""
    keep = ('draft_followthrough', 'working_agenda_id', 'question_state', 'current_speaker',
            'owner_request', 'user_updates', 'project_brief',
            'creator_mission', 'knowledge_claims', 'expert_library', 'agenda_progress', 'skills', 'source_messages',
            'saved_skill_tests', 'background_skill_work', 'goal_reconsideration', 'historical_recall', 'work_eligibility',
            'recent_activities', 'recent_reflections', 'activity_outcome', 'inspection_result',
            'creative_workflows', 'self_architecture', 'self_inspection', 'last_plan_rejection',
            'workspace_receipts', 'workspace_inspections', 'workspace_inspection_index', 'workspace_runs', 'workspace_scene_revisions',
            'design_followthrough', 'visual_projects', 'design_recovery', 'improvement_experiments', 'referenced_task_handoffs', 'active_research')
    focused = {key: context[key] for key in keep if key in context}
    # Avoid repeating the source body of the draft whose review is already in
    # focus; unrelated inspections/test outcomes still inform the next action.
    inspected = focused.get('inspection_result') or {}
    reviewed = inspected.get('draft_goal_review')
    work = focused.get('draft_followthrough') or {}
    if reviewed and (reviewed == work.get('review') or
            reviewed.get('draft_id') == work.get('draft_id') and
            reviewed.get('draft_sha256') == work.get('draft_sha256')):
        focused.pop('inspection_result', None)
    if 'skills' in focused:
        focused['skills'] = planner_skill_list(focused['skills'])
    return focused


def _excerpt_fields(record, fields, limit):
    """Shorten labeled excerpts only; identities and actual decisions remain intact."""
    compact = dict(record)
    truncated = list(record.get('truncated_fields', ()))
    for field in fields:
        text = compact.get(field)
        if isinstance(text, str) and len(text) > limit:
            compact[field] = text[:limit]
            if field not in truncated:
                truncated.append(field)
    if truncated:
        compact['truncated_fields'] = truncated
    return compact


def compact_goal_evidence(context, limit):
    """Keep full current goal/choices/IDs and point back to omitted historical text."""
    reduced = dict(context)
    state = context.get('goal_reconsideration')
    if isinstance(state, dict):
        compact = dict(state)
        compact['recent_experience'] = [_excerpt_fields(row, ('intent', 'outcome'), limit)
                                        for row in state.get('recent_experience', ())]
        compact['recent_goal_changes'] = [_excerpt_fields(row, ('goal', 'previous_goal', 'reason'), limit)
                                         for row in state.get('recent_goal_changes', ())]
        # These are excerpts of real records, never proof of completion or a
        # replacement of the model's prior choice. Full rows use the same IDs.
        compact['history_read'] = 'read_self section activities or agenda with the record id'
        if _size(compact) < _size(state):
            reduced['goal_reconsideration'] = compact
    recall = context.get('historical_recall')
    if isinstance(recall, dict):
        compact = dict(recall)
        for key in ('records', 'knowledge_claims'):
            compact[key] = [_excerpt_fields(row, ('excerpt', 'content', 'object', 'evidence', 'description'), limit)
                            for row in recall.get(key, ())]
        compact['history_read'] = 'read_self section history or claims with the record id'
        if _size(compact) < _size(recall):
            reduced['historical_recall'] = compact
    return reduced


def context_reductions(context):
    """Yield smaller copies, retaining the active goal, user messages and verified effects."""
    from .self_knowledge import architecture_reference
    from .tool_outcomes import is_test_id
    reduced = dict(context)
    if context.get('draft_followthrough'):
        reduced = draft_planning_context(context)
        yield reduced
    rejection = reduced.get('last_plan_rejection')
    if isinstance(rejection, dict):
        # Keep the exact validation reason and full-record link. A previous
        # invalid generated plan is an excerpt, not a template to repeat.
        compact = _excerpt_fields(rejection, ('output_excerpt',), 320)
        if _size(compact) < _size(rejection):
            compact['truncated'] = True
            reduced = dict(reduced, last_plan_rejection=compact)
            yield reduced
    for limit in (96,):
        compact = compact_goal_evidence(reduced, limit)
        if compact != reduced:
            reduced = compact
            yield reduced
    state = reduced.get('question_state')
    if state:
        compact = dict(state)
        for key in ('waiting', 'answered', 'decisions'):
            if state.get(key):
                compact[key] = [{field: value[:180] if field in {'objective', 'question', 'answer', 'proposed_question'} else value
                                 for field, value in state[key][0].items()}]
        if compact != state:
            reduced = dict(reduced, question_state=compact)
            yield reduced
    skills = reduced.get('skills')
    if isinstance(skills, list):
        compact = planner_skill_list(skills)
        if compact != skills:
            reduced = dict(reduced, skills=compact)
            yield reduced
    if 'self_architecture' in reduced:
        reference = architecture_reference(reduced['self_architecture'])
        if reference:
            reduced = dict(reduced, self_architecture=reference)
            yield reduced
        reduced = {key: value for key, value in reduced.items() if key != 'self_architecture'}
        yield reduced
    reviewed = reduced.get('reviewed_skill') or {}
    if isinstance(reviewed.get('definition'), dict):
        from .tool_outcomes import skill_source_inspection
        definition = reviewed['definition']
        reference = {key: definition[key] for key in ('id', 'revision') if key in definition}
        call = {'action': 'read_skill', 'parameters': reference}
        inspection = skill_source_inspection(call, definition, visible_complete=False)
        if inspection is not None:
            reduced = dict(reduced, reviewed_skill={**reference, 'source_omitted': True,
                           'inspection': inspection, 'read_source': call})
            yield reduced
    # Drop discoverable catalogs before the source pages needed for current work.
    # The compact read coverage and execution receipts survive both stages.
    for key in ('configuration_lookup_ids', 'skill_output_sources', 'owned_artifacts', 'self_controls'):
        if key in reduced:
            reduced = {k: v for k, v in reduced.items() if k != key}
            yield reduced
    # Prefer the newest observed result over older cached source pages.
    if reduced.get('workspace_inspections'):
        reduced = {key: value for key, value in reduced.items() if key != 'workspace_inspections'}
        yield reduced
    inspected = reduced.get('inspection_result')
    recent = reduced.get('recent_activities') or []
    if isinstance(inspected, dict) and recent and is_test_id(recent[0].get('activity_id')):
        identifier = recent[0]['activity_id']
        # The raw record remains available by ID. Keep zero flags for source visibility,
        # never the "complete" status from an inspection whose source is now omitted.
        summary = {'activity_id': identifier, 'truncated': True, 'source_omitted': True,
                   'source_complete': False, 'visible_complete': False,
                   'read_evidence': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': identifier}}}
        saved = inspected.get('read_saved')
        if isinstance(saved, dict) and saved.get('action') == 'read_self':
            params = saved.get('parameters') or {}
            if (isinstance(params, dict) and params.get('section') == 'activities'
                    and params.get('id') == identifier and params.get('pointer')):
                summary['read_evidence'] = saved
        if _size(summary) < _size(inspected):
            reduced = dict(reduced, inspection_result=summary)
            yield reduced
    compact = compact_goal_evidence(reduced, 0)
    if compact != reduced:
        reduced = compact
        yield reduced
    rejection = reduced.get('last_plan_rejection')
    if isinstance(rejection, dict):
        compact = _excerpt_fields(rejection, ('output_excerpt',), 0)
        if _size(compact) < _size(rejection):
            compact['truncated'] = True
            reduced = dict(reduced, last_plan_rejection=compact)
            yield reduced
    if reduced.get('draft_followthrough'):
        # Earlier assistant utterances are not evidence of user preferences.
        # All the user's current turns and the evidence-backed review survive.
        turns = reduced.get('source_messages', ())
        user_turns = [row for row in turns if row.get('role') == 'user']
        if len(user_turns) != len(turns):
            reduced = dict(reduced, source_messages=user_turns)
            yield reduced
        work = reduced['draft_followthrough']
        review = work.get('review') or {}
        if review.get('checks'):
            # Full passages remain in the pinned review activity; the write
            # operation receives the complete original source separately.
            checks = [{k: v for k, v in check.items() if k != 'evidence'} for check in review['checks']]
            yield dict(reduced, draft_followthrough=dict(work, review=dict(review, checks=checks)))


def fit_plan_evidence(content, max_chars):
    """Page optional history after the provider has priced its actual contract.

    This applies only to the host's idle envelope. Return the original when
    nothing fits so the ordinary complete-request check rejects it unchanged.
    """
    from .prompt_layout import has_prompt_reference, planner_json
    from .reflection import _unique_object
    if not isinstance(content, str) or len(content) <= max_chars or max_chars <= 0:
        return content
    try:
        data = json.loads(content, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return content
    if (not isinstance(data, dict) or data.get('type') != 'untrusted_reflection_context'
            or not isinstance(data.get('context'), dict) or has_prompt_reference(data)):
        # A second projection could remove the target of a prompt-local pointer.
        return content
    context = data['context']
    # Do not page user turns, answers, steering, the current goal, operation
    # inputs or live receipts at this late boundary. Only the history fields
    # of goal_reconsideration and last_plan_rejection are excerpted below.
    optional = {key: context[key] for key in (
        'goal_reconsideration', 'historical_recall', 'last_plan_rejection',
        'self_architecture', 'configuration_lookup_ids', 'skill_output_sources',
        'owned_artifacts', 'self_controls') if key in context}
    required = {key: value for key, value in context.items() if key not in optional}
    for reduced in context_reductions(optional):
        encoded = planner_json(dict(data, context=required | reduced))
        if len(encoded) <= max_chars:
            return encoded
    return content


def completed_skill_run(activity):
    """Summarize a host checkpoint, including any linked local outputs."""
    from .local_skills import PRIMITIVE_ACTIONS, validate_skill_reference
    from .tool_outcomes import is_test_id
    from .workflow_drafts import saved_workflow_drafts, saved_workflow_exports
    plan = activity.get('plan') or {}
    result = activity.get('result')
    if (activity.get('status') != 'completed' or plan.get('action') != 'run_skill'
            or not is_test_id(activity.get('id')) or not isinstance(result, dict)):
        return None
    try:
        params = plan['parameters']
        ref = validate_skill_reference({'id': params['id'], 'revision': params['revision']})
    except (KeyError, TypeError, ValueError):
        return None
    if result.get('skill_id') != ref['id'] or result.get('revision') != ref['revision']:
        return None
    steps, entries = result.get('resolved_steps'), result.get('results')
    count = result.get('next_step')
    if (not isinstance(steps, list) or not isinstance(entries, list) or type(count) is not int
            or not 0 <= count <= 4 or count != len(steps) or count != len(entries)):
        return None
    actions = []
    for step, entry in zip(steps, entries):
        if (not isinstance(step, dict) or not isinstance(entry, dict) or not isinstance(step.get('action'), str)
                or step['action'] not in PRIMITIVE_ACTIONS or step['action'] != entry.get('action')):
            return None
        actions.append(step['action'])
    receipt = {'status': 'completed', 'activity_id': activity['id'], 'result': result}
    drafts = saved_workflow_drafts(plan, receipt)
    exports = saved_workflow_exports(plan, receipt)
    return {'activity_id': activity['id'], 'skill_id': ref['id'], 'revision': ref['revision'],
            'executed_steps': actions, 'ran_test_suite': False,
            'saved_draft_ids': [row['id'] for row in drafts],
            'local_exports': [{key: row[key] for key in ('draft_id', 'status', 'bytes')}
                              for row in exports]}


def _agenda_receipt(activity):
    from .drafts import draft_outcome
    from .tool_outcomes import is_test_id, skill_outcome
    identifier = activity.get('id')
    if activity.get('status') != 'completed' or not is_test_id(identifier):
        return None
    from .owner_email import email_outcome
    emailed = email_outcome(activity.get('plan') or {}, activity.get('result'))
    if emailed is not None:
        return dict(emailed, action='email_owner', activity_id=identifier)
    plan = activity.get('plan') or {}
    result = activity.get('result')
    action = plan.get('action')
    if action == 'mini_task':
        from .workspace_activity_evidence import workspace_activity_evidence
        observed = workspace_activity_evidence(activity)
        if observed is not None:
            return {'action': action, 'activity_id': identifier, **observed}
    if action == 'write_draft' and isinstance(result, dict):
        observed = dict(result)
        observed.setdefault('activity_id', identifier)
        observed.setdefault('stored_as', 'activity_result')
        draft = draft_outcome(plan, observed)
        if draft['status'] == 'draft_saved' and draft['draft_id'] == identifier:
            return {'action': action, 'activity_id': identifier, 'status': 'draft_saved',
                    'title': observed['title'][:120], 'sha256': draft['sha256']}
    if action == 'export_draft':
        exported = draft_outcome(plan, result)
        if exported['status'] in {'draft_exported', 'draft_export_reused'}:
            return {'action': action, 'activity_id': identifier, **exported}
    if action == 'read_self':
        from .self_inspection import planner_source_page
        from .tool_outcomes import inspection_outcome, prompt_inspection_evidence
        result = planner_source_page(plan, result)
        observed = inspection_outcome(plan, result)
        if observed:
            # Keep the validated selection and continuation, without retaining
            # row contents or reconstructing a cursor from an unchecked offset.
            receipt = {'action': action, 'activity_id': identifier, **{k: deepcopy(observed[k]) for k in
                        ('section', 'status', 'id', 'source_complete', 'record_count',
                         'pointer', 'view', 'fields', 'offset', 'offset_unit',
                         'record_values_complete', 'next_read') if k in observed}}
            if observed.get('section') == 'drafts' and observed.get('source_complete'):
                inspected = prompt_inspection_evidence(plan, result)
                record = inspected.get('record') or {}
                if isinstance(record, dict) and record.get('id') == receipt.get('id'):
                    receipt['draft_text_read'] = isinstance(record.get('text'), str)
                    if receipt['draft_text_read']:
                        receipt['title'] = str(record.get('title', ''))[:120]
            return receipt
    if action == 'run_skill':
        run = completed_skill_run(activity)
        if run:
            return {'action': action, **{k: run[k] for k in
                    ('activity_id', 'skill_id', 'revision', 'ran_test_suite')}}
    if action == 'test_skill':
        tested = skill_outcome(plan, result, test_id=identifier)
        if tested and tested['status'] in {'tests_passed', 'tests_failed'} and tested.get('suite_id'):
            return {'action': action, 'activity_id': identifier, 'status': tested['status'],
                    **{k: tested[k] for k in ('skill_id', 'revision', 'suite_id', 'tests_total', 'tests_passed')},
                    'used_saved_cases': bool({'from_test', 'from_tests'} & plan['parameters'].keys())}
    return None


def _agenda_anchor(memory, agenda, history):
    from .tool_outcomes import is_test_id
    identifier = agenda.get('activity_id')
    if agenda.get('source') != 'reflection' or not agenda.get('text') or not is_test_id(identifier):
        return None
    anchor = next((row for row in history if row['id'] == identifier), None)
    if anchor is None:
        anchor = memory.get_activity(identifier)
    if not anchor or anchor.get('status') != 'completed':
        return None
    plan, result = anchor.get('plan') or {}, anchor.get('result')
    if (plan.get('action') != 'update_agenda' or not isinstance(result, dict)
            or (plan.get('parameters') or {}).get('text') != agenda['text']
            or any(result.get(k) != agenda.get(k) for k in ('id', 'activity_id', 'source', 'revision', 'text'))):
        return None
    return anchor


def recent_agenda_progress(memory, agenda, history, *, brief=None):
    anchor = _agenda_anchor(memory, agenda, history)
    if anchor is None:
        return None
    unchanged = []
    current = agenda
    if agenda['revision'] > 1:
        revisions = memory.agenda_history(limit=8)
        if not revisions or revisions[0]['id'] != agenda['id']:
            return None
        for older in revisions[1:]:
            if (older['revision'] + 1 != current['revision'] or older['source'] != 'reflection'
                    or older['text'] != agenda['text']):
                break
            previous = _agenda_anchor(memory, older, history)
            if not previous or previous['updated_epoch'] >= anchor['updated_epoch']:
                break
            unchanged.append({'revision': current['revision'], 'activity_id': anchor['id'],
                              'status': 'agenda_text_unchanged'})
            current, anchor = older, previous
    if not history or history[-1]['updated_epoch'] > anchor['updated_epoch']:
        from .decision_context import scoped_history
        history = scoped_history(agenda, memory.list_activities(limit=32), brief)
    records = []
    source_reads = {}
    for activity in history:
        if activity.get('updated_epoch', 0) <= anchor['updated_epoch']:
            break
        # A resumed operation can have completed recently while predating this agenda.
        if activity.get('created_epoch', activity['updated_epoch']) < anchor['updated_epoch']:
            continue
        plan = activity.get('plan') or {}
        if len(source_reads) < 4 and activity.get('status') == 'completed' and plan.get('action') == 'read_skill':
            from .tool_outcomes import skill_source_inspection
            observed = skill_source_inspection(plan, activity.get('result'))
            if observed and observed['source_complete']:
                key = observed['id'], observed['revision']
                source_reads.setdefault(key, {'id': key[0], 'revision': key[1], 'activity_id': activity['id']})
        elif len(records) < 6:
            row = _agenda_receipt(activity)
            if row:
                records.append(row)
    if records or unchanged:
        return {'agenda_id': agenda['id'], 'source': 'host_completed_activity_receipts',
                'history_complete': False, 'records': list(reversed(records)),
                **({'source_reads': list(source_reads.values())} if source_reads else {}),
                **({'unchanged_saves': unchanged} if unchanged else {})}


def expose_saved_tests(context, catalog, actions, memory):
    """Only advertise suites the current test grammar can accept, with saved evidence."""
    from .tool_outcomes import skill_outcome
    from .automatic_skill_tests import definition_digest
    if 'test_skill' not in actions or not catalog.get('test_suites'):
        return
    available = {(s['skill_id'], s['id']): s['case_count'] for s in catalog['test_suites']}
    eligible = {skill_id for skill_id, suite_id in available}
    skills = [s for s in catalog.get('skills', []) if s['enabled'] and s['id'] in eligible]
    latest = context.get('recent_skill_run', {}).get('skill_id')
    rows = []
    for skill in sorted(skills, key=lambda s: s['id'] != latest):
        key = skill['id'], skill['revision']
        definition = memory.get_skill(*key)
        if not definition:
            continue
        digest = definition_digest(definition)
        for activity in memory.skill_test_activities(*key, limit=8):
            plan, result = activity.get('plan') or {}, activity.get('result') or {}
            outcome = skill_outcome(plan, result, test_id=activity['id']) or {}
            suite_id = outcome.get('suite_id')
            tests = result if plan.get('action') == 'test_skill' else result.get('candidate_tests') or {}
            suite = key[0], suite_id
            if (outcome.get('status') not in {'tests_passed', 'tests_failed', 'skill_saved_tested'}
                    or (outcome.get('skill_id'), outcome.get('revision')) != key
                    or tests.get('definition_sha256') != digest or suite not in available
                    or available[suite] != outcome.get('tests_total')):
                continue
            rows.append({'parameters': {'id': key[0], 'revision': key[1], 'from_test': suite_id},
                         'evidence_activity_id': activity['id'],
                         'previously_passed': outcome['tests_passed'], 'cases': available.pop(suite)})
            if len(rows) == 3:
                break
        if len(rows) == 3:
            break
    if rows:
        context['saved_skill_tests'] = {'action': 'test_skill', 'records': rows,
            'scope': 'Historical exact-output checks for these revisions. Reusing a suite compares outputs without dispatching actions.'}


def idle_job_evidence(memory, job, history):
    """Keep a fixed-contract failure visible across intervening idle activities."""
    from .coding_proposals import code_job_observation
    from .skill_creation import creation_outcome
    row = code_job_observation(memory, job)
    row['goal_excerpt'] = job['goal'][:180]
    if job.get('repair_owner'):
        row['managed_by_repair'] = job['repair_owner']
    if job.get('kind') != 'creation' or row.get('source_current') is not True:
        return row
    for activity in history:
        plan = activity.get('plan') or {}
        if activity['status'] != 'completed' or plan.get('action') not in {'adopt_skill', 'update_skill'}:
            continue
        if plan.get('parameters', {}).get('proposal_id') != job['id']:
            continue
        result = activity.get('result')
        if not isinstance(result, dict):
            continue
        receipt = result.get('proposal_receipt')
        if (not isinstance(receipt, dict) or receipt.get('candidate_sha256') != job.get('code_sha256')
                or receipt.get('source_sha256') != job.get('source_sha256')):
            continue
        outcome = creation_outcome(plan, result, test_id=activity['id'])
        if outcome['status'] == 'candidate_tests_failed':
            row['failed_creation_test'] = {'activity_id': activity['id'], 'passed': outcome['tests_passed'],
                                           'total': outcome['tests_total']}
            break
    return row


def expose_adoption_targets(context, catalog, actions):
    """Present optional arguments only for jobs available in this planning snapshot."""
    from .tool_grounding import adoptable_proposals
    if 'adopt_skill' not in actions:
        return
    targets = {job['id']: job for job in adoptable_proposals(catalog)}
    for row in context.get('code_jobs', {}).get('records', []):
        job = targets.get(row['id'])
        if not job or row.get('source_current') is not True or 'managed_by_repair' in row or 'failed_creation_test' in row:
            continue
        if row['skill_id'] != job['skill_id'] or row['source_revision'] != job['source_revision']:
            continue
        row['adopt_skill_parameters'] = {'id': job['skill_id'], 'expected_revision': job['source_revision'],
                                        'proposal_id': job['id']}
        if job['source_revision']:
            references = [suite['id'] for suite in catalog.get('test_suites', []) if suite['skill_id'] == job['skill_id']]
            if references:
                row['available_from_test'] = references[:2]


def reviewed_skill_evidence(activity, *, max_chars=6000):
    """Compatibility name for source the planner read, never expert approval."""
    from .tool_outcomes import skill_source_inspection
    if not isinstance(activity, dict) or activity.get('status') != 'completed': return None
    call = activity.get('plan') or {}
    result = activity.get('result')
    inspection = skill_source_inspection(call, result)
    if inspection is None: return None
    evidence = {'definition': deepcopy(result), 'inspection': inspection}
    if _size(evidence) <= max_chars: return evidence
    return {'id': result['id'], 'revision': result['revision'], 'source_truncated': True,
            'inspection': skill_source_inspection(call, result, visible_complete=False),
            'note': 'Source exceeds this planner context; do not revise from an incomplete view. No saved tests or expert advice were read.'}


def _historical_workspace_diagnostic(result, inspection):
    """Retain only the bounded host projection, never a source/coverage claim."""
    summary = result.get('workspace_outcome')
    required = {'activity_id', 'source', 'scope', 'status', 'ok', 'correctness_verified'}
    optional = {'operation', 'exit_code', 'diagnostic', 'diagnostic_scope', 'diagnostic_truncated', 'run_failed'}
    if (inspection.get('section') != 'activities' or not isinstance(summary, dict)
            or not required <= set(summary) or set(summary) - required - optional
            or not inspection.get('id') or summary['activity_id'] != inspection['id']
            or result.get('id') != inspection['id']
            or summary['source'] != 'host_saved_tool_receipt'
            or summary['scope'] != 'untrusted_historical_operation_diagnostic'
            or summary['correctness_verified'] is not False
            or not isinstance(summary['status'], str) or not 1 <= len(summary['status']) <= 80
            or summary['ok'] is not (summary['status'] in {'execution_completed', 'inspection_completed'})
            or (summary['status'] == 'inspection_completed') != ('run_failed' in summary)
            or 'run_failed' in summary and (summary['run_failed'] is not True or summary.get('operation') != 'project')
            or 'operation' in summary and (not isinstance(summary['operation'], str) or len(summary['operation']) > 120)
            or 'exit_code' in summary and type(summary['exit_code']) is not int
            or 'diagnostic' in summary and (not isinstance(summary['diagnostic'], str)
                or summary.get('diagnostic_scope') != 'terminal_output_tail')
            or 'diagnostic_scope' in summary and summary['diagnostic_scope'] != 'terminal_output_tail'
            or 'diagnostic_truncated' in summary and summary['diagnostic_truncated'] is not True
            or _size(summary) > 1600):
        return None
    return deepcopy(summary)


def latest_inspection_evidence(activity, outcome=None, *, max_chars=6000, history=()):
    if max_chars == 0:
        from .reflection import MAX_PLAN_CHARS
        max_chars = MAX_PLAN_CHARS
    if activity.get('status') != 'completed':
        return None
    from .self_inspection import inspection_call
    plan = activity.get('plan') or {}
    plan = inspection_call(plan) or plan
    action = plan.get('action')
    result = activity.get('result')
    if not isinstance(result, dict):
        return None
    if action == 'mini_task':
        from .workspace_activity_evidence import workspace_inspection_evidence
        return workspace_inspection_evidence(activity, max_chars=max_chars)
    if action=='compare_plan' or action=='code_assist' and (plan.get('parameters') or {}).get('operation')=='compare':
        from .plan_comparison import comparison_outcome
        compared=comparison_outcome(plan,result)
        if compared is None:return None
        value={'activity_id':activity['id'],'comparison':deepcopy(result),'outcome':compared,
               'scope':'selected_historical_records_not_task_completion'}
        return value if _size(value)<=max_chars else {'activity_id':activity['id'],'outcome':compared,
            'source_truncated':True,'read_hint':'Read this comparison Activity for full selected-record evidence.'}
    candidate = (action in {'update_skill', 'adopt_skill'} and isinstance(outcome, dict) and
                 outcome.get('status') in {'candidate_tests_failed', 'skill_saved_tested'})
    if not candidate and action not in {'read_self', 'read_knowledge', 'test_skill'}:
        return None
    if action == 'read_self' and history:
        from .source_assembly import assemble_activity_source
        result = assemble_activity_source(activity, history)
    evidence = deepcopy(result)
    inspection = None
    if action == 'read_self':
        from .tool_outcomes import prompt_inspection_evidence, inspection_outcome
        call = {'action': action, 'parameters': plan.get('parameters')}
        inspection = inspection_outcome(call, result)
        evidence = prompt_inspection_evidence(call, evidence)
        if inspection is not None:
            evidence = dict(evidence, inspection=inspection)
    if candidate:
        from .tool_outcomes import prompt_test_evidence
        presented = prompt_test_evidence({'activity_id': activity['id'], 'status': activity['status'],
                                         'result': result}, outcome)
        proposal = deepcopy(plan.get('parameters') or {})
        evidence = {'activity_id': activity['id'], 'kind': 'candidate_edit_test_evidence',
                    'proposal': proposal, 'proposal_source_complete': True,
                    'candidate_saved': result['candidate_saved'], 'test_result': presented['result'],
                    'meaning': ('This exact proposal was saved after passing its supplied cases.' if result['candidate_saved'] else
                                'This proposal was rejected. It is not a saved revision; the previous head remains unchanged.'),
                    'full_evidence': {'action': 'read_self', 'parameters': {'section': 'skill_tests', 'id': activity['id']}}}
        if 'edits' in proposal:
            evidence.update(proposal_kind='exact_text_patch', proposal_source_complete=False,
                source_note='This proposal contains exact replacements, not full source. Read the current saved skill before another edit.')
        if 'proposal_id' in proposal:
            evidence.update(proposal_kind='saved_code_proposal', proposal_source_complete=False,
                source_note='The proposal id references saved code, not inline source. Inspect read_self code_jobs by that id; a rejected candidate did not create a new skill revision.')
        if _size(evidence) > max_chars:
            # Preserve useful test values even when the proposal's source needs
            # paging. Do not offer a truncated code prefix as editable source.
            evidence['proposal'] = {key: proposal[key] for key in ('id', 'expected_revision', 'from_test') if key in proposal}
            evidence['proposal_source_complete'] = False
            evidence['source_note'] = 'Read the full activity via full_evidence; do not revise from partial source.'
    if _size(evidence) <= max_chars:
        return evidence
    if inspection is not None:
        # An assembly can outgrow a smaller prompt. Prefer its actual latest
        # page to a prefix of a different offset or an empty retry.
        if result is not activity.get('result'):
            return latest_inspection_evidence(activity, outcome, max_chars=max_chars)
        from .self_inspection import fit_inspection_page
        page = fit_inspection_page(call, result, max_chars, include_inspection=True)
        if page is not None:
            return dict(deepcopy(page), inspection=inspection_outcome(call, page))
        # The summarized counts still describe the actual snapshot, but the
        # source itself is absent from this reduced context.
        inspection = inspection_outcome(call, result, visible_complete=False)
        inspection.pop('next_offset', None)
        inspection.pop('next_read', None)
    reduced = {'truncated': True, 'activity_id': activity['id'],
            **({'inspection': inspection} if inspection is not None else {}),
            'note': ('Read the full test receipt and any proposal using read_self section skill_tests, id=activity_id, with offset paging.'
                     if candidate or action == 'test_skill' else
                     'Inspection result exceeds context budget. Read a smaller page with read_self.')}
    if inspection is not None:
        summary = _historical_workspace_diagnostic(result, inspection)
        if summary is not None and _size(dict(reduced, workspace_outcome=summary)) <= max_chars:
            reduced['workspace_outcome'] = summary
        # Retry the original page or narrow it; its unread body cannot justify
        # advancing to the original result's next offset.
        retry = {'action': 'read_self', 'parameters': deepcopy(call['parameters'])}
        if _size(dict(reduced, retry_read=retry)) <= max_chars:
            reduced['retry_read'] = retry
    return reduced
