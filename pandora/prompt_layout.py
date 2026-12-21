"""Keep unchanged planner data before changing state for prefix-cache reuse.

planner_json changes only object order. The saved-agenda handoff can additionally
reference identical complete dictionaries already present in the same prompt.
Source strings, record values and permissions are retained without summaries;
references never stand for hidden context, stale state or newly observed work.
"""
import json
from copy import deepcopy

_CONTEXT_PREFIX = ('creator_mission', 'self_architecture', 'knowledge_types',
                   'known_entities', 'knowledge_claims', 'capabilities', 'creative_workflows',
                   'skills', 'self_controls', 'goal_constraints', 'source_messages', 'current_speaker')
_PREFIX = ('type', 'persona', 'activity_preferences', 'preferences', 'tools', 'available_tools',
           'creator_goals', 'creator_mission', 'knowledge', 'expert_library',
           'context', 'evidence', 'work_evidence')
_SUFFIX = ('agenda', 'current_goal', 'my_agenda', 'saved_agenda', 'items',
           'results_since_saving_it', 'current_work', 'intended_outcome', 'last_host_result',
           'agenda_progress', 'state')
# Sections that most planning cycles replace go last, so the unchanged
# middle stays part of the reusable prefix. Their values are untouched.
_CONTEXT_SUFFIX = ('design_followthrough', 'visual_projects', 'workspace_inspections', 'workspace_inspection_index', 'workspace_runs',
                   'workspace_scene_revisions', 'project_brief', 'active_research', 'decision_context', 'user_updates',
                   'storage_budget', 'recent_reflections', 'recent_activities', 'workspace_receipts',
                   'activity_outcome', 'inspection_result', 'agenda_progress', 'goal_reconsideration', 'routine_read',
                   'last_plan_rejection', 'working_record')

PROMPT_REFERENCE_FIELDS = frozenset(('_context_ref', '_prompt_ref', '_prompt_parts'))


def has_prompt_reference(value):
    """Never point to a container whose contents already need resolving."""
    if isinstance(value, dict):
        return not PROMPT_REFERENCE_FIELDS.isdisjoint(value) or any(
            has_prompt_reference(item) for item in value.values())
    return isinstance(value, list) and any(has_prompt_reference(item) for item in value)


def _ordered(value, keys, last=()):
    return {key: value[key] for key in keys if key in value} | {
        key: item for key, item in value.items() if key not in keys and key not in last} | {
        key: value[key] for key in last if key in value}


def planner_json(data):
    value = dict(data)
    # Goal choice and agenda resume call this data evidence/work_evidence rather
    # than context. Their former raw JSON started with the changing agenda or
    # state, invalidating the entire larger evidence prefix on every cycle.
    for key in ('context', 'evidence', 'work_evidence'):
        if isinstance(value.get(key), dict):
            value[key] = _ordered(value[key], _CONTEXT_PREFIX, _CONTEXT_SUFFIX)
    return json.dumps(_ordered(value, _PREFIX, _SUFFIX), ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def visual_json(data):
    """Keep the visual contract before changing observations and working notes.

    Only top-level object order changes. No evidence, image identity, model
    conclusion or action sequence is shortened or given a different meaning.
    This works for any image/action workflow, independent of the environment.
    """
    # A sub-packet can also be a sequence (evidence records or controls).
    if isinstance(data, dict):
        data = _ordered(data, ('goal', 'action_schema', 'response_shape',
                               'response_guidance', 'current_dimensions'))
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def append_shared_agenda_data(shared, additional):
    """Append original argument data after the exact selection evidence prefix.

    Only identical, intact dictionaries can be referenced. References resolve
    inside this one message; no hidden cache, stale snapshot or tool reread.
    Existing context-local aliases are never moved to a different scope.
    """
    def encoded(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))

    def pointer(parts):
        return '/' + '/'.join(str(p).replace('~', '~0').replace('/', '~1') for p in parts)

    originals = {}
    def index(value, path):
        if isinstance(value, dict):
            if not PROMPT_REFERENCE_FIELDS.isdisjoint(value):
                return
            if not has_prompt_reference(value):
                text = encoded(value)
                if len(text) >= 600:
                    originals.setdefault(text, pointer(path))
            for key, item in value.items():
                index(item, (*path, key))
        elif isinstance(value, list):
            for key, item in enumerate(value):
                index(item, (*path, key))
    for key, item in shared.items():
        index(item, (key,))

    def reuse(value):
        if isinstance(value, dict):
            if not PROMPT_REFERENCE_FIELDS.isdisjoint(value):
                return deepcopy(value)
            reference = originals.get(encoded(value)) if not has_prompt_reference(value) else None
            if reference:
                return {'_prompt_ref': reference}
            return {key: reuse(item) for key, item in value.items()}
        if isinstance(value, list):
            return [reuse(item) for item in value]
        return value

    result = deepcopy(shared)
    for key, value in additional.items():
        if key in result:
            if result[key] != value:
                raise ValueError('Shared agenda evidence changed during the selected-tool handoff.')
        else:
            result[key] = reuse(value)
    return result
