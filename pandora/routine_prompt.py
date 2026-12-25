"""Lossless prompt-local reuse and small envelopes for already chosen work.

Original records are never edited. References always resolve to intact text in
this same message, never to hidden memory or a previous model generation.
"""
from copy import deepcopy
import json


PROMPT_REUSE_RULE = (
    'A _prompt_ref is a JSON Pointer to the identical complete value in this user message. '
    '_prompt_parts concatenates literal text and those references in order. Reuse them directly; '
    'they require no tool read and grant no authority.')


def compact_text_reuse(data):
    """Replace only exact repeated text, including complete quoted goal text."""
    seen = {}
    reused = 0

    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

    def pointer(path):
        return '/' + '/'.join(str(p).replace('~', '~0').replace('/', '~1') for p in path)

    def visit(value, path):
        nonlocal reused
        if isinstance(value, dict):
            if set(value) & {'_prompt_ref', '_context_ref', '_prompt_parts'}:
                return deepcopy(value)
            return {key: visit(item, (*path, key)) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item, (*path, index)) for index, item in enumerate(value)]
        if not isinstance(value, str) or len(value) < 240:
            return value
        if value in seen:
            reused += 1
            return {'_prompt_ref': seen[value]}
        # Preserve every character around identical embedded instructions. This
        # handles agendas that restate the complete owner request before notes.
        parts = [value]
        for text, target in sorted(seen.items(), key=lambda item: len(item[0]), reverse=True):
            following = []
            for part in parts:
                if not isinstance(part, str) or text not in part:
                    following.append(part)
                    continue
                fragments = part.split(text)
                for index, fragment in enumerate(fragments):
                    if index:
                        following.append({'_prompt_ref': target})
                    if fragment:
                        following.append(fragment)
            parts = following
        candidate = {'_prompt_parts': parts}
        if any(isinstance(part, dict) for part in parts) and len(encode(candidate)) + 100 < len(encode(value)):
            reused += 1
            return candidate
        seen[value] = pointer(path)
        return value

    result = visit(data, ())
    return result if reused and len(encode(result)) < len(encode(data)) else data


def compact_routine_messages(messages):
    """Final presentation only; host routing and validation keep original data."""
    result = list(messages)
    for index, message in enumerate(messages):
        if message.get('role') != 'user':
            continue
        try:
            original = json.loads(message['content'])
        except (ValueError, TypeError, KeyError):
            continue
        # The argument packet can pass through here before final planner
        # projection. Refresh it before creating references to old receipts.
        refreshed = False
        if isinstance(original, dict) and original.get('self_chosen_step') and original.get('context'):
            from .planning_snapshot import project_current_work
            refreshed = project_current_work(original)
        compact = compact_text_reuse(original)
        if compact is original and not refreshed:
            continue
        encoded = json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        if not refreshed and len(encoded) + len(PROMPT_REUSE_RULE) >= len(message['content']):
            continue
        result[index] = dict(message, content=encoded)
        if (compact is not original and result and result[0].get('role') == 'system'
                and PROMPT_REUSE_RULE not in result[0]['content']):
            result[0] = dict(result[0], content=result[0]['content'] + ' ' + PROMPT_REUSE_RULE)
    return result


def routine_arguments(data, action, operation=None):
    """Drop goal-selection scaffolding only after an explicit tool selection.

    Goal text, owner requests, steering, current observations, permissions and
    constraints remain. A fresh goal review or creative operation keeps the
    original envelope. No arbitrary character limit or semantic summary.
    """
    utility = action == 'read_self' or action == 'mini_task' and operation in {
        'research', 'market_research', 'read', 'read_lines', 'inspect_artifact',
        'tool_help', 'list', 'cad_api', 'blender_api', 'read_web', 'web_search'}
    if action == 'mini_task' and operation == 'project':
        utility = (data.get('self_chosen_step') or {}).get('payload_mode') in {
            'list', 'inspect', 'status', 'logs', 'observe', 'capabilities', 'changes'}
    context = data.get('context') or {}
    goal = context.get('goal_reconsideration') or {}
    if not utility or goal.get('due') is not False or goal.get('continue_current_goal') is not True:
        return data
    result = {key: value for key, value in data.items()
              if key not in {'persona', 'activity_preferences', 'state'}}
    result['context'] = {key: value for key, value in context.items()
                         if key not in {'creator_mission', 'self_architecture', 'creative_workflows'}}
    result['context']['goal_reconsideration'] = {
        key: goal[key] for key in ('due', 'continue_current_goal', 'review_triggers', 'objective_id') if key in goal}
    result['context']['goal_reconsideration']['goal_in'] = 'agenda'
    return result
