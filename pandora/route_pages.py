"""A small first menu over the existing operation registry, shared by chat and agenda.

Only visibility changes. Never infer authority, dispatch an action, or promote
instructions from tool results here. The complete authorized directory is one
selection away, even when the relevance signal is wrong.
"""
import json
import re
from dataclasses import dataclass, replace

from .capability_focus import capability_focus, family_operations, operation_families
from .operation_routes import (MORE_TOOLS, OPERATION_ROUTES, PAYLOAD_MODE_ROUTES,
                               RoutePage, route_purpose)

_FIRST_PAGE = 24
_COMMON = ('read_self', 'vm_tool_help', 'vm_action_sequence', 'vm_harness_brief',
           'vm_harness_save_task', 'run_skill', 'update_agenda', 'ask_user', 'wait')
# Prefer general access to a capability over filling the menu with all of
# its rarer subcommands. A named subcommand still takes precedence.
_ENTRY = {'vm_list', 'vm_read', 'vm_write', 'vm_execute_code', 'vm_project_list',
          'vm_project_inspect', 'vm_project_save', 'vm_project_launch', 'vm_project_capabilities',
          'vm_research_read', 'vm_research_context', 'vm_research_upsert', 'vm_research_create',
          'vm_read_web', 'vm_web_search', 'vm_browser_open', 'vm_design_create', 'vm_design_list',
          'vm_blender_inspect', 'vm_inspect_artifact', 'vm_list_artifacts', 'vm_library'}
# Short descriptions for labels whose full guide mentions internal argument
# names or other operations. Full documentation remains in the argument pass.
_SHORT = {
    'read_self': 'Inspect local memory, capabilities, skills, settings or previous activity.',
    'code_assist': 'Plan or review code, work on reusable skills, inspect saved jobs.',
    'update_skill': 'Create or revise a JavaScript skill or a workflow of existing actions.',
    'vm_read': 'Read workspace source or text (/work).',
    'vm_web_search': 'Search approved providers for public sources.',
    'vm_research': 'Access saved research and analysis by mode.',
    'vm_market_research': 'Read public market data or capture evidence. No trades.',
    'vm_harness': 'Manage saved tasks, workflows and revisions by mode.',
    'vm_project': 'Work with source files and interactive runs by mode.',
    MORE_TOOLS: 'Show all enabled actions for this decision. Executes nothing.',
}
_STOP = set('the and for with from this that your have use then when only one new should into you'.split())


def _terms(text):
    return set(re.findall(r'[a-z0-9]{3,}', text.casefold())) - _STOP


def _purpose(name, effects):
    return _SHORT.get(name) or ' '.join(route_purpose(name, effects).split())


@dataclass(frozen=True)
class Menu:
    choices: RoutePage
    descriptions: dict
    recovery: tuple | None = None

    def render(self, reply):
        rows = [f'{name}: {self.descriptions[name]}' for name in self.choices]
        return 'Allowed actions:\n' + '\n'.join([*rows, 'reply: ' + reply]) + '\n\n'


def workspace_label(parameters, choices):
    """Project an observed call onto the current selector, never the reverse."""
    op = parameters['operation']
    payload = parameters.get('payload')
    if isinstance(payload, str) and op in {'project', 'harness', 'research', 'market_research'}:
        try:
            parsed = json.loads(payload)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, dict):
            mode = parsed.get('mode')
            label = next((k for k, pair in PAYLOAD_MODE_ROUTES.items() if pair == (op, mode)), None)
            if label in choices:
                return label
    return 'vm_' + op


def route_menu_page(choices, effects, request, *, receipts=(), context=None, preferred=(), expanded=False):
    """Rank only the offered names using the request and typed host metadata."""
    context = context or {}
    names = sorted(set(choices) - {'reply'})
    if not expanded and len(names) > _FIRST_PAGE:
        priority = set(preferred)
        recent = []
        for receipt in reversed(receipts):
            call = receipt.get('call') or {}
            if call.get('action') == 'mini_task':
                args = call.get('parameters') or {}
                recent.append(args.get('operation'))
                if len(recent) <= 2 and args.get('operation') in OPERATION_ROUTES.values():
                    priority.add(workspace_label(args, names))
        decision = context.get('decision_context') or {}
        recent.extend(row.get('operation') for row in decision.get('operations_newest_first', ()))
        brief = context.get('project_brief') or {}
        failure = context.get('last_plan_rejection') or {}
        failed_call = failure.get('rejected_selection') or {}
        if not context.get('user_updates') and (
                failed_call.get('retried') is True or
                (failure.get('response_validation') or {}).get('protocol_mismatch') == 'empty_public_output'):
            # Make alternatives easy to find on a costly retry, including on
            # older cards with no saved selector. Never infer or force a call.
            priority.update(('vm_harness_plan', 'vm_harness_discover'))
            if failed_call.get('operation') in OPERATION_ROUTES.values():
                recent.append(failed_call['operation'])
        if brief.get('code_execution'):
            recent.append('project')
        if context.get('active_research'):
            recent.append('research')
            # Keep the underlying work reachable after a series of file edits.
            # Rank only existing choices, without selecting or authorizing one.
            active = context['active_research']
            if (brief.get('output_review') and not context.get('user_updates')
                    and active.get('source') == 'host_task_binding'
                    and active.get('task_id') == (decision.get('workspace') or {}).get('task_id')):
                priority.update(('vm_research_read', 'vm_research_assess'))
                if (active.get('progress') or {}).get('latest_screen'):
                    priority.add('vm_research_screen')
        if brief:
            priority.update(('vm_harness_brief', 'vm_harness_save_task'))
            if not brief.get('brief_scope_changed'):
                priority.add('vm_harness_patch_task')
            if (brief.get('checklist') or {}).get('total') and not brief['checklist'].get('scope_changed'):
                priority.add('vm_harness_update_check')
            plan = brief.get('plan') or {}
            if plan or not (brief.get('brief') or {}).get('milestone') or (brief.get('decision_review') or {}).get('signals'):
                priority.update(('vm_harness_plan', 'vm_harness_discover'))
            target = (plan.get('next') or {}).get('output')
            if target:
                from .output_capabilities import find_capabilities
                priority.update(match['id'] for match in find_capabilities(target, limit=2)
                                if match['kind'] == 'tool')
        families = list(capability_focus(request))
        # A generic task checkpoint alone doesn't imply research.
        recent = list(dict.fromkeys(item for item in recent if isinstance(item, str) and item != 'harness'))[:3]
        for op in recent:
            for family in operation_families(op):
                if family not in families:
                    families.append(family)
        members = [family_operations(f) for f in families]
        if re.search(r'\b(?:pdf|docx|xlsx|pptx|slides?|spreadsheets?|documents?|workbooks?)\b', request, re.I):
            members.insert(0, {op for op in OPERATION_ROUTES.values() if op.startswith('document_')})
        words = _terms(request)
        explicit = set(re.findall(r'[a-z][a-z0-9_]*', request.casefold()))
        def score(name):
            op, mode = PAYLOAD_MODE_ROUTES.get(name, (OPERATION_ROUTES.get(name), None))
            if name in priority or name in explicit and '_' in name:
                return 1000
            if name in _COMMON:
                return 105
            value = 0
            if op:
                value += max((50 - min(i, 5) * 7 for i, group in enumerate(members)
                              if op in group and op != 'harness'), default=0)
                if op in recent:
                    value += 18
                if name in _ENTRY:
                    value += 14 if value else 6
                if value and op in ('project', 'research', 'market_research', 'harness') and not mode:
                    value += 4
            # Family tokens shared by dozens of labels are already accounted
            # for above. They should not crowd out relevant adjacent tools.
            labels = _terms(name) - {'research', 'project', 'harness', 'design', 'browser'}
            value += 16 * len(words & labels) + min(8, 2 * len(words & _terms(_purpose(name, effects))))
            return value
        # Rank for inclusion only. Stable groups avoid implying that the
        # previous operation (possibly a side effect) is the recommended one.
        names = sorted(sorted(names, key=lambda n: -score(n))[:_FIRST_PAGE]) + [MORE_TOOLS]
    return Menu(RoutePage(names), {name: _purpose(name, effects) for name in names})


def conversation_page(choices, actions, messages, checkpoint, *, expanded=False, image_binding=None):
    from .conversation_router import PURPOSES
    from .tool_recovery import fresh_recovery_choices
    from .vision_messages import text_only_content
    anchor = next((i for i in reversed(range(len(messages))) if messages[i].get('role') == 'user'
                   and not isinstance(messages[i].get('_tool_receipt'), dict)), None)
    request = text_only_content(messages[anchor].get('content', '')) if anchor is not None else ''
    receipts = [m['_tool_receipt'] for m in messages[anchor+1:] if isinstance(m.get('_tool_receipt'), dict)] if anchor is not None else []
    recovery = tuple(fresh_recovery_choices(receipts, actions))
    preferred = [workspace_label(row['call']['parameters'], choices) for row in recovery]
    if image_binding:
        preferred.extend(('vm_design_list', 'vm_design_review', 'vm_design_generate'))
    if receipts:
        from .workspace_progress import pending_runtime_recoveries
        preferred.extend(workspace_label(r['canonical_call']['parameters'], choices)
                         for r in pending_runtime_recoveries(receipts))
    page = route_menu_page(choices, PURPOSES, request, receipts=receipts, preferred=preferred,
                           context={'project_brief': checkpoint}, expanded=expanded)
    return replace(page, recovery=recovery)
