"""Bounded selection recovery from typed host receipts; never automatic execution."""
import hashlib
import json
from .mini_task_contract import RUN_OPERATIONS, validate_mini_task


def _identity(call):
    return json.dumps(call, sort_keys=True, separators=(',', ':'))


def _attempt_identity(call):
    params = dict(call.get('parameters') or {})
    params.pop('limit', None)
    if params.get('operation') == 'project' and isinstance(params.get('payload'), str):
        payload = json.loads(params['payload'])
        if payload.get('mode') in ('logs', 'status', 'observe'):
            params['payload'] = {key: payload[key] for key in ('mode', 'run_id')}
            if payload['mode'] == 'logs':
                params['payload']['offset'] = payload.get('offset', 0)
    return _identity({'action': call.get('action'), 'parameters': params})


def fresh_recovery_choices(receipts, actions):
    """Expose untried corrections without interpreting result prose as commands."""
    if 'mini_task' not in actions:
        return []
    # A later status check on the same terminal run cannot invalidate the
    # diagnostic page already received. Keep only its newest cursor hint.
    reviewed = {}
    for receipt in receipts:
        outcome = receipt.get('outcome') or {}
        if (receipt.get('type') == 'completed_tool_observation' and receipt.get('ok') is True
                and outcome.get('scope') == 'isolated_vm_project' and outcome.get('status') == 'inspection_completed'
                and (outcome.get('inspection') or {}).get('mode') == 'logs'):
            reviewed[(outcome.get('run') or {}).get('run_id')] = receipt
    attempted, choices, seen, changed_paths = set(), [], set(), set()
    for receipt in reversed(receipts):
        if receipt.get('type') != 'completed_tool_observation':
            continue
        outcome = receipt.get('outcome') or {}
        if (outcome.get('scope') == 'isolated_vm_project'
                and outcome.get('status') in {'execution_failed', 'inspection_completed'}
                and outcome.get('recovery_read')):
            # Derive only readback from a recorded run. Never retry edits, input or launches.
            candidate = outcome.get('recovery_read') or {}
            try:
                params = validate_mini_task(candidate.get('parameters'))
                payload = json.loads(params['payload'])
                if (params['operation'] == 'project' and payload['mode'] in ('logs', 'status', 'observe')
                        and payload['run_id'] == outcome['run']['run_id']
                        and (payload['mode'] != 'logs' or reviewed.get(payload['run_id'], receipt) is receipt)):
                    canonical = {'action': 'mini_task', 'parameters': params}
                    key = _attempt_identity(canonical)
                    if key not in attempted and key not in seen:
                        choices.append({'reason': 'inspect_project_run', 'call': canonical})
                        seen.add(key)
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
        if receipt.get('ok') is True and outcome.get('scope') == 'mini_vm_workspace':
            read = outcome.get('read_recovery') or {}
            source = outcome.get('source_recovery') or {}
            options = []
            if read.get('status') == 'not_found_in_requested_area':
                options.append(('read_location', read.get('next_read')))
                options.append(('installed_documentation', (read.get('documentation_lookup') or {}).get('api_read')))
            if (outcome.get('status') == 'source_edit_rejected' and source.get('reason') == 'unchanged_source'
                    and source.get('path') not in changed_paths):
                options.extend(('unchanged_source', source.get(key)) for key in ('next_read', 'next_run'))
            for reason, call in options:
                if not isinstance(call, dict) or call.get('action') != 'mini_task':
                    continue
                try:
                    canonical = {'action': 'mini_task', 'parameters': validate_mini_task(call.get('parameters'))}
                except (TypeError, ValueError):
                    continue
                key = _identity(canonical)
                if _attempt_identity(canonical) not in attempted and key not in seen:
                    choices.append({'reason': reason, 'call': canonical})
                    seen.add(key)
        call = receipt.get('call')
        if isinstance(call, dict):
            try:
                canonical = {'action': call['action'], 'parameters': validate_mini_task(call.get('parameters'))}
                attempted.add(_attempt_identity(canonical))
                params = canonical['parameters']
                if (receipt.get('ok') is True and outcome.get('status') == 'execution_completed'
                        and params['operation'] in RUN_OPERATIONS | {'write', 'edit', 'replace_lines', 'append', 'delete'}):
                    changed_paths.add(params.get('path'))
            except (KeyError, TypeError, ValueError):
                pass
    return choices[:6]


class RecoveryChoiceTracker:
    """One extra selection per distinct untried recovery, no repeated resets."""
    def __init__(self):
        self.offered = set()

    def reconsider(self, receipts, actions):
        fresh = {hashlib.sha256(_identity(choice).encode()).hexdigest()
                 for choice in fresh_recovery_choices(receipts, actions)} - self.offered
        self.offered.update(fresh)
        return bool(fresh)
