"""Conversation-local effect deduplication from actual workspace observations.

This is not a timeout or a tool-call allowance. A text save may document work,
but changing its title cannot establish new source, execution or native output.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import PurePosixPath
import re

from .mini_task_contract import RUN_OPERATIONS


TEXT_ACTIONS = frozenset({'write_draft', 'export_draft'})
READ_ACTIONS = frozenset({'read_self', 'read_skill', 'read_knowledge'})
_SOURCE_MUTATIONS = frozenset({'write', 'append', 'edit', 'replace_lines', 'delete',
                               'execute_code', 'replace_lines_and_run'})


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode('utf8')).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def text_effects(steps):
    """Use resolved primitive capabilities, never a saved skill's name."""
    if (not isinstance(steps, list) or not steps or
            any(not isinstance(step, dict) or step.get('action') not in TEXT_ACTIONS | READ_ACTIONS
                for step in steps)):
        return None
    effects = frozenset(step['action'] for step in steps if step['action'] in TEXT_ACTIONS)
    return effects or None


def no_progress_receipt(call, result):
    """Validate a host pre-dispatch observation, not claims inside draft text."""
    if not isinstance(call, dict) or not isinstance(result, dict) or result.get('status') != 'completed':
        return None
    observed = result.get('result')
    if not isinstance(observed, dict):
        return None
    steps, effects = observed.get('resolved_steps'), observed.get('workflow_effects')
    if (observed.get('skill_prepared') is not True or observed.get('next_step') != 0
            or observed.get('results') != [] or not isinstance(effects, dict)
            or not text_effects(steps)):
        return None
    action, params = call.get('action'), call.get('parameters') or {}
    if action == 'run_skill':
        if observed.get('skill_id') != params.get('id') or observed.get('revision') != params.get('revision'):
            return None
    elif action not in TEXT_ACTIONS or steps != [{'action': action, 'parameters': params}]:
        return None
    expected = {'source': 'pandora.workspace_effects', 'status': 'no_progress',
                'reason': 'text_effect_already_observed_without_workspace_progress',
                'resolved_actions': [step['action'] for step in steps],
                'primitives_executed': 0, 'workspace_changed': False, 'artifact_progress': False,
                'evidence_revision': effects.get('evidence_revision'),
                'fingerprint': effects.get('fingerprint')}
    if (effects != expected or not _digest(expected['evidence_revision'])
            or not _digest(expected['fingerprint'])):
        return None
    return deepcopy(expected)


class WorkspaceEffects:
    def __init__(self):
        self.source = {}
        self.data = None
        self.runs = {}
        self.saved = set()

    @property
    def revision(self):
        return _hash({'source': self.source, 'data': self.data, 'runs': self.runs})

    def preflight(self, request, steps):
        from .workspace_progress import requested_artifact_build
        effects = text_effects(steps)
        if not requested_artifact_build(request) or not effects:
            return None
        revision = self.revision
        if not any((revision, effect) in self.saved for effect in effects):
            return None
        return {'source': 'pandora.workspace_effects', 'status': 'no_progress',
                'reason': 'text_effect_already_observed_without_workspace_progress',
                'resolved_actions': [step['action'] for step in steps],
                'primitives_executed': 0, 'workspace_changed': False, 'artifact_progress': False,
                'evidence_revision': revision, 'fingerprint': _hash([request, revision, 'text_only'])}

    def observe(self, action, params, result):
        if not isinstance(result, dict) or result.get('workflow_effects'):
            return
        if action in TEXT_ACTIONS:
            self.saved.add((self.revision, action))
            return
        if action != 'mini_task' or result.get('operation') != params.get('operation'):
            return
        operation = params.get('operation')
        # Reads cannot reset the guard. Only committed source bytes, actual
        # execution and persisted output changes contribute to this revision.
        if operation not in _SOURCE_MUTATIONS | RUN_OPERATIONS | {'blender_edit', 'blender_preview', 'document_template', 'document_build', 'document_render', 'document_calculate'}:
            return
        manifest = result.get('after_manifest')
        if isinstance(manifest, dict) and all(isinstance(path, str) and _digest(digest)
                                              for path, digest in manifest.items()):
            self.source = {path: digest for path, digest in manifest.items()
                           if PurePosixPath(path).suffix.lower() not in {'.txt', '.md', '.rst', '.log'}}
        if _digest(result.get('data_after')):
            self.data = result['data_after']
        # Denied preflight and an unchanged rerun of the same failure are not
        # new execution evidence. Ignore timestamps, draft IDs and stdout prose.
        if (operation in RUN_OPERATIONS and result.get('execution_started', True) is True
                and type(result.get('exit_code')) is int):
            runtime = result.get('resolved_operation', operation)
            path = params.get('path')
            if isinstance(path, str):
                self.runs[path] = {'runtime': runtime, 'source': self.source.get(path),
                                   'exit_code': result['exit_code'], 'data': self.data}


class NoProgressRecovery:
    """One reconsideration for an unchanged semantic effect, not a global cap."""
    def __init__(self):
        self.reconsidered = set()

    def repeated(self, effects):
        if not isinstance(effects, dict) or effects.get('status') != 'no_progress':
            return False
        fingerprint = effects.get('fingerprint')
        if not _digest(fingerprint):
            return False
        repeated = fingerprint in self.reconsidered
        self.reconsidered.add(fingerprint)
        return repeated
