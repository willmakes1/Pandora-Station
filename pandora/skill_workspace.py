"""Stable VM step identity and real receipts for learned skill composition."""
from copy import deepcopy
from .mini_task_contract import RUN_OPERATIONS


def _python_source(text):
    """Recognize structural source without executing or interpreting its claims.

    Ordinary prose, Markdown guides and strings containing code examples are
    left alone. This is an operation-kind check, not a security boundary or a
    claim that the program is correct or supported by the VM.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 262144:
        return False
    import ast
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    structural = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.AugAssign,
                  ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor,
                  ast.While, ast.With, ast.AsyncWith, ast.If, ast.Try, ast.Match)
    return any(isinstance(node, structural) or
               isinstance(node, ast.Expr) and isinstance(node.value, (ast.Call, ast.Await))
               for node in tree.body)


def _requested_source_text(request):
    """An explicit source-as-text deliverable is legitimate even during a build."""
    import re
    patterns = (
        r'\b(?:code|source|script)\b[^.!?\n]{0,100}\b(?:as|into|to|in)\s+(?:an?\s+)?(?:plain[- ]text|text file|\.txt)',
        r'\b(?:plain[- ]text|\.txt|text file)\s+(?:copy\s+)?(?:of|containing|with)\s+(?:the\s+)?(?:python\s+)?(?:code|source|script)\b',
    )
    for pattern in patterns:
        for match in re.finditer(pattern, request, re.I):
            prefix = request[max(0, match.start() - 45):match.start()]
            if not re.search(r'\b(?:do not|don[’\']t|never)\b[^.!?\n]*$', prefix, re.I):
                return True
    return False


def _draft_source_effects(steps):
    if (not isinstance(steps, list) or not 1 <= len(steps) <= 4
            or any(not isinstance(step, dict) or step.get('action') not in {'write_draft', 'export_draft'}
                   for step in steps)):
        return None
    scripts = sum(step['action'] == 'write_draft' and _python_source((step.get('parameters') or {}).get('text'))
                  for step in steps)
    if not scripts:
        return None
    return {'source': 'pandora.workflow_preflight', 'status': 'tool_kind_mismatch',
            'reason': 'draft_workflow_cannot_execute_source',
            'resolved_actions': [step['action'] for step in steps], 'code_draft_count': scripts,
            'primitives_executed': 0, 'workspace_changed': False, 'artifact_progress': False}


def draft_source_preflight(request, steps):
    """Check resolved effects before dispatch; never rewrite or run supplied code."""
    from .workspace_progress import requested_artifact_build
    if not requested_artifact_build(request) or _requested_source_text(request):
        return None
    return _draft_source_effects(steps)


def workflow_effects_receipt(call, result):
    """Only a host preflight at step zero can establish that no primitive ran."""
    from .workspace_effects import no_progress_receipt
    no_progress = no_progress_receipt(call, result)
    if no_progress is not None:
        return no_progress
    if (not isinstance(call, dict) or call.get('action') != 'run_skill' or not isinstance(result, dict)
            or result.get('status') != 'completed'):
        return None
    observed = result.get('result')
    params = call.get('parameters') or {}
    if (not isinstance(observed, dict) or observed.get('skill_id') != params.get('id')
            or observed.get('revision') != params.get('revision') or observed.get('skill_prepared') is not True
            or type(observed.get('next_step')) is not int or observed['next_step'] != 0
            or observed.get('results') != []):
        return None
    expected = _draft_source_effects(observed.get('resolved_steps'))
    return expected if expected is not None and observed.get('workflow_effects') == expected else None


def step_activity_id(activity_id, index=None):
    if index is None:
        return activity_id
    if type(index) is not int or not 0 <= index < 4:
        raise ValueError('A VM skill step needs its host-assigned step index.')
    return f'{activity_id}:skill-step:{index}'


def step_evidence(step, result):
    if step.get('action') != 'mini_task' or not isinstance(result, dict):
        return {}
    from .mini_task import task_outcome
    outcome = task_outcome(step, result)
    if outcome is None:
        return {}
    params = {key: value for key, value in step['parameters'].items() if key not in {'content', 'old', 'new', 'replacement', 'goal'}}
    receipt = {'type': 'completed_tool_observation', 'call': {'action': 'mini_task', 'parameters': params},
               'ok': True, 'outcome': outcome, 'source': 'pandora.skill_workspace'}
    # Preserve the actual workspace identity for historical task handoffs.
    # A path alone cannot identify files across separate VM work sessions.
    import uuid
    session = result.get('session_id')
    try:
        if isinstance(session, str) and str(uuid.UUID(session)) == session:
            receipt['session_id'] = session
    except ValueError:
        pass
    path = params.get('path')
    digest = (result.get('after_manifest') or {}).get(path) if path else None
    if isinstance(digest, str):
        receipt['saved_file_sha256'] = digest
    for key in ('artifact', 'visual_review'):
        if isinstance(result.get(key), dict):
            receipt[key] = deepcopy(result[key])
    # Actual runtime observation for the shared build-completion tracker. This
    # projection is constructed after dispatch, never accepted from JS output.
    if result.get('operation') in ({'write', 'edit', 'replace_lines', 'append', 'delete', 'read', 'read_lines',
                                   'inspect_artifact'} | RUN_OPERATIONS):
        receipt['artifact_observation'] = {key: deepcopy(result[key]) for key in (
            'operation', 'path', 'ok', 'artifact_origin', 'area', 'sha256', 'bytes',
            'data_before', 'data_after', 'artifact_readback', 'artifact_observations') if key in result}
        from .workspace_progress import workspace_source_version
        version = workspace_source_version(result)
        if version:
            receipt['artifact_observation']['workspace_source_version'] = version
        input_version = workspace_source_version({'after_manifest': result.get('execution_input_manifest')})
        if input_version:
            receipt['artifact_observation']['executed_workspace_source_version'] = input_version
    elif result.get('operation') == 'design_generate':
        receipt['artifact_observation'] = {key:deepcopy(result[key]) for key in (
            'operation','ok','project','execution_scope','session_id','result','_design_queue_handoff') if key in result}
    return {'workspace_receipt': receipt}


def failed_step(evidence):
    """Stop both skill runners at a failed operation, operator hold or guarded checkpoint."""
    outcome = (evidence.get('workspace_receipt') or {}).get('outcome') or {}
    return (outcome.get('status') in {'execution_failed', 'prerequisite_required', 'blocked'}
            or outcome.get('review_required') is True)


def skill_review_required(progress):
    """Only a recorded workspace stop can override the skill's generic failure message."""
    rows = progress.get('results') if isinstance(progress, dict) else None
    if (not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict)
            or progress.get('stopped_after_vm_failure') is not True):
        return False
    receipt = rows[-1].get('workspace_receipt')
    return (isinstance(receipt, dict) and receipt.get('source') == 'pandora.skill_workspace'
            and isinstance(receipt.get('outcome'), dict) and receipt['outcome'].get('review_required') is True)


def run_receipts(call, result):
    """Project only host-recorded step results, never the JavaScript text output."""
    if call.get('action') != 'run_skill' or not isinstance(result, dict):
        return []
    observed = result.get('result', result)
    if not isinstance(observed, dict) or not isinstance(observed.get('results'), list):
        return []
    receipts = []
    for row in observed['results'][:4]:
        item = row.get('workspace_receipt') if isinstance(row, dict) else None
        if isinstance(item, dict) and item.get('source') == 'pandora.skill_workspace':
            receipts.append(deepcopy(item))
    return receipts


def text_only_skill_scope(call, result):
    """Describe actual zero-action evaluation, without judging its text's value."""
    if call.get('action') != 'run_skill' or not isinstance(result, dict) or result.get('status') != 'completed':
        return None
    observed, params = result.get('result'), call.get('parameters') or {}
    if (not isinstance(observed, dict) or observed.get('skill_prepared') is not True
            or observed.get('skill_id') != params.get('id') or observed.get('revision') != params.get('revision')
            or observed.get('resolved_steps') != [] or observed.get('results') != []
            or observed.get('next_step') != 0 or not isinstance(observed.get('code_text'), str)):
        return None
    return {'source':'host_skill_runner', 'kind':'computed_text_only', 'primitive_calls':0,
            'workspace_changed':False, 'native_artifacts_created':False,
            'note':'JavaScript returned text without primitive actions. Text claims about files are not execution receipts.'}
