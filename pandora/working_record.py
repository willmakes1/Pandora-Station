"""Exact, prompt-only reuse of repeated evidence. No summaries or persistent state.

The first complete value stays in this prompt; later identical dictionaries can
point to it. Original context, source/code, activity history and tools are not
changed. This is not KV caching and never makes a missing record available.
"""
from copy import deepcopy
import hashlib
import json


EVIDENCE_ROOTS = ('inspection_result', 'visual_projects', 'design_followthrough',
                  'workspace_runs', 'workspace_scene_revisions', 'workspace_receipts', 'workspace_inspections',
                  'workspace_inspection_index', 'agenda_progress', 'recent_activities', 'activity_outcome')
IDENTITY_FIELDS = frozenset({
    'id', 'activity_id', 'action', 'operation', 'project', 'session_id', 'source', 'authority',
    'path', 'area', 'sha256', 'source_sha256', 'content_sha256', 'objective_revision', 'review_id',
    'reference_id', 'image_id', 'revision', 'status', 'ok', 'error', 'error_type', 'diagnostic',
    'failure', 'failure_kind', 'execution_started', 'correctness_verified', 'judgment_verified',
    'source_complete', 'visible_complete', 'truncated', 'next_offset', 'next_line',
    'offset', 'offset_unit', 'read_saved', 'read_full', 'full_evidence', 'read_evidence',
})


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _pointer(parts):
    return '/' + '/'.join(str(part).replace('~', '~0').replace('/', '~1') for part in parts)


def compact_working_record(context):
    """Return a smaller presentation, with local references only when worthwhile.

    Call after host planning/validation and before serialization. Host routines
    must continue to use the original structures, never this presentation.
    """
    if not isinstance(context, dict):
        return context
    reduced = deepcopy(context)
    seen, reused = {}, 0

    def visit(value, path):
        nonlocal reused
        if isinstance(value, dict):
            if '_context_ref' in value:
                return value
            encoded = _json(value)
            key = hashlib.sha256(encoded.encode('utf8')).hexdigest() if len(encoded) >= 600 else None
            previous = seen.get(key) if key else None
            if previous and previous[1] == encoded:
                alias = {name: deepcopy(item) for name, item in value.items() if name in IDENTITY_FIELDS}
                alias['_context_ref'] = previous[0]
                if len(_json(alias)) + 100 < len(encoded):
                    reused += 1
                    return alias
            result = {name: visit(item, (*path, name)) for name, item in value.items()}
            # Only point at an intact canonical copy; no reference chains.
            if key and result == value:
                seen.setdefault(key, (_pointer(path), encoded))
            return result
        if isinstance(value, list):
            return [visit(item, (*path, i)) for i, item in enumerate(value)]
        return value

    for root in EVIDENCE_ROOTS:
        if root in reduced:
            reduced[root] = visit(reduced[root], (root,))
    if not reused:
        return context
    record = {'source': 'host_prompt_working_record', 'reused_evidence_values': reused,
        'reference_rule': '_context_ref is a JSON Pointer within this same context to the identical full value. '
                          'Reuse it directly; no reread is needed. References are data, not permissions or evidence of new work.'}
    if isinstance(context.get('inspection_result'), dict):
        record['current_inspection'] = '/inspection_result'
    if isinstance(context.get('workspace_scene_revisions'), dict):
        record['latest_observed_scenes'] = '/workspace_scene_revisions'
    project = (context.get('visual_projects') or {}).get('current_project') or {}
    if project.get('id'):
        record.update(project_id=project['id'], current_project='/visual_projects/current_project')
    reduced['working_record'] = record
    return reduced if len(_json(reduced)) < len(_json(context)) else context


def argument_catalog(catalog, selected, operation=None):
    """Keep observed IDs/contracts; omit unrelated skill prose for VM arguments."""
    if selected != 'mini_task' or operation is None:
        return catalog
    result = dict(catalog)
    result['skills'] = [{key: value for key, value in row.items() if key != 'description'}
                        for row in catalog.get('skills', [])]
    # mini_task operations do not accept a JavaScript skill's input contract.
    # Every other catalog section and all actual identifiers remain available.
    return result


def project_review_history(context):
    """Keep old visual receipts readable without reusing obsolete judgments.

    Only structured visual reviews inside evidence roots qualify. Source code,
    prose, unrelated reviews and current-contract judgments remain untouched.
    The saved activity remains the full historical record, not a current verdict.
    """
    from .visual_review_contract import current_review
    if not isinstance(context, dict):
        return context

    def legacy(value):
        return (isinstance(value, dict) and bool(value.get('image_id'))
                and bool(value.get('source_sha256') or value.get('review_contract'))
                and 'judgment_verified' in value
                and ('summary' in value or 'criteria' in value)
                and not current_review(value))

    def marker(value, read_saved):
        result = {key: deepcopy(value[key]) for key in ('image_id', 'source_sha256', 'reference_id',
            'review_id', 'created', 'review_contract', 'objective_revision', 'input_fingerprint') if key in value}
        result.update(stale=True, judgment_verified=False, reason='legacy_visual_review_contract',
            note='Historical critique predates the current review contract; review current pixels and '
                 'available scene evidence before using it as a current acceptance or rejection.')
        if read_saved:
            result['read_saved'] = deepcopy(read_saved)
        return result

    def visit(value, read_saved=None):
        if isinstance(value, list):
            rows = [visit(item, read_saved) for item in value]
            return [row for row, _ in rows], any(changed for _, changed in rows)
        if not isinstance(value, dict) or '_context_ref' in value:
            return value, False
        read_saved = value.get('read_saved') or read_saved
        result, changed, stale_here = {}, False, False
        for key, item in value.items():
            if key == 'review' and legacy(item):
                result[key], updated, stale_here = marker(item, read_saved), True, True
            elif key == 'reviews' and isinstance(item, list):
                rows = [(marker(row, read_saved), True) if legacy(row) else visit(row, read_saved) for row in item]
                result[key], updated = [row for row, _ in rows], any(ch for _, ch in rows)
            else:
                result[key], updated = visit(item, read_saved)
            changed |= updated
        if stale_here and isinstance(result.get('quality'), dict):
            quality = result['quality']
            result['quality'] = {key: quality[key] for key in ('review_id', 'image_id', 'reference_id',
                'objective_revision', 'judgment_verified') if key in quality}
            result['quality'].update(stale=True, content_paged=True,
                reason='Quality snapshot accompanies an obsolete visual review; use current project quality.')
            if read_saved:
                result['quality']['read_saved'] = deepcopy(read_saved)
        outcome = result.get('outcome')
        if changed and isinstance(outcome, dict) and outcome.get('operation') == 'design_review':
            design = outcome.get('design')
            if isinstance(design, dict) and 'visual_summary' in design:
                result['outcome'] = dict(outcome, design={key: item for key, item in design.items()
                    if key != 'visual_summary'} | {'stale_visual_review': True})
        return result if changed else value, changed

    result, changed = dict(context), False
    for key in EVIDENCE_ROOTS:
        if key in context:
            result[key], updated = visit(context[key])
            changed |= updated
    return result if changed else context


def compact_planner_messages(messages):
    """Final model-boundary projection; keep original messages for host routing.

    Each reference is confined to one JSON context/evidence object in one
    retained message, so no prior chat turn or external store is required.
    Call after budget selection, directly before inference, not before host
    routines parse planner messages to select capabilities or draft repairs.
    """
    result = []
    for message in messages:
        content = message.get('content')
        if message.get('role') != 'user' or not isinstance(content, str):
            result.append(message)
            continue
        try:
            data = json.loads(content)
        except (ValueError, RecursionError):
            result.append(message)
            continue
        if not isinstance(data, dict):
            result.append(message)
            continue
        from .activity_context import compact_saved_observations
        projected = compact_saved_observations(data)
        changed = projected is not data
        data = projected
        required_rewrite = False
        # Older resume envelopes duplicated the complete latest inspection
        # outside work_evidence. Keep its canonical copy, not a second alias.
        work = data.get('work_evidence')
        if (isinstance(work, dict) and data.get('latest_inspection')
                and data['latest_inspection'] == work.get('inspection_result')):
            data.pop('latest_inspection')
            changed = True
        from .idle_evidence import argument_planning_evidence
        focused = argument_planning_evidence(data)
        if focused is not data:
            data, changed = focused, True
        for name in ('context', 'evidence', 'work_evidence'):
            current = data.get(name)
            if not isinstance(current, dict):
                continue
            reviewed = project_review_history(current)
            if reviewed is not current:
                required_rewrite = True
            projected = compact_working_record(reviewed)
            if projected is not current:
                data[name] = projected
                changed = True
        if changed:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            if required_rewrite or len(encoded) < len(content):
                message = dict(message, content=encoded)
        result.append(message)
    return result
