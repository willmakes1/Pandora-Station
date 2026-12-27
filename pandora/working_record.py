"""Prompt-only selection and exact reuse of repeated evidence.

The first complete value stays in this prompt; later identical dictionaries can
point to it. Original context, source/code, activity history and tools are not
changed. This is not KV caching and never makes a missing record available.
"""
from copy import deepcopy
import hashlib
import json

from .prompt_layout import has_prompt_reference


EVIDENCE_ROOTS = ('inspection_result', 'visual_projects', 'design_followthrough',
                  'workspace_runs', 'workspace_scene_revisions', 'workspace_receipts', 'workspace_inspections',
                  'workspace_inspection_index', 'agenda_progress', 'recent_activities', 'activity_outcome',
                  'project_brief', 'decision_context')
# Research participates in exact reuse only, never visual review migration.
REUSE_ROOTS = (*EVIDENCE_ROOTS, 'active_research')

TASK_STATE_PROMPT = (
    'Reconcile the latest result with saved understanding: retain useful findings, revise conflicts, '
    'and keep open questions explicit. Model claims retain their sources and uncertainty; plans are not outcomes. '
    'Act on what is understood, or seek evidence for a specific uncertainty. Choose a sequence up to '
    'the next result needed to decide. Record useful changes in notes or findings in this same decision; '
    'reuse unchanged understanding without a separate review turn.')

REASSESS_PROMPT = (
    'Compare the latest result with the saved expectation. Identify the unresolved premise or missing evidence, '
    'then choose an operation that can resolve it. Retain or revise sourced findings in this decision. '
    'Intentional repetition is allowed when its expected effect is still justified; repetition alone proves no failure.')


def task_state_prompt():
    from .harness_templates import resolve_prompt
    return resolve_prompt('working_record:TASK_STATE_PROMPT', TASK_STATE_PROMPT)


def reassess_prompt():
    from .harness_templates import resolve_prompt
    return resolve_prompt('working_record:REASSESS_PROMPT', REASSESS_PROMPT)


IDENTITY_FIELDS = frozenset({
    'id', 'activity_id', 'action', 'operation', 'project', 'session_id', 'source', 'authority',
    'task_id', 'work_item_id', 'project_id', 'workspace_revision', 'workspace_sha256', 'record_revision',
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


def model_note_continuity(records, *, current_notes, scope_id, max_chars, visible_notes=(), limit=2):
    """Select a small verbatim history, never synthesize or promote a claim.

    Callers supply newest-first committed records and their exact read handles.
    The archive remains the persistence layer. This detached view is optional
    context, not another response contract, memory write or inference step.
    An empty current note deliberately clears this automatic continuity view.
    """
    if not current_notes or not scope_id or max_chars <= 0 or limit <= 0:
        return None
    seen = {current_notes, *visible_notes}
    items, remaining = [], max_chars
    for row in records:
        text = row.get('notes')
        if (row.get('scope_id') != scope_id or row.get('source') != 'model'
                or row.get('deferred_memory') or not row.get('id') or not row.get('read_full')
                or not isinstance(text, str) or not text.strip() or text in seen):
            continue
        seen.add(text)
        # Never cut a sentence or lose its qualification to fit a preview.
        # Oversized records stay available through the caller's archive index.
        if len(text) > remaining:
            continue
        items.append({key: deepcopy(row[key]) for key in
                      ('id', 'notes', 'observation_id', 'read_full', 'notes_timing') if key in row})
        remaining -= len(text)
        if len(items) == limit:
            break
    if not items:
        return None
    return {'source': 'model', 'verified': False, 'status': 'historical_notes',
            'meaning': 'Earlier authored understanding/plans, not current facts or observed outcomes. '
                       'Current evidence and revised claims take precedence.',
            'items': items}


def compact_working_record(context):
    """Return a smaller presentation, with local references only when worthwhile.

    Call after host planning/validation and before serialization. Host routines
    must continue to use the original structures, never this presentation.
    """
    # A second projection could turn an existing reference's target into a
    # reference itself. Only project intact input, never a prior projection.
    if not isinstance(context, dict) or has_prompt_reference(context):
        return context
    reduced = deepcopy(context)
    seen, reused = {}, 0

    def visit(value, path):
        nonlocal reused
        if isinstance(value, dict):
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

    for root in REUSE_ROOTS:
        if root in reduced:
            reduced[root] = visit(reduced[root], (root,))
    if not reused:
        return context
    record = {'source': 'host_prompt_working_record',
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


def _unstamped(row):
    return {k: v for k, v in row.items() if k != 'observed_at'} if isinstance(row, dict) else row


def brief_for_model(brief):
    """Leave operational timing and repetition counts on the host.

    Only project known host fields. Task text, domain dates, user data,
    explicit inspection results and the original validation inputs stay intact.
    """
    result = dict(brief)
    review = brief.get('decision_review')
    plan = brief.get('plan') or {}
    if plan.get('alternatives') and not ((review or {}).get('signals') or (plan.get('next') or {}).get('review')):
        result['plan'] = {k: v for k, v in plan.items() if k != 'alternatives'}
    if (isinstance(review, dict) and review.get('unchanged_reads')
            and not review.get('signals') and not review.get('unchanged_run_reads')
            and not review.get('covered_files') and not review.get('rechecked')):
        # Keep passive read tracking out of routine inferences. It still
        # helps the host collapse redundant operation history.
        result.pop('decision_review')
    elif isinstance(review, dict):
        shown = {k: v for k, v in review.items() if k not in (
            'observed_at', 'period', 'effort', 'task_id', 'revision', 'workspace', 'operation')}
        if review.get('unchanged_reads') and not review.get('signals'):
            shown.pop('unchanged_reads', None)
        elif review.get('unchanged_reads'):
            shown['unchanged_reads'] = [
                {k: v for k, v in item.items() if k != 'reads' and
                 (not item.get('whole_file') or k not in ('offset', 'characters'))}
                for item in review['unchanged_reads'] if isinstance(item, dict)]
        if review.get('covered_files'):
            shown['covered_files'] = [
                {k: item[k] for k in ('path', 'activity_id', 'already_covered') if item.get(k)}
                for item in review['covered_files'] if isinstance(item, dict)]
        result['decision_review'] = shown
    execution = brief.get('code_execution')
    if isinstance(execution, dict) and isinstance(execution.get('projects'), list):
        projects = []
        for project in execution['projects']:
            row = _unstamped(project)
            if isinstance(row, dict):
                for key in ('run', 'source_observation', 'last_failure', 'file'):
                    if key in row:
                        row[key] = _unstamped(row[key])
                if isinstance(row.get('files'), list):
                    row['files'] = [_unstamped(file) for file in row['files']]
                run = row.get('run')
                if isinstance(run, dict) and isinstance(run.get('log_page'), dict):
                    page = run.pop('log_page')
                    if page.get('truncated') or (page.get('has_more') and run.get('state') == 'failed'):
                        run['log_page'] = {k: page[k] for k in ('next_offset', 'has_more', 'truncated') if k in page}
            projects.append(row)
        result['code_execution'] = dict(execution, projects=projects)
    return result


def _omit_telemetry(data):
    """Operate only on a deserialized prompt copy, before making references."""
    changed = False
    for key in ('context', 'evidence', 'work_evidence', 'current_work'):
        section = data.get(key)
        if not isinstance(section, dict):
            continue
        brief = section.get('project_brief')
        if isinstance(brief, dict) and ('decision_review' in brief or 'code_execution' in brief or 'plan' in brief):
            section['project_brief'] = brief_for_model(brief)
            changed |= section['project_brief'] != brief
        decision = section.get('decision_context')
        if isinstance(decision, dict) and decision.get('agenda_id'):
            for item in decision.get('operations_newest_first') or ():
                if isinstance(item, dict) and 'count' in item:
                    item.pop('count')
                    changed = True
        storage = section.get('storage_budget')
        if isinstance(storage, dict) and 'quota_bytes' in storage and 'reserved_bytes' in storage:
            # Actual storage refusals travel in the task receipt. A routine
            # capacity snapshot is neither a failure nor a reason to stop.
            section.pop('storage_budget')
            changed = True
    return changed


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
        # Translating a legacy receipt can grow a very small message. Never
        # restore ambiguous host status merely because it used fewer bytes.
        required_rewrite = _omit_telemetry(data) or changed
        changed |= required_rewrite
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
        from .planning_snapshot import project_current_work
        if project_current_work(data):
            required_rewrite = changed = True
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
