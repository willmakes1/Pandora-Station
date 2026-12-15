"""Compact checkpoints derived from saved research, never new agent judgments."""
from copy import deepcopy
import json


def stored_research_progress(state):
    """Rebuilt only when the canonical workspace changes; survives app restarts."""
    records = state['records']
    candidates = {key: rows[-1]['payload'] for key, rows in records['candidates'].items()}
    assessments = [rows[-1]['payload'] for rows in records['assessments'].values()]
    assessed = {row['candidate_id'] for row in assessments if row.get('status') == 'assessed'} & candidates.keys()
    skipped = {row['candidate_id'] for row in assessments if row.get('status') == 'skipped'} & candidates.keys()
    pending = candidates.keys() - assessed - skipped
    analyses = [rows[-1]['payload'] for rows in records.get('analyses', {}).values()]
    stage = ('rankings_saved' if records['rankings'] else 'assessments_saved' if assessments
             else 'analysis_saved' if analyses else 'candidates_collected' if candidates
             else 'sources_collected' if records['evidence'] else 'empty')
    return {
        'source': 'saved_research_records', 'stage': stage,
        'assessed_candidates': len(assessed), 'skipped_candidates': len(skipped),
        'conflicting_dispositions': len(assessed & skipped), 'unassessed_candidates': len(pending),
        'unknown_eligibility': sum(row.get('eligibility', 'unknown') == 'unknown' for row in candidates.values()),
        'saved_analyses': len(analyses), 'saved_rankings': len(records['rankings']),
        'meaning': 'Saved dispositions, not verified truth or freshness. Reads do not advance these counts.',
        'next_decision': (
            'Review saved ranking inputs and verification before reporting completion.' if records['rankings'] else
            'Choose unresolved evidence, saved screening, assessments or explicit exclusions; rank only supported candidates.'
            if candidates else 'Choose the next needed source or candidate to save.'),
        'research_modes': {'read': 'Inspect saved fields', 'context': 'Select by query or focus',
                           'screen': 'Apply chosen numeric criteria', 'assess': 'Save supported decisions or exclusions',
                           'rank': 'Compare saved assessments'},
    }


def research_inspection_checkpoint(history, *, task_id, revision, max_chars=4000):
    """Summarize actual saved page coverage without replaying source documents.

    The Activity ledger is durable. Only the active workspace revision is used;
    this bounded window never claims that all past work or source text is visible.
    """
    from .research_observations import research_read_observation
    pages, seen, candidate_ids = [], {}, set()
    observations = 0
    empty_selections = 0
    for activity in history:
        if activity.get('status') != 'completed':
            continue
        observation = research_read_observation(activity.get('plan') or {}, activity.get('result') or {})
        if (not observation or observation['task_id'] != task_id
                or observation['workspace_revision'] != revision):
            continue
        request, result = observation['request'], observation['result']
        observations += 1
        selection_required = bool(result.get('selection_required')) or any(
            isinstance(item, dict) and item.get('code') == 'selection_required'
            for item in result.get('diagnostics', []))
        if selection_required:
            empty_selections += 1
        if request.get('kind') == 'candidates':
            candidate_ids.update(row['id'] for row in result.get('rows', [])
                                 if isinstance(row, dict) and isinstance(row.get('id'), str))
            if result.get('found') and request.get('id'):
                candidate_ids.add(request['id'])
        selection = {key: value for key, value in request.items()
                     if key not in {'limit', 'content_limit', 'budget_chars', 'expected_revision'}}
        coverage = deepcopy(observation.get('coverage') or {})
        key = json.dumps([selection, coverage], sort_keys=True, separators=(',', ':'))
        if key in seen:
            seen[key]['observations'] += 1
            continue
        page = {'activity_id': activity['id'], 'selection': selection,
                'coverage': coverage, 'observations': 1}
        if selection_required:
            page['selection_required'] = True
        seen[key] = page
        pages.append(page)
    if not pages:
        return None
    checkpoint = {
        'source': 'saved_activity_receipts', 'workspace_revision': revision,
        'history_scope': 'recent_activities_at_this_revision', 'history_complete': False,
        'read_operations': observations, 'distinct_pages': len(pages),
        'repeat_reads': observations - len(pages), 'candidate_ids_returned': len(candidate_ids),
        'empty_context_selections': empty_selections, 'pages': [], 'omitted_pages': len(pages),
        'meaning': 'Retrieved coverage, not proof of understanding. Source text is not repeated here. '
                   'Reuse saved findings; reopen only for a specific missing fact or changed revision.',
        'read_saved': {'action': 'read_self', 'parameters': {'section': 'activities', 'id': '<activity_id>'}},
    }
    for page in pages:
        checkpoint['pages'].append(page)
        checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
        if len(json.dumps(checkpoint, ensure_ascii=False, separators=(',', ':'))) > max_chars:
            checkpoint['pages'].pop()
            break
    checkpoint['omitted_pages'] = len(pages) - len(checkpoint['pages'])
    return checkpoint
