"""Observed no-progress patterns, without choosing a design or running tools.

Read only the already loaded, newest-first activity window. These facts are
navigation for the next decision, not new visual judgments or completion proof.
"""
import re
from itertools import islice


def _call(operation, **parameters):
    return {'action': 'mini_task', 'parameters': {'operation': operation, **parameters}}


def project_storage(project):
    """Typed stores and supported operations; never fabricate a VM filename."""
    return {
        'images': {'store': 'host_design_history', 'project': project,
                   'list': _call('design_list', project=project),
                   'review_operation': 'design_review', 'export_operation': 'design_export',
                   'address_fields': ['project', 'image_id']},
        'artifacts': {'store': 'vm_data', 'list': _call('list_artifacts'),
                      'inspect_operation': 'inspect_artifact'},
        'source': {'store': 'vm_work', 'list': _call('list'), 'read_operation': 'read'},
        'meaning': 'Design images are host records, not /data or /work files. An empty VM folder '
                   'does not erase them. design_export copies a selected image to /data/imports; '
                   'use its returned path, never guess one. Metadata does not show pixels or verify CAD.'}


def _observation(activity):
    if not isinstance(activity, dict) or not isinstance(activity.get('id'), str):
        return None
    plan = activity.get('plan')
    if not isinstance(plan, dict) or plan.get('action') != 'mini_task':
        return None
    params = plan.get('parameters')
    if not isinstance(params, dict):
        return None
    result = activity.get('result')
    receipt = result if isinstance(result, dict) else {}
    # Successful observations must be actual host receipts. Failed adapters may
    # raise before a receipt exists; their host-saved failure reason is separate.
    valid = (receipt.get('actor') == 'harley-pc' and isinstance(receipt.get('request_id'), str)
             and receipt.get('request_id')
             and receipt.get('operation') == params.get('operation'))
    return params, receipt if valid else {}, str(activity.get('reason') or '')


def recovery_context(history, *, project=None, max_items=3):
    """Return repeat evidence from at most 64 saved activities, or None.

Latest results supersede older results for the same review subject, query page,
or import URL. In particular an old fingerprint cannot suppress a new review
contract, changed pixels, criteria, reference, model or deliberate fresh review.
No repetition here is a permission, hard attempt limit, or inferred success.
"""
    from .visual_review_contract import current_review
    groups, current, seen, closed = {}, {}, set(), set()
    for activity in islice(history or (), 64):
        observed = _observation(activity)
        if observed is None or activity['id'] in seen:
            continue
        seen.add(activity['id'])
        params, receipt, reason = observed
        operation = params.get('operation')
        if not isinstance(operation, str) or operation not in {'design_review', 'design_search_references', 'design_import_reference'}:
            continue
        if project and params.get('project') not in (None, project):
            continue
        address = {'design_review': 'image_id', 'design_search_references': 'query',
                   'design_import_reference': 'url'}[operation]
        if not isinstance(params.get(address), str) or not isinstance(params.get('project', ''), str):
            continue
        if operation == 'design_search_references' and any(type(params.get(k, default)) is not int
                for k, default in [('offset', 0), ('limit', 8)]):
            continue
        payload = receipt.get('result')
        payload = payload if isinstance(payload, dict) else {}
        row = None
        if operation == 'design_review':
            review = payload.get('review')
            review = review if isinstance(review, dict) else {}
            fingerprint = review.get('input_fingerprint')
            identity = (operation, params.get('project'), params.get('image_id'))
            if params.get('force_review') is True:
                state = ('deliberate_fresh_review', activity['id'])
            elif receipt.get('ok') is True and isinstance(fingerprint, str) and re.fullmatch('[0-9a-f]{64}', fingerprint):
                state = fingerprint
                row = {'kind': 'unchanged_review_inputs', 'project': params.get('project'),
                       'image_id': params.get('image_id'), 'input_fingerprint': fingerprint,
                       'cached_count': int(review.get('reused') is True),
                       'choices': ['Act on an observed finding with an edit/generation and then review the new pixels.',
                                   'If the critique is inconsistent, change the relevant comparison/focus or request '
                                   'one deliberate fresh review; unchanged cached calls add no evidence.']}
                if not current_review(review):
                    state = ('obsolete_review_contract', fingerprint)
                    row.update(kind='obsolete_review_needs_refresh',
                        choices=['These repeated critiques predate the current image-role/review contract. '
                                 'Do not act on their acceptance/rejection as current evidence.',
                                 'A normal design_review now runs the corrected contract once for these inputs; '
                                 'that fresh review remains eligible and is not an unchanged-cache loop.'])
            else:
                state = ('unmatched_review', activity['id'])
        elif operation == 'design_search_references':
            # Search has no project argument. Scope is this recent activity
            # window, not a claim that the query belongs to the selected project.
            identity = (operation, params.get('query'), params.get('offset', 0), params.get('limit', 8))
            results = payload.get('results')
            state = 'empty' if receipt.get('ok') is True and isinstance(results, list) and not results else 'other'
            if state == 'empty':
                row = {'kind': 'empty_reference_search', 'query': str(params.get('query', ''))[:240],
                       'offset': params.get('offset', 0), 'cached_count': int(payload.get('reused') is True),
                       'scope': 'recent_query_not_project_bound',
                       'choices': ['Use a materially different query or an already observed alternate source.',
                                   'Inspect saved references or generate a new concept if appropriate; '
                                   'empty search metadata is not evidence that the subject cannot be made.']}
        else:
            identity = (operation, params.get('project'), params.get('url'))
            failure = ' '.join([reason, str(receipt.get('error') or ''), str(receipt.get('failure') or '')])
            failed = activity.get('status') == 'failed' or receipt.get('ok') is False
            state = 'rate_limited' if failed and re.search(r'HTTP\s*429\b|rate[ -]limit|too many requests', failure, re.I) else 'other'
            if state == 'rate_limited':
                row = {'kind': 'reference_source_rate_limited', 'project': params.get('project'),
                       'url': str(params.get('url', ''))[:500], 'cached_count': 0,
                       'choices': ['Respect the source retry/backoff receipt; do other useful work meanwhile.',
                                   'Use a saved local reference or a different observed public image URL. '
                                   'Repeating the same blocked URL is not a repair.']}
        if identity in closed:
            continue
        if identity not in current:
            current[identity] = state
        if current[identity] != state:
            closed.add(identity)
            continue
        if row is None:
            continue
        key = (identity, state)
        if key not in groups:
            groups[key] = dict(row, operation=operation, attempts=0, activity_ids=[])
        target = groups[key]
        target['attempts'] += 1
        if target['attempts'] > 1:
            target['cached_count'] += row['cached_count']
        if len(target['activity_ids']) < 3:
            target['activity_ids'].append(activity['id'])
    rows = []
    for row in groups.values():
        if row['attempts'] < 2 and not row['cached_count']:
            continue
        row['read_latest'] = {'action': 'read_self', 'parameters': {
            'section': 'activities', 'id': row['activity_ids'][0]}}
        row['new_evidence_from_identical_cached_retry'] = False
        rows.append(row)
        if len(rows) >= max(1, min(max_items, 4)):
            break
    if not rows:
        return None
    return {'source': 'host_saved_recent_activity_patterns', 'observations': rows,
            'scope': 'Repeated observed results only; historical data and model critiques remain fallible. '
                     'New input or a deliberate fresh review remains eligible. No design choice or completion is inferred.',
            'next_decision': 'Name the uncertainty this next tool call will resolve and what input changes it. '
                             'Use the saved result when inputs are unchanged; prefer an eligible edit, a changed '
                             'reference/search, or another unfinished step over another identical cached inspection.'}
