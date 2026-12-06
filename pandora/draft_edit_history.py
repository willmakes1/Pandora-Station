"""Observed correction failures for a specific saved draft and agenda."""
import json
from collections import Counter

from .memory import _rows


NO_CHANGE = 'The proposed correction left the reviewed text unchanged.'
REJECTION_MESSAGES = {
    NO_CHANGE: 'The edit left the saved draft unchanged.',
    'Targeted correction introduced or duplicated an unsupported claim': 'The edit would add or repeat an unapproved claim.',
    'Targeted correction duplicated section headings': 'The edit would duplicate headings without resolving a finding.',
    'Targeted correction reversed or removed a previously satisfied order': 'The edit would break an established section order.',
    'Targeted correction used a changing owner catalog': 'The approved facts changed during the edit.',
    'The targeted revision is stale': 'A newer draft or agenda superseded the edit.',
    'The reviewed draft or agenda changed': 'The draft or agenda changed during the edit.',
    'Targeted edits overlap': 'The edit selected overlapping passages.',
    'The author selected no targeted edits': 'No changes were selected.',
    'Targeted lines ': 'The selected passage appeared more than once.',
    'The resulting draft must contain substantive text': 'The proposed draft was empty or exceeded the size limit.',
    'Select a listed removal group': 'The selection did not resolve to available groups.',
}


def previous_edits(memory, work):
    """Return counts from recent receipts. Older failures do not establish which operation was chosen."""
    keys = ('agenda_id', 'draft_id', 'draft_sha256')
    scope = {k: work[k] for k in keys}
    with memory._operation() as conn:
        rows = _rows(conn, "MATCH (a:Activity {status:'failed'}) WHERE a.payload CONTAINS $draft_sha256 "
                     "AND a.payload CONTAINS $draft_id AND a.payload CONTAINS $agenda_id "
                     "RETURN a.payload AS payload ORDER BY a.updated_epoch DESC, a.id DESC LIMIT 64", scope)
    counts = Counter()
    methods = Counter()
    for row in rows:
        activity = json.loads(row['payload'])
        focus = (activity.get('context') or {}).get('draft_followthrough') or {}
        if any(focus.get(key) != value for key, value in scope.items()):
            continue
        reason = activity.get('reason') or ''
        message = next((value for prefix, value in REJECTION_MESSAGES.items() if reason.startswith(prefix)), None)
        if message:
            counts[message] += 1
            operation = (activity.get('result') or {}).get('selected_edit_operation')
            if operation in ('remove_groups', 'replace_passages', 'defer'):
                methods[operation] += 1
    return {'rejections_seen': sum(counts.values()), 'outcomes': dict(counts),
            'recorded_operations': dict(methods), 'window_full': len(rows) == 64}
