"""Reuse complete visual records within one detached model request."""
from collections import Counter
import json


def _encoded(value):
    # Match visual_json's character count. Comparing JSON also distinguishes
    # booleans from numbers, unlike Python dictionary equality.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _recalled_copy(row, recalled, fields):
    """Only selection provenance can differ between working and recalled beliefs."""
    entry = recalled.get(row.get('id'))
    if entry is None or 'full_record_at' in row:
        return row, 0
    index, original = entry
    record = {key: value for key, value in row.items() if key != 'selected_because'}
    if _encoded(record) != _encoded(original):
        return row, 0
    alias = {key: value for key, value in row.items() if key not in fields}
    alias['full_record_at'] = f'/recalled_evidence/items/{index}'
    saved = len(_encoded(row)) - len(_encoded(alias))
    return (alias, saved) if saved > 0 else (row, 0)


def _layered_cards(working, recalled, pending):
    """Keep focus and alerts intact, with exact revision handles for supporting cards."""
    rows = working.get('items', ())
    if len(rows) < 3 or 'layers' in working:
        return working, 0
    focus = set(working.get('focus_ids', ())) | pending
    layers, ids, cards = {}, [], []
    for row in rows:
        key, revision = row.get('id'), row.get('revision_id')
        role = row.get('selected_because')
        if (not key or not revision or key in focus or key in recalled or 'full_record_at' in row
                or row.get('dependency_review', {}).get('needed')
                or role not in ('selected_claim_dependency', 'goal_notes_overlap_or_recency')):
            cards.append(row)
            continue
        layers.setdefault('premises' if role == 'selected_claim_dependency' else 'background', []).append(key)
        ids.append(revision)
        # Preserve claims, scope, status, revision bindings and every citation.
        # Provenance and empty fields are recoverable from the pinned revision.
        card = dict(row)
        for field in ('selected_because', 'authored_in_decision', 'start_id', 'observation_id',
                      'reference_normalizations', 'dependency_review'):
            card.pop(field, None)
        for field in ('support', 'counter', 'depends_on', 'dependency_revisions', 'scope'):
            if not card.get(field):
                card.pop(field, None)
        if 'applicability' in card:
            card['applicability'] = {k: v for k, v in card['applicability'].items()
                                     if k not in ('authored_start_id', 'authored_observation_id')}
        cards.append(card)
    if not ids:
        return working, 0
    layers['read_full'] = {'kind': 'belief_revisions', 'ids': ids, 'limit': min(100, len(ids))}
    result = dict(working, items=cards, layers=layers)
    delta = len(_encoded(rows)) - len(_encoded(cards)) - len(_encoded(layers)) - len(',"layers":')
    return (result, delta) if delta > 0 else (working, 0)


def compact_repeated_reviews(packet, previous, observation_id):
    """Project unchanged, previously shown conflicts without clearing them.

    Compare the complete public receipts. A different review author, set of
    unresolved revisions, or execution result gets its full first presentation.
    The ledger and checkpoint log keep the original records.
    """
    review = packet.get('prediction_review') or {}
    prior = {row['decision_id']: row for row in previous.get('items', ())}
    reminders = saved = 0
    for index, row in enumerate(review.get('items', ())):
        if (row.get('review_state') != 'unresolved' or row.get('background')
                or row.get('after_observation_id') == observation_id
                or not row.get('unresolved_belief_ids') or row.get('unresolved_belief_ids_omitted')
                or row.get('dependency_ids_omitted') or not row.get('recall')
                or prior.get(row['decision_id']) != row):
            continue
        card = {key: row[key] for key in (
            'decision_id', 'prediction_id', 'review_state', 'unresolved_belief_ids',
            'before_observation_id', 'after_observation_id', 'pixel_comparison', 'measurement_comparison',
            'depends_on', 'dependency_revision_ids', 'recall', 'evidence_recall') if key in row}
        if 'outcome_review' in row:
            card['outcome_review'] = {key: row['outcome_review'][key] for key in
                ('outcome', 'authored_in_decision', 'source', 'verified') if key in row['outcome_review']}
        card['repeat'] = True
        delta = len(_encoded(row)) - len(_encoded(card))
        if delta > 0:
            review['items'][index] = card
            reminders += 1
            saved += delta
    return reminders, saved


def compact_visual_memory(data, *, hierarchical=False):
    """Replace exact duplicates in the final packet and return JSON characters saved.

    Call after selection, validation and paging. Optional hierarchy keeps
    provenance available by revision while exact aliases always point inside
    the packet. Replace containers so even a shared input row stays intact.
    """
    page = data.get('recalled_evidence') or {}
    kind = page.get('kind')
    recalled = {}
    if kind in ('beliefs', 'frames', 'actions'):
        for index, row in enumerate(page.get('items', ())):
            if row.get('id'):
                recalled.setdefault(row['id'], (index, row))

    saved = 0
    summary = data.get('evidence_summary') or {}
    if kind == 'frames' and summary.get('current_frame'):
        frame, saved = _recalled_copy(summary['current_frame'], recalled, ('rgba_sha256', 'encoded_sha256'))
        if saved:
            data['evidence_summary'] = dict(summary, current_frame=frame)
    elif kind == 'actions' and summary.get('action_usage'):
        usage = []
        for row in summary['action_usage']:
            item, delta = _recalled_copy(row, recalled, ('action',))
            saved += delta
            usage.append(item)
        if saved:
            data['evidence_summary'] = dict(summary, action_usage=usage)

    working = data.get('working_memory') or {}
    items = working.get('items', ())
    pending = set(working.get('review_needed_ids', ()))
    for review in (data.get('prediction_review') or {}).get('items', ()):
        pending.update(review.get('unresolved_belief_ids', ()))
        if hierarchical:
            pending.update(review.get('depends_on', ()))
    if hierarchical:
        working, delta = _layered_cards(working, recalled, pending)
        if delta:
            data['working_memory'] = working
            items = working['items']
            saved += delta
    revisions = Counter(row.get('revision_id') for row in items)
    applicability = {}
    projected = list(items)
    for index, row in enumerate(items):
        revision = row.get('revision_id')
        if (not revision or revisions[revision] != 1 or 'full_record_at' in row or row.get('id') in pending
                or row.get('dependency_review', {}).get('needed')):
            continue

        if kind == 'beliefs':
            item, delta = _recalled_copy(row, recalled, (
                'claim', 'support', 'counter', 'authored_in_decision', 'start_id', 'observation_id'))
            if delta:
                projected[index] = item
                saved += delta
                continue

        # Multiple claims can have identical authored scope anchors. Keep
        # lifetime and current inline, pointing only to an intact first copy.
        scope = row.get('applicability')
        if not scope or set(scope) != {'lifetime', 'current', 'authored_start_id', 'authored_observation_id'}:
            continue
        key = _encoded(scope)
        first = applicability.setdefault(key, revision)
        if first != revision:
            alias = {'lifetime': scope['lifetime'], 'current': scope['current'], 'same_as_revision': first}
            delta = len(key) - len(_encoded(alias))
            if delta > 0:
                projected[index] = dict(row, applicability=alias)
                saved += delta
    if projected and projected != items:
        data['working_memory'] = dict(working, items=projected)
    return saved
