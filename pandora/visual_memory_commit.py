"""Explicitly independent actions may defer an invalid optional memory group.

This is a transaction boundary, not a reference repair. Actions and their retained
references must validate unchanged. Deferred data is never treated as a saved
belief, resolved review or current working note, and never carries replay actions.
"""
from copy import deepcopy
import hashlib
import json
import re

from jsonschema import Draft202012Validator


_GROUP = ('belief_updates', 'outcome_review')


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(',', ':'))


def _mentions_alias(value, aliases):
    if isinstance(value, dict):
        return any(_mentions_alias(item, aliases) for item in value.values())
    if isinstance(value, list):
        return any(_mentions_alias(item, aliases) for item in value)
    if isinstance(value, str):
        return any(re.search(r'(?<![\w@])@' + re.escape(alias) + r'(?![\w-])', value)
                   for alias in aliases)
    return False


def _revision_confirmation(row, index, ledger):
    """Offer one exact current record, never an inferred claim or status."""
    if ('status' not in row or 'alias' in row
            or not re.fullmatch(r'b[1-9][0-9]*', row.get('id', ''))):
        return None
    current = ledger.lookup('beliefs', ids=[row['id']], limit=1)['items'][0]
    if (current['id'] != row['id'] or not current['applicability']['current']
            or current['dependency_review']['needed'] or current['status'] in ('retired', 'contradicted')):
        return None
    # Do not treat a revision number as a field to silently discard, or
    # complete a partial rewrite of a claim's meaning from an old record.
    if 'revision' in row:
        if type(row['revision']) is not int or row['revision'] != current['revision']:
            return None
    if 'claim' in row:
        if row['claim'] != current['claim']:
            return None
    elif row.keys() - {'id', 'revision', 'status', 'support', 'counter', 'confidence'}:
        return None
    move = {'row': index, 'current_revision': current['revision'], 'current_claim': current['claim'],
            'submitted': deepcopy(row), 'effect': 'Keep this exact claim and submit only the proposed update. '
                'The revision number is read-only.'}
    row['claim'] = current['claim']
    row.pop('revision', None)
    return move


def proposed_belief_placement(value, ledger):
    """Prepare a confirmation, never a commit. Input is a private working copy.

    Confirm a declaration marker, a new name, the placement of a live premise
    or the exact text of one current revision. Each needs model confirmation.
    No replacement IDs, inferred statuses, counter-evidence or inferred clears.
    Recheck the whole transaction before asking, then again on the normal path.
    """
    from .visual_predictions import validate_prediction_fields

    updates = value.get('belief_updates')
    if (not isinstance(updates, list) or 'preview' in value
            or any(not isinstance(row, dict) for row in updates)):
        return None
    moves = []
    try:
        revised = {row['id'] for row in updates if 'id' in row}
        for i, row in enumerate(updates):
            if 'revision' in row or 'claim' not in row:
                move = _revision_confirmation(row, i, ledger)
                if move is None:
                    return None
                moves.append(move)
                continue
            alias = row.get('alias')
            if isinstance(alias, str) and alias.startswith('@'):
                name = alias[1:]
                if ('id' in row or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', name)
                        or re.fullmatch(r'[A-Za-z][0-9]+|[bB][_-]*[0-9].*', name)):
                    return None
                row['alias'] = name
                moves.append({'row': i, 'from_alias': alias, 'to_alias': name,
                              'effect': 'declaration only; references stay unchanged'})
            key = row.get('id')
            if 'id' in row and not isinstance(key, str):
                return None
            if key is not None and not re.fullmatch(r'b[1-9][0-9]*', key):
                if ('alias' in row or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', key)
                        or re.fullmatch(r'[A-Za-z][0-9]+|[bB][_-]*[0-9].*', key)
                        or _mentions_alias(value, {key})):
                    return None
                row['alias'] = row.pop('id')
                moves.append({'row': i, 'claim': row['claim'], 'from_id': key,
                              'to_alias': key, 'effect': 'create a new claim, no revision'})
                key = None

            support = row.get('support', [])
            if not isinstance(support, list) or not all(isinstance(ref, str) for ref in support):
                return None
            misplaced = [ref for ref in support if re.fullmatch(r'b[1-9][0-9]*', ref)]
            if not misplaced:
                continue
            moving = set(misplaced)
            if moving & revised or len(moving) != len(misplaced):
                return None
            prior = ledger.lookup('beliefs', ids=[key], limit=1)['items'][0] if key else {}
            dependencies = row.get('depends_on', prior.get('depends_on', []))
            if (not isinstance(dependencies, list) or ('depends_on' in row and not dependencies)
                    or set(dependencies).intersection(misplaced)):
                return None
            for ref in misplaced:
                target = ledger.lookup('beliefs', ids=[ref], limit=1)['items'][0]
                if (target['status'] in ('retired', 'contradicted')
                        or not target['applicability']['current'] or target['dependency_review']['needed']):
                    return None
            remaining = [ref for ref in support if ref not in moving]
            if remaining:
                row['support'] = remaining
            else:
                del row['support']  # Inherit previous evidence, never synthesize [].
            row['depends_on'] = dependencies + misplaced
            moves.append({'row': i, 'claim': row['claim'], 'from_support': misplaced,
                          'to_depends_on': misplaced, 'effect': 'required premises, not direct evidence'})
        if not moves or (len(moves) > 1 and any('current_revision' in move for move in moves)):
            return None
        ledger.validate_belief_updates(updates)
        if value.get('recall') is not None:
            ledger.validate_recall(value['recall'])
        validate_prediction_fields(value, ledger, planned_actions=len(value['actions']))
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return None
    return updates, moves


def candidate_for_independent_commit(value, effective_schema, ledger, action_schema, *, notes_before):
    """Return a validated core plus uncommitted draft, or None (remain atomic).

Only the model's explicit ``memory_commit: independent`` declaration permits a
split. Unknown fields, invalid actions/recall/prediction, custom schema constraints
and dependencies on the proposed memory still block the whole decision. The full
memory group and its notes are deferred together; no valid subset is cherry-picked.
The caller must retain its ordinary execution checks and persist the receipt.
    """
    from .structured_response import schema_diagnostics
    from .visual_decision import BELIEF_UPDATES_SCHEMA, RECALL_SCHEMA
    from .visual_predictions import validate_prediction_fields

    if (not isinstance(value, dict) or value.get('memory_commit') != 'independent'
            or not isinstance(value.get('actions'), list) or not value['actions']
            or not isinstance(value.get('notes'), str) or not isinstance(notes_before, str)
            or ledger is None):
        return None
    fields = [field for field in _GROUP if field in value]
    if not fields:
        return None
    updates = value.get('belief_updates', [])
    if (not isinstance(updates, list) or any(not isinstance(row, dict) for row in updates)
            or any(key in row and not isinstance(row[key], str)
                   for row in updates for key in ('id', 'alias'))):
        return None  # Cannot establish identity/dependency independence.
    try:
        source = _encoded(value)
        core = {key: deepcopy(item) for key, item in value.items() if key not in _GROUP}
        core['notes'] = notes_before
        # Preserve unknown root fields: validation must reject, not discard, them.
        if not Draft202012Validator(effective_schema).is_valid(core):
            return None
        action_validator = Draft202012Validator(action_schema)
        if any(not action_validator.is_valid(action) for action in core['actions']):
            return None
        aliases = {row['alias'] for row in updates if 'alias' in row}
        if _mentions_alias(core, aliases):
            return None
        revised = {row['id'] for row in updates if 'id' in row}
        prediction = core.get('prediction') or {}
        pending, visited = list(prediction.get('depends_on', [])), set()
        while pending:
            identifier = pending.pop()
            if identifier in revised:
                return None
            if identifier not in visited:
                visited.add(identifier)
                row = ledger.lookup('beliefs', ids=[identifier], limit=1)['items'][0]
                pending.extend(row.get('depends_on', []))
        recall = core.get('recall')
        if recall is not None:
            if not Draft202012Validator(RECALL_SCHEMA).is_valid(recall):
                return None
            ledger.validate_recall(recall)
        validate_prediction_fields(core, ledger, planned_actions=len(core['actions']))

        # A valid optional group commits normally; independent is not a command
        # to discard memory. Discover failures without mutating the ledger.
        diagnostic = schema_diagnostics(value, effective_schema)
        if diagnostic is None or not diagnostic:
            try:
                if not Draft202012Validator(BELIEF_UPDATES_SCHEMA).is_valid(updates):
                    return None
                ledger.validate_belief_updates(updates)
                validate_prediction_fields(value, ledger, planned_actions=len(core['actions']))
            except (ValueError, KeyError, TypeError) as exc:
                diagnostic = deepcopy(getattr(exc, 'diagnostic', None)) or {
                    'category': 'memory_commit', 'message': str(exc)}
        if not diagnostic:
            return None
    except (ValueError, KeyError, TypeError, IndexError, RecursionError):
        return None
    receipt = {
        'status': 'uncommitted', 'fields': fields + ['notes'],
        'proposed': {**{field: deepcopy(value[field]) for field in fields}, 'notes': value['notes']},
        'diagnostic': diagnostic,
        'source_sha256': hashlib.sha256(source.encode('utf-8', errors='surrogatepass')).hexdigest(),
    }
    return core, receipt
