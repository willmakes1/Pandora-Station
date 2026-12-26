"""Literal recurrence over accepted public transitions, without task judgments."""
from copy import deepcopy
from itertools import islice


def _sample_ids(values, limit):
    if len(values) <= limit:
        return list(values)
    tail = list(islice(reversed(values), limit - 1))
    return [next(iter(values)), *reversed(tail)]


class VisualRepetitionLedgerMixin:
    def _reset_repetition(self):
        # These are disposable current-start indexes. The public archive keeps
        # every original transition, operation and decision across all starts.
        self._recurrences_by_input = {}
        self._latest_transition_signature = None
        self._same_signature_tail = None
        self._same_operation_tail = None
        self._notes_seen_decisions = set()
        self._executed_note_tail = None

    def _record_repetition(self, transition_id, action_id):
        row = self._rows['transitions'][transition_id]
        signature = (row['before_id'], action_id, row['after_id'])
        by_operation = self._recurrences_by_input.setdefault(row['before_id'], {})
        record = by_operation.setdefault(signature, {'transition_ids': [], 'decision_ids': {},
            'before_id': row['before_id'], 'after_id': row['after_id'], 'action_id': action_id})
        record['transition_ids'].append(transition_id)
        record['decision_ids'][row['decision_id']] = None
        if signature != self._latest_transition_signature:
            self._same_signature_tail = {'transition_ids': [], 'decision_ids': {},
                'before_id': row['before_id'], 'after_id': row['after_id'], 'action_id': action_id}
        self._same_signature_tail['transition_ids'].append(transition_id)
        self._same_signature_tail['decision_ids'][row['decision_id']] = None
        self._latest_transition_signature = signature
        decision_id = row['decision_id']
        # An animation or counter can change the frame after every operation.
        # Keep operation repetition separate from exact outcome recurrence;
        # neither tells us whether those changes advance the user's goal.
        operation_tail = self._same_operation_tail
        if operation_tail is None or operation_tail['action_id'] != action_id:
            operation_tail = self._same_operation_tail = {
                'transition_ids': [], 'decision_ids': {}, 'action_id': action_id,
                'before_id': row['before_id'], 'after_id': row['after_id']}
        operation_tail['after_id'] = row['after_id']
        operation_tail['transition_ids'].append(transition_id)
        operation_tail['decision_ids'][decision_id] = None
        if decision_id not in self._notes_seen_decisions:
            self._notes_seen_decisions.add(decision_id)
            notes = self._rows['decisions'][decision_id]['notes']
            if self._executed_note_tail is None or notes != self._executed_note_tail['notes']:
                self._executed_note_tail = {'notes': notes, 'decision_ids': []}
            self._executed_note_tail['decision_ids'].append(decision_id)

    def _repetition_record(self, record, reference_limit):
        transitions = record['transition_ids']
        transition_ids = _sample_ids(transitions, reference_limit)
        decision_ids = _sample_ids(record['decision_ids'], reference_limit)
        return {'operation_id': record['action_id'],
            'operation': deepcopy(self._rows['actions'][record['action_id']]['action']),
            'before_id': record['before_id'], 'after_id': record['after_id'],
            'transition_count': len(transitions), 'decision_count': len(record['decision_ids']),
            'transition_ids': transition_ids, 'transition_ids_omitted': len(transitions) - len(transition_ids),
            'decision_ids': decision_ids, 'decision_ids_omitted': len(record['decision_ids']) - len(decision_ids),
            'recall': {'kind': 'transitions', 'ids': transition_ids, 'limit': len(transition_ids)}}

    def repetition_feedback(self, *, pattern_limit=3, reference_limit=4):
        """Summarize exact recurring outcomes and consecutive accepted operations.

        Outcome recurrence matches input pixels, exact operation and output
        pixels. The operation tail matches only the complete operation, across
        at least three accepted decisions; a single batch cannot trigger it.
        Hidden state, elapsed world time and intent are not inferred.
        Memory-only decisions and rejected requests never enter these indexes.
        """
        if type(pattern_limit) is not int or pattern_limit < 1:
            raise ValueError('pattern_limit must be a positive integer.')
        if type(reference_limit) is not int or reference_limit < 2:
            raise ValueError('reference_limit must be an integer of at least two.')
        records = [record for record in self._recurrences_by_input.get(self._current_id, {}).values()
                   if len(record['transition_ids']) >= 2]
        records.sort(key=lambda record: int(record['transition_ids'][-1][1:]), reverse=True)
        tail = self._same_signature_tail
        unchanged = (tail is not None and tail['before_id'] == tail['after_id'] == self._current_id
                     and len(tail['transition_ids']) >= 2)
        operation_tail = self._same_operation_tail
        repeated_operation = (operation_tail is not None
                              and len(operation_tail['decision_ids']) >= 3)
        if not records and not unchanged and not repeated_operation:
            return None
        selected = records[:pattern_limit]
        result = {'start_id': self._start_id, 'input_frame_id': self._current_id,
            'recurring_transitions': [self._repetition_record(record, reference_limit)
                                      for record in selected],
            'recurring_patterns_omitted': max(0, len(records) - pattern_limit),
            'source': 'accepted_public_transitions',
            'meaning': 'Recorded public pixels and accepted operations only. Repetition does not establish '
                       'failure or lack of progress; intentional waiting may have unchanged pixels.'}
        if repeated_operation:
            result['repeated_operation_tail'] = dict(
                self._repetition_record(operation_tail, reference_limit),
                first_transition_id=operation_tail['transition_ids'][0],
                last_transition_id=operation_tail['transition_ids'][-1],
                comparison='Same exact operation across consecutive accepted decisions; frames may differ.')
        if unchanged:
            # The tail owns the latest transition, so its complete recurrence
            # record sorts first and cannot be hidden by a positive page limit.
            index = next(i for i, record in enumerate(selected)
                         if record['transition_ids'][-1] == tail['transition_ids'][-1])
            result['unchanged_operation_tail'] = {
                'operation_id': tail['action_id'], 'recurring_transition_index': index,
                'transition_count': len(tail['transition_ids']), 'decision_count': len(tail['decision_ids']),
                'first_transition_id': tail['transition_ids'][0], 'last_transition_id': tail['transition_ids'][-1]}
        notes = self._executed_note_tail
        if notes is not None and notes['notes'] and len(notes['decision_ids']) >= 2:
            ids = _sample_ids(notes['decision_ids'], reference_limit)
            result['identical_executed_notes'] = {'decision_count': len(notes['decision_ids']),
                'decision_ids': ids, 'decision_ids_omitted': len(notes['decision_ids']) - len(ids),
                'recall': {'kind': 'decisions', 'ids': ids, 'limit': len(ids)},
                'comparison': 'Exact nonempty public notes across consecutively first-executed decisions.'}
        return result
