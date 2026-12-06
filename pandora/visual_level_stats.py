"""Observed per-level trial accounting, independent of ARC scoring or planners.

Only accepted-action observations establish boundaries. These experimental
statistics do not reconstruct missing attempts from native scoring counters.
"""
from copy import deepcopy
import math
import statistics


_MEASURES = ('moves', 'resets', 'total_actions', 'decision_calls',
             'inference_seconds', 'environment_seconds', 'elapsed_seconds')


def _number(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _levels(state):
    completed, total = state.get('levels_completed'), state.get('win_levels')
    if type(completed) is int and type(total) is int and total > 0 and 0 <= completed <= total:
        return completed, total
    return None, None


def _status(state):
    return str(state.get('public_status', '')).upper()


def _terminal(state):
    return state.get('terminal') is True or _status(state) in ('WIN', 'GAME_OVER')


def _native_run(state):
    receipt = state.get('arc_scoring') or state.get('arc_score') or {}
    value = receipt.get('run_count') if isinstance(receipt, dict) else None
    return value if type(value) is int and value > 0 else None


class LevelTracker:
    """Track reset-delimited level attempts from an initial observed state.

    ``rows`` contains finalized dictionaries; ``current`` is the live dictionary.
    Call begin_decision once per planner call, then charge_inference once its
    total cost is known. Repeated charges for that call are ignored. A completed
    row remains the owner of a decision that began there and crossed levels.
    """
    def __init__(self, state, identity, elapsed_seconds=None):
        self.identity = deepcopy(identity)
        self.rows = []
        self._current = self._decision_row = None
        self._charged = False
        self._attempts = {}
        self._row_index = 0
        self._started = None
        self._state = deepcopy(state)
        self.levels_completed, self.win_levels = _levels(state)
        self._last_elapsed = _number(elapsed_seconds)
        if self.levels_completed is not None and self.levels_completed < self.win_levels and not _terminal(state):
            known = self.levels_completed == 0 and state.get('sequence', 0) == 0
            self._start(self.levels_completed + 1, elapsed_seconds, known=known)

    @property
    def current(self):
        return self._current

    @staticmethod
    def _note(row, message):
        if message not in row['caveats']:
            row['caveats'].append(message)

    def _unknown(self, row, message):
        row.update({key: None for key in _MEASURES})
        row['boundary_known'] = False
        row['level_attempt'] = None
        self._note(row, message)

    def _start(self, level, elapsed, *, known=True):
        self._row_index += 1
        if known:
            self._attempts[level] = self._attempts.get(level, 0) + 1
        self._current = {**self.identity,
            'level_id': f"{self.identity.get('episode_id', 'episode')}:{self._row_index}",
            'level': level, 'level_attempt': self._attempts[level] if known else None, 'outcome': 'running',
            'moves': 0, 'resets': 0, 'total_actions': 0, 'decision_calls': 0,
            'inference_seconds': 0., 'environment_seconds': 0., 'elapsed_seconds': None,
            'boundary_known': known, 'caveats': []}
        self._started = _number(elapsed) if known else None
        if not known:
            self._unknown(self._current, 'The level start or action boundary was not observed; totals are unavailable.')
        elif self._started is None:
            self._note(self._current, 'The level start time was not recorded; elapsed time is unavailable.')

    def _duration(self, elapsed):
        end = _number(elapsed)
        return end - self._started if self._started is not None and end is not None and end >= self._started else None

    def _close(self, outcome, elapsed):
        if self._current is None:
            return
        self._current['outcome'] = outcome
        self._current['elapsed_seconds'] = self._duration(elapsed)
        self.rows.append(self._current)
        self._current = None
        self._started = None

    def begin_decision(self):
        self._decision_row, self._charged = self._current, False
        if self._decision_row is not None and self._decision_row['decision_calls'] is not None:
            self._decision_row['decision_calls'] += 1

    def charge_inference(self, seconds):
        if self._charged:
            return
        self._charged = True
        row = self._decision_row
        if row is None:
            return
        seconds = _number(seconds)
        if seconds is None:
            row['inference_seconds'] = None
            self._note(row, 'At least one inference duration was not recorded.')
        elif row['inference_seconds'] is not None:
            row['inference_seconds'] += seconds

    def accept(self, action, state, elapsed_seconds=None, environment_seconds=None):
        """Apply one accepted action and its observed post-state; return closed copies."""
        before = len(self.rows)
        previous, previous_total = self.levels_completed, self.win_levels
        completed, total = _levels(state)
        old_state = self._state
        self._state = deepcopy(state)
        self.levels_completed, self.win_levels = completed, total
        self._last_elapsed = _number(elapsed_seconds)
        reset = isinstance(action, dict) and action.get('id') == 'RESET'
        initial_reset = reset and _status(old_state) == 'NOT_PLAYED'
        row = self._current
        if row is not None:
            if not isinstance(action, dict):
                self._unknown(row, 'An observation boundary has no matching accepted-action receipt.')
            else:
                for key in ('total_actions', 'resets' if reset else 'moves'):
                    if row[key] is not None:
                        row[key] += 1
                cost = _number(environment_seconds)
                if cost is None:
                    row['environment_seconds'] = None
                    self._note(row, 'At least one environment action duration was not recorded.')
                elif row['environment_seconds'] is not None:
                    row['environment_seconds'] += cost
        if completed is None or previous is None or total != previous_total:
            if row is not None:
                self._unknown(row, 'Level progress became unavailable or changed shape; no level split was inferred.')
                self._close('incomplete', None)
            if completed is not None and completed < total and not _terminal(state):
                self._start(completed + 1, None, known=False)
        elif initial_reset and completed == previous and not _terminal(state):
            if row is not None:
                self._note(row, 'Initial RESET started play; no failed level attempt was created.')
        elif completed > previous:
            if completed == previous + 1 and row is not None and row['level'] == previous + 1:
                self._close('completed', elapsed_seconds)
            else:
                if row is not None:
                    self._unknown(row, 'Several levels changed in one observation; per-level costs cannot be split.')
                    self._close('completed', None)
                first_missing = previous + 1 + int(row is not None)
                for level in range(first_missing, completed + 1):
                    self._start(level, None, known=False)
                    self._note(self._current, 'Completion was observed only as part of a multi-level change.')
                    self._close('completed', None)
            if completed < total and not _terminal(state):
                self._start(completed + 1, elapsed_seconds)
        elif completed < previous or (_native_run(state) is not None and _native_run(old_state) is not None
                                      and _native_run(state) > _native_run(old_state)):
            if row is not None:
                self._note(row, 'An observed restart began another native game play.')
                self._close('reset' if reset else 'incomplete', elapsed_seconds)
            if completed < total and not _terminal(state):
                self._start(completed + 1, elapsed_seconds)
        elif _terminal(state):
            outcome = 'loss' if _status(state) == 'GAME_OVER' or state.get('outcome') == 'loss' else 'incomplete'
            if row is not None and outcome == 'incomplete':
                self._note(row, 'The game ended without an observed level-completion boundary.')
            self._close(outcome, elapsed_seconds)
        elif reset:
            if row is not None:
                if _native_run(state) is None and completed == 0:
                    self._note(row, 'The receipt does not distinguish a level reset from a full reset at level 1.')
                self._close('reset', elapsed_seconds)
            self._start(completed + 1, elapsed_seconds)
        elif self._current is None and completed < total:
            self._start(completed + 1, None, known=False)
        return deepcopy(self.rows[before:])

    def finish(self, outcome, elapsed_seconds=None):
        """Close the still-active level; a game result alone cannot prove its completion."""
        before = len(self.rows)
        if self._current is not None:
            if outcome not in ('loss', 'error', 'incomplete'):
                self._note(self._current, 'The attempt ended without an observed level-completion boundary.')
                outcome = 'incomplete'
            self._close(outcome, elapsed_seconds)
        self._last_elapsed = _number(elapsed_seconds)
        return deepcopy(self.rows[before:])

    def progress(self, elapsed_seconds=None):
        current = deepcopy(self._current)
        if current is not None:
            current['elapsed_seconds'] = self._duration(elapsed_seconds)
        return {'current': current, 'levels_completed': self.levels_completed, 'win_levels': self.win_levels}


def compare_levels(rows):
    """Compare observed attempts; missing counts never become zero or fabricated trials."""
    groups = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get('level')) is not int or row['level'] < 1:
            continue
        groups.setdefault((row.get('model_id'), row.get('environment_id'), row['level']), []).append(row)
    answer = []
    for (model, environment, level), group in groups.items():
        observed = [row for row in group if row.get('boundary_known') is True]
        complete = [row for row in observed if row.get('outcome') == 'completed']
        def values(key):
            return [value for row in complete if (value := _number(row.get(key))) is not None]
        actions, inference, elapsed = values('total_actions'), values('inference_seconds'), values('elapsed_seconds')
        answer.append({'model_id': model, 'environment_id': environment, 'level': level,
            'attempts': len(observed), 'completed': len(complete),
            'resets': sum(row.get('outcome') == 'reset' for row in observed),
            'losses': sum(row.get('outcome') == 'loss' for row in observed),
            'incomplete': sum(row.get('outcome') == 'incomplete' for row in observed),
            'errors': sum(row.get('outcome') == 'error' for row in observed),
            'running': sum(row.get('outcome') == 'running' for row in observed),
            'mean_actions_on_completions': statistics.mean(actions) if actions else None,
            'best_actions_on_completions': min(actions) if actions else None,
            'mean_inference_seconds_on_completions': statistics.mean(inference) if inference else None,
            'mean_elapsed_seconds_on_completions': statistics.mean(elapsed) if elapsed else None,
            'completed_with_action_counts': len(actions),
            'completed_with_inference_times': len(inference), 'completed_with_elapsed_times': len(elapsed),
            'unknown_boundaries': len(group) - len(observed),
            'unobserved_completions': sum(row.get('outcome') == 'completed'
                and row.get('boundary_known') is not True for row in group)})
    return sorted(answer, key=lambda row: (str(row['model_id']), str(row['environment_id']), row['level']))


def derive_level_results(events):
    """Read legacy decision->observation journals without modifying saved evidence.

    Unmatched decisions do not prove accepted effects. Final native counters
    alone never reconstruct level attempts, wall time, or inference splits.
    """
    episodes = {}
    for event in events:
        if not isinstance(event, dict) or not event.get('episode_id'):
            continue
        identity = {key: event[key] for key in ('run_id', 'episode_id', 'model_id', 'environment_id', 'episode') if key in event}
        item = episodes.setdefault(event['episode_id'], {'tracker': None, 'pending': None,
            'decision_id': None, 'begun': False, 'elapsed': None, 'explicit': None, 'finished': False})
        kind, tracker = event.get('type'), item['tracker']
        elapsed = _number(event.get('elapsed_seconds'))
        if elapsed is not None:
            item['elapsed'] = elapsed
        if kind == 'observation':
            if tracker is None:
                tracker = item['tracker'] = LevelTracker(event, identity, elapsed)
            elif item['pending'] is not None:
                pending = item['pending']
                tracker.accept(pending.get('action'), event,
                    elapsed if elapsed is not None else pending.get('elapsed_seconds'), pending.get('environment_seconds'))
                item['pending'] = None
            elif _levels(event) != (tracker.levels_completed, tracker.win_levels):
                tracker.accept(None, event, elapsed, None)
        elif tracker is not None and kind == 'deciding':
            tracker.begin_decision()
            item['begun'] = True
            item['decision_id'] = None
        elif tracker is not None and kind == 'decision':
            decision_id = event.get('decision_id')
            first = (decision_id != item['decision_id'] if decision_id is not None
                     else event.get('sequence_index', 0) == 0)
            if first:
                if not item['begun']:
                    tracker.begin_decision()
                tracker.charge_inference(event.get('inference_seconds'))
                item['begun'] = False
                item['decision_id'] = decision_id
            item['pending'] = event
        elif tracker is not None and kind in ('invalid_decision', 'inference_error'):
            if not item['begun']:
                tracker.begin_decision()
            tracker.charge_inference(event.get('inference_seconds'))
            item['begun'] = False
        elif kind == 'episode_finished':
            result = event.get('result') or {}
            if isinstance(result.get('level_results'), list):
                item['explicit'] = deepcopy(result['level_results'])
            elif tracker is not None:
                tracker.finish(result.get('outcome', 'incomplete'), result.get('elapsed_seconds', item['elapsed']))
                if tracker.rows and result.get('reason'):
                    tracker.rows[-1]['reason'] = str(result['reason'])
            item['finished'] = True
    results = []
    for item in episodes.values():
        if item['explicit'] is not None:
            results.extend(row for row in item['explicit'] if isinstance(row, dict))
        elif item['tracker'] is not None:
            tracker = item['tracker']
            results.extend(deepcopy(tracker.rows))
            if not item['finished'] and tracker.current is not None:
                current = tracker.progress(item['elapsed'])['current']
                if item['pending'] is not None:
                    tracker._note(current, 'The final action lacks a matching observation; its effect was not inferred.')
                results.append(current)
    return results
