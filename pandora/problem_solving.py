"""Provider-neutral decision support for observed work.

Adapters own observation identity, permissions, validation and execution. This
module sees only typed receipts and opaque keys. It never invokes a model,
executes an action, infers a goal, or promotes an observation to a rule.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable


def invalid_reference_indices(values, exists):
    """Check exact public IDs. Bound diagnostic size, never the valid list."""
    errors = []
    for index, value in enumerate(values):
        if not isinstance(value, str) or not exists(value):
            errors.append(index)
            if len(errors) == 16:
                break
    return errors


@dataclass(frozen=True)
class Experience:
    ref: str
    operation: str
    before: str = ''
    after: str = ''
    check: bool | None = None
    expected: str = ''
    complete: bool = True
    boundary: bool = False
    # A similarity key is only a cue for review, never a prediction input.
    similar: str = ''
    # Different reads can make progress even if the source revision is fixed.
    interactive: bool = False
    # Opaque scope, returned page identity and registered reader. Separate
    # from before/after so observing output never proves an executable path.
    inspection: tuple[str, str, str] | None = None
    # Repeated identical polls are context for review, never proof a live
    # process stopped or that refreshing should be disabled.
    live_poll: bool = False
    # Opaque (target, unresolved result). An empty result clears a previous
    # issue for that target. This is never used for path predictions.
    outcome: tuple[str, str] | None = None


@dataclass(frozen=True)
class Projection:
    matched: int
    stop: str
    endpoint: str
    references: tuple[str, ...]
    first_unconfirmed: int | None
    # Kept internal: no state keys or tool inputs in the model-facing report.
    minimum_observations: int = 0

    def public(self):
        # State and operation keys can contain private names or digests.
        result = {'matched_prefix': self.matched, 'stop': self.stop,
                  'evidence': list(self.references), 'executed': 0}
        if self.first_unconfirmed is not None:
            result['first_unconfirmed_step'] = self.first_unconfirmed
        return result


@dataclass
class _Transition:
    """One index entry per distinct input. Conflicts cannot be voted away."""
    result: str
    reference: str
    count: int = 1
    conflict: str = ''

    def add(self, event):
        result = event.after if event.check is not False else ''
        if result != self.result:
            self.conflict = event.ref
        elif not self.conflict:
            self.reference = event.ref
        self.count += 1


@dataclass(frozen=True)
class Review:
    flags: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    period: int = 0
    established: bool = False

    def packet(self):
        if not self.flags:
            return {}
        return {'signals': list(self.flags), 'evidence': list(self.refs),
                **({'period': self.period} if self.period else {}),
                'meaning': ('Same unresolved result. Check the prerequisite or change the approach before retrying.'
                            if 'repeated_issue' in self.flags else
                            'Review the premise or seek new evidence. Repetition alone proves no failure.')}

    def effort(self, *, routine=False, changed=False, requested='auto', unresolved=False,
               already_shown=(), checked_followup=False, consecutive_checks=0):
        """Choose a work class, never override a user's model or sampling settings."""
        # Do not pay to re-evaluate the exact same repetition notice after a
        # committed metadata-only turn. Actual conflicts still block this path.
        seen_repeat = (routine and not changed and self.flags == tuple(already_shown)
            and all(flag in ('repeated_observation', 'repeated_cycle', 'unchanged_observation',
                             'similar_observations') for flag in self.flags))
        if (self.flags and not seen_repeat) or requested == 'deep' or unresolved:
            return 'review'
        if not changed and routine:
            return 'routine'
        # One explicitly requested, checked continuation, or two successive
        # confirmations in the same scope. A matching output by itself never
        # qualifies. Adapters must reset the streak at the first failed check.
        if checked_followup and (requested == 'routine'
                                 or requested == 'auto' and consecutive_checks >= 2):
            return 'routine'
        if self.established and (routine or requested == 'routine'):
            return 'routine'
        return 'configured'


def _cycle(rows, *, similar=False):
    """Require stronger repetition for approximate matches than for exact ones."""
    tail = []
    for row in reversed(rows):
        state = row.similar if similar else row.after
        if not row.complete or not state or not row.operation:
            break
        tail.append((row.operation, '' if similar else row.before, state))
    copies = 3 if similar else 2
    for size in range(1, len(tail) // copies + 1):
        if tail[0] == tail[size] and tail[:size] * copies == tail[:size*copies]:
            return size
    return 0


class DecisionLoop:
    """Short ordered history plus an indexed graph of observed effects.

    The caller supplies a single evidence scope. A fresh session or a changed
    environment starts an empty graph. Returning to a previously seen state
    inside the scope retains the observations, regardless of elapsed steps.
    """

    def __init__(self, events: Iterable[Experience] = ()):
        self._recent = deque(maxlen=96)
        self._edges = {}
        self._matched_tail = 0
        self._prior = None
        for event in events:
            self.observe(event)

    def __eq__(self, other):
        return isinstance(other, DecisionLoop) and vars(self) == vars(other)

    def observe(self, event: Experience):
        if event.boundary or not event.complete:
            self._recent.clear()
            self._edges.clear()
        self._prior = None
        if event.complete and not event.boundary and event.operation and event.before:
            key = event.before, event.operation
            edge = self._edges.get(key)
            if edge is None:
                self._edges[key] = _Transition(event.after if event.check is not False else '', event.ref)
            else:
                # Compare before adding the observation. A step cannot count as
                # its own precedent. Failed checks never establish a path.
                if edge.result and not edge.conflict and edge.result == event.after and event.check is not False:
                    self._prior = edge.reference
                edge.add(event)
        contiguous = self.latest is not None and self.latest.after == event.before
        self._matched_tail = ((self._matched_tail if contiguous else 0) + 1) if self._prior else 0
        if not event.boundary:
            self._recent.append(event)

    @property
    def familiar_steps(self):
        return self._matched_tail

    @property
    def prior_reference(self):
        return self._prior

    def repeated_inspections(self):
        """Spot interleaved rereads even when their order or page limits vary.

        Require a repeated tail, not a single return to an earlier source.
        Fresh evidence, a new revision or an intervening action breaks it.
        """
        last = self.latest
        if last is None or not last.inspection:
            return ()
        tail = []
        for event in reversed(self._recent):
            if (not event.complete or not event.inspection
                    or event.inspection[0] != last.inspection[0]):
                break
            tail.append(event)
            if len(tail) == 16:
                break
        visited, repeats, same = set(), [], []
        for event in reversed(tail):
            page = event.inspection[1]
            if page == last.inspection[1]:
                same.append(event)
            if page in visited:
                repeats.append(event)
            else:
                repeats.clear()
                visited.add(page)
        if len(repeats) >= 2 and (any(not row.live_poll for row in repeats) or len(repeats) >= 3):
            return tuple(repeats)
        # Inspecting different pages between visits to a single unchanged
        # result can conceal a loop. Never flag the new pages themselves.
        return tuple(same) if not last.live_poll and len(same) >= 3 else ()

    @property
    def latest(self):
        return self._recent[-1] if self._recent else None

    def project(self, operations: Iterable[str], *, start=None) -> Projection:
        """Walk only a caller-proposed path. Never search for or select actions.

        An ambiguous transition cannot be resolved by a majority vote. Unknown
        states, failed checks and an unobservable suffix stop the projection.
        """
        state = start if start is not None else (self.latest.after if self.latest else '')
        refs = deque(maxlen=4)
        matched = minimum = 0
        for index, operation in enumerate(operations, 1):
            edge = self._edges.get((state, operation))
            if not edge or edge.conflict or not edge.result:
                if edge and edge.conflict:
                    refs.extend((edge.reference, edge.conflict))
                return Projection(matched, 'conflicting_observations' if edge and edge.conflict else 'unknown',
                                  state, tuple(refs), index, minimum)
            state = edge.result
            refs.append(edge.reference)
            minimum = min(minimum, edge.count) if matched else edge.count
            matched += 1
        return Projection(matched, 'observed_path', state, tuple(refs), None, minimum)

    def review(self) -> Review:
        rows = list(self._recent)
        if not rows:
            return Review()
        last = rows[-1]
        if not last.complete:
            return Review(('incomplete_observation',), (last.ref,))
        flags, refs = [], []
        if last.check is False:
            flags.append('check_failed')
        if last.outcome and last.outcome[1]:
            prior = next((r for r in reversed(rows[-9:-1]) if r.outcome
                          and r.outcome[0] == last.outcome[0]), None)
            if prior and prior.outcome == last.outcome and prior.ref != last.ref:
                flags.append('repeated_issue')
                refs.append(prior.ref)
        if last.expected and last.after and last.expected != last.after:
            flags.append('prediction_mismatch')
        same = [r for r in rows[:-1] if r.complete and r.before and r.before == last.before
                and r.operation and r.operation == last.operation]
        different = next((r for r in reversed(same) if r.after and last.after and r.after != last.after
                          or r.check is not None and last.check is not None and r.check != last.check), None)
        edge = self._edges.get((last.before, last.operation))
        if different or (edge and edge.conflict):
            flags.append('inconsistent_outcomes')
            if different:
                refs.append(different.ref)
            else:
                refs.extend((edge.reference, edge.conflict))
        period = _cycle(rows)
        if period:
            flags.append('repeated_observation' if period == 1 else 'repeated_cycle')
        elif (len(rows) >= 3 and last.after and all(
                r.interactive and r.complete and r.before == r.after == last.after for r in rows[-3:])):
            # Trying different operations can also leave the observable state
            # unchanged. No inferences about a hidden state or task objective.
            flags.append('unchanged_observation')
            refs.append(rows[-3].ref)
        elif last.similar:
            period = _cycle(rows, similar=True)
            if period:
                flags.append('similar_observations')
        if period:
            refs.append(rows[-1-period].ref)
        elif repeated := self.repeated_inspections():
            flags.append('revisited_evidence')
            refs.append(repeated[0].ref)
        if flags:
            refs.append(last.ref)
        established = bool(not flags and self._prior and last.before != last.after and edge
                           and (edge.count >= 3 or self._matched_tail >= 2))
        return Review(tuple(flags), tuple(dict.fromkeys(refs)), period, established)
