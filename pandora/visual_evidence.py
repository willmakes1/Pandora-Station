"""Caller-owned visual experience, without task knowledge or generated conclusions.

Only public pixels, validated actions and model-authored pre-execution notes
belong here. Callers serialize access and decide what to retrieve; pagination
limits one response, never the number of operations or retained experiences.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import heapq
from itertools import islice, zip_longest
import json
import math
import re
from typing import TypedDict

from .visual_prediction_ledger import VisualPredictionLedgerMixin
from .visual_repetition import VisualRepetitionLedgerMixin
from .visual_experience_adapter import VisualExperience
from .problem_solving import invalid_reference_indices
from .limits_policy import LIMIT_SPECS, WORKING_MEMORY_DEFAULTS

SELECTION_DESCRIPTION = ('explicit references, current authored focus, linked premises, dependency changes, '
                         'goal then notes relevance; not truth')
COMPACT_RECEIPT_DESCRIPTION = ('Public evidence receipts, not verified claims; omitted fields have exact reads. '
                               'Frame metadata contains no image interpretation.')


class PublicObservation(TypedDict):
    frame_png: bytes
    width: int
    height: int


_EVIDENCE_KINDS = {'f': 'frames', 'o': 'observations', 't': 'transitions', 'd': 'decisions'}


class EvidenceReferenceError(ValueError):
    """Public, actionable lookup diagnostics; no hidden state or guessed IDs."""
    def __init__(self, message, *, path, invalid, available, kind, indices=None):
        # Read only a bounded tail, even if the archive contains thousands of IDs.
        recent = list(islice(reversed(available), 16))[::-1]
        self.diagnostic = {'category': 'evidence_reference', 'path': list(path),
            'invalid_ids': [value for value in invalid if isinstance(value, str)][:16],
            'available_ids': recent, 'lookup': {'kind': kind, 'limit': 20}}
        if indices is not None:
            self.diagnostic['invalid_indices'] = indices[:16]
        super().__init__(message + ' ' + json.dumps(self.diagnostic, ensure_ascii=False, separators=(',', ':')))


class BeliefAliasError(ValueError):
    """Identify a rejected declaration without guessing the author's intent."""
    def __init__(self, message, *, index, reason, first_index=None):
        self.diagnostic = {'category': 'belief_alias', 'phase': 'reference',
            'path': ['belief_updates', index, 'alias'], 'reason': reason}
        if first_index is not None:
            self.diagnostic['first_path'] = ['belief_updates', first_index, 'alias']
        super().__init__(message + ' ' + json.dumps(self.diagnostic, separators=(',', ':')))


class VisualEvidenceLedger(VisualPredictionLedgerMixin, VisualRepetitionLedgerMixin):
    def __init__(self):
        self._inspection = None
        self._rows = {kind: {} for kind in ('frames', 'transitions', 'decisions', 'actions', 'starts',
                                          'beliefs', 'belief_revisions', 'observations')}
        self._pixels = {}
        self._prepared = {}
        self._similarities = {}
        self.experience = VisualExperience()
        self._frame_keys = {}
        self._action_keys = {}
        self._decision_transitions = {}
        self._decision_pixel_counts = {}
        self._last_executed_by_start = {}
        # Tokenize only model-authored public text once when saved/revised.
        # Retrieval never scans pixels or consults an external knowledge source.
        self._search_terms = {kind: {} for kind in ('decisions', 'beliefs', 'belief_revisions')}
        self._current_id = self._start_id = None
        self._observation_id = None
        self._init_predictions()
        self._reset_repetition()

    def _observe(self, frame_id, *, transition_id=None):
        identifier = f'o{len(self._rows["observations"]) + 1}'
        self._rows['observations'][identifier] = {'id': identifier, 'frame_id': frame_id,
            'start_id': self._start_id, 'transition_id': transition_id}
        self._observation_id = identifier
        return identifier

    @staticmethod
    def _terms(text):
        return frozenset(re.findall(r'[^\W_]+', text.casefold()))

    def _prepare(self, observation: PublicObservation):
        # Check the whitelist even on a cached PNG; evaluator metadata must
        # never become part of an experience or slip through a cache fast path.
        if (not isinstance(observation, dict) or set(observation) != {'frame_png', 'width', 'height'}
                or not isinstance(observation['frame_png'], bytes)
                or any(type(observation[key]) is not int or observation[key] < 1 for key in ('width', 'height'))):
            raise ValueError('Visual evidence accepts only public PNG bytes and integer dimensions.')
        key = (observation['width'], observation['height'], hashlib.sha256(observation['frame_png']).hexdigest())
        if key not in self._prepared:
            from .visual_decision import _frame
            block, identity = _frame(observation, similarity_index=self._similarities)
            png = base64.b64decode(block['image_url']['url'].split(',', 1)[1])
            self._prepared[key] = (identity, png)
        return self._prepared[key]

    @staticmethod
    def _pixel_key(identity):
        return (identity['width'], identity['height'], identity['rgba_sha256'])

    @property
    def current_frame_id(self):
        return self._current_id

    def _ensure_frame(self, prepared):
        identity, png = prepared
        key = self._pixel_key(identity)
        frame_id = self._frame_keys.get(key)
        if frame_id is None:
            frame_id = f'f{len(self._rows["frames"]) + 1}'
            self._frame_keys[key] = frame_id
            self._rows['frames'][frame_id] = dict(identity, id=frame_id, seen_count=0, last_transition_id=None)
            self._pixels[frame_id] = {'frame_png': png, 'width': identity['width'], 'height': identity['height']}
        return frame_id

    def start(self, observation: PublicObservation) -> str:
        """Record an initial observation; a new start is not an executed action.

        Reusing this ledger across fresh sessions preserves earlier experience
        while explicitly marking the discontinuity between their observations.
        """
        frame_id = self._ensure_frame(self._prepare(observation))
        self._inspection = None
        self._start_id = f's{len(self._rows["starts"]) + 1}'
        self._rows['starts'][self._start_id] = {'id': self._start_id, 'frame_id': frame_id,
            'after_transition_count': len(self._rows['transitions'])}
        self._rows['frames'][frame_id]['seen_count'] += 1
        self._current_id = frame_id
        self._rows['starts'][self._start_id]['observation_id'] = self._observe(frame_id)
        self.experience = VisualExperience()
        self._reset_repetition()
        return frame_id

    def validate_belief_updates(self, updates):
        """Validate without mutating input or memory; return resolved revisions.

        Status and confidence express the model's view. Evidence references
        establish provenance, never that the claim is true. Omitted evidence
        lists inherit the previous revision; explicit empty lists clear them.
        Keep the original updates for subsequent validation/commit: newly
        allocated IDs in this return value do not exist until commit.
        """
        return self._validate_belief_updates(updates)[0]

    def _check_citations(self, refs, path):
        if not isinstance(refs, list):
            raise EvidenceReferenceError('Evidence references must be an array.',
                path=path, invalid=[refs], available=self._rows['observations'], kind='observations')
        def exists(ref):
            kind = _EVIDENCE_KINDS.get(ref[:1])
            return kind is not None and ref in self._rows[kind]

        invalid = invalid_reference_indices(refs, exists)
        if not invalid:
            return
        # A single wrong field must not invalidate other IDs in the diagnostic.
        bad = [refs[i] for i in invalid]
        kind = next((_EVIDENCE_KINDS[ref[0]] for ref in bad
                     if isinstance(ref, str) and ref[:1] in _EVIDENCE_KINDS), 'observations')
        message = ('Belief evidence must reference existing public frame, observation, transition or decision IDs. '
                   'Use fN/oN/tN/dN here. Belief premises (bN) belong in depends_on.')
        raise EvidenceReferenceError(message, path=path, invalid=bad, indices=invalid,
            available=self._rows[kind], kind=kind)

    def _validate_belief_updates(self, updates):
        """Resolve references and collect host-owned, commit-only format audits."""
        if not isinstance(updates, (list, tuple)):
            raise ValueError('Belief updates must be an array.')
        clean, revised, aliases, allocated = [], set(), {}, {}
        normalizations = {}
        next_belief = len(self._rows['beliefs']) + 1
        for index, update in enumerate(updates):
            if not isinstance(update, dict):
                raise ValueError('Each belief update must be an object.')
            if 'id' not in update:
                allocated[index] = f'b{next_belief}'
                next_belief += 1
            if 'alias' in update:
                alias = update['alias']
                if 'id' in update:
                    raise BeliefAliasError('Use id alone to revise a belief, or alias without id to create one.',
                        index=index, reason='id_alias_conflict')
                if not isinstance(alias, str):
                    raise BeliefAliasError('A new belief alias must be a text name.',
                        index=index, reason='invalid_alias_type')
                if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', alias):
                    if alias.startswith('@'):
                        raise BeliefAliasError('Declare alias as name; use @name only in depends_on references.',
                            index=index, reason='reference_marker_in_declaration')
                    raise BeliefAliasError('Alias must start with a letter and contain 1-64 letters, digits, underscores or hyphens.',
                        index=index, reason='invalid_alias_syntax')
                if alias in aliases:
                    first_index = next(i for i, target in allocated.items() if target == aliases[alias])
                    raise BeliefAliasError('Alias declarations must be unique within this decision; references are ambiguous.',
                        index=index, reason='duplicate_alias', first_index=first_index)
                aliases[alias] = allocated[index]
        for index, update in enumerate(updates):
            if (not isinstance(update, dict) or set(update) - {
                    'id', 'alias', 'claim', 'status', 'support', 'counter', 'confidence', 'kind', 'scope', 'lifetime', 'depends_on'}
                    or not isinstance(update.get('claim'), str) or not update['claim'].strip()
                    or update.get('status') not in ('hypothesis', 'supported', 'contradicted', 'retired')):
                raise ValueError('Each belief requires a claim and an allowed model-authored status.')
            belief_id = update.get('id')
            if 'id' in update:
                if not isinstance(belief_id, str) or belief_id not in self._rows['beliefs']:
                    raise EvidenceReferenceError('Unknown belief id; omit id to create a claim, or retrieve an existing belief to revise.',
                        path=['belief_updates', index, 'id'], invalid=[belief_id], available=self._rows['beliefs'], kind='beliefs')
                if belief_id in revised:
                    raise ValueError('Revise an existing belief ID at most once per decision.')
                revised.add(belief_id)
            row = deepcopy(update)
            previous = self._rows['beliefs'].get(belief_id, {})
            for key, default in (('kind', 'interpretation'), ('scope', ''), ('depends_on', [])):
                row.setdefault(key, deepcopy(previous.get(key, default)))
            if row['kind'] not in ('observation', 'interpretation', 'objective', 'plan', 'question'):
                raise ValueError('Belief kind must be observation, interpretation, objective, plan or question.')
            if not isinstance(row['scope'], str):
                raise ValueError('Belief scope must be text describing where the claim applies.')
            default_lifetime = ('observation' if row['kind'] == 'observation' else
                                'session' if row['kind'] in ('plan', 'question') else 'archive')
            row.setdefault('lifetime', previous.get('lifetime', default_lifetime))
            if row['lifetime'] not in ('observation', 'session', 'archive'):
                raise ValueError('Belief lifetime must be observation, session or archive.')
            if not isinstance(row['depends_on'], list):
                raise ValueError('depends_on must be an array of existing belief IDs or @aliases from this update.')
            resolved = []
            for ref_index, ref in enumerate(row['depends_on']):
                # Only recover the missing alias marker for an exact, unique
                # declaration in this update. Existing IDs win; never guess a
                # future bN ID, old alias, spelling, case or surrounding space.
                if (isinstance(ref, str) and ref in aliases
                        and ref not in self._rows['beliefs']
                        and not re.fullmatch(r'b[0-9]+', ref)):
                    normalizations.setdefault(index, []).append({
                        'source': 'host', 'kind': 'declared_alias_marker',
                        'path': ['belief_updates', index, 'depends_on', ref_index],
                        'original': ref, 'canonical': '@' + ref, 'resolved_id': aliases[ref]})
                    ref = '@' + ref
                target = aliases.get(ref[1:]) if isinstance(ref, str) and ref.startswith('@') else ref
                if (not isinstance(target, str) or target == (belief_id or allocated.get(index))
                        or target not in self._rows['beliefs'] and not (
                            isinstance(ref, str) and ref.startswith('@') and target in aliases.values())):
                    raise EvidenceReferenceError('depends_on requires another existing belief ID or a declared @alias.',
                        path=['belief_updates', index, 'depends_on'], invalid=[ref], indices=[ref_index],
                        available=(list(islice(reversed(self._rows['beliefs']), 16))[::-1]
                                   + ['@' + key for key in islice(reversed(aliases), 16)][::-1]), kind='beliefs')
                resolved.append(target)
            row['depends_on'] = list(dict.fromkeys(resolved))
            for key in ('support', 'counter'):
                refs = row.setdefault(key, deepcopy(self._rows['beliefs'][belief_id][key]) if belief_id else [])
                self._check_citations(refs, ['belief_updates', index, key])
            if 'confidence' in row:
                value = row['confidence']
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('Model confidence must be a finite number from zero to one.')
            clean.append(row)
        graph = {key: row.get('depends_on', []) for key, row in self._rows['beliefs'].items()}
        graph.update({row.get('id', allocated.get(index)): row['depends_on'] for index, row in enumerate(clean)})
        visiting, visited = {}, set()
        def visit(key):
            if key in visiting:
                # Only point at edges introduced explicitly in this proposal.
                # Inherited links and saved edges cannot be silently discarded.
                cycle = list(visiting)[visiting[key]:] + [key]
                successors = dict(zip(cycle, cycle[1:]))
                names = {value: '@' + alias for alias, value in aliases.items()}
                proposed = []
                for i, row in enumerate(clean):
                    source = row.get('id', allocated.get(i))
                    target = successors.get(source)
                    if (target is None or target in self._rows['beliefs'].get(source, {}).get('depends_on', ())
                            or len(updates[i].get('depends_on', ())) != len(row['depends_on'])):
                        continue
                    proposed.append(['belief_updates', i, 'depends_on', row['depends_on'].index(target)])
                detail = {'category': 'dependency_cycle', 'cycle': [names.get(k, k) for k in cycle],
                          'proposed_edges': proposed}
                error = ValueError('Belief dependencies must not contain a cycle. '
                                   + json.dumps(detail, separators=(',', ':')))
                error.diagnostic = detail
                raise error
            if key in visited:
                return
            visiting[key] = len(visiting)
            for ref in graph[key]:
                visit(ref)
            del visiting[key]
            visited.add(key)
        for key in graph:
            visit(key)
        return clean, normalizations

    @staticmethod
    def validate_deferred_memory(value, *, planned_actions=0):
        """Validate an inert rejected-memory receipt, never its proposed claims.

        Contents may be invalid belief/review data: that is why they are held.
        Only the host-owned envelope is accepted here. Nothing in it is indexed
        as a belief, applied as a review, repaired, or scheduled for execution.
        """
        if value is None:
            return None
        if type(planned_actions) is not int or planned_actions < 1:
            raise ValueError('Deferred memory requires an independent action decision.')
        if (not isinstance(value, dict) or set(value) != {
                'status', 'fields', 'proposed', 'diagnostic', 'source_sha256'}
                or value.get('status') != 'uncommitted'
                or not isinstance(value.get('source_sha256'), str)
                or re.fullmatch(r'[a-f0-9]{64}', value['source_sha256']) is None
                or not isinstance(value.get('diagnostic'), dict)):
            raise ValueError('Deferred memory requires a valid uncommitted receipt.')
        proposed, fields = value.get('proposed'), value.get('fields')
        if (not isinstance(proposed, dict) or set(proposed) - {'notes', 'belief_updates', 'outcome_review'}
                or not isinstance(proposed.get('notes'), str)
                or not set(proposed) & {'belief_updates', 'outcome_review'}
                or not isinstance(fields, list) or any(not isinstance(key, str) for key in fields)
                or len(fields) != len(set(fields)) or set(fields) != set(proposed)):
            raise ValueError('Deferred memory may contain only the declared notes and bookkeeping fields.')
        try:
            clean = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError('Deferred memory must contain finite JSON data.') from exc
        if clean != value:
            raise ValueError('Deferred memory must use JSON-native values and string keys.')
        return clean

    def begin_decision(self, notes: str, *, belief_updates=(), prediction=None,
                       outcome_review=None, planned_actions=0, deferred_memory=None) -> str:
        """Atomically store notes and validated belief revisions before execution.

        The caller must validate the entire action/recall decision first. No
        revision or decision row is published if any belief update is invalid.
        """
        if self._current_id is None or not isinstance(notes, str):
            raise ValueError('Start a session and supply textual public decision notes.')
        deferred_memory = self.validate_deferred_memory(deferred_memory, planned_actions=planned_actions)
        if deferred_memory is not None and (belief_updates or outcome_review is not None):
            raise ValueError('Deferred bookkeeping cannot also commit belief updates or an outcome review.')
        updates, normalizations = self._validate_belief_updates(belief_updates)
        prediction, outcome_review = self._validate_prediction_review(
            prediction, outcome_review, planned_actions, updates)
        decision_id = f'd{len(self._rows["decisions"]) + 1}'
        prepared, next_belief = [], len(self._rows['beliefs']) + 1
        revisions = {key: row['revision'] for key, row in self._rows['beliefs'].items()}
        revisions.update({row['id']: revisions[row['id']] + 1 for row in updates if 'id' in row})
        revisions.update({f'b{next_belief + index}': 1
                          for index, _row in enumerate(row for row in updates if 'id' not in row)})
        for update_index, update in enumerate(updates):
            if 'id' in update:
                belief_id = update['id']
                revision = self._rows['beliefs'][belief_id]['revision'] + 1
            else:
                belief_id, revision = f'b{next_belief}', 1
                next_belief += 1
            prepared.append(dict(update, id=belief_id, revision=revision, revision_id=f'{belief_id}:r{revision}',
                source='model', verified=False, authored_in_decision=decision_id, start_id=self._start_id,
                observation_id=self._observation_id,
                dependency_revisions={ref: revisions[ref] for ref in update['depends_on']}))
            if update_index in normalizations:
                prepared[-1]['reference_normalizations'] = normalizations[update_index]
        decision = {'id': decision_id, 'start_id': self._start_id,
            'before_id': self._current_id, 'observation_id': self._observation_id, 'notes': notes, 'source': 'model',
            'notes_timing': 'pre_execution', 'verified': False, 'accepted_actions': 0,
            'first_transition_id': None, 'last_transition_id': None}
        if prepared:
            decision['belief_updates'] = [{key: row[key] for key in ('id', 'revision', 'revision_id')} for row in prepared]
        self._bind_prediction_review(decision, prediction, outcome_review, prepared, planned_actions)
        if deferred_memory is not None:
            decision['deferred_memory'] = deferred_memory
        for row in prepared:
            self._rows['belief_revisions'][row['revision_id']] = row
            terms = self._terms(row['claim'] + ' ' + row['scope'])
            self._search_terms['belief_revisions'][row['revision_id']] = terms
            self._search_terms['beliefs'].pop(row['id'], None)
            self._search_terms['beliefs'][row['id']] = terms
            # Latest beliefs are ordered by their latest model-authored update.
            self._rows['beliefs'].pop(row['id'], None)
            self._rows['beliefs'][row['id']] = row
        self._rows['decisions'][decision_id] = decision
        self._index_prediction_review(decision)
        self._search_terms['decisions'][decision_id] = self._terms(notes)
        self._decision_transitions[decision_id] = []
        self._decision_pixel_counts[decision_id] = {'changed': 0, 'different_from_start': 0}
        return decision_id

    def record_preview(self, decision_id, actions):
        """Keep the proposal recoverable and disjoint from accepted history."""
        decision = self._rows['decisions'].get(decision_id)
        if (not decision or decision['start_id'] != self._start_id or decision['accepted_actions']
                or decision['observation_id'] != self._observation_id or 'hypothetical_actions' in decision
                or 'prediction' in decision or not actions):
            raise ValueError('Preview requires an unused decision at the current observation.')
        preview = self.experience.preview(actions, self._current_id, decision_id)
        decision['hypothetical_actions'] = deepcopy(actions)
        return preview

    def record_transition(self, before: PublicObservation, action: dict, after: PublicObservation,
                          *, decision_id: str) -> str:
        """Record an already accepted operation, never execute or interpret it."""
        decision = self._rows['decisions'].get(decision_id)
        if decision is None or decision['start_id'] != self._start_id:
            raise ValueError('The decision must belong to the current session start.')
        if 'hypothetical_actions' in decision:
            raise ValueError('A preview cannot receive executed actions.')
        if 'prediction_execution' in decision:
            raise ValueError('A finalized prediction execution cannot accept further transitions.')
        if not isinstance(action, dict) or not action:
            raise ValueError('An accepted action must be a nonempty JSON object.')
        try:
            action_key = json.dumps(action, sort_keys=True, separators=(',', ':'), allow_nan=False)
            clean_action = json.loads(action_key)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError('An accepted action must contain finite JSON data.') from exc
        if clean_action != action:
            raise ValueError('An accepted action must contain JSON-native values and string keys.')
        prepared_before, prepared_after = self._prepare(before), self._prepare(after)
        if self._pixel_key(prepared_before[0]) != self._pixel_key(self._rows['frames'][self._current_id]):
            raise ValueError('The before observation must match the last recorded public frame.')
        # All inputs are validated before publishing any new record.
        before_id, after_id = self._current_id, self._ensure_frame(prepared_after)
        transition_id = f't{len(self._rows["transitions"]) + 1}'
        before_occurrence = self._observation_id
        after_occurrence = self._observe(after_id, transition_id=transition_id)
        self._rows['transitions'][transition_id] = {'id': transition_id, 'start_id': self._start_id,
            'decision_id': decision_id, 'before_id': before_id, 'action': clean_action, 'after_id': after_id,
            'before_observation_id': before_occurrence, 'after_observation_id': after_occurrence}
        self._decision_transitions[decision_id].append(transition_id)
        pixel_counts = self._decision_pixel_counts[decision_id]
        pixel_counts['changed'] += before_id != after_id
        pixel_counts['different_from_start'] += after_id != decision['before_id']
        self._last_executed_by_start[self._start_id] = decision_id
        action_id = self._action_keys.get(action_key)
        if action_id is None:
            action_id = f'a{len(self._rows["actions"]) + 1}'
            self._action_keys[action_key] = action_id
            self._rows['actions'][action_id] = {'id': action_id, 'action': clean_action, 'count': 0}
        self._rows['actions'][action_id]['count'] += 1
        decision['accepted_actions'] += 1
        decision['first_transition_id'] = decision['first_transition_id'] or transition_id
        decision['last_transition_id'] = transition_id
        self._rows['frames'][after_id]['seen_count'] += 1
        self._rows['frames'][after_id]['last_transition_id'] = transition_id
        self._current_id = after_id
        self._record_repetition(transition_id, action_id)
        self.experience.observe(self._rows['transitions'][transition_id],
            self._similarities.get(self._pixel_key(prepared_after[0]), ''))
        delta = self.experience.spatial.observe(decision_id, before_id, after_id, self._pixels)
        self.experience.record_effect(transition_id, action_id, delta)
        test = decision.get('prediction', {}).get('measure')
        if test and test.get('each'):
            from .visual_measurements import comparison
            self._rows['transitions'][transition_id]['measurement'] = comparison(
                self._pixels, test, before_id, after_id)
        self._mark_prediction_executed(decision_id)
        return transition_id

    @staticmethod
    def _nonnegative(value, name):
        if type(value) is not int or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer.')

    def _premise_changed(self, key, pinned, *, _memo=None):
        """A new citation for the identical claim is not a new premise.

        Inspect the entire intervening chain, so changing a claim and reverting
        it never hides a conflict. Revision IDs and prediction receipts stay
        exact. New counters, scope changes, withdrawn sources and changes in
        upstream bindings all require review.
        """
        row = self._rows['beliefs'][key]
        if pinned == row['revision']:
            return False
        if (type(pinned) is not int or not 0 < pinned < row['revision']
                or row['status'] != 'supported' or row.get('counter')
                # Conflicts preceding the dependent's binding are historical.
                # Never skip an adverse review of the pinned or a later version.
                or self._last_conflicted_revision.get(key, 0) >= pinned
                or row.get('lifetime') == 'observation'):
            return True
        memo_key = (key, pinned)
        if _memo is not None and memo_key in _memo:
            return _memo[memo_key]
        fields = ('claim', 'status', 'scope', 'kind', 'confidence', 'lifetime',
                  'start_id', 'depends_on', 'dependency_revisions')
        changed = False
        newer = row
        for number in range(row['revision'] - 1, pinned - 1, -1):
            older = self._rows['belief_revisions'].get(f'{key}:r{number}')
            if (not older or older.get('counter') or not older.get('support')
                    or any(older.get(field) != row.get(field) for field in fields)
                    or not set(older['support']).issubset(newer['support'])):
                changed = True
                break
            newer = older
        if _memo is not None:
            _memo[memo_key] = changed
        return changed

    def dependency_review(self, belief_id, *, _memo=None):
        """Mechanical provenance checks, never adjudication of the model's claims."""
        memo = {} if _memo is None else _memo
        if belief_id in memo:
            return deepcopy(memo[belief_id])
        row = self._rows['beliefs'][belief_id]
        reasons = self._prediction_dependency_reasons(belief_id)
        for ref in row.get('depends_on', []):
            premise = self._rows['beliefs'][ref]
            saved = row.get('dependency_revisions', {}).get(ref)
            if not self.applicability(premise)['current']:
                reasons.append({'id': ref, 'premise_scope_expired': True})
            elif (premise['status'] in ('contradicted', 'retired')
                  or self._premise_changed(ref, saved, _memo=memo)):
                reasons.append({'id': ref, 'recorded_revision': saved, 'current_revision': premise['revision'],
                                'current_status': premise['status']})
            elif self.dependency_review(ref, _memo=memo)['needed']:
                reasons.append({'id': ref, 'upstream_dependency_changed': True})
        memo[belief_id] = {'needed': bool(reasons), 'reasons': reasons}
        return deepcopy(memo[belief_id])

    def applicability(self, row):
        """Compare authored lifetime anchors, never decide whether a claim is true."""
        lifetime = row.get('lifetime', 'archive')  # Existing archives retain their original behavior.
        current = (lifetime == 'archive' or lifetime == 'session' and row.get('start_id') == self._start_id
                   or lifetime == 'observation' and row.get('observation_id') == self._observation_id)
        return {'lifetime': lifetime, 'current': current,
                'authored_start_id': row.get('start_id'), 'authored_observation_id': row.get('observation_id')}

    def recent_expired_findings(self, decision_id, *, selected_ids=(), max_chars=None, limit=2):
        """Expose a just-expired write once, without reviving it as working memory.

        The immediately preceding committed decision is the only source. A
        small detached card makes an unintended one-observation lifetime
        visible before the model loses the reference needed to revise it.
        Explicit lifetime, status, revision and session boundaries stay intact.
        """
        self._nonnegative(limit, 'limit')
        if max_chars is not None:
            self._nonnegative(max_chars, 'max_chars')
        decisions = self._rows['decisions']
        if not limit or max_chars == 0 or not decision_id or decision_id != next(reversed(decisions), None):
            return None
        decision = decisions[decision_id]
        if decision['start_id'] != self._start_id or not decision['accepted_actions']:
            return None
        visible = set(selected_ids)
        result = {'source': 'model', 'verified': False, 'status': 'expired_observation_findings',
                  'meaning': 'Archived, not current facts. Reassess before reuse; revise by id with '
                             'lifetime:session only for a finding that should survive observations. '
                             'scope is descriptive text, not lifetime.',
                  'items': []}
        for written in decision.get('belief_updates', ()):
            row = self._rows['beliefs'].get(written['id'])
            if (not row or row['id'] in visible or row['revision_id'] != written['revision_id']
                    or row['authored_in_decision'] != decision_id or row['start_id'] != self._start_id
                    or row['status'] in ('retired', 'contradicted') or row.get('lifetime') != 'observation'
                    or self.applicability(row)['current']):
                continue
            item = {key: deepcopy(row[key]) for key in
                    ('id', 'revision_id', 'claim', 'status', 'kind', 'lifetime', 'scope')}
            item['applicability'] = {'lifetime': 'observation', 'current': False}
            item['read_full'] = {'kind': 'belief_revisions', 'ids': [row['revision_id']], 'limit': 1}
            candidate = dict(result, items=[*result['items'], item])
            if max_chars is not None and len(json.dumps(candidate, ensure_ascii=False, separators=(',', ':'))) > max_chars:
                # Do not shorten a claim and accidentally remove uncertainty.
                continue
            result = candidate
            if len(result['items']) == limit:
                break
        return result if result['items'] else None

    def review_reference_context(self, ids, *, selected_ids=(), offset=0, limit=8):
        """Page review provenance without promoting it into current focus.

        These are status cards, not additional selected claims. Full claim text
        and revision history remain in the ordinary exact-lookup archive.
        """
        self._nonnegative(offset, 'offset')
        if type(limit) is not int or limit < 1:
            raise ValueError('Review reference limit must be a positive page size.')
        rows = self._rows['beliefs']
        if (not isinstance(ids, (list, tuple))
                or any(not isinstance(key, str) or key not in rows for key in ids)):
            raise ValueError('Review references require existing belief IDs.')
        if (not isinstance(selected_ids, (list, tuple))
                or any(not isinstance(key, str) or key not in rows for key in selected_ids)):
            raise ValueError('Selected review references require existing belief IDs.')
        unique = list(dict.fromkeys(ids))
        visible = set(selected_ids)
        pending = [key for key in unique if key not in visible]
        page, memo = pending[offset:offset + limit], {}
        items = []
        for key in page:
            row = rows[key]
            applicable = self.applicability(row)
            items.append({'id': key, 'revision': row['revision'],
                'status': row['status'], 'kind': row['kind'], 'verified': False,
                'applicability': {name: applicable[name] for name in ('lifetime', 'current')},
                'dependency_review_needed': self.dependency_review(key, _memo=memo)['needed'],
                'read_full': {'kind': 'beliefs', 'ids': [key], 'limit': 1}})
        next_offset = offset + len(page) if offset + len(page) < len(pending) else None
        return {'items': items, 'total': len(pending), 'offset': offset, 'limit': limit,
                'omitted': len(pending) - len(page), 'next_offset': next_offset,
                'already_visible_ids': [key for key in unique if key in visible],
                'read_full': {'kind': 'beliefs', 'ids': pending, 'offset': offset, 'limit': limit}
                    if pending else None,
                'next_page': {'kind': 'beliefs', 'ids': pending, 'offset': next_offset, 'limit': limit}
                    if next_offset is not None else None,
                'source': 'automatic_review_provenance; not current focus or verified truth'}

    def working_memory(self, goal, notes='', *, limit=WORKING_MEMORY_DEFAULTS['working_memory_details'],
                       conclusion_limit=WORKING_MEMORY_DEFAULTS['working_memory_conclusions'],
                       referenced_ids=(), review_ids=()):
        """Select a small working set from this archive only, retaining full recall.

        Model-authored current focus precedes lexical matches, not truth scoring.
        Automatic review provenance never consumes explicit-reference slots;
        its unselected IDs remain visible in a separate paged status index.
        Never synthesize conclusions or consult evaluator state or other runs.
        """
        self._nonnegative(limit, 'limit')
        self._nonnegative(conclusion_limit, 'conclusion_limit')
        rows, memo = self._rows['beliefs'], {}
        ignored = {'the', 'a', 'an', 'and', 'or', 'is', 'are', 'to', 'of', 'in', 'on', 'it',
                   'this', 'that', 'with', 'for', 'from', 'my', 'your', 'i', 'we', 'as'}
        goal_terms = self._terms(goal) - ignored
        focus_terms = self._terms(notes) - ignored
        explicit = (set(re.findall(r'\bb[1-9][0-9]*\b', notes)) | set(referenced_ids)) & rows.keys()
        reviews = {key: self.dependency_review(key, _memo=memo) for key in rows}
        ranked = sorted(rows, key=lambda key: (
            key in explicit,
            len(goal_terms & self._search_terms['beliefs'][key]),
            len(focus_terms & self._search_terms['beliefs'][key]),
            int(rows[key]['authored_in_decision'][1:])), reverse=True)
        active = [key for key in ranked if rows[key]['status'] not in ('contradicted', 'retired')
                  and self.applicability(rows[key])['current']]
        selected, reasons = [], {}
        def add(key, reason):
            if key not in reasons and len(selected) < limit:
                selected.append(key)
                reasons[key] = reason
        # References deliberately selected by the model retain first priority,
        # including inactive claims whose status it needs to inspect.
        for key in ranked:
            if key in explicit:
                add(key, 'explicit_reference')
        # Retain one current model-authored anchor per role even when new work
        # uses different words from old notes. A revision refreshes that anchor;
        # recency selects focus, never truth. Old-session archive objectives can
        # still be selected by relevance but are not treated as current focus.
        latest = sorted(active, key=lambda key: int(rows[key]['authored_in_decision'][1:]), reverse=True)
        focus = []
        for kind in ('objective', 'plan', 'observation', 'question'):
            candidates = [key for key in latest if rows[key].get('kind') == kind
                          and rows[key].get('start_id') == self._start_id
                          and (kind != 'observation' or rows[key].get('observation_id') == self._observation_id)]
            if candidates:
                key = candidates[0]
                add(key, 'current_' + kind)
                if key in selected:
                    focus.append(key)
            elif kind != 'observation':
                for key in [key for key in active if rows[key].get('kind') == kind
                            and self._search_terms['beliefs'][key] & (goal_terms | focus_terms)][:1]:
                    add(key, 'relevant_' + kind)
        # Prefer premises of the selected focus over unrelated lexical filler.
        # Scope-expired/contradicted premises remain visible as such; selecting
        # them does not revive them or clear their dependency-review markers.
        pending, visited = list(selected), set()
        while pending and len(selected) < limit:
            key = pending.pop(0)
            if key in visited:
                continue
            visited.add(key)
            for ref in rows[key].get('depends_on', []):
                add(ref, 'selected_claim_dependency')
                if ref in selected and ref not in visited:
                    pending.append(ref)
        # A historical review backlog must not consume the working set merely
        # because it exists. Relevance comes from the current goal/notes.
        for key in [key for key in active if reviews[key]['needed'] and
                    self._search_terms['beliefs'][key] & (goal_terms | focus_terms)][:2]:
            # A keyword appearing in working notes should surface a warning,
            # but cannot by itself establish a live dependency. Deliberate ID
            # references and links from active plans still take priority.
            goal_match = self._search_terms['beliefs'][key] & goal_terms
            # A task label alone can retrieve a warning without making it
            # an active premise. Explicit IDs and actual links take priority.
            if goal_match and goal_match <= {'goal', 'goals', 'task', 'tasks', 'objective', 'objectives'}:
                add(key, 'related_goal_review')
            else:
                add(key, 'relevant_dependency_changed' if goal_match else 'related_note_review')
        # Spare capacity should not promote a different topic's pending review
        # into the active task. Explicit references, focus and linked premises
        # have already been included, even when they use different vocabulary.
        topic = goal_terms | focus_terms
        relevant = {key for key in active if self._search_terms['beliefs'][key] & topic}
        for key in active:
            if len(selected) >= limit:
                break
            if relevant and key not in relevant and reviews[key]['needed']:
                continue
            add(key, 'goal_notes_overlap_or_recency')
        closure = set(selected)
        pending = list(selected)
        while pending:
            for ref in rows[pending.pop()].get('depends_on', []):
                if ref not in closure:
                    closure.add(ref)
                    pending.append(ref)
        needed_ids = [key for key in ranked if key in closure and reviews[key]['needed']]
        backlog = [key for key in ranked if key not in closure and reviews[key]['needed']
                   and rows[key]['status'] not in ('contradicted', 'retired')]
        items = [dict(deepcopy(rows[key]), dependency_review=reviews[key],
                      applicability=self.applicability(rows[key]), selected_because=reasons[key])
                 for key in selected]
        for item in items:
            review = item['dependency_review']
            if len(review['reasons']) > 4:
                # Many failed predictions may cite the same premise. Preserve
                # every receipt in the archive without repeating that history
                # in each prompt; exact belief reads still show all reasons.
                item['dependency_review'] = dict(review, reasons=review['reasons'][-4:],
                    reasons_omitted=len(review['reasons']) - 4,
                    read_full={'kind': 'beliefs', 'ids': [item['id']], 'limit': 1})
        result = {'items': items, 'total': len(rows), 'omitted': len(rows) - len(items),
                'focus_ids': focus,
                'review_needed_ids': needed_ids, 'background_review_count': len(backlog),
                'scope_expired_count': sum(not self.applicability(row)['current'] for row in rows.values()),
                'background_review_lookup': {'kind': 'beliefs', 'limit': 20},
                'selection': SELECTION_DESCRIPTION,
                'source': 'current_public_archive_only'}
        # Reserve no full working slots for background knowledge. A small,
        # detachable index keeps supported conclusions accessible even as
        # newer plans/observations occupy all the detailed slots.
        if limit and conclusion_limit and len(rows) > len(selected):
            index = self._supported_index(rows, active, set(selected), reviews, goal_terms, focus_terms,
                                          conclusion_limit)
            if index:
                result['supported_context'] = index
        if review_ids:
            result['review_references'] = self.review_reference_context(review_ids, selected_ids=selected)
        return result

    def _supported_index(self, rows, active, selected, reviews, goal_terms, focus_terms, limit):
        """Surface verbatim, cited model claims. Never make them verified facts."""
        use_count = {}
        for key in active:
            if reviews[key]['needed']:
                continue
            for ref in rows[key]['depends_on']:
                use_count[ref] = use_count.get(ref, 0) + 1
        terms = self._search_terms['beliefs']
        def priority(key):
            return (len(terms[key] & goal_terms), use_count.get(key, 0),
                    len(terms[key] & focus_terms), int(rows[key]['authored_in_decision'][1:]))
        candidates = [key for key in active if key not in selected
                      and rows[key]['status'] == 'supported' and not reviews[key]['needed']
                      and rows[key]['kind'] in ('observation', 'interpretation')
                      and rows[key]['start_id'] == self._start_id
                      and rows[key]['lifetime'] != 'observation'
                      and rows[key].get('support') and not rows[key].get('counter')
                      and (use_count.get(key) or terms[key] & (goal_terms | focus_terms))]
        seen = {(rows[key]['claim'], rows[key]['scope']) for key in selected}
        items, remaining = [], 400 * limit
        for key in sorted(candidates, key=priority, reverse=True):
            row = rows[key]
            if (row['claim'], row['scope']) in seen:
                continue
            item = {field: row[field] for field in ('id', 'revision_id', 'claim', 'scope', 'kind',
                    'lifetime', 'confidence') if field in row and row[field] != ''}
            cost = len(json.dumps(item, ensure_ascii=False, separators=(',', ':')))
            if cost > remaining:
                continue  # optional background only, never truncate a claim
            items.append(item)
            seen.add((row['claim'], row['scope']))
            remaining -= cost
            if len(items) == limit:
                break
        if items:
            return {'items': items, 'source': 'model', 'status': 'supported', 'verified': False,
                    'read_full': {'kind': 'belief_revisions', 'ids': [i['revision_id'] for i in items],
                                  'limit': min(100, len(items))}}

    def summary(self, *, latest_transitions=0, latest_decisions=0, action_usage_limit=20, latest_beliefs=8):
        self._nonnegative(latest_transitions, 'latest_transitions')
        self._nonnegative(latest_decisions, 'latest_decisions')
        self._nonnegative(action_usage_limit, 'action_usage_limit')
        self._nonnegative(latest_beliefs, 'latest_beliefs')
        action_usage_total = len(self._rows['actions'])
        result = {'counts': {kind: len(rows) for kind, rows in self._rows.items()},
            'current_frame_id': self._current_id, 'current_start_id': self._start_id,
            'current_observation_id': self._observation_id,
            'current_frame': self._rows['frames'].get(self._current_id),
            'action_usage': list(islice(self._rows['actions'].values(), action_usage_limit)),
            'action_usage_total': action_usage_total,
            'action_usage_omitted': max(0, action_usage_total - action_usage_limit)}
        for kind, amount in (('transitions', latest_transitions), ('decisions', latest_decisions),
                             ('beliefs', latest_beliefs)):
            if amount:
                latest = list(islice(reversed(self._rows[kind].values()), amount))
                latest.reverse()
                result['latest_' + kind] = latest
        result['beliefs_omitted'] = max(0, len(self._rows['beliefs']) - latest_beliefs)
        return deepcopy(result)

    def recent_note_records(self, *, limit=12):
        """Bounded committed prose from this start, without copying image metadata.

        Older starts remain explicitly retrievable, not automatic working notes.
        There is no new persistence format; these are detached archive records.
        """
        self._nonnegative(limit, 'limit')
        result = []
        for row in islice(reversed(self._rows['decisions'].values()), limit):
            if row['start_id'] != self._start_id:
                break
            if row.get('deferred_memory'):
                continue
            result.append({key: deepcopy(row[key]) for key in
                ('id', 'start_id', 'source', 'notes', 'notes_timing', 'observation_id') if key in row})
        return result

    def reference_catalog(self):
        """Detached IDs accepted by reference validators, without record content.

        Include all retained public records in this caller-owned ledger, not
        just the bounded recent-context selection. Earlier starts remain valid
        references exactly as they do in validation; no external archive is read.
        Uncommitted aliases and unexecuted predictions are never listed.
        """
        return {'belief_ids': list(self._rows['beliefs']),
                'reviewable_decision_ids': self._reviewable_decision_ids()}

    @property
    def inspection_names(self):
        return self._inspection.names() if self._inspection is not None else []

    def _inspector(self):
        if self._inspection is None:
            from .visual_inspection import VisualInspection
            self._inspection = VisualInspection()
        return self._inspection

    def validate_recall(self, request):
        """Preflight only. A rejected decision may never save a recipe."""
        if request.get('kind') == 'inspect' and request.get('operation') == 'replay':
            from .visual_measurements import replay
            replay(self._pixels, self._rows['transitions'], request, validate_only=True)
        elif request.get('kind') == 'inspect':
            self._inspector().validate(self._pixels, **request)
        else:
            self.lookup(**request)

    def commit_inspection(self, request):
        if request and request.get('kind') == 'inspect' and 'save_as' in request:
            self._inspector().commit(self._pixels, **request)

    def lookup(self, kind='transitions', **options):
        if kind == 'inspect':
            if options.get('operation') == 'replay':
                from .visual_measurements import replay
                return replay(self._pixels, self._rows['transitions'], dict(options, kind=kind))
            return self._inspector().lookup(self._pixels, kind=kind, **options)
        return self._lookup_records(kind, **options)

    def _lookup_records(self, kind, *, offset=0, limit=20, ids=None, include_pixels=False,
               image_ids=None, image_offset=0, image_limit=2, query=None):
        """Page records, or retrieve caller-selected IDs in the requested order.

        No records are evicted when a page ends. PNGs are opt-in and available
        only for frames; callers can also request an individual get_frame().
        Optional query searches saved claims/notes by literal casefolded words;
        ranking is retrieval convenience, never host verification of a claim.
        """
        if kind not in self._rows and kind != 'bundles':
            raise ValueError('Unknown visual evidence record kind.')
        self._nonnegative(offset, 'offset')
        if type(limit) is not int or limit < 1:
            raise ValueError('limit must be a positive page size.')
        if type(include_pixels) is not bool or (include_pixels and kind != 'frames'):
            raise ValueError('Pixels are available only through explicit frame retrieval.')
        if query is not None:
            if (kind not in self._search_terms or ids is not None or not isinstance(query, str)
                    or not self._terms(query)):
                raise ValueError('Query requires words and kind beliefs, belief_revisions or decisions, without ids.')
        if kind == 'bundles':
            return self._bundle(ids, offset=offset, limit=limit, image_ids=image_ids,
                                image_offset=image_offset, image_limit=image_limit)
        if image_ids is not None or image_offset != 0 or image_limit != 2:
            raise ValueError('Image selection fields belong to an evidence bundle. '
                             'For kind:frames, select frame IDs with ids and page them with offset/limit; '
                             'omit image_ids, image_offset and image_limit. These fields apply only to kind:bundles.')
        rows = self._rows[kind]
        if query is not None:
            terms = self._terms(query)
            ranked = []
            for order, (key, words) in enumerate(self._search_terms[kind].items()):
                matched = len(terms & words)
                if not matched:
                    continue
                row = rows[key]
                current = self._rows['beliefs'].get(row.get('id'))
                active = (current is not None and current['revision'] == row['revision']
                          and current['status'] not in ('contradicted', 'retired'))
                ranked.append((matched, active, order, key))
            ranked.sort(reverse=True)
            total = len(ranked)
            selected = [row[-1] for row in ranked[offset:offset + limit]]
        elif ids is not None:
            indices = invalid_reference_indices(ids, rows.__contains__) if isinstance(ids, (list, tuple)) else None
            if indices is None or indices:
                invalid = [ids[i] for i in indices] if indices else [ids]
                raise EvidenceReferenceError('Requested evidence IDs must exist in the selected record kind.',
                    path=['recall', 'ids'], invalid=invalid, available=rows, kind=kind, indices=indices)
            total = len(ids)
            selected = ids[offset:offset + limit]
        else:
            total = len(rows)
            selected = list(islice(rows, offset, offset + limit))
        items = [deepcopy(rows[key]) for key in selected]
        if kind == 'beliefs':
            for row in items:
                row['dependency_review'] = self.dependency_review(row['id'])
                row['applicability'] = self.applicability(row)
        if kind == 'belief_revisions':
            for row in items:
                current = self._rows['beliefs'][row['id']]
                row.update(current_revision=current['revision'], current_status=current['status'],
                           superseded=row['revision'] != current['revision'])
        if include_pixels:
            for key, row in zip(selected, items):
                row['observation'] = self.get_frame(key)
        end = offset + len(selected)
        return {'kind': kind, 'offset': offset, 'total': total,
            **({'query': query, 'ranking': 'word_matches,current_active_revision,recency'} if query is not None else {}),
            'next_offset': end if end < total else None, 'items': items}

    def linked_text(self, beliefs, *, visible_ids=(), max_chars=LIMIT_SPECS['automatic_result_chars'].default, compact=False):
        """Dereference model-selected belief citations without another model turn.

        Only original public records are supplied. Whole records fit a prompt
        allowance; omitted IDs remain explicitly retrievable. This never reads
        pixels, evaluates a claim or chooses a task-specific interpretation.
        """
        if max_chars is not None:
            self._nonnegative(max_chars, 'max_chars')
        if type(compact) is not bool:
            raise ValueError('compact must be boolean.')
        if compact:
            # Model-selected focus comes first. Give each claim a chance to
            # show both sides before spending the page on any long source list.
            streams = [belief.get(field, ()) for belief in beliefs for field in ('counter', 'support')
                       if belief.get(field)]
            requested = dict.fromkeys(ref for group in zip_longest(*streams) for ref in group if ref is not None)
        else:
            requested = dict.fromkeys(ref for belief in beliefs
                for field in ('support', 'counter') for ref in belief.get(field, []))
        visible = set(visible_ids)
        records, omitted, present, used = [], [], [], 0
        for ref in requested:
            if ref in visible:
                present.append(ref)
                continue
            kind = next((kind for kind in ('frames', 'transitions', 'decisions', 'observations')
                         if ref in self._rows[kind]), None)
            if kind is None:
                raise ValueError('Belief citations must reference public evidence records.')
            original = self._rows[kind][ref]
            item = {'kind': kind, 'record': original}
            # A belief already states the saved conclusion. Repeating its full
            # author's notes at every checkpoint adds tokens without new data.
            # Keep original records intact and provide exact, revision-safe reads.
            omitted_fields = [key for key in ('notes', 'prediction', 'outcome_review') if original.get(key)]
            if compact and kind == 'decisions' and omitted_fields:
                item = {'kind': kind, 'record': {key: value for key, value in original.items()
                                               if key not in omitted_fields},
                    'omitted_fields': omitted_fields, 'notes_characters': len(original.get('notes', '')),
                    'sha256': hashlib.sha256(json.dumps(original, sort_keys=True, ensure_ascii=False,
                        separators=(',', ':')).encode('utf8')).hexdigest(),
                    'read_full': {'kind': kind, 'ids': [ref], 'limit': 1}}
            size = len(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
            if max_chars is not None and used + size > max_chars:
                omitted.append(ref)
                continue
            records.append(deepcopy(item))
            used += size
        return {'records': records, 'already_visible_ids': present, 'omitted_ids': omitted,
                'text_characters': used,
                'compact': compact,
                'meaning': (COMPACT_RECEIPT_DESCRIPTION if compact else
                            'Original public evidence, not verified claims. Frame metadata contains no image interpretation.')}

    def _bundle(self, ids, *, offset, limit, image_ids, image_offset, image_limit):
        """Join selected public records, paging transitions and images separately."""
        if (not isinstance(ids, (list, tuple)) or not ids or any(not isinstance(key, str)
                or key not in self._rows['decisions'] and key not in self._rows['transitions'] for key in ids)):
            raise ValueError('Bundles require existing decision or transition IDs.')
        self._nonnegative(image_offset, 'image_offset')
        self._nonnegative(image_limit, 'image_limit')
        selected_decisions = list(dict.fromkeys(key for key in ids if key in self._rows['decisions']))
        selected_transitions = set(key for key in ids if key in self._rows['transitions'])
        streams = [iter(self._decision_transitions[key]) for key in selected_decisions]
        streams.append(iter(sorted(selected_transitions, key=lambda key: int(key[1:]))))
        page_ids, total, previous = [], 0, None
        for key in heapq.merge(*streams, key=lambda key: int(key[1:])):
            if key == previous:
                continue
            previous = key
            if offset <= total < offset + limit:
                page_ids.append(key)
            total += 1
        items = [deepcopy(self._rows['transitions'][key]) for key in page_ids]
        decision_ids = list(dict.fromkeys(row['decision_id'] for row in items))
        # A read-only decision still has public notes and a source observation.
        # Expose those requested sources on the first transition page only.
        if offset == 0:
            decision_ids += [key for key in selected_decisions
                             if not self._decision_transitions[key] and key not in decision_ids]
        decisions = [deepcopy(self._rows['decisions'][key]) for key in decision_ids]
        frame_ids = list(dict.fromkeys(key for row in items for key in (row['before_id'], row['after_id'])))
        frame_ids += [row['before_id'] for row in decisions if row['before_id'] not in frame_ids]
        # Preserve order while deduplicating frames shared by read-only decisions.
        frame_ids = list(dict.fromkeys(frame_ids))
        if image_ids is not None:
            if not isinstance(image_ids, (list, tuple)):
                raise ValueError('Bundle image_ids must be a list of related frame ID strings, or omitted.')
            invalid = [key for key in image_ids if not isinstance(key, str) or key not in frame_ids]
            if invalid:
                # This is public archive metadata, not a suggested game action
                # or image interpretation. Bound diagnostics only; retrieval
                # pages and stored evidence retain their existing limits.
                shown_invalid = [key for key in invalid if isinstance(key, str)
                                 and re.fullmatch(r'f[1-9][0-9]{0,18}', key)][:16]
                details = {'kind': 'bundle_image_selection', 'offset': offset, 'limit': limit,
                    'category': 'retrieval_page_mismatch', 'path': ['recall', 'image_ids'],
                    'total_transitions': total,
                    'next_offset': offset + len(items) if offset + len(items) < total else None,
                    'available_frame_ids': frame_ids[:32],
                    'available_frame_ids_omitted': max(0, len(frame_ids) - 32),
                    'invalid_image_ids': shown_invalid,
                    'invalid_image_id_values_omitted': len(invalid) - len(shown_invalid)}
                # Offer an exact read of caller-selected, already existing IDs.
                # This is an alternative request, never an automatic action,
                # invented ID or silent expansion of the requested evidence.
                if (image_limit > 0 and 0 < len(image_ids) <= 16
                        and all(isinstance(key, str) and key in self._rows['frames'] for key in image_ids)):
                    details['suggested_recall'] = {'kind': 'frames', 'ids': list(dict.fromkeys(image_ids)),
                        'offset': image_offset, 'limit': min(image_limit, 100)}
                error = ValueError('Bundle image IDs must belong to the delivered transition/decision page. '
                    'offset/limit page transitions, not source decision IDs. Select frames from that page, '
                    'choose another record page, or omit image_ids. For direct known-frame retrieval use '
                    'kind:frames with ids and offset/limit, without image_* fields. '
                    + json.dumps(details, ensure_ascii=False, separators=(',', ':')))
                error.diagnostic = details
                raise error
            image_candidates = list(dict.fromkeys(image_ids))
        else:
            endpoints = [items[0]['before_id'], items[-1]['after_id']] if items else []
            image_candidates = list(dict.fromkeys(endpoints + frame_ids))
        chosen_images = image_candidates[image_offset:image_offset + image_limit]
        image_end, end = image_offset + len(chosen_images), offset + len(items)
        return {'kind': 'bundles', 'source_ids': list(ids), 'offset': offset, 'total': total,
            'next_offset': end if end < total else None, 'transition_order': 'recorded',
            'items': items, 'decisions': decisions, 'frame_ids': frame_ids,
            'images': {'ids': chosen_images, 'offset': image_offset, 'total': len(image_candidates),
                'next_offset': image_end if image_end < len(image_candidates) else None,
                'candidate_ids': image_candidates, 'explicit_selection': image_ids is not None,
                'selection_order': 'caller-selected order' if image_ids is not None else
                    'page first-before, page last-after, then other associated frames; duplicate IDs removed'}}

    def spatial_feedback(self):
        """Latest accepted batch's pixel changes, isolated by the current observation scope."""
        return self.experience.spatial.feedback(self._pixels)

    def last_batch_feedback(self, decision_id=None, *, transition_limit=20):
        """Literal pixel comparisons; equal endpoints do not imply unchanged steps."""
        if type(transition_limit) is not int or transition_limit < 1:
            raise ValueError('transition_limit must be a positive page size.')
        if decision_id is None:
            decision_id = self._last_executed_by_start.get(self._start_id)
            if decision_id is None:
                return None
        if not isinstance(decision_id, str) or decision_id not in self._rows['decisions']:
            raise ValueError('Unknown decision ID for batch feedback.')
        keys = self._decision_transitions[decision_id]
        if not keys:
            return None
        first, final = self._rows['transitions'][keys[0]], self._rows['transitions'][keys[-1]]
        before_id, after_id = first['before_id'], final['after_id']
        counts = self._decision_pixel_counts[decision_id]
        return {'decision_id': decision_id, 'start_id': first['start_id'],
            'before_id': before_id, 'after_id': after_id, 'transition_count': len(keys),
            'before_observation_id': first['before_observation_id'],
            'after_observation_id': final['after_observation_id'],
            'endpoint_pixels_equal': before_id == after_id,
            'any_step_pixels_changed': bool(counts['changed']),
            'changed_transition_count': counts['changed'],
            'unchanged_transition_count': len(keys) - counts['changed'],
            'any_intermediate_pixels_differ_from_start': counts['different_from_start'] - (after_id != before_id) > 0,
            'transition_ids': keys[:transition_limit],
            'next_offset': transition_limit if len(keys) > transition_limit else None,
            'recall': {'kind':'bundles', 'ids':[decision_id], 'offset':0, 'limit':transition_limit},
            'meaning': 'Decoded pixel equality only; no motion, blockage, success or other world-state inference.'}

    def get_frame(self, frame_id: str) -> PublicObservation:
        if not isinstance(frame_id, str) or frame_id not in self._pixels:
            raise ValueError('Unknown visual evidence frame ID.')
        return deepcopy(self._pixels[frame_id])
