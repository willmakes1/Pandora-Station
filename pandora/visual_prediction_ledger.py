"""Model-authored prediction provenance over public visual evidence only."""
from copy import deepcopy
from itertools import islice
import re

from .limits_policy import WorkingMemoryBudget


def prediction_mismatch(receipt):
    return (receipt.get('pixel_comparison', {}).get('matched') is False
            or receipt.get('measurement_comparison', {}).get('result') == 'mismatch')


def _pixel_comparison_view(comparison):
    """Annotate a detached receipt, including old records, without judging prose.

    ``matched`` checks only the authored pixels_changed boolean. The expected
    effect and its relevance to the goal remain model claims, even when that
    low-level check agrees. Stored receipts and conflict gates stay unchanged.
    """
    return dict(deepcopy(comparison), scope='endpoint_pixel_change_only',
                meaning='Only whether endpoint pixels changed as predicted; not confirmation '
                        'of the expected effect or progress toward the goal.')


class VisualPredictionLedgerMixin:
    def _init_predictions(self):
        self._prediction_decision_ids = []
        self._prediction_reviews = {}
        self._prediction_adverse_reviews = {}
        self._prediction_adverse_by_start = {}
        self._prediction_review_beliefs = {}
        self._last_conflicted_revision = {}
        self._unreviewed_predictions_by_start = {}

    def _has_executed_prediction(self, decision_id):
        target = self._rows['decisions'].get(decision_id) if isinstance(decision_id, str) else None
        return target is not None and 'prediction' in target and bool(target['accepted_actions'])

    def _reviewable_decision_ids(self):
        return [key for key in self._prediction_decision_ids if self._has_executed_prediction(key)]

    def _mark_prediction_executed(self, decision_id):
        if self._has_executed_prediction(decision_id) and not self._prediction_reviews.get(decision_id):
            decision = self._rows['decisions'][decision_id]
            self._unreviewed_predictions_by_start.setdefault(decision['start_id'], {})[decision_id] = None

    def unreviewed_prediction_summary(self, *, limit=4):
        """Keep compact reminders after later actions, without inventing outcomes."""
        if type(limit) is not int or limit < 1:
            raise ValueError('limit must be a positive integer.')
        pending = self._unreviewed_predictions_by_start.get(self._start_id, {})
        ids = list(islice(pending, limit))
        return {'count': len(pending), 'decision_ids': ids, 'omitted': len(pending) - len(ids),
            'lookup': {'kind': 'decisions', 'ids': ids, 'limit': len(ids)} if ids else None,
            'source': 'current_start_public_archive',
            'meaning': 'Executed predictions with no model-authored outcome review. '
                       'No outcome or obligation to change actions is inferred.'}

    def validate_prediction_review(self, *, belief_updates=(), prediction=None,
                                   outcome_review=None, planned_actions=0):
        """Validate references and shapes without publishing any memory.

        Keep the original inputs for commit: aliases in this detached result
        can refer to beliefs that do not exist until the decision is saved.
        """
        if self._current_id is None:
            raise ValueError('Start a session before validating a prediction or outcome review.')
        updates = self._validate_belief_updates(belief_updates)[0]
        prediction, review = self._validate_prediction_review(
            prediction, outcome_review, planned_actions, updates)
        return {'prediction': prediction, 'outcome_review': review}

    def _validate_prediction_review(self, prediction, outcome_review, planned_actions, updates):
        from .visual_evidence import EvidenceReferenceError

        self._nonnegative(planned_actions, 'planned_actions')
        clean_prediction, clean_review = None, None
        if prediction is not None:
            if planned_actions == 0:
                raise ValueError('A prediction requires at least one planned action.')
            if (not isinstance(prediction, dict) or set(prediction) - {'expected', 'depends_on', 'pixels_changed', 'measure'}
                    or not isinstance(prediction.get('expected'), str) or not prediction['expected'].strip()
                    or not isinstance(prediction.get('depends_on', []), list)):
                raise ValueError('A prediction needs nonempty expected text and optional belief depends_on references.')
            if 'pixels_changed' in prediction and type(prediction['pixels_changed']) is not bool:
                raise ValueError('Prediction pixels_changed must be a boolean when present.')
            aliases, next_belief = {}, len(self._rows['beliefs']) + 1
            for update in updates:
                if 'id' not in update:
                    if 'alias' in update:
                        aliases[update['alias']] = f'b{next_belief}'
                    next_belief += 1
            clean_prediction = {'expected': prediction['expected'], 'depends_on': []}
            if 'pixels_changed' in prediction:
                clean_prediction['pixels_changed'] = prediction['pixels_changed']
            if 'measure' in prediction:
                from .visual_measurements import validate_measure
                validate_measure(prediction['measure'])
                clean_prediction['measure'] = deepcopy(prediction['measure'])
            normalizations = []
            for index, original in enumerate(prediction.get('depends_on', [])):
                ref = original
                # Match belief-update normalization exactly. Existing IDs win;
                # undeclared aliases, future bN IDs, case and whitespace never do.
                if (isinstance(ref, str) and ref in aliases and ref not in self._rows['beliefs']
                        and not re.fullmatch(r'b[0-9]+', ref)):
                    ref = '@' + ref
                    normalizations.append({'source': 'host', 'kind': 'declared_alias_marker',
                        'path': ['prediction', 'depends_on', index], 'original': original,
                        'canonical': ref, 'resolved_id': aliases[original]})
                target = aliases.get(ref[1:]) if isinstance(ref, str) and ref.startswith('@') else ref
                if (not isinstance(target, str) or target not in self._rows['beliefs'] and not (
                        isinstance(ref, str) and ref.startswith('@') and target in aliases.values())):
                    raise EvidenceReferenceError('Prediction depends_on requires an existing belief ID or declared @alias.',
                        path=['prediction', 'depends_on', index], invalid=[original],
                        available=list(self._rows['beliefs']) + ['@' + key for key in aliases], kind='beliefs')
                if target not in clean_prediction['depends_on']:
                    clean_prediction['depends_on'].append(target)
            if normalizations:
                clean_prediction['reference_normalizations'] = normalizations
        if outcome_review is not None:
            if (not isinstance(outcome_review, dict) or set(outcome_review) - {
                    'decision_id', 'outcome', 'observed', 'alternative', 'next_check'}
                    or outcome_review.get('outcome') not in ('matched', 'mismatched', 'uncertain')
                    or not isinstance(outcome_review.get('observed'), str) or not outcome_review['observed'].strip()
                    or any(outcome_review.get(key) is not None and not isinstance(outcome_review[key], str)
                           for key in ('alternative', 'next_check'))):
                raise ValueError('An outcome review needs decision_id, matched/mismatched/uncertain outcome and nonempty observed text.')
            target_id = outcome_review.get('decision_id')
            if not self._has_executed_prediction(target_id):
                available = self._reviewable_decision_ids()
                raise EvidenceReferenceError('An outcome review must reference a prior decision with an executed prediction.',
                    path=['outcome_review', 'decision_id'], invalid=[target_id], available=available, kind='decisions')
            clean_review = deepcopy(outcome_review)
            # Optional null text means no explanation/test was supplied. Keep
            # the caller's public response intact and omit only these fields
            # from stored memory; required text and all other types stay strict.
            for key in ('alternative', 'next_check'):
                if clean_review.get(key) is None:
                    clean_review.pop(key, None)
        return clean_prediction, clean_review

    def _bind_prediction_review(self, decision, prediction, review, prepared, planned_actions):
        if prediction is not None:
            decision['planned_actions'] = planned_actions
            beliefs = dict(self._rows['beliefs'])
            beliefs.update({row['id']: row for row in prepared})
            # Bind the full declared premise chain to this prediction's time.
            # Neither a later revision nor a new graph edge rewrites that chain.
            pending, revisions = list(reversed(prediction['depends_on'])), {}
            while pending:
                key = pending.pop()
                if key in revisions:
                    continue
                revisions[key] = beliefs[key]['revision']
                pending.extend(reversed(beliefs[key].get('depends_on', [])))
            decision['prediction'] = dict(prediction, id=decision['id'] + ':prediction',
                dependency_revisions=revisions,
                dependency_revision_ids={key: f'{key}:r{value}' for key, value in revisions.items()},
                dependency_evidence={key: {field: deepcopy(beliefs[key][field])
                    for field in ('revision_id', 'support', 'counter')} for key in revisions},
                source='model', verified=False, authored_in_decision=decision['id'],
                start_id=self._start_id, observation_id=self._observation_id,
                before_id=self._current_id, planned_actions=planned_actions)
        if review is not None:
            target = self._rows['decisions'][review['decision_id']]
            decision['outcome_review'] = dict(review, prediction_id=target['prediction']['id'],
                source='model', verified=False, authored_in_decision=decision['id'],
                start_id=self._start_id, observation_id=self._observation_id, frame_id=self._current_id)

    def _index_prediction_review(self, decision):
        if 'prediction' in decision:
            self._prediction_decision_ids.append(decision['id'])
        review = decision.get('outcome_review')
        if review is None:
            return
        target_id = review['decision_id']
        target_start = self._rows['decisions'][target_id]['start_id']
        self._unreviewed_predictions_by_start.get(target_start, {}).pop(target_id, None)
        self._prediction_reviews.setdefault(target_id, []).append(decision['id'])
        if review['outcome'] in ('mismatched', 'uncertain'):
            self._prediction_adverse_reviews[target_id] = decision['id']
            self._index_prediction_conflict(target_id)

    def _index_prediction_conflict(self, target_id):
        target = self._rows['decisions'][target_id]
        self._prediction_adverse_by_start.setdefault(target['start_id'], set()).add(target_id)
        # A host pixel comparison can flag premises without authoring a review.
        review_id = self._prediction_adverse_reviews.get(target_id)
        for key, revision in target['prediction']['dependency_revisions'].items():
            self._prediction_review_beliefs.setdefault(key, {})[target_id] = review_id
            # A late assessment of an older decision cannot supersede a
            # conflict on a newer revision. Keep all receipts for recall.
            self._last_conflicted_revision[key] = max(revision, self._last_conflicted_revision.get(key, 0))

    def finish_prediction(self, decision_id, execution):
        """Bind the host's accepted prefix receipt; never interpret an outcome."""
        decision = self._rows['decisions'].get(decision_id) if isinstance(decision_id, str) else None
        if decision is None:
            raise ValueError('Unknown decision ID for prediction execution.')
        if 'prediction' not in decision:
            return None
        if (not isinstance(execution, dict) or set(execution) - {
                'status', 'planned', 'completed', 'next_index', 'remaining_actions', 'reason'}
                or execution.get('status') not in ('completed', 'checkpoint', 'interrupted', 'error', 'uncertain')
                or any(type(execution.get(key)) is not int or execution[key] < 0
                       for key in ('planned', 'completed', 'next_index'))):
            raise ValueError('Prediction execution requires a public host status and accepted-prefix counts.')
        planned, completed = execution['planned'], execution['completed']
        if (planned != decision['planned_actions'] or completed != decision['accepted_actions']
                or completed > planned or execution['next_index'] != completed
                or execution['status'] == 'completed' and completed != planned
                or 'remaining_actions' in execution and (not isinstance(execution['remaining_actions'], list)
                    or len(execution['remaining_actions']) != planned - completed
                    or any(not isinstance(action, dict) for action in execution['remaining_actions']))
                or 'reason' in execution and not isinstance(execution['reason'], str)):
            raise ValueError('Prediction execution counts must match its recorded accepted action prefix and plan.')
        last = self._rows['transitions'].get(decision['last_transition_id'])
        receipt = {key: execution[key] for key in ('status', 'planned', 'completed', 'next_index')}
        receipt.update(source='host', before_id=decision['before_id'],
            after_id=last['after_id'] if last else decision['before_id'],
            before_observation_id=decision['observation_id'],
            after_observation_id=last['after_observation_id'] if last else decision['observation_id'])
        prediction = decision['prediction']
        if receipt['status'] == 'completed' and 'pixels_changed' in prediction:
            # Frame IDs are interned by dimensions and decoded RGBA identity.
            # Endpoints can agree even when intermediate frames differ.
            observed = receipt['before_id'] != receipt['after_id']
            expected = prediction['pixels_changed']
            receipt['pixel_comparison'] = {'source': 'host', 'expected_changed': expected,
                'observed_changed': observed, 'matched': expected == observed}
        if 'measure' in prediction:
            from .visual_measurements import measurement_receipt
            receipt['measurement_comparison'] = measurement_receipt(
                self._pixels, prediction['measure'], receipt, self._rows['transitions'],
                self._decision_transitions[decision_id])
        previous = decision.get('prediction_execution')
        if previous is not None and previous != receipt:
            raise ValueError('A finalized prediction execution receipt cannot be rewritten.')
        decision['prediction_execution'] = receipt
        if prediction['dependency_revisions'] and prediction_mismatch(receipt):
            self._index_prediction_conflict(decision_id)
        return deepcopy(receipt)

    def _prediction_dependency_reasons(self, belief_id):
        belief = self._rows['beliefs'][belief_id]
        if self._last_conflicted_revision.get(belief_id, 0) < belief['revision']:
            return []
        reasons = []
        for target_id, review_id in self._prediction_review_beliefs.get(belief_id, {}).items():
            target = self._rows['decisions'][target_id]
            prediction = target['prediction']
            recorded = prediction['dependency_revisions'][belief_id]
            if belief['revision'] != recorded:
                continue
            reason = {'prediction_id': prediction['id'], 'decision_id': target_id,
                      'recorded_revision': recorded, 'current_revision': belief['revision']}
            if review_id is not None:
                review = self._rows['decisions'][review_id]['outcome_review']
                reason.update(review_decision_id=review_id, outcome=review['outcome'])
            receipt = target.get('prediction_execution', {})
            mismatch = prediction_mismatch(receipt) and self.applicability(belief)['current']
            if mismatch and receipt.get('pixel_comparison', {}).get('matched') is False:
                reason['pixel_comparison'] = _pixel_comparison_view(receipt['pixel_comparison'])
            if mismatch and receipt.get('measurement_comparison', {}).get('result') == 'mismatch':
                reason['measurement_comparison'] = deepcopy(receipt['measurement_comparison'])
            if review_id is not None or mismatch:
                reasons.append(reason)
        return reasons

    @staticmethod
    def _compact_prediction_text(value):
        return value if len(value) <= 600 else value[:599] + '\u2026'

    def _prediction_candidates(self):
        """Collect unresolved receipts before applying any display limit."""
        candidates = []
        eligible = set(self._prediction_adverse_by_start.get(self._start_id, ()))
        last_executed = self._last_executed_by_start.get(self._start_id)
        if last_executed is not None and 'prediction' in self._rows['decisions'][last_executed]:
            eligible.add(last_executed)
        for decision_id in sorted(eligible,
                key=lambda key: int(self._prediction_adverse_reviews.get(key, key)[1:]), reverse=True):
            decision = self._rows['decisions'][decision_id]
            if decision['start_id'] != self._start_id or not decision['accepted_actions']:
                continue
            prediction = decision['prediction']
            last = self._rows['transitions'][decision['last_transition_id']]
            review_ids = self._prediction_reviews.get(decision_id, [])
            adverse_id = self._prediction_adverse_reviews.get(decision_id)
            unresolved = []
            if adverse_id is not None or prediction_mismatch(decision.get('prediction_execution', {})):
                unresolved = [key for key, revision in prediction['dependency_revisions'].items()
                              if self._rows['beliefs'][key]['revision'] == revision
                              and self.applicability(self._rows['beliefs'][key])['current']]
            unlinked_adverse = (adverse_id is not None and not prediction['dependency_revisions']
                and self._rows['decisions'][review_ids[-1]]['outcome_review']['outcome'] != 'matched')
            pending = not review_ids and last['after_observation_id'] == self._observation_id
            if pending or unresolved or unlinked_adverse:
                # An explicit assessment can agree with the text expectation
                # even when different endpoint pixels were predicted.
                review_id = adverse_id or (review_ids[-1] if review_ids else None)
                candidates.append((decision, last, unresolved, review_id, pending))
        return candidates

    def decision_memory(self, goal, notes='', *, referenced_ids=(), budget=WorkingMemoryBudget()):
        """Choose focus first, then join only relevant prediction provenance.

        The scope is local scheduling metadata. All receipts remain available
        through prediction_context and by exact ID. A pending prediction is a
        request to compare evidence, not evidence of a discrepancy.
        """
        referenced_ids = tuple(referenced_ids)
        memory = self.working_memory(goal, notes, referenced_ids=referenced_ids,
                                     limit=budget.details, conclusion_limit=budget.conclusions)
        beliefs = self._rows['beliefs']
        roots = set(memory['focus_ids']) | (set(referenced_ids) & beliefs.keys())
        roots.update(set(re.findall(r'\bb[1-9][0-9]*\b', notes)) & beliefs.keys())
        for row in memory['items']:
            if row['selected_because'] in ('explicit_reference', 'relevant_objective',
                                          'relevant_plan', 'relevant_question', 'relevant_dependency_changed'):
                roots.add(row['id'])
        candidates = self._prediction_candidates()
        now, related, background = [], [], []
        blockers, pending = set(), False
        direct = set(roots)
        # Inspect all pinned premises of the current operation, even beyond
        # the short list shown in the model's packet.
        for candidate in candidates:
            decision, last, unresolved, _, waiting = candidate
            if last['after_observation_id'] != self._observation_id:
                continue
            now.append(candidate)
            pending |= waiting
            receipt = decision.get('prediction_execution') or {}
            if not waiting or unresolved:
                blockers.add('unresolved_prediction')
            if receipt.get('status') != 'completed':
                blockers.add('incomplete_execution')
            if prediction_mismatch(receipt):
                blockers.add('prediction_mismatch')
            if receipt.get('measurement_comparison', {}).get('result') == 'inconclusive':
                blockers.add('measurement_inconclusive')
            if waiting:
                # depends_on is the authored list. dependency_revisions also
                # pins its entire ancestry for validation, not for priority.
                direct.update(decision['prediction']['depends_on'])
                for key, revision in decision['prediction']['dependency_revisions'].items():
                    if beliefs[key]['revision'] != revision or beliefs[key]['status'] in ('contradicted', 'retired'):
                        blockers.add('changed_prediction_premise')
                    elif self.applicability(beliefs[key])['current']:
                        roots.add(key)
        # Recency filler and automatic review references cannot promote
        # themselves into the active premise graph.
        active, checked = set(), {}
        origins = set()
        queue = list(roots)
        while queue:
            key = queue.pop()
            if key in active:
                continue
            active.add(key)
            row = beliefs[key]
            if row['status'] in ('contradicted', 'retired') or not self.applicability(row)['current']:
                continue
            for ref in row.get('depends_on', ()):
                revision = row.get('dependency_revisions', {}).get(ref)
                premise = beliefs[ref]
                if premise['status'] in ('contradicted', 'retired'):
                    blockers.add('inactive_dependency')
                elif not self.applicability(premise)['current']:
                    blockers.add('expired_dependency')
                elif self._premise_changed(ref, revision, _memo=checked):
                    blockers.add('revised_dependency')
                else:
                    queue.append(ref)
                    continue
                origins.add(key)
        for candidate in candidates:
            if candidate[1]['after_observation_id'] == self._observation_id:
                continue
            if active.intersection(candidate[2]):
                related.append(candidate)
            else:
                background.append(candidate)
        # Also retain direct dependency alarms for archive-lifetime claims
        # selected in a later session, independent of its prediction list.
        if related:
            blockers.add('linked_prediction')
            for candidate in related:
                origins.update(active.intersection(candidate[2]))
        if active.intersection(memory['review_needed_ids']):
            blockers.add('dependency_review')
        selected = now + related
        if selected:
            packet = self._prediction_packet(selected, 2)
            refs = packet['relevant_belief_ids']
            if refs:
                memory['review_references'] = self.review_reference_context(
                    refs, selected_ids=[row['id'] for row in memory['items']])
        else:
            packet = self._prediction_packet([], 0)
            if background:
                # Keep an exact handle without re-injecting past hypotheses.
                past = background[0]
                packet['items'] = [{'decision_id': past[0]['id'], 'review_state': 'unresolved',
                    'background': True, 'recall': {'kind': 'decisions',
                    'ids': [key for key in (past[0]['id'], past[3]) if key], 'limit': 2}}]
        if background:
            packet['background_count'] = len(background)
        scope = {'pending': pending, 'conflict': bool(blockers), 'focus_count': len(active),
                 'background': len(background), 'review_causes': sorted(blockers)}
        # Record the actual sources of inherited warnings, not every descendant
        # waiting for the same review. A direct or hidden conflict can never
        # be classified as a repeat just because its category was seen before.
        if origins:
            visible = {row['id']: row for row in memory['items']}
            scope['origin_ids'] = sorted(origins)
            if (not direct.intersection(origins) and origins <= visible.keys()
                    and blockers <= {'revised_dependency', 'dependency_review', 'linked_prediction'}
                    and all(visible[k]['dependency_review']['needed']
                            and not visible[k]['dependency_review'].get('reasons_omitted') for k in origins)):
                scope['inherited_only'] = True
        return memory, packet, scope

    def prediction_context(self, *, limit=2):
        """A bounded reminder of current evidence to review, with full recall.

        Historical predictions are never discarded. Old unexecuted predictions
        and an earlier start's observations are not automatic pending work.
        """
        self._nonnegative(limit, 'limit')
        return self._prediction_packet(self._prediction_candidates(), limit)

    def _prediction_packet(self, candidates, limit):
        items, relevant = [], []
        for decision, last, unresolved, review_id, pending in candidates[:limit]:
            prediction, receipt = decision['prediction'], decision.get('prediction_execution')
            shown_refs = list(prediction['dependency_revisions'])[:16]
            item = {'decision_id': decision['id'], 'prediction_id': prediction['id'],
                'expected': self._compact_prediction_text(prediction['expected']),
                'source': 'model', 'verified': False, 'depends_on': prediction['depends_on'][:16],
                'dependency_revision_ids': {key: prediction['dependency_revision_ids'][key] for key in shown_refs},
                'dependency_ids_omitted': max(0, len(prediction['dependency_revisions']) - len(shown_refs)),
                'planned_actions': decision['planned_actions'], 'accepted_actions': decision['accepted_actions'],
                'execution_status': receipt['status'] if receipt else 'unfinalized',
                'execution_complete': bool(receipt and receipt['status'] == 'completed'),
                'before_id': decision['before_id'], 'after_id': last['after_id'],
                'before_observation_id': decision['observation_id'],
                'after_observation_id': last['after_observation_id'],
                'review_state': 'pending' if pending else 'unresolved',
                'unresolved_belief_ids': unresolved[:16],
                'unresolved_belief_ids_omitted': max(0, len(unresolved) - 16),
                'recall': {'kind': 'decisions', 'ids': [decision['id']], 'limit': 1},
                'evidence_recall': {'kind': 'bundles', 'ids': [decision['id']], 'limit': 20}}
            if 'pixels_changed' in prediction:
                item['pixels_changed'] = prediction['pixels_changed']
            if receipt and 'pixel_comparison' in receipt:
                item['pixel_comparison'] = _pixel_comparison_view(receipt['pixel_comparison'])
            if receipt and 'measurement_comparison' in receipt:
                item['measurement_comparison'] = deepcopy(receipt['measurement_comparison'])
            if len(prediction['expected']) > 600:
                item['expected_characters'] = len(prediction['expected'])
            if review_id is not None:
                review = self._rows['decisions'][review_id]['outcome_review']
                item['outcome_review'] = {key: self._compact_prediction_text(value)
                    if key in ('observed', 'alternative', 'next_check') else deepcopy(value)
                    for key, value in review.items()}
                item['recall'] = {'kind': 'decisions', 'ids': [decision['id'], review_id], 'limit': 2}
            for key in shown_refs:
                if key not in relevant:
                    relevant.append(key)
            items.append(item)
        return {'items': items, 'relevant_belief_ids': relevant, 'needs_review': bool(candidates),
            'omitted': max(0, len(candidates) - len(items)), 'lookup': {'kind': 'decisions', 'limit': 20},
            'source': 'current_public_archive_only',
            'meaning': 'Model-authored expectations and outcome reviews, not verified outcomes. '
                       'Execution counts describe only the host-accepted prefix; full evidence is available by recall.'}
