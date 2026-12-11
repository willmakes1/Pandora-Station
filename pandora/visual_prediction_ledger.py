"""Model-authored prediction provenance over public visual evidence only."""
from copy import deepcopy
from itertools import islice
import re


class VisualPredictionLedgerMixin:
    def _init_predictions(self):
        self._prediction_decision_ids = []
        self._prediction_reviews = {}
        self._prediction_adverse_reviews = {}
        self._prediction_adverse_by_start = {}
        self._prediction_review_beliefs = {}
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
            if (not isinstance(prediction, dict) or set(prediction) - {'expected', 'depends_on'}
                    or not isinstance(prediction.get('expected'), str) or not prediction['expected'].strip()
                    or not isinstance(prediction.get('depends_on', []), list)):
                raise ValueError('A prediction needs nonempty expected text and optional belief depends_on references.')
            aliases, next_belief = {}, len(self._rows['beliefs']) + 1
            for update in updates:
                if 'id' not in update:
                    if 'alias' in update:
                        aliases[update['alias']] = f'b{next_belief}'
                    next_belief += 1
            clean_prediction = {'expected': prediction['expected'], 'depends_on': []}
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
            target = self._rows['decisions'][target_id]
            self._prediction_adverse_by_start.setdefault(target['start_id'], set()).add(target_id)
            for key in self._rows['decisions'][target_id]['prediction']['dependency_revisions']:
                self._prediction_review_beliefs.setdefault(key, {})[target_id] = decision['id']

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
        previous = decision.get('prediction_execution')
        if previous is not None and previous != receipt:
            raise ValueError('A finalized prediction execution receipt cannot be rewritten.')
        decision['prediction_execution'] = receipt
        return deepcopy(receipt)

    def _prediction_dependency_reasons(self, belief_id):
        reasons = []
        for target_id, review_id in self._prediction_review_beliefs.get(belief_id, {}).items():
            prediction = self._rows['decisions'][target_id]['prediction']
            recorded = prediction['dependency_revisions'][belief_id]
            current = self._rows['beliefs'][belief_id]['revision']
            if current <= recorded:
                review = self._rows['decisions'][review_id]['outcome_review']
                reasons.append({'prediction_id': prediction['id'], 'decision_id': target_id,
                    'review_decision_id': review_id, 'outcome': review['outcome'],
                    'recorded_revision': recorded, 'current_revision': current})
        return reasons

    @staticmethod
    def _compact_prediction_text(value):
        return value if len(value) <= 600 else value[:599] + '\u2026'

    def prediction_context(self, *, limit=2):
        """A bounded reminder of current evidence to review, with full recall.

        Historical predictions are never discarded. Old unexecuted predictions
        and an earlier start's observations are not automatic pending work.
        """
        self._nonnegative(limit, 'limit')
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
            if adverse_id is not None:
                unresolved = [key for key, revision in prediction['dependency_revisions'].items()
                              if self._rows['beliefs'][key]['revision'] <= revision
                              and self.applicability(self._rows['beliefs'][key])['current']]
            unlinked_adverse = (adverse_id is not None and not prediction['dependency_revisions']
                and self._rows['decisions'][review_ids[-1]]['outcome_review']['outcome'] != 'matched')
            pending = not review_ids and last['after_observation_id'] == self._observation_id
            if pending or unresolved or unlinked_adverse:
                candidates.append((decision, last, unresolved, adverse_id, pending))
        items, relevant = [], []
        for decision, last, unresolved, adverse_id, pending in candidates[:limit]:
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
            if len(prediction['expected']) > 600:
                item['expected_characters'] = len(prediction['expected'])
            if adverse_id is not None and not pending:
                review = self._rows['decisions'][adverse_id]['outcome_review']
                item['outcome_review'] = {key: self._compact_prediction_text(value)
                    if key in ('observed', 'alternative', 'next_check') else deepcopy(value)
                    for key, value in review.items()}
                item['recall'] = {'kind': 'decisions', 'ids': [decision['id'], adverse_id], 'limit': 2}
            for key in shown_refs:
                if key not in relevant:
                    relevant.append(key)
            items.append(item)
        return {'items': items, 'relevant_belief_ids': relevant, 'needs_review': bool(candidates),
            'omitted': max(0, len(candidates) - len(items)), 'lookup': {'kind': 'decisions', 'limit': 20},
            'source': 'current_public_archive_only',
            'meaning': 'Model-authored expectations and outcome reviews, not verified outcomes. '
                       'Execution counts describe only the host-accepted prefix; full evidence is available by recall.'}
