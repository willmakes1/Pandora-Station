"""Translate public observations into the same decisions used for workspace tools."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json

from .problem_solving import DecisionLoop, Experience, Review
from .visual_changes import SpatialChanges


def visual_signature(image):
    """A change in a tiny region can be important. This key only raises attention."""
    from PIL import Image
    small = image.resize((12, 12), Image.Resampling.BOX)
    return str(image.size) + hashlib.sha256(bytes(v >> 4 for v in small.tobytes())).hexdigest()


def _key(action):
    return json.dumps(action, sort_keys=True, separators=(',', ':'), allow_nan=False)


def validate_preview(decision, validator, *, available):
    """Hypotheses and executable control lists have disjoint envelopes."""
    if 'preview' not in decision:
        return
    proposed = decision['preview']
    if (not available or set(decision) != {'preview', 'notes', 'reason', 'actions'}
            or decision.get('actions') != [] or not isinstance(proposed, list) or not proposed):
        raise ValueError('Preview needs actions=[], preview=[proposed controls], notes and reason only.')
    if any(not isinstance(a, dict) or not a or not validator.is_valid(a) for a in proposed):
        raise ValueError('Every preview step must use the current action schema.')
    try:
        if json.loads(_key(proposed)) != proposed:
            raise ValueError()
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError('Preview requires finite JSON controls.') from exc


class VisualExperience:
    """Ephemeral index of one uninterrupted observation scope. No environment access."""

    def __init__(self):
        self.loop = DecisionLoop()
        self.spatial = SpatialChanges()
        # Per-step observations, separate from the exact path index. Only
        # small immutable measurements survive, never additional pixels.
        self._effects = deque(maxlen=16)
        self.proposal = None
        self.comparison = None
        self._previews = deque(maxlen=4)
        self._batch_flags = {}
        self._batch_id = None
        self._matched_steps = 0
        self._first_difference = None
        self.preflight = None

    def __eq__(self, other):
        return isinstance(other, VisualExperience) and vars(self) == vars(other)

    def record_effect(self, transition, action_id, delta):
        """Index an accepted operation, including steps within a longer batch."""
        if delta.get('comparable') is False:
            self._effects.clear()
            return
        shifts = tuple((r['rgb'], r['dx'], r['dy']) for r in delta.get('color_mask_shifts', ()))
        self._effects.append((transition, action_id, delta['changed_pixels'], shifts))

    def effect_history(self, spatial):
        """Show measured results for the last exact control, without inferring a rule.

        Only observed transitions count, including counterexamples. Equality of
        counts or similarity of endpoints cannot establish a reusable path.
        """
        if len(self._effects) < 2 or not spatial:
            return None
        latest = self._effects[-1]
        near = spatial.get('near_return')
        result = {}
        if near:
            # Ready to request if the unresolved difference matters. Nothing
            # is dispatched on the model's behalf.
            result['optional_recall'] = dict(kind='inspect', operation='compare',
                                             ids=[near['prior_id'], spatial['after_id']])
            actions = [item[1] for item in self._effects]
            for length in range(2, len(actions) // 2 + 1):
                if (actions[-length:] == actions[-2*length:-length]
                        and len(set(actions[-length:])) > 1):
                    result['repeated_inputs'] = dict(period=length, first=self._effects[-2*length][0],
                                                     last=latest[0])
                    break
        same = [row for row in reversed(self._effects) if row[1] == latest[1]]
        if len(same) >= 2:
            # Prefer an exception to the most recent pattern over another
            # identical example. Do not claim a missing mask shift is zero.
            prior = next((r for r in same[1:] if r[2:] != latest[2:]), same[1])
            pair = (prior, latest)
            result['action_id'] = latest[1]
            result['changed_pixels'] = {t: n for t, _, n, _ in pair}
            shifts = {t: [list(s) for s in vectors] for t, _, _, vectors in pair if vectors}
            if shifts:
                result['observed_mask_shifts_rgb_dx_dy'] = shifts
        return result or None

    def project(self, actions, frame):
        projection = self.loop.project((_key(a) for a in actions), start=frame)
        value = dict(projection.public(), proposed=len(actions), from_frame=frame,
                     basis='Past public transitions only. Hidden state can differ.')
        if projection.matched:
            value['prefix_end_frame'] = projection.endpoint
            value['minimum_observations'] = projection.minimum_observations
        return value

    def preview(self, actions, frame, decision_id):
        value = self.project(actions, frame)
        signature = hashlib.sha256(_key(actions).encode()).hexdigest()
        self._previews.append((frame, signature))
        value['decision_id'] = decision_id
        value['same_preview_count'] = self._previews.count((frame, signature))
        value['read_full'] = {'kind': 'decisions', 'ids': [decision_id], 'limit': 1}
        self.proposal = value
        return deepcopy(value)

    def observe(self, row, similar):
        self.proposal = self.comparison = None
        self.preflight = None
        if row['decision_id'] != self._batch_id:
            self._batch_id = row['decision_id']
            self._matched_steps = 0
            self._first_difference = None
        self._previews.clear()
        self.loop.observe(Experience(row['id'], _key(row['action']), row['before_id'], row['after_id'],
                                     similar=similar, interactive=True))
        # A later step in a batch must not conceal an earlier contradiction.
        review = self.loop.review()
        if self.loop.prior_reference:
            self._matched_steps += 1
        if 'inconsistent_outcomes' in review.flags:
            self._batch_flags = {'decision': row['decision_id'], 'refs': review.refs}
            self._first_difference = self._first_difference or row['id']

    def finish(self, decision_id, projection, execution, frame):
        if not execution['completed']:
            return
        if self._batch_flags.get('decision') != decision_id:
            self._batch_flags.clear()
        # Capture partial matches too. An unknown first step may itself
        # arrive at a well-known path. Never count unexecuted controls.
        self.preflight = {'decision': decision_id, 'known_prefix': projection['matched_prefix'],
                          'stop': projection['stop'], 'executed': execution['completed'],
                          'previously_observed_steps': self._matched_steps,
                          'familiar_tail': self.loop.familiar_steps}
        if self._first_difference:
            self.preflight['inconsistent_at'] = self._first_difference
        if self.loop.prior_reference:
            self.preflight['last_match'] = self.loop.prior_reference
        if projection['evidence']:
            self.preflight['evidence'] = projection['evidence']
        if (execution['status'] == 'completed' and projection['stop'] == 'observed_path'
                and execution['completed'] == projection['matched_prefix']):
            self.comparison = {'decision': decision_id, 'observed_frame': frame,
                'projected_frame': projection['prefix_end_frame'], 'evidence': projection['evidence'],
                'same_pixels': frame == projection['prefix_end_frame']}

    def path_feedback(self):
        """Compress a familiar stretch without relaying directions or recommending actions."""
        p = self.preflight
        if not p or not (p['familiar_tail'] >= 2 or p['previously_observed_steps'] >= 2
                         or p.get('inconsistent_at') or p['stop'] == 'conflicting_observations'):
            return None
        return dict(p, meaning='Earlier observed effects only. Check what changed or remains unknown.')

    def review(self):
        review = self.loop.review()
        flags, refs = list(review.flags), list(review.refs)
        if self._batch_flags:
            flags.append('inconsistent_outcomes')
            refs.extend(self._batch_flags['refs'])
        if self.comparison and not self.comparison['same_pixels']:
            flags.append('projection_mismatch')
            refs.append(self.comparison['decision'])
        if self.proposal and (self.proposal['same_preview_count'] > 1
                              or self.proposal['stop'] == 'conflicting_observations'):
            flags.append('review_preview')
            refs.append(self.proposal['decision_id'])
        return Review(tuple(dict.fromkeys(flags)), tuple(dict.fromkeys(refs)), review.period,
                      review.established and not flags)
