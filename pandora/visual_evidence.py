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
from itertools import islice
import json
import math
import re
from typing import TypedDict


class PublicObservation(TypedDict):
    frame_png: bytes
    width: int
    height: int


class VisualEvidenceLedger:
    def __init__(self):
        self._rows = {kind: {} for kind in ('frames', 'transitions', 'decisions', 'actions', 'starts',
                                          'beliefs', 'belief_revisions')}
        self._pixels = {}
        self._prepared = {}
        self._frame_keys = {}
        self._action_keys = {}
        self._decision_transitions = {}
        self._decision_pixel_counts = {}
        self._last_executed_by_start = {}
        # Tokenize only model-authored public text once when saved/revised.
        # Retrieval never scans pixels or consults an external knowledge source.
        self._search_terms = {kind: {} for kind in ('decisions', 'beliefs', 'belief_revisions')}
        self._current_id = self._start_id = None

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
            block, identity = _frame(observation)
            png = base64.b64decode(block['image_url']['url'].split(',', 1)[1])
            self._prepared[key] = (identity, png)
        return self._prepared[key]

    @staticmethod
    def _pixel_key(identity):
        return (identity['width'], identity['height'], identity['rgba_sha256'])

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
        self._start_id = f's{len(self._rows["starts"]) + 1}'
        self._rows['starts'][self._start_id] = {'id': self._start_id, 'frame_id': frame_id,
            'after_transition_count': len(self._rows['transitions'])}
        self._rows['frames'][frame_id]['seen_count'] += 1
        self._current_id = frame_id
        return frame_id

    def validate_belief_updates(self, updates):
        """Validate a complete model-authored revision set without changing it.

        Status and confidence express the model's view. Evidence references
        establish provenance, never that the claim is true. Omitted evidence
        lists inherit the previous revision; explicit empty lists clear them.
        """
        if not isinstance(updates, (list, tuple)):
            raise ValueError('Belief updates must be an array.')
        clean, revised = [], set()
        for update in updates:
            if (not isinstance(update, dict) or set(update) - {
                    'id', 'claim', 'status', 'support', 'counter', 'confidence'}
                    or not isinstance(update.get('claim'), str) or not update['claim'].strip()
                    or update.get('status') not in ('hypothesis', 'supported', 'contradicted', 'retired')):
                raise ValueError('Each belief requires a claim and an allowed model-authored status.')
            belief_id = update.get('id')
            if 'id' in update:
                if (not isinstance(belief_id, str) or belief_id not in self._rows['beliefs']
                        or belief_id in revised):
                    raise ValueError('Revise an existing belief ID at most once per decision.')
                revised.add(belief_id)
            row = deepcopy(update)
            for key in ('support', 'counter'):
                refs = row.setdefault(key, deepcopy(self._rows['beliefs'][belief_id][key]) if belief_id else [])
                if (not isinstance(refs, list) or any(not isinstance(ref, str) or not any(
                        ref in self._rows[kind] for kind in ('frames', 'transitions', 'decisions')) for ref in refs)):
                    raise ValueError('Belief evidence must reference existing public frame, transition or decision IDs.')
            if 'confidence' in row:
                value = row['confidence']
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('Model confidence must be a finite number from zero to one.')
            clean.append(row)
        return clean

    def begin_decision(self, notes: str, *, belief_updates=()) -> str:
        """Atomically store notes and validated belief revisions before execution.

        The caller must validate the entire action/recall decision first. No
        revision or decision row is published if any belief update is invalid.
        """
        if self._current_id is None or not isinstance(notes, str):
            raise ValueError('Start a session and supply textual public decision notes.')
        updates = self.validate_belief_updates(belief_updates)
        decision_id = f'd{len(self._rows["decisions"]) + 1}'
        prepared, next_belief = [], len(self._rows['beliefs']) + 1
        for update in updates:
            if 'id' in update:
                belief_id = update['id']
                revision = self._rows['beliefs'][belief_id]['revision'] + 1
            else:
                belief_id, revision = f'b{next_belief}', 1
                next_belief += 1
            prepared.append(dict(update, id=belief_id, revision=revision, revision_id=f'{belief_id}:r{revision}',
                source='model', verified=False, authored_in_decision=decision_id, start_id=self._start_id))
        decision = {'id': decision_id, 'start_id': self._start_id,
            'before_id': self._current_id, 'notes': notes, 'source': 'model',
            'notes_timing': 'pre_execution', 'verified': False, 'accepted_actions': 0,
            'first_transition_id': None, 'last_transition_id': None}
        if prepared:
            decision['belief_updates'] = [{key: row[key] for key in ('id', 'revision', 'revision_id')} for row in prepared]
        for row in prepared:
            self._rows['belief_revisions'][row['revision_id']] = row
            terms = self._terms(row['claim'])
            self._search_terms['belief_revisions'][row['revision_id']] = terms
            self._search_terms['beliefs'].pop(row['id'], None)
            self._search_terms['beliefs'][row['id']] = terms
            # Latest beliefs are ordered by their latest model-authored update.
            self._rows['beliefs'].pop(row['id'], None)
            self._rows['beliefs'][row['id']] = row
        self._rows['decisions'][decision_id] = decision
        self._search_terms['decisions'][decision_id] = self._terms(notes)
        self._decision_transitions[decision_id] = []
        self._decision_pixel_counts[decision_id] = {'changed': 0, 'different_from_start': 0}
        return decision_id

    def record_transition(self, before: PublicObservation, action: dict, after: PublicObservation,
                          *, decision_id: str) -> str:
        """Record an already accepted operation, never execute or interpret it."""
        decision = self._rows['decisions'].get(decision_id)
        if decision is None or decision['start_id'] != self._start_id:
            raise ValueError('The decision must belong to the current session start.')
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
        self._rows['transitions'][transition_id] = {'id': transition_id, 'start_id': self._start_id,
            'decision_id': decision_id, 'before_id': before_id, 'action': clean_action, 'after_id': after_id}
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
        return transition_id

    @staticmethod
    def _nonnegative(value, name):
        if type(value) is not int or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer.')

    def summary(self, *, latest_transitions=0, latest_decisions=0, action_usage_limit=20, latest_beliefs=8):
        self._nonnegative(latest_transitions, 'latest_transitions')
        self._nonnegative(latest_decisions, 'latest_decisions')
        self._nonnegative(action_usage_limit, 'action_usage_limit')
        self._nonnegative(latest_beliefs, 'latest_beliefs')
        action_usage_total = len(self._rows['actions'])
        result = {'counts': {kind: len(rows) for kind, rows in self._rows.items()},
            'current_frame_id': self._current_id, 'current_start_id': self._start_id,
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

    def lookup(self, kind='transitions', *, offset=0, limit=20, ids=None, include_pixels=False,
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
            if not isinstance(ids, (list, tuple)) or any(not isinstance(key, str) or key not in rows for key in ids):
                raise ValueError('Requested evidence IDs must exist in the selected record kind.')
            total = len(ids)
            selected = ids[offset:offset + limit]
        else:
            total = len(rows)
            selected = list(islice(rows, offset, offset + limit))
        items = [deepcopy(rows[key]) for key in selected]
        if query is not None and kind == 'belief_revisions':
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

    def linked_text(self, beliefs, *, visible_ids=(), max_chars=6000):
        """Dereference model-selected belief citations without another model turn.

        Only original public records are supplied. Whole records fit a prompt
        allowance; omitted IDs remain explicitly retrievable. This never reads
        pixels, evaluates a claim or chooses a task-specific interpretation.
        """
        self._nonnegative(max_chars, 'max_chars')
        requested = list(dict.fromkeys(ref for belief in beliefs
            for field in ('support', 'counter') for ref in belief.get(field, [])))
        visible = set(visible_ids)
        records, omitted, present, used = [], [], [], 0
        for ref in requested:
            if ref in visible:
                present.append(ref)
                continue
            kind = next((kind for kind in ('frames', 'transitions', 'decisions')
                         if ref in self._rows[kind]), None)
            if kind is None:
                raise ValueError('Belief citations must reference public evidence records.')
            item = {'kind': kind, 'record': self._rows[kind][ref]}
            size = len(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
            if used + size > max_chars:
                omitted.append(ref)
                continue
            records.append(deepcopy(item))
            used += size
        return {'records': records, 'already_visible_ids': present, 'omitted_ids': omitted,
                'text_characters': used,
                'meaning': 'Original public evidence, not verified claims. Frame metadata contains no image interpretation.'}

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
                    'total_transitions': total,
                    'next_offset': offset + len(items) if offset + len(items) < total else None,
                    'available_frame_ids': frame_ids[:32],
                    'available_frame_ids_omitted': max(0, len(frame_ids) - 32),
                    'invalid_image_ids': shown_invalid,
                    'invalid_image_id_values_omitted': len(invalid) - len(shown_invalid)}
                raise ValueError('Bundle image IDs must belong to the delivered transition/decision page. '
                    'offset/limit page transitions, not source decision IDs. Select frames from that page, '
                    'choose another record page, or omit image_ids. For direct known-frame retrieval use '
                    'kind:frames with ids and offset/limit, without image_* fields. '
                    + json.dumps(details, ensure_ascii=False, separators=(',', ':')))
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
