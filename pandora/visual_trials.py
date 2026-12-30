"""Recorded trials of a general visual interaction loop, with no task solver.

Environment adapters own actions/outcomes. The model sees pixels, its own notes,
and the allowed action schema, never evaluator state. Learning mode retains
experience only within the selected model/environment batch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from copy import deepcopy
import csv
import io
import hashlib
import json
from pathlib import Path
import statistics
import time
import uuid

from .arc_scoring import score_attempt, score_statistics, scorecards, METHODOLOGY_VERSION
from .visual_level_stats import LevelTracker, compare_levels
from .visual_recovery import RepeatedInvalidResponse, recovery_state
from .vision_defaults import OBSERVER_CONTEXT, observer_temperature, observer_performance, OBSERVER_PERFORMANCE_KEYS

INFERENCE_RETRY_DELAYS = (1., 2.)
RECOVERY_PAUSE_THRESHOLD = 3
EXPERIENCE_POLICY = {'external_memory_input': 'disabled',
    'outbound': 'selected_public_conclusions_after_cohort',
    'retrieval': 'explicit_only', 'game_hints_injected': False}

@dataclass(frozen=True)
class TrialConfig:
    model_ids: tuple[str, ...]
    environment_ids: tuple[str, ...]
    repetitions: int = 10
    max_actions: int = 0
    seed: int = 0
    carry_notes: bool = False
    goal: str = 'Play the game. Your goal is to win.'
    competition_mode: bool = False
    competition_rehearsal: bool = False
    research_rehearsal: bool = False
    visual_observer_model: str = ''
    visual_observer_device: str = 'auto'
    visual_observer_context: int = OBSERVER_CONTEXT
    model_engines: dict[str, str] = field(default_factory=dict)
    # Old saved configs omit this field. New runs explicitly use the GUI preference.
    visual_workflow: str = 'standard'
    # Missing values use the observer's own default, not the reasoner's sampler.
    visual_observer_temperature: float | None = None
    visual_observer_image_tokens: int | None = None
    visual_observer_max_tokens: int = 0
    visual_observer_threads: int = 8
    research_rehearsal_required: bool = False

    def __post_init__(self):
        from .visual_workflow import validate_workflow
        validate_workflow(self.visual_workflow)
        for field in ('model_ids', 'environment_ids'):
            values = getattr(self, field)
            if (not isinstance(values, (list, tuple)) or not values
                    or any(not isinstance(x, str) or not x.strip() for x in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f'{field} needs distinct configured identifiers.')
            object.__setattr__(self, field, tuple(values))
        if type(self.repetitions) is not int or self.repetitions < 1:
            raise ValueError('Choose at least one attempt per model and environment.')
        if type(self.max_actions) is not int or self.max_actions < 0:
            raise ValueError('Action budget is nonnegative; zero means unlimited.')
        if type(self.seed) is not int or not 0 <= self.seed < 2**31:
            raise ValueError('Environment seed must be a nonnegative 32-bit integer.')
        if type(self.carry_notes) is not bool or not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError('Choose an explicit memory mode and goal.')
        if type(self.competition_mode) is not bool or type(self.competition_rehearsal) is not bool:
            raise ValueError('Competition Mode must be an explicit boolean.')
        if type(self.research_rehearsal) is not bool:
            raise ValueError('Research rehearsal must be an explicit boolean.')
        if type(self.research_rehearsal_required) is not bool:
            raise ValueError('Rehearse each decision must be an explicit boolean.')
        if self.research_rehearsal_required and not self.research_rehearsal:
            raise ValueError('Rehearse each decision requires Research rehearsal.')
        if self.research_rehearsal and (self.competition_mode or self.competition_rehearsal):
            raise ValueError('The selected evaluation protocol does not permit isolated research branches.')
        if self.competition_mode and self.competition_rehearsal:
            raise ValueError('Select online Competition Mode or offline rehearsal, not both.')
        if not isinstance(self.visual_observer_model, str):
            raise ValueError('The visual observer must be a model identifier or empty for native vision.')
        from .gpu_devices import validate_selector
        validate_selector(self.visual_observer_device)
        if type(self.visual_observer_context) is not int or not 2048 <= self.visual_observer_context <= 131072:
            raise ValueError('Visual observer context must be from 2048 to 131072 tokens.')
        object.__setattr__(self, 'visual_observer_temperature',
                           observer_temperature(self.visual_observer_model, self.visual_observer_temperature))
        performance = observer_performance(self.visual_observer_model,
                                          {key: getattr(self, key) for key in OBSERVER_PERFORMANCE_KEYS})
        for key, value in performance.items():
            object.__setattr__(self, key, value)
        if (not isinstance(self.model_engines, dict) or any(key not in self.model_ids or not isinstance(value, str)
                for key, value in self.model_engines.items())):
            raise ValueError('Runtime choices must map selected model IDs to runtime identifiers.')
        object.__setattr__(self, 'model_engines', dict(self.model_engines))
        if (self.competition_mode or self.competition_rehearsal) and (len(self.model_ids) != 1 or self.repetitions != 1
                or self.carry_notes or self.max_actions != 0):
            raise ValueError('Competition Mode requires one model, one attempt per environment, '
                             'isolated environment memory and no local action cutoff.')


def compare_results(results):
    """Keep failures/incomplete attempts separate from successful move counts."""
    groups = {}
    for row in results:
        key = row['model_id'], row['environment_id']
        groups.setdefault(key, []).append(row)
    answer = []
    for (model, environment), rows in groups.items():
        wins = [r for r in rows if r['outcome'] == 'win']
        completed = [r for r in rows if r['outcome'] in ('win', 'loss')]
        answer.append({
            'model_id': model, 'environment_id': environment, 'attempts': len(rows),
            'terminal_attempts': len(completed), 'wins': len(wins),
            'losses': sum(r['outcome'] == 'loss' for r in rows),
            'incomplete': sum(r['outcome'] == 'incomplete' for r in rows),
            'errors': sum(r['outcome'] == 'error' for r in rows),
            'win_fraction_of_terminal_attempts': len(wins) / len(completed) if completed else None,
            'mean_moves_on_wins': statistics.mean(r['moves'] for r in wins) if wins else None,
            'median_moves_on_wins': statistics.median(r['moves'] for r in wins) if wins else None,
            'total_actions': sum(r['total_actions'] for r in rows),
            'resets': sum(r['resets'] for r in rows),
            'invalid_decisions': sum(r['invalid_decisions'] for r in rows),
            'transport_failures': sum(r.get('transport_failures', 0) for r in rows),
            'inference_failures': sum(r.get('inference_failures', r.get('transport_failures', 0)) for r in rows),
            'technical_failures': sum(r.get('technical_failures', r['invalid_decisions'] + r.get('inference_failures', r.get('transport_failures', 0)) + int(r['outcome'] == 'error')) for r in rows),
            'recovered_decisions': sum(r.get('recovered_decisions', 0) for r in rows),
            'inference_recoveries': sum(r.get('inference_recoveries', 0) for r in rows),
            'recovery_pauses': sum(r.get('recovery_pauses', 0) for r in rows),
            'format_repair_attempts': sum(r.get('format_repair_attempts', 0) for r in rows),
            'format_repair_successes': sum(r.get('format_repair_successes', 0) for r in rows),
            'format_repair_seconds': sum(r.get('format_repair_seconds', 0.) for r in rows),
            'routine_continuations': sum(r.get('routine_continuations', 0) for r in rows),
            'inference_seconds': sum(r['inference_seconds'] for r in rows),
            'environment_seconds': sum(r['environment_seconds'] for r in rows),
            'elapsed_seconds': sum(r['elapsed_seconds'] for r in rows),
            'initial_frame_hashes': sorted({r['initial_frame_sha256'] for r in rows if r.get('initial_frame_sha256')}),
            **score_statistics(rows),
        })
    return answer


class TrialRunner:
    def __init__(self, config, output_root, environment_factory, planner_factory,
                 profile_factory=None, *, session_factory=None, clock=time.monotonic, storage=None,
                 manifest_factory=None, experience_sink=None):
        if not isinstance(config, TrialConfig):
            raise TypeError('Use a validated TrialConfig.')
        self.config = config
        self.output_root = Path(output_root)
        self.environment_factory = environment_factory
        self.planner_factory = planner_factory
        self.profile_factory = profile_factory or (lambda model: {'model_id': model})
        self.session_factory = session_factory
        self.clock = clock
        self.storage = storage
        self.manifest_factory = manifest_factory
        # Output-only callback, invoked after every environment in this cohort
        # has closed. It is never passed to a planner or visual session.
        self.experience_sink = experience_sink
        self._experience_paths = []
        self.experience_receipt = {'status': 'pending', **EXPERIENCE_POLICY}
        self.run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:10]
        self.folder = self.output_root / self.run_id
        self.results = []
        self.level_results = []
        self._level_result_indices = {}
        self._level_tracker = None
        self._level_episode_id = self._episode_started = None
        self._used = False
        self.competition_scorecard = None

    def _stage_experience(self, session, identity, row):
        """Archive only agent-saved, cited conclusions; never invent lessons."""
        if session is None or getattr(session, 'evidence', None) is None:
            return
        try:
            from .visual_experience import capture_experience
            packet = capture_experience(session.evidence, provenance={
                'run_id': self.run_id, 'episode_id': identity['episode_id'],
                'model_id': identity['model_id'], 'environment_id': identity['environment_id'],
                'harness_sha256': self._experience_harness_hash,
                'profile_sha256': self._experience_profile_hashes[identity['model_id']],
                'protocol': 'isolated-visual-trial'},
                journal_path=str((self.folder / 'events.jsonl').resolve()))
            if not packet['conclusions']:
                row['experience_export'] = {'status': 'no_cited_conclusions'}
                return
            path = self.folder / ('experience-' + identity['episode_id'] + '.json')
            self._json(path, packet)
            self._experience_paths.append(path)
            row['experience_export'] = {'status': 'staged', 'path': path.name,
                                        'sha256': packet['sha256']}
        except Exception as exc:
            # Experience persistence must not change the game outcome or cause
            # action replay. The normal trial journal remains authoritative.
            row['experience_export'] = {'status': 'unavailable', 'error_type': type(exc).__name__}

    def _publish_experience(self):
        receipt = {'status': 'no_cited_conclusions', 'packets': len(self._experience_paths),
                   **EXPERIENCE_POLICY}
        if self._experience_paths:
            receipt['status'] = 'staged'
            if self.experience_sink is not None:
                try:
                    packets = [json.loads(path.read_text(encoding='utf8')) for path in self._experience_paths]
                    result = self.experience_sink(packets)
                    receipt.update(status='published', result=result)
                except Exception as exc:
                    # Keep the quota-accounted packets for an explicit retry;
                    # a failed projection is not a failed benchmark attempt.
                    receipt.update(status='pending_retry', error_type=type(exc).__name__)
        self.experience_receipt = receipt

    def _benchmark_manifest(self, profiles):
        if self.manifest_factory is None:
            return {'status': 'not_collected', 'reason': 'No benchmark manifest collector was supplied.'}
        try:
            value = self.manifest_factory(deepcopy(profiles))
            if not isinstance(value, dict):
                raise ValueError('The benchmark manifest must be an object.')
            # Metadata collection is evidence, never a reason to prevent play.
            json.dumps(value, ensure_ascii=False, allow_nan=False)
            return value
        except Exception as exc:
            # Collector errors can include private paths or endpoint credentials.
            return {'status': 'unavailable', 'reason': type(exc).__name__}

    def _write(self, path, data, *, append=False):
        previous = path.stat().st_size if path.exists() else 0
        token = self.storage.reserve(max(1, len(data))) if self.storage is not None else None
        temporary = None
        write_error = None
        try:
            if append:
                with path.open('ab') as stream:
                    stream.write(data)
            else:
                temporary = path.with_suffix(path.suffix + '.' + uuid.uuid4().hex + '.tmp')
                temporary.write_bytes(data)
                # Windows readers/antivirus can briefly deny atomic replacement.
                # Retry only the file commit, never an already accepted game action.
                for attempt in range(8):
                    try:
                        temporary.replace(path)
                        break
                    except PermissionError:
                        if attempt == 7:
                            raise
                        time.sleep(.02 * (2 ** attempt))
        except BaseException as exc:
            write_error = exc
            raise
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass  # Retain the original write error; account for leftovers below.
            if token is not None:
                try:
                    actual = max(0, (path.stat().st_size if path.exists() else 0) - previous)
                    if temporary is not None and temporary.exists():
                        actual += temporary.stat().st_size
                except OSError:
                    actual = len(data)  # Conservatively retain the reservation's byte charge.
                try:
                    self.storage.commit(token, actual)
                except Exception:
                    if write_error is None:
                        raise

    def _json(self, path, value):
        self._write(path, (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8'))

    def _event(self, event, callback):
        event = {'run_id': self.run_id, **event}
        if self._level_tracker is not None and event.get('episode_id') == self._level_episode_id:
            elapsed = self.clock() - self._episode_started
            event.setdefault('elapsed_seconds', elapsed)
            event['level_progress'] = self._level_tracker.progress(elapsed)
        # UI callbacks receive pixels in memory; durable events use content hashes.
        # Never serialize a full model reasoning stream or arbitrary environment state.
        safe = {k: v for k, v in event.items() if k not in {'frame_png', 'observation_frames', 'keyframes'}}
        if event.get('type') == 'rehearsal':
            safe['keyframes'] = [self._frame(frame) for frame in event.get('keyframes', ())]
        self._write(self.folder / 'events.jsonl',
                    (json.dumps(safe, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'), append=True)
        if event.get('type') == 'rehearsal':
            if callback:
                callback(event)
            return  # A side branch must not replace the live run status.
        progress = {key: event[key] for key in ('type', 'run_id', 'episode_id', 'model_id', 'environment_id',
                    'episode', 'moves', 'resets', 'elapsed_seconds', 'error', 'game_unchanged',
                    'consecutive', 'sequence', 'recovery', 'recovery_kind', 'retry_after_seconds',
                    'native_runtime_diagnostic', 'failure', 'failure_stage', 'action_submitted',
                    'repeated_invalid_response', 'level_progress') if key in event}
        progress.update(updated_at=time.time(), output_dir=str(self.folder.resolve()),
                        completed_attempts=len(self.results))
        if event['type'] == 'finished':
            progress['status'] = event['summary']['status']
        elif event['type'] == 'episode_finished':
            progress['outcome'] = event['result']['outcome']
        elif event['type'] in ('paused', 'recovery_paused'):
            progress['status'] = 'paused'
        self._json(self.folder / 'progress.json', progress)
        self._json(self.output_root.parent / 'status.json', progress)
        if callback:
            callback(event)

    def _publish_levels(self, rows, identity, callback):
        for row in rows:
            row = deepcopy(row)
            key = row['level_id']
            index = self._level_result_indices.get(key)
            if index is None:
                self._level_result_indices[key] = len(self.level_results)
                self.level_results.append(row)
            elif self.level_results[index] == row:
                continue
            else:
                self.level_results[index] = row
            self._event({'type':'level_finished', **identity, 'result':row,
                         'level_comparisons':compare_levels(self.level_results)}, callback)
            self._summary('running')

    @staticmethod
    def _decision_diagnostics(planner):
        # Only the public final response and format metadata belong in this log.
        # Never persist a client reasoning stream, arbitrary receipt fields or images.
        receipt = getattr(planner, 'last_receipt', {}) or {}
        diagnostic = {key: receipt[key] for key in ('response_text', 'response_validation', 'current_image', 'metrics')
                      if key in receipt}
        if receipt.get('schema_correction_failure'):
            from .schema_correction import compact_correction_diagnostic
            diagnostic['schema_correction_failure'] = compact_correction_diagnostic(receipt['schema_correction_failure'])
        if receipt.get('schema_correction_skipped') == 'identical_failed_response_and_schema':
            diagnostic['schema_correction_skipped'] = receipt['schema_correction_skipped']
        return diagnostic

    @staticmethod
    def _decision_image_inputs(receipt):
        """Copy only identities/layout of submitted images, never image payloads."""
        if not isinstance(receipt, dict):
            return {}

        def identity(value):
            if not isinstance(value, dict):
                return {}
            if any(type(value.get(key)) is not int or value[key] < 1 for key in ('width', 'height')):
                return {}
            for key in ('rgba_sha256', 'encoded_sha256'):
                digest = value.get(key)
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(char not in '0123456789abcdefABCDEF' for char in digest)):
                    return {}
            return {key: value[key] for key in ('width', 'height', 'rgba_sha256', 'encoded_sha256')}

        current = identity(receipt.get('current_image'))
        if not current:
            return {}
        result = {'current_image': current}
        prior = identity(receipt.get('prior_image'))
        recalled = bool(receipt.get('recalled_frames'))
        temporal_source = receipt.get('recalled_frames') if recalled else receipt.get('temporal_frames')
        temporal = identity(temporal_source)
        if prior:
            result['prior_image'] = prior
        if temporal:
            count = temporal_source.get('frame_count')
            if type(count) is int and count > 0:
                temporal['frame_count'] = count
            if temporal_source.get('chronological_order') == 'row-major, numbered from 1':
                temporal['chronological_order'] = 'row-major, numbered from 1'
            cells = temporal_source.get('cells')
            keys = ('frame', 'x', 'y', 'width', 'height')
            if (isinstance(cells, list) and len(cells) == count and all(
                    isinstance(cell, dict) and all(type(cell.get(key)) is int and
                        cell[key] >= (0 if key in ('x', 'y') else 1) for key in keys)
                    for cell in cells)):
                temporal['cells'] = [{key: cell[key] for key in keys} for cell in cells]
            if type(temporal_source.get('native_pixels_preserved')) is bool:
                temporal['native_pixels_preserved'] = temporal_source['native_pixels_preserved']
            result['recalled_frames' if recalled else 'temporal_frames'] = temporal
        # The adapter submits either its sheet or its prior image, then current.
        result['submitted_order'] = (['recalled_frames' if recalled else 'temporal_frames'] if temporal else ['prior_image'] if prior else []) + ['current_image']
        role = receipt.get('reference_image_role')
        if role in ('before_previous_sequence', 'previous_session_final'):
            result['reference_image_role'] = role
            if temporal and prior:
                result['reference_frame_index'] = 1
        if type(receipt.get('prior_current_pixels_equal')) is bool:
            result['prior_current_pixels_equal'] = receipt['prior_current_pixels_equal']
        frame_ids = receipt.get('recalled_frame_ids')
        if isinstance(frame_ids, list) and all(isinstance(value, str) and
                value.startswith('f') and value[1:].isdigit() for value in frame_ids):
            result['recalled_frame_ids'] = list(frame_ids)
        return result

    def _frame(self, observation):
        data = observation.get('frame_png')
        if not isinstance(data, bytes) or not data:
            raise ValueError('Environment did not provide a PNG observation.')
        digest = hashlib.sha256(data).hexdigest()
        path = self.folder / 'frames' / (digest + '.png')
        if not path.exists():
            self._write(path, data)
        return {'sha256': digest, 'path': path.relative_to(self.folder).as_posix(),
                'width': observation['width'], 'height': observation['height']}

    def _observe(self, session, identity, callback, *, state=None, moves=None, resets=None):
        state = session.state if state is None else state
        observation = state['observation']
        frames = state.get('observation_frames') or [observation]
        identities = [self._frame(frame) for frame in frames]
        current = self._frame(observation)
        self._event({'type': 'observation', **identity, 'moves': session.moves if moves is None else moves,
            'resets': session.resets if resets is None else resets, 'frame_png': observation['frame_png'],
            'width': observation['width'], 'height': observation['height'],
            'frame': current, 'frames': identities,
            'public_status': state.get('public_status', ''),
            'levels_completed': state.get('levels_completed', 0),
            'win_levels': state.get('win_levels', 0),
            'sequence': state.get('sequence'),
            'action_schema_sha256': hashlib.sha256(json.dumps(state['action_schema'],
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()
                if isinstance(state.get('action_schema'), dict) else None,
            'arc_score': score_attempt(state.get('arc_scoring'), state.get('outcome', 'running')),
            'adapter_metadata': state.get('adapter_metadata', {})}, callback)

    def _journal_action(self, session, record, identity, callback, *, journal,
                        inference_before, started, decision_id, decision=None, decision_receipt=None):
        count = record['total_actions']
        if count in journal['actions']:
            return
        # Mark before I/O: a failed journal write is uncertain and must not
        # cause another action or a duplicate accepted-action event on unwind.
        journal['actions'].add(count)
        first = not journal['inference_recorded']
        journal['inference_recorded'] = True
        metadata_available = decision is not None
        decision = decision or {}
        receipt = decision_receipt if decision_receipt is not None else getattr(session.planner, 'last_receipt', {}) or {}
        image_inputs = self._decision_image_inputs(receipt) if first else {}
        elapsed = self.clock() - started
        finished_levels, action_level = [], None
        if self._level_tracker is not None:
            self._level_tracker.charge_inference(max(0., session.inference_seconds-inference_before))
            current_level = self._level_tracker.current
            action_level = current_level.get('level') if current_level else None
            finished_levels = self._level_tracker.accept(record['action'], record['state'],
                elapsed_seconds=elapsed, environment_seconds=record.get('environment_seconds'))
        self._event({'type': 'decision', **identity, 'decision_id': decision_id,
            'sequence_index': record['index'], 'action': record['action'],
            **({'reason':decision.get('reason', ''), 'notes':decision.get('notes', '')}
                if metadata_available and first else {'decision_metadata_source':'checkpoint'}),
            'moves': record['moves'], 'resets': record['resets'],
            'total_actions': count, 'elapsed_seconds': elapsed, 'action_level':action_level,
            'inference_seconds': max(0., session.inference_seconds-inference_before) if first else 0.,
            'environment_seconds': record.get('environment_seconds', 0),
            **({'image_inputs': image_inputs} if image_inputs else {}),
            'metrics': receipt.get('metrics', {}) if first else {}}, callback)
        self._observe(session, identity, callback, state=record['state'],
                      moves=record['moves'], resets=record['resets'])
        self._publish_levels(finished_levels, identity, callback)

    def _journal_execution(self, session, step, identity, callback, *, before_actions,
                           inference_before, started, decision_id, journal):
        """Record each committed action, including a prefix before an exception.

        Observation events describe actual intermediate states. A model decision
        can select several actions, but its inference cost is recorded once.
        No inference, action selection or replay occurs while writing evidence.
        """
        step = step or {}
        records = step.get('sequence_receipts')
        if records is None:
            records = getattr(session, 'last_sequence_receipts', None)
        if records is None and step:
            # Legacy single-action sessions remain valid test/tool adapters.
            decision = step.get('decision') or {}
            records = [{'index': 0, 'action': decision.get('action'), 'state': session.state,
                'moves': session.moves, 'resets': session.resets,
                'total_actions': session.total_actions,
                'environment_seconds': step.get('environment_seconds', 0)}]
        records = [row for row in records or [] if row.get('total_actions', 0) > before_actions]
        if not step and not records:
            committed = getattr(session, 'last_evidence_commit', None)
            if isinstance(committed, dict) and any(committed.get(key) for key in
                                                 ('belief_revisions', 'prediction', 'outcome_review', 'deferred_memory')):
                # Memory was validly committed before a failed/uncertain first
                # action. Record that fact without claiming the action failed
                # harmlessly or double-charging the ensuing error's inference.
                self._event({'type': 'memory_commit', **identity, 'decision_id': decision_id,
                    'evidence_decision_id': committed['evidence_decision_id'],
                    'belief_revisions': deepcopy(committed['belief_revisions']),
                    **{key: deepcopy(committed[key]) for key in
                       ('prediction', 'outcome_review', 'prediction_execution', 'deferred_memory') if key in committed},
                    'moves': session.moves, 'resets': session.resets,
                    'total_actions': session.total_actions,
                    'action_receipt_available': False, 'inference_seconds': 0.}, callback)
            return
        decision = step.get('decision') or {}
        receipt = step.get('decision_receipt') or getattr(session.planner, 'last_receipt', {}) or {}
        inference = max(0., session.inference_seconds - inference_before)
        for record in records:
            self._journal_action(session, record, identity, callback, journal=journal,
                inference_before=inference_before, started=started, decision_id=decision_id, decision=decision,
                decision_receipt=receipt)
        sequence = step.get('sequence') or (getattr(session, 'last_execution', None) if records else None)
        if sequence is not None:
            image_inputs = self._decision_image_inputs(receipt) if not journal['inference_recorded'] else {}
            # These fields are published after session validation/commit, not
            # copied from an unaccepted model response. Preserve revision audit
            # even when an action prefix was journaled before step() returned.
            evidence = {key: deepcopy(step.get(key, receipt.get(key))) for key in
                ('evidence_decision_id', 'belief_revisions', 'batch_feedback',
                 'prediction', 'outcome_review', 'prediction_execution', 'prediction_review', 'deferred_memory',
                 'decision_support', 'next_reasoning', 'preview', 'path_check', 'preflight', 'spatial_summary',
                 'rehearsal_review')
                if step.get(key, receipt.get(key)) is not None}
            self._event({'type': 'checkpoint', **identity, 'decision_id': decision_id,
                'execution': {key: sequence[key] for key in
                    ('status', 'planned', 'completed', 'next_index', 'remaining_actions', 'reason') if key in sequence},
                'moves': session.moves, 'resets': session.resets, 'total_actions': session.total_actions,
                'elapsed_seconds': self.clock()-started,
                'reason': decision.get('reason', ''), 'notes': decision.get('notes', ''),
                **({'recall': step['recall'], 'environment_unchanged': True} if step.get('recall') else {}),
                **({'recall_after_execution': step['recall_after_execution']} if step.get('recall_after_execution') else {}),
                **({'environment_unchanged': True} if not records and
                    sequence.get('planned') == 0 else {}),
                **evidence,
                'inference_seconds': 0. if records else inference,
                **({'image_inputs': image_inputs} if image_inputs else {}),
                'metrics': {} if records else receipt.get('metrics', {})}, callback)

    def _evaluation_protocol(self):
        return {'evidence_protocol': 'public-evidence-bundles-beliefs-v6',
            'working_memory': 'focus_and_premises; relevant_conflicts; background_by_revision',
            'observed_paths': 'exact_prefix_before_dispatch; same_controls_and_epoch_only; advisory',
            'spatial_feedback': 'native_endpoint_regions_and_batch_counts; recent_measured_effects; advisory_near_returns; no_semantic_labels',
            'memory_commit_policy': 'atomic_default; explicit_independent_validated_actions_may_defer_invalid_optional_memory; no_deferred_dependencies_or_replay',
            'prediction_policy': 'optional_model_expectation_and_outcome_review; executed_prefix_evidence; no_host_truth_assignment',
            'reference_policy': 'atomic_aliases_and_exact_lookup; model_authored_lifetimes; scoped_dependency_review',
            'text_preferences': 'advisory; complete_public_notes_and_responses_retained',
            'reasoning_policy': 'configured_for_conflicts; lighter_verified_paths_and_requested_checked_followups; routine_unchanged_memory_continuations; agent_deep_escalation',
            'evaluation_mode': ('competition' if self.config.competition_mode else
                'competition_rehearsal' if self.config.competition_rehearsal else
                'continual_learning' if self.config.carry_notes else 'fresh_attempts'),
            'research_rehearsal': self.config.research_rehearsal,
            'research_rehearsal_required': self.config.research_rehearsal_required,
            'branch_results': 'research_only_not_live_evidence' if self.config.research_rehearsal else 'disabled',
            'environment_service': 'official_api' if self.config.competition_mode else 'offline_cached',
            'harness': 'custom_harley_visual',
            'arc_verified_evaluation': False,
            'memory_within_game_and_resets': 'retained',
            'memory_across_full_attempts': 'retained_within_model_environment_batch' if self.config.carry_notes else 'cleared',
            'memory_across_models_or_environments': 'isolated',
            'app_restart': 'new_batch_without_automatic_memory_import',
            'official_submission': False}

    def record_competition_scorecard(self, receipt, *, status):
        """Persist the adapter's sanitized post-close score, never in-flight data."""
        if not self.config.competition_mode or not isinstance(receipt, dict):
            raise ValueError('A Competition Mode scorecard receipt is required.')
        json.dumps(receipt, allow_nan=False)
        self.competition_scorecard = deepcopy(receipt)
        return self._summary(status)

    def _summary(self, status):
        summary = {'version': 1, 'run_id': self.run_id, 'status': status,
            'experience_bridge': deepcopy(self.experience_receipt),
            'config': asdict(self.config), 'results': list(self.results),
            'comparisons': compare_results(self.results), 'output_dir': str(self.folder.resolve()),
            'level_results': deepcopy(self.level_results),
            'level_comparisons': compare_levels(self.level_results),
            'level_measurement': 'Observed level attempts, separated at accepted RESET or completion. '
                'Inputs include resets; planner inference belongs to the level where the decision began. '
                'Elapsed time includes pauses/recovery; unknown boundaries and timings remain unavailable. '
                'These experiment statistics are separate from ARC RHAE scoring.',
            'arc_scorecards': scorecards(self.results, self.config.model_ids, self.config.environment_ids),
            'arc_methodology_version': METHODOLOGY_VERSION,
            'official_score': False,
            'evaluation_protocol': self._evaluation_protocol(),
            **({'competition_scorecard': deepcopy(self.competition_scorecard)}
               if self.config.competition_mode and self.competition_scorecard is not None else {}),
            'measurement': 'Local trials. Initial reset excluded; accepted non-reset actions are moves. '
                'All accepted RESETs are counted separately. Errors/interruptions are not wins or losses. '
                'Optional local level retries keep failed visits and all their inputs in the same game trial; '
                'this is not an official competition submission. '
                'Fresh attempts share no working notes; learning mode carries own notes and public '
                'interaction evidence only within one model/environment batch. Repeated public-task '
                'learning trials are not directly comparable to a held-out Competition Mode evaluation.'}
        self._json(self.folder / 'summary.json', summary)
        fields = ('episode_id', 'model_id', 'environment_id', 'episode', 'outcome', 'reason',
            'moves', 'resets', 'total_actions', 'invalid_decisions', 'transport_failures', 'inference_failures', 'technical_failures',
            'recovered_decisions', 'inference_recoveries', 'recovery_pauses', 'levels_completed', 'win_levels',
            'elapsed_seconds', 'inference_seconds', 'environment_seconds', 'initial_frame_sha256',
            'format_repair_attempts', 'format_repair_successes', 'format_repair_seconds', 'routine_continuations',
            'arc_score_percent', 'arc_score_status', 'arc_score_provisional', 'arc_methodology_version')
        with io.StringIO(newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in self.results:
                # CSV is operator output, not a formula execution surface.
                writer.writerow({k: ("'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v)
                                 for k, v in row.items() if k in fields})
            encoded = stream.getvalue().encode('utf-8')
        self._write(self.folder / 'results.csv', encoded)
        with io.StringIO(newline='') as stream:
            fields = ('episode_id', 'model_id', 'environment_id', 'episode', 'level_id', 'level',
                'level_attempt', 'outcome', 'moves', 'resets', 'total_actions', 'decision_calls',
                'inference_seconds', 'environment_seconds', 'elapsed_seconds')
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in self.level_results:
                writer.writerow({key: "'" + value if isinstance(value, str) and value.startswith(('=', '+', '-', '@'))
                    else value for key, value in row.items() if key in fields})
            self._write(self.folder / 'levels.csv', stream.getvalue().encode('utf-8'))
        return summary

    def run(self, cancel, pause_event, on_event=None, *, on_rehearsal_preview=None):
        if self._used:
            raise RuntimeError('A recorded trial run cannot be replayed in place; create a new run.')
        self._used = True
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / 'frames').mkdir()
        self._event({'type': 'preparing', 'message': 'Recording model profiles and benchmark configuration'}, on_event)
        profiles = {model: self.profile_factory(model) for model in self.config.model_ids}
        harness = self._harness_identity()
        fingerprint = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True,
            ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()
        self._experience_harness_hash = fingerprint(harness)
        self._experience_profile_hashes = {model: fingerprint(profile) for model, profile in profiles.items()}
        self._event({'type': 'preparing', 'message': 'Checking hardware and runtime versions for the benchmark'}, on_event)
        self._json(self.folder / 'config.json', {'version': 1, 'run_id': self.run_id,
            'config': asdict(self.config), 'profiles': profiles,
            'benchmark_manifest': self._benchmark_manifest(profiles),
            'started_at': time.time(), 'harness': harness,
            'experience_bridge': deepcopy(EXPERIENCE_POLICY),
            'arc_scoring': {'methodology_version': METHODOLOGY_VERSION, 'official_score': False,
                'scope': ('Official service scorecard retrieved only after closing Competition Mode.'
                    if self.config.competition_mode else
                    'Published RHAE from native SDK per-level counters; local experimental trial protocol.')},
            'evaluation_protocol': self._evaluation_protocol(),
            'memory_mode': 'learning_checkpoint_within_model_environment' if self.config.carry_notes else 'fresh_each_attempt'})
        self._event({'type': 'started', 'config': asdict(self.config)}, on_event)
        self._summary('running')
        if self.session_factory is None:
            from .visual_interaction import VisualSession
            self.session_factory = VisualSession
        from .visual_decision import VisualDecisionError, VisualInferenceError
        status = 'complete'
        try:
            for model in self.config.model_ids:
                if cancel.is_set():
                    status = 'stopped'
                    break
                self._event({'type': 'preparing', 'message': 'Preparing the selected decision model · ' + model}, on_event)
                made = self.planner_factory(model)
                planner, cleanup = made if isinstance(made, tuple) else (made, None)
                try:
                    for environment in self.config.environment_ids:
                        notes = ''
                        learning_checkpoint = None
                        learning_evidence = None
                        for episode in range(1, self.config.repetitions + 1):
                            if cancel.is_set():
                                status = 'stopped'
                                break
                            identity = {'episode_id': uuid.uuid4().hex, 'model_id': model,
                                        'environment_id': environment, 'episode': episode}
                            session = None
                            self._level_tracker = None
                            initial_frame = None
                            learning_checkpoint_imported = False
                            started = self.clock()
                            outcome, reason, bad = 'incomplete', '', 0
                            recovery_pending = recovery_pause = False
                            recovery_kind, retry_delay = 'format', 0.
                            transport_pending = False
                            recovered_decisions = inference_recoveries = recovery_pauses = 0
                            native_runtime_diagnostics = []
                            inference_failure_kinds = {}
                            repeated_invalid = RepeatedInvalidResponse()
                            try:
                                self._event({'type': 'preparing', **identity,
                                    'message': 'Opening the trial environment and capturing its first observation'}, on_event)
                                session = self.session_factory(
                                    self.environment_factory(environment, self.config.seed),
                                    planner, self.config.goal)
                                if self.config.carry_notes and learning_evidence is not None and hasattr(session, 'evidence'):
                                    session.evidence = learning_evidence
                                session.start()
                                if self.config.research_rehearsal:
                                    def rehearsal_event(event, identity=identity):
                                        self._event({'type': 'rehearsal', **identity, **event}, on_event)
                                    preview_options = {}
                                    if callable(on_rehearsal_preview):
                                        def rehearsal_preview(event, identity=identity):
                                            # Direct worker-thread display delivery. No frame
                                            # storage, event journal, metrics or live status write.
                                            on_rehearsal_preview({**event, 'run_id': self.run_id, **identity})
                                        preview_options['preview_callback'] = rehearsal_preview
                                    session.enable_rehearsal(callback=rehearsal_event,
                                        competition=self.config.competition_mode or self.config.competition_rehearsal,
                                        required=self.config.research_rehearsal_required, **preview_options)
                                self._level_tracker = LevelTracker(session.state, identity,
                                    elapsed_seconds=self.clock()-started)
                                self._level_episode_id, self._episode_started = identity['episode_id'], started
                                if self.config.max_actions and hasattr(session, 'checkpoint_callback'):
                                    # Optional operator-selected experiment budget only.
                                    # Default zero leaves sequence execution unlimited.
                                    session.checkpoint_callback = lambda: (
                                        'Configured action budget reached.'
                                        if session.total_actions >= self.config.max_actions else None)
                                initial_frame = hashlib.sha256(session.state['observation']['frame_png']).hexdigest()
                                if self.config.carry_notes:
                                    restore = getattr(session, 'import_learning_checkpoint', None)
                                    if learning_checkpoint is not None and callable(restore):
                                        restore(deepcopy(learning_checkpoint))
                                        learning_checkpoint_imported = True
                                    else:
                                        # Compatibility for older custom session adapters.
                                        session.notes = notes
                                self._observe(session, identity, on_event)
                                while not session.state.get('terminal', False):
                                    if cancel.is_set():
                                        reason = 'Stopped by operator.'
                                        status = 'stopped'
                                        break
                                    paused = False
                                    while pause_event.is_set() and not cancel.is_set():
                                        if not paused:
                                            if not recovery_pause:
                                                self._event({'type': 'paused', **identity}, on_event)
                                            paused = True
                                        cancel.wait(.1)
                                    if cancel.is_set():
                                        continue
                                    if paused or recovery_pause:
                                        repeated_invalid.reset()
                                    if recovery_pause:
                                        recovery_pause = False
                                        bad = 0
                                    if retry_delay:
                                        # Event.wait allows Stop to interrupt the backoff.
                                        # Re-enter the pause/cancel checks before inference.
                                        cancel.wait(retry_delay)
                                        retry_delay = 0.
                                        continue
                                    if self.config.max_actions and session.total_actions >= self.config.max_actions:
                                        reason = 'Configured action budget reached.'
                                        break
                                    try:
                                        if recovery_pending:
                                            self._event({'type': 'recovery_attempt', **identity,
                                                'moves': session.moves, 'resets': session.resets,
                                                'sequence': session.state.get('sequence'),
                                                'game_unchanged': True, 'recovery_kind': recovery_kind}, on_event)
                                        self._event({'type': 'deciding', **identity, 'moves': session.moves,
                                                     'elapsed_seconds': self.clock() - started}, on_event)
                                        step = None
                                        before_actions, inference_before = session.total_actions, session.inference_seconds
                                        before_recovery_state = recovery_state(session)
                                        decision_id = uuid.uuid4().hex
                                        journal = {'actions': set(), 'inference_recorded': False}
                                        if hasattr(session, 'action_callback'):
                                            session.action_callback = lambda record: self._journal_action(
                                                session, record, identity, on_event, journal=journal,
                                                inference_before=inference_before, started=started, decision_id=decision_id)
                                        try:
                                            self._level_tracker.begin_decision()
                                            step = session.step(cancel)
                                        finally:
                                            self._level_tracker.charge_inference(max(0., session.inference_seconds-inference_before))
                                            if hasattr(session, 'action_callback'):
                                                session.action_callback = None
                                            self._journal_execution(session, step, identity, on_event,
                                                before_actions=before_actions, inference_before=inference_before,
                                                started=started, decision_id=decision_id, journal=journal)
                                    except (VisualDecisionError, VisualInferenceError) as exc:
                                        if cancel.is_set():
                                            continue
                                        bad += 1
                                        recovery_pending = True
                                        inference_failure = isinstance(exc, VisualInferenceError)
                                        failure = asdict(exc.failure) if inference_failure else None
                                        retry_inference = inference_failure and exc.failure.retry_same_request
                                        if inference_failure:
                                            kind = exc.failure.kind
                                            inference_failure_kinds[kind] = inference_failure_kinds.get(kind, 0) + 1
                                        recovery_kind = 'inference' if inference_failure else 'format'
                                        transport_pending = transport_pending or inference_failure
                                        diagnostic = getattr(exc, 'native_runtime_diagnostic', {})
                                        if diagnostic and diagnostic not in native_runtime_diagnostics:
                                            native_runtime_diagnostics.append(deepcopy(diagnostic))
                                        retry_delay = (INFERENCE_RETRY_DELAYS[min(bad - 1, len(INFERENCE_RETRY_DELAYS) - 1)]
                                            if retry_inference and bad < RECOVERY_PAUSE_THRESHOLD else 0.)
                                        decision_diagnostics = self._decision_diagnostics(planner)
                                        if inference_failure:
                                            repeated_invalid.reset()
                                            repetition = None
                                        else:
                                            repetition = repeated_invalid.observe(decision_diagnostics, exc,
                                                before=before_recovery_state, after=recovery_state(session))
                                        equivalent_empty = (repetition or {}).get('consecutive_equivalent', 0)
                                        repetition_diagnostic = ({'repeated_invalid_response': repetition}
                                            if repetition and max(repetition['consecutive_identical'], equivalent_empty) > 1 else {})
                                        self._event({'type': 'inference_error' if inference_failure else 'invalid_decision', **identity,
                                            'error': str(exc), 'consecutive': bad,
                                            'recovery_kind': recovery_kind, 'retry_after_seconds': retry_delay,
                                            'inference_seconds':max(0., session.inference_seconds-inference_before),
                                            **({'failure': failure, 'failure_stage':getattr(exc, 'failure_stage', 'planner'), 'action_submitted':False}
                                               if inference_failure else {}),
                                            'moves': session.moves, 'resets': session.resets,
                                            'sequence': session.state.get('sequence'), 'game_unchanged': True,
                                            **({'native_runtime_diagnostic': diagnostic} if diagnostic else {}),
                                            **repetition_diagnostic,
                                            'diagnostics': decision_diagnostics}, on_event)
                                        if (inference_failure and (bad >= RECOVERY_PAUSE_THRESHOLD or not retry_inference)
                                                or repeated_invalid.should_pause):
                                            # Retain the exact live environment, notes and frame. Resume
                                            # retries the decision; no fallback move or RESET is submitted.
                                            recovery_pause = True
                                            recovery_pauses += 1
                                            pause_event.set()
                                            self._event({'type': 'recovery_paused', **identity,
                                                'error': str(exc), 'consecutive': bad, 'recovery': True,
                                                'recovery_kind': recovery_kind,
                                                **({'failure': failure, 'failure_stage':getattr(exc, 'failure_stage', 'planner'), 'action_submitted':False}
                                                   if inference_failure else {}),
                                                **({'native_runtime_diagnostic': diagnostic} if diagnostic else {}),
                                                **repetition_diagnostic,
                                                'moves': session.moves, 'resets': session.resets,
                                                'sequence': session.state.get('sequence'), 'game_unchanged': True,
                                                'message': (exc.failure.operator_action + ' The live game is unchanged.'
                                                    if inference_failure and not retry_inference else
                                                    'Three decisions requested no operation on the same observation. '
                                                    'The live game is unchanged. Resume trial to retry.'
                                                    if repeated_invalid.should_pause and equivalent_empty else
                                                    'The same completed response was rejected three times on the unchanged observation. '
                                                    'The live game is unchanged. Resume trial to retry.'
                                                    if repeated_invalid.should_pause else
                                                    ('Inference' if inference_failure else 'Response')
                                                    + ' recovery paused; the live game is unchanged. Resume trial to retry.')}, on_event)
                                        continue
                                    bad = 0
                                    repeated_invalid.reset()
                                    if cancel.is_set() and not step:
                                        continue
                                    if recovery_pending:
                                        recovered_decisions += 1
                                        inference_recoveries += int(transport_pending)
                                        transport_pending = False
                                        recovery_pending = False
                                        self._event({'type': 'recovery_succeeded', **identity,
                                            'moves': session.moves, 'resets': session.resets,
                                            'sequence': session.state.get('sequence'),
                                            'recovery_kind': recovery_kind}, on_event)
                                if session.state.get('terminal'):
                                    outcome = session.state.get('outcome')
                                    if outcome not in ('win', 'loss'):
                                        raise RuntimeError('Environment terminal result has no verified win/loss state.')
                                    reason = session.state.get('public_status', '')
                            except Exception as exc:
                                if cancel.is_set():
                                    outcome, reason, status = 'incomplete', 'Stopped by operator.', 'stopped'
                                else:
                                    outcome, reason, status = 'error', str(exc), 'error'
                            finally:
                                if self._level_tracker is not None:
                                    self._level_tracker.finish(outcome, elapsed_seconds=self.clock()-started)
                                    self._publish_levels(self._level_tracker.rows, identity, on_event)
                                state = (session.state if session is not None else {}) or {}
                                row = {**identity, 'outcome': outcome, 'reason': reason,
                                    'initial_frame_sha256': initial_frame,
                                    'learning_checkpoint_imported': learning_checkpoint_imported,
                                    'environment_metadata': state.get('adapter_metadata', {}),
                                    'moves': getattr(session, 'moves', 0), 'resets': getattr(session, 'resets', 0),
                                    'total_actions': getattr(session, 'total_actions', 0),
                                    'invalid_decisions': getattr(session, 'invalid_decisions', 0),
                                    'transport_failures': getattr(session, 'transport_failures', 0),
                                    'inference_failures': getattr(session, 'inference_failures', 0),
                                    'inference_failure_kinds': inference_failure_kinds,
                                    'technical_failures': getattr(session, 'invalid_decisions', 0)
                                        + getattr(session, 'inference_failures', 0) + int(outcome == 'error'),
                                    'recovered_decisions': recovered_decisions,
                                    'inference_recoveries': inference_recoveries,
                                    'recovery_pauses': recovery_pauses,
                                    'format_repair_attempts': getattr(session, 'format_repair_attempts', 0),
                                    'format_repair_successes': getattr(session, 'format_repair_successes', 0),
                                    'format_repair_seconds': getattr(session, 'format_repair_seconds', 0.),
                                    'routine_continuations': getattr(session, 'routine_continuations', 0),
                                    'native_runtime_diagnostics': native_runtime_diagnostics,
                                    'inference_seconds': getattr(session, 'inference_seconds', 0),
                                    'environment_seconds': getattr(session, 'environment_seconds', 0),
                                    'elapsed_seconds': self.clock() - started,
                                    'levels_completed': state.get('levels_completed', 0),
                                    'win_levels': state.get('win_levels', 0)}
                                row['level_results'] = [deepcopy(level) for level in self.level_results
                                                        if level.get('episode_id') == identity['episode_id']]
                                row['arc_score'] = score_attempt(state.get('arc_scoring'), outcome)
                                row.update(arc_score_percent=row['arc_score']['score_percent'],
                                           arc_score_status=row['arc_score']['status'],
                                           arc_score_provisional=row['arc_score']['provisional'],
                                           arc_methodology_version=METHODOLOGY_VERSION)
                                self.results.append(row)
                                if session is not None:
                                    notes, learning_checkpoint = '', None
                                    learning_evidence = None
                                    try:
                                        if (self.config.carry_notes and outcome != 'error' and not cancel.is_set()
                                                and not getattr(session, '_uncertain', False)):
                                            export = getattr(session, 'export_learning_checkpoint', None)
                                            if callable(export):
                                                learning_checkpoint = deepcopy(export())
                                                if learning_checkpoint is not None:
                                                    notes = session.notes
                                            else:
                                                notes = session.notes
                                            learning_evidence = getattr(session, 'evidence', None)
                                        row['learning_checkpoint_available'] = learning_checkpoint is not None
                                    except Exception as exc:
                                        # Do not continue with incomplete/stale evidence if
                                        # a custom checkpoint adapter fails to export it.
                                        row['learning_checkpoint_error'] = type(exc).__name__
                                        row['learning_checkpoint_failure'] = {
                                            'stage':'export', 'error_type':type(exc).__name__,
                                            'actions_retried':False}
                                        row['learning_checkpoint_available'] = False
                                        row['technical_failures'] += 1
                                        notes, learning_checkpoint = '', None
                                        status = 'error'
                                    try:
                                        session.close()
                                        if self.config.research_rehearsal:
                                            row['research_rehearsal'] = True
                                            row['research_rehearsal_required'] = self.config.research_rehearsal_required
                                            row['rehearsal_costs'] = session.rehearsal.stats if session.rehearsal else {}
                                        if getattr(session, 'close_error', None):
                                            raise RuntimeError(session.close_error)
                                    except Exception as exc:
                                        row['cleanup_error'] = str(exc)
                                        row['learning_checkpoint_available'] = False
                                        row['technical_failures'] += 1
                                        notes, learning_checkpoint = '', None
                                        status = 'error'
                                    if self.config.competition_rehearsal:
                                        final_score = getattr(getattr(session, 'environment', None), 'final_score', None)
                                        row['arc_score'] = score_attempt(final_score, outcome)
                                        row.update(arc_score_percent=row['arc_score']['score_percent'],
                                            arc_score_status=row['arc_score']['status'],
                                            arc_score_provisional=row['arc_score']['provisional'])
                                self._stage_experience(session, identity, row)
                                self._summary(status if status != 'complete' else 'running')
                                self._event({'type': 'episode_finished', **identity, 'result': row}, on_event)
                            if status in ('error', 'stopped'):
                                break
                        if status in ('error', 'stopped'):
                            break
                finally:
                    if cleanup:
                        cleanup()
                if status in ('error', 'stopped'):
                    break
        except Exception as exc:
            status = 'stopped' if cancel.is_set() else 'error'
            self._event({'type': 'error', 'error': str(exc)}, on_event)
        self._publish_experience()
        summary = self._summary(status)
        self._event({'type': 'finished', 'summary': summary}, on_event)
        return summary

    @staticmethod
    def _harness_identity():
        from .benchmark_manifest import VISUAL_DECISION_SOURCES
        names = ('visual_trials.py', *VISUAL_DECISION_SOURCES,
                 'visual_experience.py', 'expert_library.py',
                 'strata_vision.py', 'strata_vision_server.py', 'gpu_resource_leases.py',
                 'vision_messages.py', 'strata_tools.py', 'strata_runtime.py', 'strata_qwen36.py',
                 'model_runtimes.py', 'structured_json.py', 'structured_response.py', 'schema_correction.py', 'schema_presentation.py', 'trial_models.py',
                 'local_model_registry.py', 'vision_defaults.py', 'arc_environment.py',
                 'arc_competition.py', 'arc_competition_worker.py',
                 'arc_environment_worker.py', 'arc_scoring.py', 'conversation.py',
                 'cached_llama.py', 'qwen_reasoned_tools.py', 'action_sequences.py', 'visual_level_stats.py',
                 'fast_controller.py', 'fast_controller_runtime.py', 'controller_delegation.py', 'rehearsal_contract.py', 'rehearsal_environment.py',
                 'rehearsal_model.py', 'rehearsal_runtime.py',
                 'visual_residency.py')
        return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in names if Path(__file__).with_name(name).is_file()}
