import base64
from copy import deepcopy
import json
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from pandora.conversation import LocalGenerationError, LocalServiceError
from pandora.visual_decision import VisualDecisionError
from pandora.visual_trials import TrialConfig, TrialRunner, compare_results
from pandora.arc_scoring import VERIFIED_SDK_SHA256


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg==')


def test_decision_diagnostics_retains_compact_correction_failure_without_private_payload():
    failure = dict(category='semantic_violation', phase='schema_correction', validator='measure_expression',
                   pointer='/rehearsal/measure/expr', syntax_issue='invalid_operand', received_token='mask',
                   token_index=2, character_offset=6)
    planner = Mock(last_receipt=dict(response_text='public', schema_correction_failure=dict(failure,
        private_reasoning='PRIVATE', rejected_patch='PRIVATE'),
        schema_correction_skipped='identical_failed_response_and_schema', private_reasoning='PRIVATE'))
    diagnostic = TrialRunner._decision_diagnostics(planner)
    assert diagnostic['schema_correction_failure'] == failure
    assert diagnostic['schema_correction_skipped'] == 'identical_failed_response_and_schema'
    assert 'PRIVATE' not in json.dumps(diagnostic)


def test_atomic_snapshot_retries_transient_reader_lock_and_uses_unique_temporaries(tmp_path, monkeypatch):
    runner = TrialRunner.__new__(TrialRunner)
    runner.storage = Mock()
    path = tmp_path / 'progress.json'
    path.write_bytes(b'old')
    replace = Path.replace
    attempts, delays = [], []

    def temporarily_locked(source, destination):
        attempts.append(source)
        if len(attempts) <= 2:
            assert destination.read_bytes() == b'old'
            raise PermissionError('Reader sharing lock')
        return replace(source, destination)

    monkeypatch.setattr(Path, 'replace', temporarily_locked)
    monkeypatch.setattr('pandora.visual_trials.time.sleep', delays.append)
    runner._write(path, b'updated')
    assert path.read_bytes() == b'updated' and delays == [.02, .04]
    assert attempts[0] == attempts[1] == attempts[2]
    runner.storage.commit.assert_called_once_with(runner.storage.reserve.return_value, 4)
    runner._write(path, b'latest')
    assert attempts[-1] != attempts[0] and not list(tmp_path.glob('*.tmp'))


def test_atomic_snapshot_persistent_lock_preserves_previous_file_and_releases_reservation(tmp_path, monkeypatch):
    runner = TrialRunner.__new__(TrialRunner)
    runner.storage = Mock()
    path = tmp_path / 'progress.json'
    path.write_bytes(b'previous')
    error = PermissionError('Persistent reader sharing lock')
    replacement = Mock(side_effect=error)
    delays = []
    monkeypatch.setattr(Path, 'replace', replacement)
    monkeypatch.setattr('pandora.visual_trials.time.sleep', delays.append)
    with pytest.raises(PermissionError) as raised:
        runner._write(path, b'new snapshot')
    assert raised.value is error and replacement.call_count == 8
    assert len(delays) == 7 and sum(delays) == pytest.approx(2.54)
    assert path.read_bytes() == b'previous' and not list(tmp_path.glob('*.tmp'))
    runner.storage.commit.assert_called_once_with(runner.storage.reserve.return_value, 0)


def test_atomic_snapshot_cleanup_failure_keeps_original_error_and_accounts_leftover(tmp_path, monkeypatch):
    runner = TrialRunner.__new__(TrialRunner)
    runner.storage = Mock()
    path = tmp_path / 'progress.json'
    path.write_bytes(b'previous')
    error = PermissionError('Original replacement failure')
    monkeypatch.setattr(Path, 'replace', Mock(side_effect=error))
    monkeypatch.setattr(Path, 'unlink', Mock(side_effect=PermissionError('Cleanup sharing lock')))
    monkeypatch.setattr('pandora.visual_trials.time.sleep', lambda duration: None)
    with pytest.raises(PermissionError) as raised:
        runner._write(path, b'new snapshot')
    assert raised.value is error and path.read_bytes() == b'previous'
    leftovers = list(tmp_path.glob('*.tmp'))
    assert len(leftovers) == 1 and leftovers[0].read_bytes() == b'new snapshot'
    runner.storage.commit.assert_called_once_with(runner.storage.reserve.return_value, len(b'new snapshot'))


class Environment:
    def __init__(self, *, terminal_at=2, fail_reset=False):
        self.n = 0
        self.terminal_at = terminal_at
        self.closed = False
        self.fail_reset = fail_reset
        self.reset_count = 0

    def state(self):
        observation = {'frame_png': PNG, 'width': 1, 'height': 1}
        return {'observation': observation, 'observation_frames': [observation],
            'action_schema': {'type': 'object', 'properties': {'id': {'enum': ['ACTION1', 'RESET']}},
                'required': ['id'], 'additionalProperties': False},
            'terminal': self.n >= self.terminal_at,
            'outcome': 'win' if self.n >= self.terminal_at else 'running',
            'public_status': 'WIN' if self.n >= self.terminal_at else 'PLAYING',
            'levels_completed': int(self.n >= self.terminal_at), 'win_levels': 1, 'sequence': self.n}

    def reset(self):
        self.reset_count += 1
        if self.fail_reset:
            raise RuntimeError('fixture reset failure')
        return self.state()

    def step(self, action, request_id):
        self.n += 1
        return self.state()

    def close(self):
        self.closed = True


class Planner:
    def __init__(self, *, invalid=0, cancel=None, reset=False):
        self.invalid, self.cancel, self.reset = invalid, cancel, reset
        self.last_receipt = {}
        self.notes_seen = []

    def decide(self, observation, **kwargs):
        assert set(observation) == {'frame_png', 'width', 'height'}
        assert 'levels_completed' not in kwargs and 'outcome' not in kwargs
        self.notes_seen.append(kwargs['notes'])
        self.last_receipt = {'metrics': {'output_tokens': 10}}
        if self.invalid:
            self.invalid -= 1
            raise VisualDecisionError('Return one valid JSON action.')
        if self.cancel:
            self.cancel.set()
        return {'action': {'id': 'RESET' if self.reset else 'ACTION1'},
                'notes': 'Own observation summary.', 'reason': 'Try an available action.'}


def make_runner(tmp_path, config=None, planner=None, env_factory=None):
    created = []
    def environment_factory(_id, _seed):
        env = env_factory() if env_factory else Environment()
        created.append(env)
        return env
    p = planner or Planner()
    runner = TrialRunner(config or TrialConfig(('model',), ('fixture',), repetitions=2), tmp_path,
                         environment_factory, lambda model: p)
    return runner, p, created


def test_full_attempts_record_exact_moves_frames_and_no_cross_attempt_notes(tmp_path):
    runner, planner, environments = make_runner(tmp_path)
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete'
    assert [r['moves'] for r in result['results']] == [2, 2]
    assert [r['outcome'] for r in result['results']] == ['win', 'win']
    assert planner.notes_seen == ['', 'Own observation summary.', '', 'Own observation summary.']
    assert all(env.closed for env in environments)
    assert len(list((runner.folder / 'frames').glob('*.png'))) == 1
    assert (runner.folder / 'results.csv').read_text().count('\n') == 3
    assert json.loads((runner.folder / 'summary.json').read_text())['official_score'] is False
    assert result['comparisons'][0]['mean_moves_on_wins'] == 2
    assert 'frame_png' not in (runner.folder / 'events.jsonl').read_text()
    assert any(e['type'] == 'observation' and e['frame_png'] == PNG for e in events)
    with pytest.raises(RuntimeError, match='replayed'):
        runner.run(threading.Event(), threading.Event())


def test_learning_mode_retains_only_own_notes_within_same_model_environment(tmp_path):
    config = TrialConfig(('one', 'two'), ('a', 'b'), repetitions=2, carry_notes=True)
    runner, planner, _ = make_runner(tmp_path, config, env_factory=lambda: Environment(terminal_at=1))
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete'
    assert planner.notes_seen == ['', 'Own observation summary.'] * 4


@pytest.mark.parametrize('carry', [True, False])
def test_learning_handoff_has_actual_terminal_frame_and_partial_prefix_without_replay(tmp_path, carry):
    from tests.test_visual_decision import frame
    class DistinctFrameEnvironment(Environment):
        def state(self):
            state = super().state()
            observation = frame((10+self.n, 40, 90, 255))
            state.update(observation=observation, observation_frames=[observation],
                         hidden_strategy='DO_NOT_FORWARD_EVALUATOR_DATA')
            return state
    class LearningPlanner(Planner):
        def __init__(self):
            super().__init__()
            self.calls = []
        def decide(self, observation, **kwargs):
            self.calls.append((deepcopy(observation),
                {key:deepcopy(value) for key, value in kwargs.items() if key != 'cancel'}))
            decision = super().decide(observation, **kwargs)
            decision.pop('action')
            decision['actions'] = [{'id':'ACTION1'}] * (3 if len(self.calls) == 1 else 1)
            decision['notes'] = 'Prediction written before the resulting frame.'
            return decision
    environments = []
    def make_environment(_game, _seed):
        environment = DistinctFrameEnvironment(terminal_at=1 if not environments else 2)
        environments.append(environment)
        return environment
    planner = LearningPlanner()
    runner = TrialRunner(TrialConfig(('model',), ('fixture',), repetitions=2, carry_notes=carry),
                         tmp_path, make_environment, lambda _:planner)
    summary = runner.run(threading.Event(), threading.Event())
    assert summary['status'] == 'complete'
    assert [environment.n for environment in environments] == [1,2]
    assert len(planner.calls) == 3  # No terminal-summary inference or tail replay.
    first_new_frame, first_new_input = planner.calls[1]
    assert first_new_input['recent'] == [] and 'execution' not in first_new_input
    assert 'previous_session' not in planner.calls[0][1]
    assert 'previous_session' not in planner.calls[2][1]  # Consumed after a new accepted action.
    if carry:
        checkpoint = first_new_input['previous_session']
        assert set(checkpoint) == {'version', 'notes', 'final_observation', 'last_execution',
            'executed_action_runs', 'accepted_action_count', 'session_ended', 'terminal_observed'}
        assert checkpoint['final_observation'] == environments[0].state()['observation']
        assert checkpoint['final_observation']['frame_png'] != first_new_frame['frame_png']
        assert checkpoint['notes'] == first_new_input['notes'] == 'Prediction written before the resulting frame.'
        assert checkpoint['terminal_observed'] is True and checkpoint['session_ended'] is True
        assert checkpoint['accepted_action_count'] == 1
        assert checkpoint['executed_action_runs'] == [{'action':{'id':'ACTION1'}, 'count':1}]
        assert checkpoint['last_execution']['planned'] == 3
        assert checkpoint['last_execution']['completed'] == 1
        assert len(checkpoint['last_execution']['remaining_actions']) == 2
        assert 'DO_NOT_FORWARD_EVALUATOR_DATA' not in repr(checkpoint)
        assert summary['results'][1]['learning_checkpoint_imported'] is True
    else:
        assert 'previous_session' not in first_new_input and first_new_input['notes'] == ''
        assert all(not row['learning_checkpoint_available'] for row in summary['results'])
        assert all(not row['learning_checkpoint_imported'] for row in summary['results'])
    assert 'frame_png' not in (runner.folder/'summary.json').read_text()


def test_learning_checkpoints_do_not_cross_model_game_or_new_batch(tmp_path):
    class RecordingPlanner(Planner):
        def __init__(self):
            super().__init__()
            self.previous = []
        def decide(self, observation, **kwargs):
            self.previous.append(deepcopy(kwargs.get('previous_session')))
            return super().decide(observation, **kwargs)
    config = TrialConfig(('one', 'two'), ('a', 'b'), repetitions=2, carry_notes=True)
    planner = RecordingPlanner()
    for batch in ('first', 'second'):
        runner, _, _ = make_runner(tmp_path/batch, config, planner=planner,
                                  env_factory=lambda: Environment(terminal_at=1))
        assert runner.run(threading.Event(), threading.Event())['status'] == 'complete'
    assert [value is not None for value in planner.previous] == [False, True] * 8
    assert planner.notes_seen == ['', 'Own observation summary.'] * 8


def test_uncertain_attempt_never_exports_or_reuses_a_learning_checkpoint(tmp_path):
    from pandora.visual_interaction import VisualSession
    exports, sessions, environments = [], [], []
    class TrackedSession(VisualSession):
        def __init__(self, *args):
            super().__init__(*args)
            sessions.append(self)
        def export_learning_checkpoint(self):
            exports.append(self)
            return super().export_learning_checkpoint()
    class UncertainEnvironment(Environment):
        def step(self, action, request_id):
            self.n += 1
            raise RuntimeError('Acknowledgement lost after submission.')
    def make_environment(_game, _seed):
        env = Environment(terminal_at=1) if not environments else UncertainEnvironment()
        environments.append(env)
        return env
    runner = TrialRunner(TrialConfig(('model',), ('fixture',), repetitions=3, carry_notes=True),
        tmp_path, make_environment, lambda _:Planner(), session_factory=TrackedSession)
    summary = runner.run(threading.Event(), threading.Event())
    assert summary['status'] == 'error' and len(summary['results']) == 2
    assert exports == [sessions[0]] and sessions[1]._uncertain
    assert summary['results'][1]['learning_checkpoint_imported'] is True
    assert summary['results'][1]['learning_checkpoint_available'] is False
    assert all(environment.closed for environment in environments)


def test_checkpoint_export_failure_keeps_game_result_closes_and_stops_before_reuse(tmp_path):
    from pandora.visual_interaction import VisualSession
    class BrokenCheckpointSession(VisualSession):
        def export_learning_checkpoint(self):
            raise ValueError('A custom checkpoint could not be validated.')
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=2, carry_notes=True),
        env_factory=lambda:Environment(terminal_at=1))
    runner.session_factory = BrokenCheckpointSession
    events = []
    summary = runner.run(threading.Event(), threading.Event(), events.append)
    assert summary['status'] == 'error' and len(summary['results']) == len(environments) == 1
    row = summary['results'][0]
    assert row['outcome'] == 'win' and row['technical_failures'] == 1
    assert row['learning_checkpoint_error'] == 'ValueError'
    assert row['learning_checkpoint_failure'] == {'stage':'export', 'error_type':'ValueError', 'actions_retried':False}
    assert row['learning_checkpoint_imported'] is row['learning_checkpoint_available'] is False
    assert environments[0].closed and environments[0].n == 1
    assert next(event for event in events if event['type'] == 'episode_finished')['result'] == row


def test_legacy_session_notes_fallback_and_fresh_mode_never_call_checkpoint_api(tmp_path):
    from pandora.visual_interaction import VisualSession
    class NotesOnlySession(VisualSession):
        export_learning_checkpoint = import_learning_checkpoint = None
    class ForbiddenCheckpointSession(VisualSession):
        def export_learning_checkpoint(self):
            raise AssertionError('Fresh attempts must not export.')
        def import_learning_checkpoint(self, checkpoint):
            raise AssertionError('Fresh attempts must not import.')
    for carry, session_type in [(True, NotesOnlySession), (False, ForbiddenCheckpointSession)]:
        runner, planner, environments = make_runner(tmp_path/str(carry),
            TrialConfig(('model',), ('fixture',), repetitions=2, carry_notes=carry),
            env_factory=lambda:Environment(terminal_at=1))
        runner.session_factory = session_type
        summary = runner.run(threading.Event(), threading.Event())
        assert summary['status'] == 'complete' and all(environment.closed for environment in environments)
        assert planner.notes_seen == ['', 'Own observation summary.' if carry else '']
        assert all(not row['learning_checkpoint_available'] for row in summary['results'])


def test_environment_cleanup_failure_clears_prepared_learning_checkpoint(tmp_path):
    class BadCleanupEnvironment(Environment):
        def close(self):
            self.closed = True
            raise OSError('Environment cleanup failed.')
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=2, carry_notes=True),
        env_factory=lambda:BadCleanupEnvironment(terminal_at=1))
    summary = runner.run(threading.Event(), threading.Event())
    assert summary['status'] == 'error' and len(summary['results']) == len(environments) == 1
    row = summary['results'][0]
    assert row['outcome'] == 'win' and row['technical_failures'] == 1
    assert row['cleanup_error'] == 'Environment cleanup failed.'
    assert row['learning_checkpoint_available'] is False and environments[0].closed


def test_optional_budget_is_incomplete_not_a_loss_or_win(tmp_path):
    config = TrialConfig(('model',), ('fixture',), repetitions=1, max_actions=1)
    runner, _, _ = make_runner(tmp_path, config)
    result = runner.run(threading.Event(), threading.Event())
    assert result['results'][0]['outcome'] == 'incomplete'
    assert result['comparisons'][0]['terminal_attempts'] == 0
    assert result['comparisons'][0]['mean_moves_on_wins'] is None


def test_invalid_model_output_retries_without_inventing_or_counting_a_move(tmp_path):
    class DiagnosedPlanner(Planner):
        def decide(self, observation, **kwargs):
            try:
                return super().decide(observation, **kwargs)
            except VisualDecisionError:
                self.last_receipt.update(response_text='{"action":{"id":"ACTION1"}}',
                    response_validation={'missing':['notes', 'reason']},
                    current_image={'rgba_sha256':'fixture-hash'}, private_reasoning='must not be logged')
                raise
    runner, planner, environments = make_runner(tmp_path, planner=DiagnosedPlanner(invalid=1))
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete'
    assert result['results'][0]['invalid_decisions'] == 1
    assert result['results'][0]['moves'] == 2
    assert result['results'][0]['recovered_decisions'] == 1
    assert result['results'][0]['technical_failures'] == 1
    assert environments[0].reset_count == 1
    rejected = next(e for e in events if e['type'] == 'invalid_decision')
    assert rejected['game_unchanged'] is True and rejected['sequence'] == 0
    assert rejected['diagnostics']['response_text'] == '{"action":{"id":"ACTION1"}}'
    assert 'private_reasoning' not in rejected['diagnostics']
    assert rejected['diagnostics']['response_validation']['missing'] == ['notes', 'reason']
    assert [e['type'] for e in events if e['type'].startswith('recovery_')] == ['recovery_attempt', 'recovery_succeeded']


def test_repeated_invalid_output_keeps_retrying_same_game_without_pause(tmp_path):
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=Planner(invalid=5))
    cancel, pause = threading.Event(), threading.Event()
    output, events = [], []
    thread = threading.Thread(target=lambda: output.append(runner.run(cancel, pause, events.append)))
    thread.start()
    try:
        thread.join(5)
        assert not thread.is_alive() and not pause.is_set()
        assert not any(e['type'] == 'recovery_paused' for e in events)
        assert [e['consecutive'] for e in events if e['type'] == 'invalid_decision'] == [1, 2, 3, 4, 5]
        result = output[0]
        assert result['status'] == 'complete'
        row = result['results'][0]
        assert row['outcome'] == 'win' and row['moves'] == 2
        assert row['invalid_decisions'] == row['technical_failures'] == 5
        assert row['recovery_pauses'] == 0 and row['recovered_decisions'] == 1
        assert environments[0].reset_count == 1 and environments[0].closed
        assert result['comparisons'][0]['losses'] == 0
        assert sum(e['type'] == 'recovery_succeeded' for e in events) == 1
    finally:
        cancel.set()
        thread.join(3)


def test_stop_during_format_recovery_is_incomplete_not_game_loss(tmp_path):
    runner, _, environments = make_runner(tmp_path, planner=Planner(invalid=5))
    cancel, pause = threading.Event(), threading.Event()
    def event(row):
        if row['type'] == 'invalid_decision' and row['consecutive'] == 3:
            assert not environments[0].closed
            cancel.set()
    result = runner.run(cancel, pause, event)
    assert result['status'] == 'stopped'
    assert result['results'][0]['outcome'] == 'incomplete'
    assert result['results'][0]['technical_failures'] == 3
    assert result['comparisons'][0]['terminal_attempts'] == 0
    assert environments[0].n == 0 and environments[0].reset_count == 1 and environments[0].closed


class RepeatedRejectedPlanner(Planner):
    def __init__(self, invalid, *, fail_after=0):
        super().__init__(invalid=invalid)
        self.fail_after = fail_after

    def decide(self, observation, **kwargs):
        if self.fail_after:
            self.fail_after -= 1
            invalid, self.invalid = self.invalid, 0
            result = super().decide(observation, **kwargs)
            self.invalid = invalid
            return result
        try:
            return super().decide(observation, **kwargs)
        except VisualDecisionError:
            self.last_receipt.update(response_text='{"next_reasoning":"auto","next_reasoning":null}',
                response_validation={'category': 'invalid_json', 'message': 'Duplicate JSON fields.'})
            self.last_receipt['metrics']['agent_provider_finish_reason'] = 'stop'
            raise


@pytest.mark.parametrize('equivalent_empty', [False, True])
def test_identical_completed_rejections_pause_then_resume_same_game_with_fresh_retry_count(tmp_path, equivalent_empty):
    class EmptyPlanner(RepeatedRejectedPlanner):
        def decide(self, observation, **kwargs):
            try:
                return super().decide(observation, **kwargs)
            except VisualDecisionError:
                self.last_receipt.update(
                    response_text=json.dumps(dict(actions=[], notes='', reason=f'Explanation {self.invalid}')),
                    response_validation=dict(category='schema_violation', validator='minItems',
                                             constraint=1, path=['actions']))
                raise
    planner = (EmptyPlanner if equivalent_empty else RepeatedRejectedPlanner)(4, fail_after=1)
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner)
    cancel, pause, reached = threading.Event(), threading.Event(), threading.Event()
    output, events = [], []
    def event(row):
        events.append(row)
        if row['type'] == 'recovery_paused':
            reached.set()
    thread = threading.Thread(target=lambda: output.append(runner.run(cancel, pause, event)))
    thread.start()
    try:
        assert reached.wait(3)
        assert pause.is_set() and not environments[0].closed
        assert environments[0].n == environments[0].reset_count == 1
        assert len(planner.notes_seen) == 4 and not runner.results
        progress = json.loads((runner.folder/'progress.json').read_text())
        assert progress['status'] == 'paused' and progress['recovery_kind'] == 'format'
        repeated = progress['repeated_invalid_response']
        assert repeated['consecutive_identical'] == (1 if equivalent_empty else 3)
        if equivalent_empty:
            assert repeated['consecutive_equivalent'] == 3
            assert 'no operation' in next(e for e in events if e['type'] == 'recovery_paused')['message']
        pause.clear()
        thread.join(3)
        assert not thread.is_alive()
        result = output[0]
        row = result['results'][0]
        assert result['status'] == 'complete' and row['outcome'] == 'win'
        assert row['invalid_decisions'] == row['technical_failures'] == 4
        assert row['moves'] == row['total_actions'] == 2 and row['resets'] == 0
        assert row['recovery_pauses'] == row['recovered_decisions'] == 1
        assert environments[0].reset_count == 1 and environments[0].closed
        assert planner.notes_seen[1:] == ['Own observation summary.'] * 5
        assert [e['consecutive'] for e in events if e['type'] == 'invalid_decision'] == [1, 2, 3, 1]
        assert sum(e['type'] == 'recovery_attempt' for e in events) == 4
        assert sum(e['type'] == 'recovery_paused' for e in events) == 1
    finally:
        cancel.set()
        thread.join(3)


@pytest.mark.parametrize('change', ['response', 'validation', 'incomplete'])
def test_changing_or_incomplete_invalid_receipts_keep_retrying(tmp_path, change):
    class ChangingPlanner(RepeatedRejectedPlanner):
        def decide(self, observation, **kwargs):
            try:
                return super().decide(observation, **kwargs)
            except VisualDecisionError:
                if change == 'response':
                    self.last_receipt['response_text'] += ' ' * self.invalid
                elif change == 'validation':
                    self.last_receipt['response_validation']['message'] += str(self.invalid)
                else:
                    self.last_receipt['metrics']['agent_provider_finish_reason'] = 'length'
                raise
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=ChangingPlanner(5))
    cancel, pause, events = threading.Event(), threading.Event(), []
    def event(row):
        events.append(row)
        if row['type'] == 'recovery_paused':
            cancel.set()
    result = runner.run(cancel, pause, event)
    assert result['status'] == 'complete' and result['results'][0]['moves'] == 2
    assert result['results'][0]['invalid_decisions'] == 5
    assert not pause.is_set() and environments[0].reset_count == 1
    assert not any(row['type'] == 'recovery_paused' for row in events)


class InterruptedPlanner(Planner):
    def __init__(self, failures, *, fail_after=0):
        super().__init__()
        self.failures, self.fail_after = failures, fail_after
        self.calls = []

    def decide(self, observation, **kwargs):
        from copy import deepcopy
        self.calls.append((deepcopy(observation),
            {key: deepcopy(value) for key, value in kwargs.items() if key != 'cancel'}))
        if len(self.calls) > self.fail_after and self.failures:
            self.failures -= 1
            error = LocalServiceError('Local chat stream failed: connection reset.')
            error.native_runtime_diagnostic = {'id':'native-crash', 'path':'diagnostics/native-crash.json',
                'event':'unexpected_exit', 'exit_code':1, 'exit_code_hex':'0x00000001'}
            raise error
        return super().decide(observation, **kwargs)


def test_inference_disconnect_retries_same_live_game_without_reset_or_action_replay(tmp_path, monkeypatch):
    monkeypatch.setattr('pandora.visual_trials.INFERENCE_RETRY_DELAYS', (.01, .02))
    planner = InterruptedPlanner(1, fail_after=1)
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner)
    events = []
    summary = runner.run(threading.Event(), threading.Event(), events.append)
    row = summary['results'][0]
    assert summary['status'] == 'complete' and row['outcome'] == 'win'
    assert row['moves'] == row['total_actions'] == environments[0].n == 2
    assert row['resets'] == row['invalid_decisions'] == 0
    assert row['transport_failures'] == row['technical_failures'] == 1
    assert row['inference_recoveries'] == row['recovered_decisions'] == 1
    assert row['native_runtime_diagnostics'][0]['id'] == 'native-crash'
    assert environments[0].reset_count == 1 and len(environments) == 1
    assert planner.calls[1] == planner.calls[2]
    assert planner.calls[2][1]['notes'] == 'Own observation summary.'
    assert planner.calls[2][1]['execution']['completed'] == 1
    interruption = next(event for event in events if event['type'] == 'inference_error')
    assert interruption['game_unchanged'] is True and interruption['sequence'] == 1
    assert interruption['retry_after_seconds'] == .01 and interruption['recovery_kind'] == 'inference'
    assert interruption['native_runtime_diagnostic']['path'] == 'diagnostics/native-crash.json'
    assert not any(event['type'] == 'invalid_decision' for event in events)
    assert [event['total_actions'] for event in events if event['type'] == 'decision'] == [1, 2]
    assert summary['comparisons'][0]['transport_failures'] == 1
    assert summary['comparisons'][0]['losses'] == summary['comparisons'][0]['errors'] == 0
    assert 'transport_failures' in (runner.folder/'results.csv').read_text()


def test_repeated_inference_disconnects_pause_then_resume_same_live_game(tmp_path, monkeypatch):
    monkeypatch.setattr('pandora.visual_trials.INFERENCE_RETRY_DELAYS', (.01, .02))
    planner = InterruptedPlanner(3, fail_after=1)
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner)
    cancel, pause, reached = threading.Event(), threading.Event(), threading.Event()
    output, events = [], []
    def event(row):
        events.append(row)
        if row['type'] == 'recovery_paused':
            reached.set()
    thread = threading.Thread(target=lambda: output.append(runner.run(cancel, pause, event)))
    thread.start()
    try:
        assert reached.wait(3)
        assert pause.is_set() and not environments[0].closed
        assert environments[0].n == 1 and environments[0].reset_count == 1
        assert len(planner.calls) == 4 and not runner.results
        progress = json.loads((runner.folder/'progress.json').read_text())
        assert progress['status'] == 'paused' and progress['recovery_kind'] == 'inference'
        assert progress['native_runtime_diagnostic']['id'] == 'native-crash'
        pause.clear()
        thread.join(3)
        assert not thread.is_alive()
        row = output[0]['results'][0]
        assert output[0]['status'] == 'complete' and row['outcome'] == 'win'
        assert row['transport_failures'] == row['technical_failures'] == 3
        assert row['invalid_decisions'] == 0 and row['moves'] == 2
        assert row['recovery_pauses'] == row['inference_recoveries'] == 1
        assert environments[0].reset_count == 1 and environments[0].closed
        assert all(call == planner.calls[1] for call in planner.calls[1:])
        assert [event['retry_after_seconds'] for event in events if event['type'] == 'inference_error'] == [.01, .02, 0]
    finally:
        cancel.set()
        thread.join(3)


def test_stop_interrupts_inference_backoff_without_another_decision(tmp_path, monkeypatch):
    monkeypatch.setattr('pandora.visual_trials.INFERENCE_RETRY_DELAYS', (30., 30.))
    waiting = threading.Event()
    class Cancellation(threading.Event):
        def wait(self, timeout=None):
            if timeout == 30.:
                waiting.set()
            return super().wait(timeout)
    cancel, pause = Cancellation(), threading.Event()
    planner = InterruptedPlanner(5)
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner)
    output = []
    thread = threading.Thread(target=lambda: output.append(runner.run(cancel, pause)))
    thread.start()
    try:
        assert waiting.wait(3)
        assert environments[0].n == 0 and not environments[0].closed
        cancel.set()
        thread.join(3)
        assert not thread.is_alive()
        row = output[0]['results'][0]
        assert output[0]['status'] == 'stopped' and row['outcome'] == 'incomplete'
        assert row['technical_failures'] == row['transport_failures'] == 1
        assert row['invalid_decisions'] == row['moves'] == row['inference_recoveries'] == 0
        assert len(planner.calls) == 1 and environments[0].closed
    finally:
        cancel.set()
        thread.join(3)


def test_environment_service_failure_stays_terminal_technical_error_without_retry(tmp_path):
    class UncertainEnvironment(Environment):
        def step(self, action, request_id):
            self.n += 1
            raise LocalServiceError('Environment acknowledgement lost.')
    runner, planner, environments = make_runner(tmp_path, env_factory=UncertainEnvironment)
    events = []
    summary = runner.run(threading.Event(), threading.Event(), events.append)
    row = summary['results'][0]
    assert summary['status'] == 'error' and row['outcome'] == 'error'
    assert row['transport_failures'] == row['invalid_decisions'] == row['moves'] == 0
    assert row['technical_failures'] == environments[0].n == len(planner.notes_seen) == 1
    assert environments[0].reset_count == 1 and environments[0].closed
    assert not any(event['type'] in ('inference_error', 'recovery_attempt') for event in events)


@pytest.mark.parametrize('error,kind', [
    (LocalGenerationError('Output exhausted.', finish_reason='length', recoverable=True), 'output_budget'),
    (LocalGenerationError('Context exhausted.', finish_reason='length', recoverable=True,
                          metrics={'agent_context_truncated':True}), 'context'),
    (LocalServiceError('Unsupported schema.', failure_kind='configuration'), 'configuration'),
    (LocalServiceError('Unknown service error.'), 'service')])
def test_nontransient_inference_failure_pauses_immediately_without_unchanged_retry(tmp_path, error, kind):
    class BlockedPlanner(Planner):
        calls = 0
        def decide(self, observation, **kwargs):
            self.calls += 1
            if self.calls > 1:
                raise error
            return super().decide(observation, **kwargs)
    planner = BlockedPlanner()
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner)
    cancel, pause, events = threading.Event(), threading.Event(), []
    def event(row):
        events.append(row)
        if row['type'] == 'recovery_paused':
            assert pause.is_set() and not environments[0].closed
            assert environments[0].n == environments[0].reset_count == 1
            assert row['consecutive'] == 1 and row['failure']['kind'] == kind
            assert row['failure']['retry_same_request'] is False
            assert row['failure_stage'] == 'planner' and row['action_submitted'] is False
            cancel.set()
    summary = runner.run(cancel, pause, event)
    row = summary['results'][0]
    assert summary['status'] == 'stopped' and row['outcome'] == 'incomplete'
    assert planner.calls == 2 and row['moves'] == 1
    assert row['technical_failures'] == row['inference_failures'] == row['recovery_pauses'] == 1
    assert row['transport_failures'] == row['invalid_decisions'] == 0
    assert row['inference_failure_kinds'] == {kind:1}
    assert not any(row['type'] == 'recovery_attempt' for row in events)
    interruption = next(row for row in events if row['type'] == 'inference_error')
    assert interruption['retry_after_seconds'] == 0


def test_stop_during_generation_never_applies_selected_action(tmp_path):
    cancel = threading.Event()
    runner, _, environments = make_runner(tmp_path, planner=Planner(cancel=cancel))
    result = runner.run(cancel, threading.Event())
    assert result['status'] == 'stopped'
    assert result['results'][0]['outcome'] == 'incomplete'
    assert result['results'][0]['moves'] == 0 and environments[0].n == 0


def test_reset_and_transport_failures_are_distinguished(tmp_path):
    runner, _, _ = make_runner(tmp_path / 'resets', planner=Planner(reset=True))
    result = runner.run(threading.Event(), threading.Event())
    assert result['results'][0]['moves'] == 0 and result['results'][0]['resets'] == 2
    runner, _, environments = make_runner(tmp_path / 'error', env_factory=lambda: Environment(fail_reset=True))
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'error' and result['results'][0]['reason'] == 'fixture reset failure'
    assert environments[0].closed


def test_pause_keeps_session_open_and_no_actions_run_until_resume(tmp_path):
    runner, _, environments = make_runner(tmp_path, TrialConfig(('m',), ('e',), repetitions=1))
    pause, cancel, reached = threading.Event(), threading.Event(), threading.Event()
    pause.set()
    output = []
    def event(row):
        if row['type'] == 'paused': reached.set()
    thread = threading.Thread(target=lambda: output.append(runner.run(cancel, pause, event)))
    thread.start()
    try:
        assert reached.wait(2)
        assert environments[0].n == 0 and not environments[0].closed
        pause.clear()
        thread.join(3)
        assert not thread.is_alive() and output[0]['status'] == 'complete'
    finally:
        cancel.set()
        thread.join(3)


def test_native_scoring_is_saved_without_entering_the_model_prompt(tmp_path):
    class ScoredEnvironment(Environment):
        def state(self):
            state = super().state()
            complete = self.n >= self.terminal_at
            state['arc_scoring'] = {'status':'available', 'score_percent':25 if complete else 0,
                'level_actions':[self.n], 'level_baseline_actions':[1], 'levels_completed':int(complete),
                'sdk_scorecard_sha256':VERIFIED_SDK_SHA256}
            return state
    class GuardedPlanner(Planner):
        def decide(self, observation, **kwargs):
            assert 'arc_score' not in kwargs and 'arc_scoring' not in kwargs
            assert 'baseline_actions' not in json.dumps(kwargs, default=lambda _: '<image>')
            return super().decide(observation, **kwargs)
    runner, _, _ = make_runner(tmp_path, planner=GuardedPlanner(), env_factory=ScoredEnvironment)
    result = runner.run(threading.Event(), threading.Event())
    assert result['results'][0]['moves'] == 2
    assert result['results'][0]['arc_score_percent'] == 25
    assert result['comparisons'][0]['arc_mean_score_percent'] == 25
    assert result['arc_scorecards'][0]['score_percent'] == 25
    assert 'arc_score_percent' in (runner.folder/'results.csv').read_text()
    assert '"arc_score": {"status": "available"' in (runner.folder/'events.jsonl').read_text()


class SequencePlanner(Planner):
    def __init__(self, plans):
        super().__init__()
        self.plans = iter(plans)
        self.calls = 0

    def decide(self, observation, **kwargs):
        self.calls += 1
        self.notes_seen.append(kwargs['notes'])
        self.last_receipt = {'metrics': {'agent_output_tokens': 90}}
        return {'actions': next(self.plans), 'notes': 'Own sequence observations.',
                'reason': 'Execute the selected sequence before observing again.'}


def test_sequence_stops_at_level_boundary_and_charges_fresh_decision_to_next_level(tmp_path):
    class TwoLevelEnvironment(Environment):
        def state(self):
            state = super().state()
            state.update(levels_completed=min(2, self.n//2), win_levels=2,
                         observation_epoch=min(2, self.n//2))
            return state
    planner = SequencePlanner([[{'id':'ACTION1'}]*4, [{'id':'ACTION1'}]*2])
    runner, _, _ = make_runner(tmp_path, TrialConfig(('model',), ('fixture',), repetitions=1),
        planner=planner, env_factory=lambda:TwoLevelEnvironment(terminal_at=4))
    events = []
    summary = runner.run(threading.Event(), threading.Event(), events.append)
    assert summary['status'] == 'complete' and planner.calls == 2
    levels = summary['level_results']
    assert [(row['level'], row['level_attempt'], row['outcome']) for row in levels] == [
        (1,1,'completed'), (2,1,'completed')]
    assert [row['total_actions'] for row in levels] == [2,2]
    assert [row['decision_calls'] for row in levels] == [1,1]
    assert all(row['inference_seconds'] > 0 for row in levels)
    assert sum(row['inference_seconds'] for row in levels) == pytest.approx(summary['results'][0]['inference_seconds'])
    assert [event['action_level'] for event in events if event['type'] == 'decision'] == [1,1,2,2]
    first_batch = next(event['execution'] for event in events if event['type'] == 'checkpoint')
    assert first_batch['status'] == 'checkpoint' and first_batch['completed'] == 2
    assert first_batch['remaining_actions'] == [{'id':'ACTION1'}]*2
    finished = [event for event in events if event['type'] == 'level_finished']
    assert len(finished) == 2 and finished[0]['level_progress']['current']['level'] == 2
    assert finished[1]['level_progress']['current'] is None
    assert summary['results'][0]['level_results'] == levels
    assert [row['mean_actions_on_completions'] for row in summary['level_comparisons']] == [2,2]
    assert (runner.folder/'levels.csv').read_text().count('\n') == 3
    assert json.loads((runner.folder/'summary.json').read_text())['level_results'] == levels


def test_sequence_journals_every_action_and_frame_before_next_action_once(tmp_path):
    class JournalCheckedEnvironment(Environment):
        def step(self, action, request_id):
            saved = [json.loads(line) for line in (runner.folder/'events.jsonl').read_text().splitlines()]
            assert len([row for row in saved if row['type'] == 'decision']) == self.n
            assert len([row for row in saved if row['type'] == 'observation']) == self.n + 1
            return super().step(action, request_id)
    planner = SequencePlanner([[{'id':'ACTION1'}, {'id':'RESET'}, {'id':'ACTION1'}]])
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner,
        env_factory=lambda: JournalCheckedEnvironment(terminal_at=3))
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete' and planner.calls == 1
    row = result['results'][0]
    assert row['moves'] == 2 and row['resets'] == 1 and row['total_actions'] == 3
    actions = [event for event in events if event['type'] == 'decision']
    assert [event['total_actions'] for event in actions] == [1,2,3]
    assert [event['sequence_index'] for event in actions] == [0,1,2]
    assert len({event['decision_id'] for event in actions}) == 1
    assert sum(event['inference_seconds'] for event in actions) == pytest.approx(row['inference_seconds'])
    assert [event['metrics'] for event in actions] == [{'agent_output_tokens':90}, {}, {}]
    observations = [event for event in events if event['type'] == 'observation']
    assert [event['sequence'] for event in observations] == [0,1,2,3]
    assert all(len(event['action_schema_sha256']) == 64 for event in observations)
    checkpoint = next(event for event in events if event['type'] == 'checkpoint')
    assert all(event['decision_metadata_source'] == 'checkpoint' for event in actions)
    assert all('notes' not in event and 'reason' not in event for event in actions)
    assert checkpoint['decision_id'] == actions[0]['decision_id']
    assert checkpoint['notes'] == 'Own sequence observations.'
    assert checkpoint['execution']['completed'] == 3 and not checkpoint['execution']['remaining_actions']
    assert checkpoint['inference_seconds'] == 0 and checkpoint['metrics'] == {}
    assert environments[0].reset_count == 1


@pytest.mark.parametrize('image_kind', ['current', 'prior', 'temporal'])
@pytest.mark.parametrize('deferred_journal', [False, True])
def test_image_input_identities_follow_each_decision_once_without_raw_receipt_fields(
        tmp_path, image_kind, deferred_journal):
    def identity(digit):
        return {'width': 64, 'height': 64, 'rgba_sha256': digit * 64,
                'encoded_sha256': digit * 64}

    class ImagePlanner(SequencePlanner):
        def decide(self, observation, **kwargs):
            decision = super().decide(observation, **kwargs)
            self.last_receipt.update(current_image=dict(identity(str(self.calls)),
                frame_png=b'SECRET PNG', base64='SECRET BASE64', pixels='SECRET PIXELS'),
                response_text='SECRET RESPONSE', reasoning='SECRET REASONING',
                extra={'arbitrary': 'SECRET METADATA'}, action_selected=True)
            if image_kind in ('prior', 'temporal'):
                self.last_receipt.update(prior_image=dict(identity('a'), extra='SECRET PRIOR'),
                    reference_image_role='before_previous_sequence', prior_current_pixels_equal=False)
            if image_kind == 'temporal':
                self.last_receipt['temporal_frames'] = dict(identity('b'), width=136, height=84,
                    frame_count=2, chronological_order='row-major, numbered from 1',
                    native_pixels_preserved=True, frame_png=b'SECRET SHEET', cells=[
                        {'frame':1, 'x':2, 'y':18, 'width':64, 'height':64, 'extra':'SECRET CELL'},
                        {'frame':2, 'x':70, 'y':18, 'width':64, 'height':64}])
            return decision

    planner = ImagePlanner([[{'id':'ACTION1'}]*2, [{'id':'ACTION1'}]*2])
    runner, _, _ = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner,
        env_factory=lambda: Environment(terminal_at=4))
    if deferred_journal:
        from pandora.visual_interaction import VisualSession
        class DeferredJournalSession:
            def __init__(self, *args):
                self.inner = VisualSession(*args)
            def __getattr__(self, name):
                if name == 'action_callback':
                    raise AttributeError(name)
                return getattr(self.inner, name)
            def step(self, cancel):
                step = self.inner.step(cancel)
                # The completed step's receipt must win over a newer receipt.
                self.inner.planner.last_receipt = {'current_image': identity('f')}
                return step
        runner.session_factory = DeferredJournalSession
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete' and planner.calls == 2
    saved = (runner.folder/'events.jsonl').read_text()
    events = [json.loads(line) for line in saved.splitlines()]
    decisions = [event for event in events if event['type'] == 'decision']
    evidence = [event for event in events if 'image_inputs' in event]
    assert len(decisions) == 4 and len(evidence) == 2
    assert [event['total_actions'] for event in evidence] == [1, 3]
    assert [event['decision_id'] for event in evidence] == [decisions[0]['decision_id'], decisions[2]['decision_id']]
    assert all(event['sequence_index'] == 0 for event in evidence)
    for index, event in enumerate(evidence, 1):
        inputs = event['image_inputs']
        assert inputs['current_image'] == identity(str(index))
        expected_order = {'current':['current_image'], 'prior':['prior_image', 'current_image'],
                          'temporal':['temporal_frames', 'current_image']}[image_kind]
        assert inputs['submitted_order'] == expected_order
        if image_kind != 'current':
            assert inputs['prior_image'] == identity('a')
            assert inputs['reference_image_role'] == 'before_previous_sequence'
            assert inputs['prior_current_pixels_equal'] is False
        if image_kind == 'temporal':
            sheet = inputs['temporal_frames']
            assert (sheet['width'], sheet['height'], sheet['frame_count']) == (136, 84, 2)
            assert sheet['chronological_order'] == 'row-major, numbered from 1'
            assert sheet['native_pixels_preserved'] is True and inputs['reference_frame_index'] == 1
            assert sheet['cells'] == [
                {'frame':1, 'x':2, 'y':18, 'width':64, 'height':64},
                {'frame':2, 'x':70, 'y':18, 'width':64, 'height':64}]
    assert 'SECRET' not in saved


def test_image_input_identity_log_omits_missing_or_malformed_metadata():
    assert TrialRunner._decision_image_inputs({'metrics': {}}) == {}
    assert TrialRunner._decision_image_inputs({'current_image': {
        'width':1, 'height':1, 'rgba_sha256':'data:image/png;base64,SECRET',
        'encoded_sha256':'a'*64}}) == {}


def test_unknown_failure_after_prefix_preserves_action_and_frame_as_technical_error(tmp_path):
    class UncertainEnvironment(Environment):
        def step(self, action, request_id):
            if self.n == 1:
                raise RuntimeError('Transport outcome unknown.')
            return super().step(action, request_id)
    planner = SequencePlanner([[{'id':'ACTION1'}]*3])
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner,
        env_factory=lambda: UncertainEnvironment(terminal_at=3))
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'error' and planner.calls == 1
    row = result['results'][0]
    assert row['outcome'] == 'error' and row['total_actions'] == row['moves'] == 1
    assert result['comparisons'][0]['terminal_attempts'] == 0
    assert result['comparisons'][0]['losses'] == 0
    assert sum(event['type'] == 'decision' for event in events) == 1
    assert [event['sequence'] for event in events if event['type'] == 'observation'] == [0,1]
    checkpoint = next(event for event in events if event['type'] == 'checkpoint')
    assert checkpoint['execution']['completed'] == 1 and checkpoint['execution']['status'] in ('error','uncertain')
    assert environments[0].n == 1 and environments[0].reset_count == 1


def test_rejected_suffix_replans_without_replaying_successful_prefix(tmp_path):
    class RejectedEnvironment(Environment):
        rejected = False
        def step(self, action, request_id):
            if self.n == 1 and not self.rejected:
                self.rejected = True
                raise ValueError('No action applied.')
            return super().step(action, request_id)
    planner = SequencePlanner([[{'id':'ACTION1'}]*3, [{'id':'ACTION1'}]])
    runner, _, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1), planner=planner,
        env_factory=RejectedEnvironment)
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete' and planner.calls == 2
    row = result['results'][0]
    assert row['outcome'] == 'win' and row['total_actions'] == row['moves'] == 2
    assert row['technical_failures'] == 1
    assert [event['total_actions'] for event in events if event['type'] == 'decision'] == [1,2]
    checkpoints = [event['execution'] for event in events if event['type'] == 'checkpoint']
    assert checkpoints[0]['status'] == 'error' and checkpoints[0]['completed'] == 1
    assert len(checkpoints[0]['remaining_actions']) == 2
    assert checkpoints[1]['completed'] == 1 and environments[0].reset_count == 1


def test_stop_after_sequence_prefix_keeps_committed_evidence_without_loss(tmp_path):
    cancel = threading.Event()
    class CancelledEnvironment(Environment):
        def step(self, action, request_id):
            state = super().step(action, request_id)
            cancel.set()
            return state
    runner, planner, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1),
        planner=SequencePlanner([[{'id':'ACTION1'}]*3]),
        env_factory=lambda: CancelledEnvironment(terminal_at=3))
    events = []
    result = runner.run(cancel, threading.Event(), events.append)
    assert result['status'] == 'stopped' and planner.calls == 1
    assert result['results'][0]['outcome'] == 'incomplete'
    assert result['results'][0]['total_actions'] == 1
    assert sum(event['type'] == 'decision' for event in events) == 1
    assert environments[0].n == 1 and environments[0].reset_count == 1


def test_optional_manifest_collected_once_and_cannot_mutate_profile_snapshot(tmp_path):
    runner, _, _ = make_runner(tmp_path)
    calls = []
    def collect(profiles):
        calls.append(profiles)
        profiles['model']['model_id'] = 'changed-only-in-collector'
        return {'status': 'available', 'fixture': True}
    runner.manifest_factory = collect
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete' and len(calls) == 1
    saved = json.loads((runner.folder/'config.json').read_text())
    assert saved['profiles']['model']['model_id'] == 'model'
    assert saved['benchmark_manifest'] == {'status': 'available', 'fixture': True}


def test_manifest_failure_is_unavailable_evidence_not_a_game_failure(tmp_path):
    runner, _, _ = make_runner(tmp_path)
    def unavailable(profiles):
        raise OSError('Metadata unavailable at SECRET-ENDPOINT.')
    runner.manifest_factory = unavailable
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete'
    saved = json.loads((runner.folder/'config.json').read_text())
    assert saved['benchmark_manifest']['status'] == 'unavailable'
    assert 'SECRET' not in json.dumps(saved['benchmark_manifest'])
    assert result['comparisons'][0]['errors'] == 0


def test_legacy_session_without_sequence_receipts_keeps_single_action_logging(tmp_path):
    from pandora.visual_interaction import VisualSession
    class LegacySession:
        def __init__(self, *args):
            self.inner = VisualSession(*args)
        def __getattr__(self, name):
            if name in {'action_callback', 'last_sequence_receipts', 'last_execution'}:
                raise AttributeError(name)
            return getattr(self.inner, name)
        def step(self, cancel):
            step = self.inner.step(cancel)
            return {key: value for key, value in step.items() if key not in {'sequence', 'sequence_receipts'}}
    runner, _, _ = make_runner(tmp_path, TrialConfig(('model',), ('fixture',), repetitions=1))
    runner.session_factory = LegacySession
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete'
    assert [event['total_actions'] for event in events if event['type'] == 'decision'] == [1,2]
    assert len([event for event in events if event['type'] == 'observation']) == 3


@pytest.mark.parametrize('budget,expected_actions,outcome', [(0,3,'win'), (1,1,'incomplete')])
def test_only_explicit_trial_budget_stops_inside_sequence(tmp_path, budget, expected_actions, outcome):
    runner, planner, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1, max_actions=budget),
        planner=SequencePlanner([[{'id':'ACTION1'}]*3]),
        env_factory=lambda: Environment(terminal_at=3))
    events = []
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete' and planner.calls == 1
    row = result['results'][0]
    assert row['total_actions'] == environments[0].n == expected_actions
    assert row['outcome'] == outcome and row['technical_failures'] == 0
    if budget:
        assert row['reason'] == 'Configured action budget reached.'
        checkpoint = next(event for event in events if event['type'] == 'checkpoint')
        assert checkpoint['execution']['completed'] == 1
        assert len(checkpoint['execution']['remaining_actions']) == 2


def test_journal_callback_failure_stops_suffix_and_never_replays_or_double_logs(tmp_path):
    runner, planner, environments = make_runner(tmp_path,
        TrialConfig(('model',), ('fixture',), repetitions=1),
        planner=SequencePlanner([[{'id':'ACTION1'}]*3]),
        env_factory=lambda: Environment(terminal_at=3))
    def callback(event):
        if event['type'] == 'decision':
            raise OSError('Audit callback failed after the action was committed.')
    result = runner.run(threading.Event(), threading.Event(), callback)
    assert result['status'] == 'error' and planner.calls == 1
    assert result['results'][0]['outcome'] == 'error'
    assert result['results'][0]['total_actions'] == environments[0].n == 1
    assert result['comparisons'][0]['losses'] == 0
    saved = [json.loads(line) for line in (runner.folder/'events.jsonl').read_text().splitlines()]
    assert sum(event['type'] == 'decision' for event in saved) == 1
    checkpoint = next(event for event in saved if event['type'] == 'checkpoint')
    assert checkpoint['execution']['status'] == 'uncertain'
    assert checkpoint['execution']['completed'] == 1
