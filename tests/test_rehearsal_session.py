"""Rehearsal/live separation through sessions and recorded synthetic trials."""
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

import pytest

from pandora.visual_decision import VisualDecisionError, VisualInferenceError
from pandora.visual_interaction import VisualSession
from pandora.visual_trials import TrialConfig, TrialRunner
from test_rehearsal_runtime import ACTION, ASSIGNMENT, Environment


class Planner:
    supports_evidence_recall = True

    def __init__(self):
        self.last_receipt = {}
        self.calls = []
        self.invalid = False
        self.response = {'actions': [ACTION], 'notes': '', 'reason': 'Inspect the panel.',
                         'rehearsal': deepcopy(ASSIGNMENT)}

    def decide(self, observation, **kwargs):
        assert set(observation) == {'frame_png', 'width', 'height'}
        self.calls.append(deepcopy(getattr(self, 'rehearsal_context', None)))
        self.last_receipt = {'metrics': {}}
        if self.invalid:
            raise VisualDecisionError('Synthetic invalid decision.')
        return deepcopy(self.response)


def start(*, enabled=True, required=False, proposer=None):
    environment, planner, events = Environment(), Planner(), []
    planner.rehearsal_proposer = proposer
    session = VisualSession(environment, planner, 'Inspect the panel.')
    session.start()
    if enabled:
        session.enable_rehearsal(callback=events.append, required=required)
    return session, environment, planner, events


def finish(session):
    session.rehearsal._worker.join(3)
    assert not session.rehearsal._worker.is_alive()


def test_live_actions_continue_while_branch_waits_and_reports_keep_preaction_origin():
    session, environment, planner, events = start()
    gate = threading.Event()
    environment.factory_options = {'reset_gate': gate}
    try:
        result = session.step(threading.Event())
        assert result['decision_receipt']['rehearsal_submission']['status'] == 'scheduled'
        assert session.total_actions == session.moves == 1 and environment.actions == [ACTION]
        assert session.rehearsal._worker.is_alive()
        assert not session.rehearsal.status.get('result')
        assert planner.calls[0]['reports'] == []
        gate.set()
        finish(session)
        session._refresh_rehearsal()
        report, = planner.rehearsal_context['reports']
        assert report['origin']['action_count'] == 0
        assert report['origin']['frame_id'] == 'f1' and report['origin']['decision_id'] == 'd1'
        assert report['context_at_delivery'] == 'historical_branch_recheck_before_live_use'
        assert report['accepted_runs'] == [{'action': ACTION, 'count': 1}]
        assert report['result'] == 'observed'
        assert environment.children[0].actions == [ACTION]
        assert session.total_actions == session.moves == 1
        assert session.evidence.lookup('transitions')['total'] == 1
        assert session.evidence.lookup('beliefs')['total'] == 0
        assert 'frame_png' not in json.dumps(planner.rehearsal_context)
        assert len(planner.rehearsal_images[0][1]) == 2
        assert {event['status'] for event in events} == {'scheduled', 'replaying', 'running', 'completed'}
        assert events[-1]['status'] == 'completed'
    finally:
        gate.set()
        session.close()
    assert not planner.rehearsal_enabled and planner.rehearsal_context is None
    assert environment.close_count == environment.children[0].close_count == 1


def test_completed_report_survives_invalid_and_controller_turn_until_main_accepts():
    session, environment, planner, _ = start()
    try:
        session.step(threading.Event())
        finish(session)
        planner.response.pop('rehearsal')
        planner.invalid = True
        with pytest.raises(VisualDecisionError):
            session.step(threading.Event())
        report = deepcopy(planner.calls[-1]['reports'])
        assert len(report) == 1 and session.total_actions == 1
        planner.invalid = False
        planner.fast_controller_bridge = SimpleNamespace(last_route='controller')
        session.step(threading.Event())
        assert planner.calls[-1]['reports'] == report
        assert session._rehearsal_pending
        planner.fast_controller_bridge.last_route = 'main'
        session.step(threading.Event())
        assert planner.calls[-1]['reports'] == report
        assert session._rehearsal_pending == []
        session.step(threading.Event())
        assert planner.calls[-1]['reports'] == []
        finding, = planner.calls[-1]['findings']
        assert finding['request_id'] == report[0]['request_id']
        assert finding['disposition'] == 'unreviewed' and finding['verified'] is False
        assert finding['context_at_delivery'] == 'historical_branch_recheck_before_live_use'
        assert len(environment.actions) == session.total_actions == 4
        assert session.evidence.lookup('beliefs')['total'] == 0
    finally:
        session.close()


@pytest.mark.parametrize('enabled', [False, True])
def test_session_rechecks_assignment_before_any_live_action_or_branch(enabled):
    session, environment, planner, _ = start(enabled=enabled)
    planner.response['rehearsal']['max_actions'] = 0
    try:
        with pytest.raises(VisualDecisionError):
            session.step(threading.Event())
        assert not environment.actions and not environment.children
        assert session.total_actions == 0
        assert session.evidence.lookup('decisions')['total'] == 0
    finally:
        session.close()


def test_rehearsal_cannot_be_enabled_after_live_execution_or_for_competition():
    session, _, planner, _ = start(enabled=False)
    try:
        with pytest.raises(ValueError, match='competition'):
            session.enable_rehearsal(competition=True)
        planner.response.pop('rehearsal')
        session.step(threading.Event())
        with pytest.raises(ValueError, match='before the first live action'):
            session.enable_rehearsal()
    finally:
        session.close()


def test_required_assignment_is_validated_before_live_or_memory_mutations():
    session, environment, planner, _ = start(required=True)
    planner.response.pop('rehearsal')
    try:
        assert planner.rehearsal_required
        with pytest.raises(VisualDecisionError, match='include a rehearsal assignment'):
            session.step(threading.Event())
        assert session.total_actions == 0 and not environment.children
        assert session.evidence.lookup('decisions')['total'] == 0
        assert session.invalid_decisions == 1
    finally:
        session.close()
    assert not planner.rehearsal_required


@pytest.mark.parametrize('finish_during_inference', [False, True])
def test_required_assignment_respects_busy_snapshot_without_duplicate_branch(finish_during_inference):
    session, environment, planner, _ = start(required=True)
    gate = threading.Event()
    environment.factory_options = {'reset_gate': gate}
    try:
        session.step(threading.Event())
        planner.response.pop('rehearsal')
        original = planner.decide
        if finish_during_inference:
            def decide(*args, **kwargs):
                result = original(*args, **kwargs)
                gate.set()
                finish(session)
                return result
            planner.decide = decide
        session.step(threading.Event())
        assert session.total_actions == 2 and session.rehearsal.stats['jobs'] == 1
        assert planner.calls[-1]['status']['status'] == 'replaying'
        gate.set()
        finish(session)
        planner.decide = original
        with pytest.raises(VisualDecisionError, match='include a rehearsal assignment'):
            session.step(threading.Event())
        assert session.total_actions == 2 and len(environment.children) == 1
    finally:
        gate.set()
        session.close()


@pytest.mark.parametrize('controller_turn', [False, True])
def test_required_assignment_exempts_memory_only_and_controller_turns(controller_turn):
    session, environment, planner, _ = start(required=True)
    planner.response.pop('rehearsal')
    if controller_turn:
        planner.fast_controller_bridge = SimpleNamespace(last_route='controller')
    else:
        planner.response['actions'] = []
        planner.response['belief_updates'] = [{'claim': 'The synthetic panel is visible.', 'status': 'hypothesis'}]
    try:
        session.step(threading.Event())
        assert session.total_actions == int(controller_turn)
        assert not environment.children and session.rehearsal.stats['jobs'] == 0
    finally:
        session.close()


@pytest.mark.parametrize('status', ['unavailable', 'closed', 'invalid'])
def test_required_scheduling_failure_keeps_valid_memory_but_blocks_live_actions(monkeypatch, status):
    session, environment, planner, _ = start(required=True)
    monkeypatch.setattr(session.rehearsal, 'submit', lambda *args, **kwargs: {'status': status})
    try:
        with pytest.raises(VisualInferenceError, match='No live actions ran') as raised:
            session.step(threading.Event())
        assert not raised.value.failure.retry_same_request
        assert not environment.actions and not environment.children
        assert session.evidence.lookup('decisions')['total'] == 1
        assert session.last_evidence_commit['evidence_decision_id'] == 'd1'
        assert planner.last_receipt['rehearsal_submission']['status'] == status
    finally:
        session.close()


def test_session_and_service_share_the_controller_effort_authority():
    from test_rehearsal_contract import effort_policy
    from test_rehearsal_runtime import PLAN
    proposer = lambda *args: {'handoff': 'Done.'}
    proposer.controller_effort_policy = effort_policy(level='low')
    session, environment, planner, _ = start(required=True, proposer=proposer)
    planner.response['rehearsal'].update(controller=PLAN, controller_effort='high')
    try:
        assert planner.rehearsal_controller_effort_policy == proposer.controller_effort_policy
        with pytest.raises(VisualDecisionError, match='ceiling'):
            session.step(threading.Event())
        assert not environment.actions and not environment.children
        assert session.evidence.lookup('decisions')['total'] == 0
        planner.response['rehearsal']['controller_effort'] = 'low'
        session.step(threading.Event())
        finish(session)
        assert session.total_actions == 1 and len(environment.children) == 1
    finally:
        session.close()


@pytest.mark.parametrize('options', [
    {'research_rehearsal': 1},
    {'research_rehearsal': True, 'competition_mode': True},
    {'research_rehearsal': True, 'competition_rehearsal': True},
])
def test_trial_research_mode_is_explicit_and_separate_from_constrained_modes(options):
    with pytest.raises(ValueError):
        TrialConfig(('model',), ('synthetic',), repetitions=1, **options)
    assert not TrialConfig(('model',), ('synthetic',), repetitions=1).research_rehearsal


def test_runner_records_branch_frames_and_costs_without_counting_them_as_live_moves(tmp_path):
    class CheckpointSession(VisualSession):
        def step(self, cancel):
            result = super().step(cancel)
            if self.rehearsal._worker is not None:
                finish(self)
            self.flush_rehearsal_events()
            return result

    class OncePlanner(Planner):
        def decide(self, observation, **kwargs):
            if self.calls:
                self.response.pop('rehearsal', None)
            return super().decide(observation, **kwargs)

    environment, planner, events = Environment(), OncePlanner(), []
    config = TrialConfig(('model',), ('synthetic',), repetitions=1,
                         max_actions=2, research_rehearsal=True)
    runner = TrialRunner(config, tmp_path / 'runs', lambda *_: environment, lambda _: planner,
                         session_factory=CheckpointSession)
    result = runner.run(threading.Event(), threading.Event(), events.append)
    assert result['status'] == 'complete'
    row, = result['results']
    assert row['moves'] == 2 and len(environment.actions) == 2
    assert row['research_rehearsal'] is True
    assert row['rehearsal_costs'] == {'jobs': 1, 'replay_actions': 0, 'branch_actions': 1}
    assert environment.children[0].actions == [ACTION]
    assert environment.close_count == environment.children[0].close_count == 1
    lines = (runner.folder / 'events.jsonl').read_text(encoding='utf8')
    assert 'frame_png' not in lines
    recorded = [json.loads(line) for line in lines.splitlines()]
    branch = [event for event in recorded if event['type'] == 'rehearsal' and event.get('keyframes')]
    completed = [event for event in branch if event['status'] == 'completed']
    assert len(completed) == 1 and len(completed[0]['keyframes']) == 2
    assert {event['status'] for event in branch} == {'replaying', 'running', 'completed'}
    assert 'PRIVATE' not in json.dumps(branch)
    for event in branch:
        for frame in event['keyframes']:
            assert (runner.folder / frame['path']).is_file()
    assert any(event['type'] == 'rehearsal' and event.get('keyframes') for event in events)
    protocol = json.loads((runner.folder / 'config.json').read_text(encoding='utf8'))['evaluation_protocol']
    assert protocol['branch_results'] == 'research_only_not_live_evidence'
    assert protocol['official_submission'] is False


def test_runner_carries_required_mode_into_each_idle_decision_and_saved_run(tmp_path):
    class CheckpointSession(VisualSession):
        def step(self, cancel):
            assert self.planner.rehearsal_required is True
            result = super().step(cancel)
            finish(self)
            return result

    environment, planner = Environment(), Planner()
    config = TrialConfig(('model',), ('synthetic',), repetitions=1, max_actions=2,
                         research_rehearsal=True, research_rehearsal_required=True)
    runner = TrialRunner(config, tmp_path / 'runs', lambda *_: environment, lambda _: planner,
                         session_factory=CheckpointSession)
    result = runner.run(threading.Event(), threading.Event(), lambda *_: None)
    assert result['status'] == 'complete'
    row, = result['results']
    assert row['research_rehearsal_required'] is True
    assert row['moves'] == len(environment.actions) == 2
    assert row['rehearsal_costs']['jobs'] == len(environment.children) == 2
    saved = json.loads((runner.folder / 'config.json').read_text(encoding='utf8'))
    assert saved['evaluation_protocol']['research_rehearsal_required'] is True
