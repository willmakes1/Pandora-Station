"""Ephemeral previews use synthetic accepted frames, without audit growth."""
from copy import deepcopy
import json
import threading
from types import SimpleNamespace

from pandora.rehearsal_runtime import RehearsalService
from pandora.visual_interaction import VisualSession
from pandora.visual_trials import TrialConfig, TrialRunner
from test_rehearsal_runtime import ACTION, ASSIGNMENT, Environment, finish, state, submit
from test_rehearsal_session import Planner


def assignment(count=3):
    return dict(ASSIGNMENT, actions=[deepcopy(ACTION) for _ in range(count)], max_actions=count)


def test_each_accepted_frame_is_direct_public_and_separate_from_reports():
    live, previews, historical = Environment(), [], []
    proposer = SimpleNamespace(controller=SimpleNamespace(model_id='fixture-controller'))
    service = RehearsalService(live, state(0), proposer=proposer,
        callback=historical.append, preview_callback=previews.append)
    scheduled = submit(service, assignment(), origin={'session_id': 'fixture-session', 'frame_id': 'f1'})
    report = finish(service)
    service.close()
    assert [(e['status'], e['branch_actions']) for e in previews] == [
        ('replaying', 0), ('running', 0), ('running', 1), ('running', 2), ('running', 3), ('completed', 3)]
    for event in previews:
        assert event['type'] == 'rehearsal_frame' and event['scope'] == 'rehearsal'
        assert event['request_id'] == scheduled['request_id'] == report['request_id']
        assert event['branch_id'] == report['branch_id']
        assert event['origin'] == {'session_id': 'fixture-session', 'frame_id': 'f1'}
        assert event['controller_model_id'] == 'fixture-controller'
        assert event['frame_png'] == state(event['branch_actions'])['observation']['frame_png']
        assert (event['width'], event['height']) == (2, 2)
        assert event['max_actions'] == 3 and event['replayed_actions'] == 0
        assert 'PRIVATE' not in repr(event) and 'observation_epoch' not in event
    assert previews[-1]['frame_role'] == 'final'
    assert live.actions == [] and live.children[0].actions == [ACTION] * 3
    assert [e['status'] for e in historical] == ['scheduled', 'replaying', 'running', 'completed']
    assert report['keyframes'] == [state(0)['observation'], state(3)['observation']]
    assert 'frame_png' not in json.dumps(service.status)
    assert service.stats == {'jobs': 1, 'replay_actions': 0, 'branch_actions': 3}


def test_preview_failure_or_mutation_cannot_change_actions():
    calls = []
    def display(event):
        calls.append(event['branch_actions'])
        event['origin']['session_id'] = 'changed-display-copy'
        if 'action' in event:
            event['action']['id'] = 'OTHER'
        raise RuntimeError('Display unavailable.')
    live = Environment()
    service = RehearsalService(live, state(0), preview_callback=display)
    submit(service, assignment(), origin={'session_id': 'original-session'})
    report = finish(service)
    service.close()
    assert calls == [0, 0, 1, 2, 3, 3] and report['status'] == 'completed'
    assert report['origin']['session_id'] == 'original-session'
    assert report['accepted_runs'] == [{'action': ACTION, 'count': 3}]
    assert live.children[0].actions == [ACTION] * 3


def test_acceptance_during_cancellation_keeps_current_and_final_frame():
    live, cancel, previews = Environment(), threading.Event(), []
    live.factory_options = {'after_step': cancel.set}
    service = RehearsalService(live, state(0), preview_callback=previews.append)
    scheduled = submit(service, assignment(), cancel=cancel, origin={'session_id': 'cancelled-session'})
    report = finish(service)
    service.close()
    assert report['branch_actions'] == 1 and report['status'] == 'cancelled'
    assert [(r['status'], r['branch_actions']) for r in previews[-2:]] == [('running', 1), ('cancelled', 1)]
    assert previews[-1]['frame_role'] == 'final'
    assert previews[-1]['frame_png'] == state(1)['observation']['frame_png']
    assert previews[-1]['request_id'] == scheduled['request_id']
    assert previews[-1]['origin']['session_id'] == 'cancelled-session'
    assert live.children[0].close_count == 1 and live.close_count == 0


def test_close_during_step_delivers_terminal_preview_before_returning():
    live, reached_step, previews = Environment(), threading.Event(), []
    live.factory_options = {'step_gate': reached_step}
    service = RehearsalService(live, state(0), preview_callback=previews.append)
    scheduled = submit(service, origin={'session_id': 'closing-session'})
    assert reached_step.wait(3)
    service.close()
    assert not service._worker.is_alive()
    assert previews[-1]['status'] == 'cancelled' and previews[-1]['frame_role'] == 'final'
    assert previews[-1]['request_id'] == scheduled['request_id']
    assert previews[-1]['frame_png'] == state(0)['observation']['frame_png']
    assert live.children[0].actions == []


def test_failed_replay_delivers_scoped_terminal_origin_frame():
    live, previews = Environment(), []
    live.factory_options = {'states': [state(42)]}
    service = RehearsalService(live, state(0), preview_callback=previews.append)
    scheduled = submit(service, origin={'session_id': 'failed-session'})
    report = finish(service)
    service.close()
    assert [r['status'] for r in previews] == ['replaying', 'error']
    assert previews[-1]['frame_png'] == state(0)['observation']['frame_png']
    assert previews[-1]['request_id'] == scheduled['request_id'] == report['request_id']
    assert previews[-1]['branch_id'] == report['branch_id'] and live.children[0].actions == []


def test_session_preview_bypasses_boundary_flush_and_history_queue():
    live, planner, previews = Environment(), Planner(), []
    planner.response['rehearsal'] = assignment(12)
    session = VisualSession(live, planner, 'Inspect.')
    session.start()
    session.enable_rehearsal(preview_callback=previews.append)
    try:
        session.step(threading.Event())
        session.rehearsal._worker.join(3)
        assert not session.rehearsal._worker.is_alive() and previews[-1]['status'] == 'completed'
        assert [e['branch_actions'] for e in previews if e.get('action') and e['frame_role'] == 'current'] == list(range(1, 13))
        assert len(session._rehearsal_events) <= 4 and session._rehearsal_pending == []
        assert all(e.get('type') != 'rehearsal_frame' for e in session._rehearsal_events)
        assert session.total_actions == 1 and session.evidence.lookup('transitions')['total'] == 1
        assert all(e['origin']['session_id'] == session._rehearsal_session for e in previews)
    finally:
        session.close()


def test_trial_preview_does_not_enter_journal_frame_store_or_live_metrics(tmp_path):
    class CheckpointSession(VisualSession):
        def step(self, cancel):
            result = super().step(cancel)
            self.rehearsal._worker.join(3)
            assert not self.rehearsal._worker.is_alive()
            self.flush_rehearsal_events()
            return result
    live, planner, previews, events = Environment(), Planner(), [], []
    planner.response['rehearsal'] = assignment()
    planner.rehearsal_proposer = SimpleNamespace(controller=SimpleNamespace(model_id='fixture-controller'))
    config = TrialConfig(('fixture-main',), ('synthetic',), repetitions=1, max_actions=1, research_rehearsal=True)
    runner = TrialRunner(config, tmp_path / 'runs', lambda *_: live, lambda _: planner, session_factory=CheckpointSession)
    result = runner.run(threading.Event(), threading.Event(), events.append, on_rehearsal_preview=previews.append)
    assert result['status'] == 'complete' and result['results'][0]['moves'] == 1
    assert previews[-1]['status'] == 'completed' and previews[-1]['branch_actions'] == 3
    assert all(r['run_id'] == runner.run_id and r['model_id'] == 'fixture-main'
               and r['controller_model_id'] == 'fixture-controller' and r['episode_id']
               and r['environment_id'] == 'synthetic' for r in previews)
    assert not any(r.get('type') == 'rehearsal_frame' for r in events)
    for path in runner.folder.rglob('*.json*'):
        text = path.read_text(encoding='utf8')
        assert 'rehearsal_frame' not in text and 'frame_png' not in text
    intermediate = state(2)['observation']['frame_png']
    assert not any(p.read_bytes() == intermediate for p in (runner.folder / 'frames').glob('*.png'))
    assert result['results'][0]['rehearsal_costs'] == {'jobs': 1, 'replay_actions': 0, 'branch_actions': 3}
    assert live.children[0].actions == [ACTION] * 3 and live.actions == [ACTION]
