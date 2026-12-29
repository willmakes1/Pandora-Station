"""Offline rehearsal contracts with fabricated frames, no real game execution."""
import base64
import hashlib
import json
import os
from types import SimpleNamespace as NS
import sys
import pytest

from pandora.arc_environment_worker import EngineSession


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    path = tmp_path / 'fixture.py'
    path.write_text('# dummy asset, never executed')
    row = {'game_id':'test-v1', 'base_id':'test', 'source_sha256':'fixture',
           'files':[{'path':'fixture.py', 'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]}
    (tmp_path / 'manifest.json').write_text(json.dumps({'games':[row], 'packages':{}}))
    monkeypatch.setitem(sys.modules, 'arcengine', NS(GameAction=NS(from_name=lambda name:name)))
    monkeypatch.delenv('ONLY_RESET_LEVELS', raising=False)
    env = NS(observation_space=NS(frame=['one'], state=NS(name='NOT_FINISHED'),
                                 available_actions=[1], levels_completed=1, win_levels=3))
    made, actions = [], []
    def factory():
        assert os.environ.get('ONLY_RESET_LEVELS') is None
        made.append(True)
        return env
    def step(action, data, reasoning):
        assert os.environ.get('ONLY_RESET_LEVELS') == 'true'
        actions.append(action)
        return env.observation_space
    env.step = step
    session = EngineSession('test', root=tmp_path, factory=factory, competition_rehearsal=True,
        encoder=lambda _: {'frame_png_b64':base64.b64encode(b'fake').decode(), 'width':64, 'height':64})
    return session, env, made, actions


def test_rehearsal_initial_make_once_and_no_inflight_scoring(rehearsal):
    session, env, made, actions = rehearsal
    session._scoring_snapshot = lambda: pytest.fail('No inflight scoring')
    state = session.reset()
    assert state['arc_scoring']['status'] == 'unavailable'
    assert state['adapter_metadata']['network'] == 'disabled'
    assert state['adapter_metadata']['mode'] == 'competition_rehearsal'
    with pytest.raises(ValueError, match='one initial make'): session.reset()
    assert made == [True] and os.environ.get('ONLY_RESET_LEVELS') is None


def test_rehearsal_gameover_retains_session_and_only_allows_level_reset(rehearsal):
    session, env, made, actions = rehearsal
    session.reset()
    env.observation_space.state.name = 'GAME_OVER'
    state = session.step({'id':'ACTION1'}, 'a')
    assert not state['terminal'] and state['outcome'] == 'running'
    assert len(state['action_schema']['oneOf']) == 1
    with pytest.raises(ValueError): session.step({'id':'ACTION1'}, 'b')
    env.observation_space.state.name = 'NOT_FINISHED'
    state = session.step({'id':'RESET'}, 'c')
    assert state['levels_completed'] == 1 and made == [True]
    assert actions == ['ACTION1','RESET'] and os.environ.get('ONLY_RESET_LEVELS') is None
    env.observation_space.state.name = 'WIN'
    assert session.step({'id':'ACTION1'}, 'd')['terminal']
    with pytest.raises(ValueError): session.step({'id':'RESET'}, 'e')


def test_rehearsal_restores_environment_policy_on_error(rehearsal):
    session, env, made, actions = rehearsal
    session.reset()
    def failure(*args, **kwargs): raise RuntimeError('fixture')
    env.step = failure
    with pytest.raises(RuntimeError): session.step({'id':'ACTION1'}, 'fail')
    assert os.environ.get('ONLY_RESET_LEVELS') is None


def test_rehearsal_score_only_after_irreversible_finalization(rehearsal):
    session, env, made, actions = rehearsal
    calls = []
    def score():
        calls.append(True)
        return {'status':'available', 'score_percent':12, 'official_score':False}
    session._scoring_snapshot = score
    session.reset()
    session.step({'id':'ACTION1'}, 'a')
    assert not calls
    result = session.final_score()
    assert result['competition_rehearsal'] and result['official_score'] is False
    assert session.final_score() == result and calls == [True]
    with pytest.raises(ValueError): session.step({'id':'ACTION1'}, 'b')
    with pytest.raises(ValueError): session.observe()
