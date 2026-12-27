"""Evidence access uses recorded pixels only; no model or game is invoked."""
from copy import deepcopy
import json
import threading

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_interaction import VisualSession
from pandora.visual_trials import TrialConfig, TrialRunner
from test_visual_decision import Client, frame
from test_visual_interaction import Environment


def output(actions=None, **extra):
    return json.dumps({'actions': [{'id': 'ACTION1'}] if actions is None else actions,
                       'notes': 'A hypothesis, not a verified fact.', 'reason': 'Inspect the observation.', **extra})


def request_data(client):
    return json.loads(client.calls[-1][1][1]['content'][0]['text'].split('\n', 1)[0])


def setup_session():
    client = Client(output())
    planner = CachedVisualDecisionAdapter(client, 'test-model')
    environment = Environment()
    session = VisualSession(environment, planner)
    session.start()
    return session, client, environment


def test_recall_reads_old_frames_without_actions_or_overwriting_execution_checkpoint():
    session, client, env = setup_session()
    cancel = threading.Event()
    client.output = output([{'id': 'ACTION1'}] * 12)
    session.step(cancel)
    before = deepcopy((session.state, session.last_checkpoint, session.last_execution, session.recent))
    client.output = output([], recall={'kind': 'frames', 'ids': ['f1', 'f2']})
    detail = session.step(cancel)
    assert detail['sequence']['completed'] == 0 and detail['recall']['ids'] == ['f1', 'f2']
    assert len(env.actions) == session.total_actions == 12
    assert (session.state, session.last_checkpoint, session.last_execution, session.recent) == before
    assert request_data(client)['evidence_summary']['action_usage'][0]['count'] == 12
    client.output = output()
    session.step(cancel)
    data = request_data(client)
    assert [x['id'] for x in data['recalled_evidence']['items']] == ['f1', 'f2']
    assert 'temporal_frames' not in data
    assert data['reference_image_role'] == 'before_previous_sequence'
    assert data['displayed_evidence']['before_cell'] == 1
    assert data['previous_execution']['completed'] == 12
    images = [x for x in client.calls[-1][1][1]['content'] if x['type'] == 'image_url']
    assert len(images) == 2
    assert 'recalled_frames' in session.planner.last_receipt
    assert len(env.actions) == 13 and session.recalled_evidence is None
    # The oldest action remains individually available after recent_actions evicts it.
    first = session.evidence.lookup('transitions', ids=['t1'])['items'][0]
    assert first['before_id'] == 'f1' and first['after_id'] == 'f2'
    assert session.evidence.lookup('decisions', ids=['d1'])['items'][0]['verified'] is False


@pytest.mark.parametrize('recall,actions', [
    ({'kind': 'frames', 'ids': ['f999']}, []),
    ({'kind': 'frames', 'ids': ['f1'], 'hidden': 'solution'}, []),
])
def test_invalid_recall_never_changes_notes_environment_or_archive(recall, actions):
    session, client, env = setup_session()
    before = session.evidence.summary()
    client.output = output(actions, recall=recall)
    with pytest.raises(VisualDecisionError):
        session.step(threading.Event())
    assert not env.actions and session.total_actions == 0 and session.notes == ''
    assert session.evidence.summary() == before


def test_reset_keeps_action_evidence_and_prior_decision_notes():
    session, client, env = setup_session()
    client.output = output([{'id': 'RESET'}, {'id': 'ACTION1'}])
    session.step(threading.Event())
    assert session.resets == 1 and session.moves == 1
    rows = session.evidence.lookup('transitions')['items']
    assert [r['action']['id'] for r in rows] == ['RESET', 'ACTION1']
    assert rows[0]['after_id'] == rows[1]['before_id']
    assert session.evidence.get_frame(rows[0]['after_id']) == session.evidence.get_frame(rows[1]['before_id'])


def test_null_recall_means_no_retrieval_but_cannot_authorize_an_empty_turn():
    from jsonschema import Draft202012Validator
    session, client, env = setup_session()
    def structured(model, messages, cancel, *, response_schema):
        # Generation now rejects the no-op too; still exercise the host guard
        # with a deliberately nonconforming provider response.
        value = json.loads(client.output)
        assert Draft202012Validator(response_schema).is_valid(value) == bool(value['actions'])
        yield from client.stream_chat(model, messages, cancel)
    client.stream_structured_chat = structured
    client.output = output(recall=None)
    session.step(threading.Event())
    assert len(env.actions) == 1 and session.recalled_evidence is None
    client.output = output([], recall=None)
    with pytest.raises(VisualDecisionError, match='nonempty'):
        session.step(threading.Event())
    assert len(env.actions) == 1


def test_model_can_select_historical_evidence_for_next_action_checkpoint_in_one_turn():
    session, client, env = setup_session()
    client.output = output([{'id': 'ACTION1'}, {'id': 'ACTION1'}], recall={'kind': 'frames', 'ids': ['f1']})
    detail = session.step(threading.Event())
    assert len(client.calls) == 1 and len(env.actions) == 2
    assert detail['recall_after_execution']['ids'] == ['f1']
    assert 'recall' not in detail and detail['sequence']['completed'] == 2
    client.output = output()
    session.step(threading.Event())
    data = request_data(client)
    assert data['previous_execution']['completed'] == 2
    assert data['recalled_evidence']['items'][0]['id'] == 'f1'
    assert len(env.actions) == 3


@pytest.mark.parametrize('failure', ['sheet', 'context'])
def test_oversized_recall_can_be_replaced_without_inference_or_world_changes(monkeypatch, failure):
    import pandora.visual_decision as module
    session, client, env = setup_session()
    session.step(threading.Event())
    client.output = output([], recall={'kind': 'frames', 'ids': ['f1']})
    session.step(threading.Event())
    before = deepcopy((session.state, session.last_execution, session.last_checkpoint))
    calls = len(client.calls)
    with monkeypatch.context() as patch:
        if failure == 'sheet':
            def oversized(*args):
                raise VisualDecisionError('Contact sheet does not fit.')
            patch.setattr(module, '_temporal_sheet', oversized)
        else:
            patch.setattr('pandora.conversation.bounded_messages', lambda *a, **k: [])
        with pytest.raises(VisualDecisionError, match='page'):
            session.step(threading.Event())
    assert len(client.calls) == calls and len(env.actions) == 1
    assert (session.state, session.last_execution, session.last_checkpoint) == before
    assert session.recalled_evidence is None
    client.output = output()
    session.step(threading.Event())
    assert len(env.actions) == 2 and 'page' in request_data(client)['previous_output_error']


def test_real_context_overflow_releases_pending_recall_and_allows_smaller_page():
    session, client, env = setup_session()
    client.sampling = dict(client.sampling, context_size=16384)
    session.step(threading.Event())
    for index in range(12):
        session.evidence.begin_decision(f'Unverified public note {index}: ' + 'x' * 3900)
    client.output = output([], recall={'kind':'decisions', 'offset':0, 'limit':12})
    session.step(threading.Event())
    before = deepcopy((session.state, session.last_execution, session.last_checkpoint, session.evidence.summary()))
    calls = len(client.calls)
    with pytest.raises(VisualDecisionError, match='page exceeds context'):
        session.step(threading.Event())
    assert session.recalled_evidence is None and len(client.calls) == calls and len(env.actions) == 1
    assert (session.state, session.last_execution, session.last_checkpoint, session.evidence.summary()) == before
    client.output = output([], recall={'kind':'decisions', 'offset':0, 'limit':1})
    session.step(threading.Event())
    assert 'page exceeds context' in request_data(client)['previous_output_error']
    client.output = output()
    session.step(threading.Event())
    assert len(request_data(client)['recalled_evidence']['items']) == 1 and len(env.actions) == 2


@pytest.mark.parametrize('failure_kind,message', [
    ('transport', 'Provider transport unavailable.'),
    (None, 'Remote image URLs are prohibited.'),
])
def test_non_context_failures_during_recall_keep_their_original_classification(monkeypatch, failure_kind, message):
    from pandora.conversation import LocalServiceError
    from pandora.visual_decision import VisualInferenceError
    session, client, env = setup_session()
    client.output = output([], recall={'kind':'frames', 'ids':['f1']})
    session.step(threading.Event())
    error = LocalServiceError(message, failure_kind=failure_kind)
    def fail_validation(*args, **kwargs):
        raise error
    monkeypatch.setattr('pandora.conversation.bounded_messages', fail_validation)
    with pytest.raises(VisualInferenceError) as raised:
        session.step(threading.Event())
    assert raised.value.__cause__ is error
    assert session.recalled_evidence == {'kind':'frames', 'ids':['f1']}
    assert not env.actions and len(client.calls) == 1


@pytest.mark.parametrize('during_iteration', [False, True])
def test_provider_context_rejection_after_preflight_releases_pending_recall(during_iteration):
    from pandora.conversation import LocalServiceError
    session, client, env = setup_session()
    client.output = output([], recall={'kind':'decisions', 'limit':1})
    session.step(threading.Event())
    before = deepcopy((session.state, session.last_execution, session.last_checkpoint, session.evidence.summary()))
    error = LocalServiceError('Provider schema or exact-token context overflow.', failure_kind='context')
    def rejected_stream():
        raise error
        yield  # Keep the error deferred until provider iteration.
    def structured(*args, **kwargs):
        if during_iteration:
            return rejected_stream()
        raise error
    client.stream_structured_chat = structured
    with pytest.raises(VisualDecisionError, match='page exceeds context') as raised:
        session.step(threading.Event())
    assert raised.value.__cause__ is error
    assert session.recalled_evidence is None and not env.actions
    assert (session.state, session.last_execution, session.last_checkpoint, session.evidence.summary()) == before
    del client.stream_structured_chat
    client.output = output()
    session.step(threading.Event())
    assert len(env.actions) == 1 and 'page exceeds context' in request_data(client)['previous_output_error']


@pytest.mark.parametrize('carry', [False, True])
def test_trial_carries_archive_only_in_selected_learning_mode_and_counts_recalls_as_no_moves(tmp_path, carry):
    from test_visual_trials import Environment as TrialEnvironment
    client = Client(output())
    planner = CachedVisualDecisionAdapter(client, 'test-model')
    runner = TrialRunner(TrialConfig(('test-model',), ('fixture',), repetitions=2, carry_notes=carry),
                         tmp_path, lambda *_: TrialEnvironment(terminal_at=1), lambda _: planner)
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete'
    assert [r['moves'] for r in result['results']] == [1, 1]
    data = request_data(client)['evidence_summary']
    assert data['counts']['transitions'] == (1 if carry else 0)
    assert data['counts']['starts'] == (2 if carry else 1)
    assert data['current_start_id'] == ('s2' if carry else 's1')
    assert 'levels_completed' not in json.dumps(data) and 'secret' not in json.dumps(data)


def test_trial_journals_recall_cost_once_without_action_or_loss(tmp_path):
    from test_visual_trials import Environment as TrialEnvironment
    class RecallThenAct(Client):
        def stream_chat(self, *args):
            self.output = output([], recall={'kind': 'frames', 'ids': ['f1']}) if not self.calls else output()
            yield from super().stream_chat(*args)
    client = RecallThenAct()
    runner = TrialRunner(TrialConfig(('test-model',), ('fixture',), repetitions=1), tmp_path,
                         lambda *_: TrialEnvironment(terminal_at=1),
                         lambda _: CachedVisualDecisionAdapter(client, 'test-model'))
    result = runner.run(threading.Event(), threading.Event())
    assert result['status'] == 'complete' and result['results'][0]['moves'] == 1
    events = [json.loads(x) for x in (runner.folder/'events.jsonl').read_text().splitlines()]
    recalls = [x for x in events if x.get('recall')]
    assert len(recalls) == 1 and recalls[0]['environment_unchanged']
    assert recalls[0]['execution']['planned'] == 0
    assert len([x for x in events if x['type'] == 'decision']) == 1
    assert result['level_results'][0]['decision_calls'] == 2
