"""Observer-composed text decisions retain the cached runtime's strict validator."""
from contextlib import contextmanager
from copy import deepcopy
import json
from threading import Event

import pytest

from pandora.cache import DORY2_MODEL_ID
from pandora.cached_llama import CachedLlamaClient
from pandora.conversation import LocalServiceError
from pandora.strata_tools import StrataToolClient
from pandora.trial_models import ObserverReasonerClient, _structured_text
from pandora.visual_decision import CachedVisualDecisionAdapter
from pandora.visual_evidence import VisualEvidenceLedger
from test_trial_models import Client, observation_messages
from test_visual_decision import ACTION_SCHEMA, frame
from test_visual_response_schema import belief, response, validator


class StructuredRuntime(StrataToolClient):
    """Only inference is stubbed: the real Strata host validation still runs."""
    def __init__(self, value, *, finish='stop', cancel_during=False, patch=None):
        super().__init__(supports_images=False, context_size=98304,
                         enable_thinking=True, max_tokens=0)
        self.value, self.finish = value, finish
        self.cancel_during, self.patch = cancel_during, patch
        self.calls = []

    def _llama_request(self, model, messages, cancel, *, thinking, response_schema):
        correction = 'corrections' in response_schema.get('properties', {})
        self.calls.append({'model': model, 'messages': deepcopy(messages),
            'schema': deepcopy(response_schema), 'thinking': thinking,
            'correction': correction,
            'scope': getattr(self, '_reasoning_budget_scope', None),
            'callback': getattr(self, 'generation_progress_callback', None),
            'context': getattr(self, 'generation_progress_context', None)})
        self.last_metrics = {'agent_provider_finish_reason': self.finish,
            'agent_output_tokens': 5 if correction else 50}
        if self.cancel_during:
            cancel.set()
        yield json.dumps(self.patch if correction else self.value)


class CachedTextRuntime(CachedLlamaClient):
    """Exercise the real cached proxy without discovering or launching models."""
    def __init__(self, runtime):
        self.runtime = runtime
        self.supports_images = False
        self.supports_reasoning_effort = False
        self.sampling = dict(runtime.sampling)
        self.enable_thinking = True
        self.model_id = DORY2_MODEL_ID
        self.last_metrics = {}
        self.leases = []
        self.reasoning_effort = 'xhigh'
        self.routine_reasoning_effort = 'inherit'

    @contextmanager
    def _connect(self, model, cancel, **kwargs):
        self.leases.append((model, deepcopy(kwargs)))
        yield self.runtime


@pytest.fixture(autouse=True)
def isolated_templates(monkeypatch, tmp_path):
    monkeypatch.setattr('pandora.harness_templates.STORE', tmp_path / 'templates')


def text_request(client, schema, *, thinking=True, cancel=None):
    return ''.join(_structured_text(client, DORY2_MODEL_ID,
        [{'role': 'user', 'content': 'Decide from the supplied evidence.'}],
        cancel or Event(), schema, thinking=thinking))


@pytest.mark.parametrize('thinking', [True, False])
def test_cached_text_route_preserves_thinking_progress_scope_and_metrics(thinking):
    value = response([{'id': 'MOVE'}], belief_updates=[belief(alias='premise')])
    runtime = StructuredRuntime(value)
    client = CachedTextRuntime(runtime)
    callback = lambda event: None
    client.generation_progress_callback = callback
    client.generation_progress_context = {'phase': 'visual_decision'}
    client._reasoning_budget_scope = 'visual_decision'
    assert json.loads(text_request(client, validator().schema, thinking=thinking)) == value
    assert client.leases == [(DORY2_MODEL_ID, {'thinking': thinking})]
    [call] = runtime.calls
    assert call['thinking'] is thinking
    assert call['scope'] == 'visual_decision' and call['callback'] is callback
    assert call['context'] == {'phase': 'visual_decision'}
    assert client.last_metrics['agent_structured_validation'] == 'accepted'
    assert client.last_metrics['agent_provider_finish_reason'] == 'stop'
    assert client.last_metrics['agent_output_tokens'] == 50
    assert client._active_cancel is None


@pytest.mark.parametrize('fields', [{'alias': '@premise'}, {'id': 'b999'},
                                   {'alias': 'premise', 'depends_on': ['b999']}])
def test_cached_text_route_rejects_invalid_aliases_and_unknown_ids(fields):
    value = response([{'id': 'MOVE'}], belief_updates=[belief(**fields)])
    runtime = StructuredRuntime(value)
    client = CachedTextRuntime(runtime)
    with pytest.raises(LocalServiceError) as error:
        text_request(client, validator().schema)
    assert error.value.failure_kind == 'response_format'
    assert json.loads(error.value.public_response) == value
    assert error.value.response_validation['category'] == 'schema_violation'
    assert client.last_metrics['agent_structured_validation'] == 'rejected'
    assert client.last_metrics['agent_provider_finish_reason'] == 'stop'
    assert client._active_cancel is None and len(runtime.calls) == 1


def test_text_only_schema_normalizes_only_exact_declared_reference_shorthand():
    value = response([{'id': 'MOVE'}], belief_updates=[belief(alias='premise'),
        belief(alias='conclusion', depends_on=['premise'])])
    runtime = StructuredRuntime(value)
    client = CachedTextRuntime(runtime)
    output = json.loads(text_request(client, validator().schema))
    assert output['belief_updates'][1]['depends_on'] == ['@premise']
    assert value['belief_updates'][1]['depends_on'] == ['premise']
    assert len(client.last_metrics['agent_reference_normalizations']) == 1
    # Merely having similarly named fields is insufficient authorization.
    output = json.loads(text_request(client, {'type': 'object'}))
    assert output == value
    assert 'agent_reference_normalizations' not in client.last_metrics


@pytest.mark.parametrize('cancel_during', [False, True])
def test_cached_text_route_never_yields_cancelled_output(cancel_during):
    runtime = StructuredRuntime(response([{'id': 'MOVE'}]), cancel_during=cancel_during)
    client = CachedTextRuntime(runtime)
    cancel = Event()
    if not cancel_during:
        cancel.set()
    assert text_request(client, validator().schema, cancel=cancel) == ''
    assert len(runtime.calls) == int(cancel_during)


def test_cached_text_route_rejects_missing_completion_marker_and_raw_images():
    runtime = StructuredRuntime(response([{'id': 'MOVE'}]), finish=None)
    client = CachedTextRuntime(runtime)
    with pytest.raises(LocalServiceError, match='successful completion marker'):
        text_request(client, validator().schema)
    with pytest.raises(ValueError, match='remove all raw images'):
        list(_structured_text(client, DORY2_MODEL_ID, observation_messages(), Event(),
                              validator().schema, thinking=True))
    assert len(runtime.calls) == 1


def test_composed_cached_decision_corrects_alias_once_without_replaying_images_or_actions():
    source = response([{'id': 'ACTION1'}], belief_updates=[belief(alias='@premise')])
    runtime = StructuredRuntime(source, patch={
        'corrections': [{'pointer': '/belief_updates', 'value': 'confirm'}]})
    client = CachedTextRuntime(runtime)
    observer = Client('vision', {'description': 'A square.', 'elements': [],
        'visible_text': [], 'uncertainties': []}, True)
    composed = ObserverReasonerClient(client, observer, model_id=DORY2_MODEL_ID,
                                      observer_id='vision')
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    before = deepcopy(ledger._rows)
    adapter = CachedVisualDecisionAdapter(composed, DORY2_MODEL_ID, workflow='compact')
    output = adapter.decide(frame(), action_schema=ACTION_SCHEMA,
                            goal='Inspect.', evidence_ledger=ledger)
    expected = deepcopy(source)
    expected['belief_updates'][0]['alias'] = 'premise'
    assert output == expected and ledger._rows == before
    assert [(call['correction'], call['thinking']) for call in runtime.calls] == [
        (False, True), (True, False)]
    assert len(observer.calls) == 1
    assert all(isinstance(row['content'], str)
               for call in runtime.calls for row in call['messages'])
    packet = json.loads(runtime.calls[-1]['messages'][1]['content'])
    assert set(packet) == {'fields', 'moves'} and 'actions' not in packet
    assert adapter.last_receipt['schema_correction']['accepted']
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 55
