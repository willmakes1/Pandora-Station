"""Image-only decision protocol tests: no inference, downloads or environment actions."""
import base64
from copy import deepcopy
import io
import json
import threading
from types import SimpleNamespace

from PIL import Image, PngImagePlugin
import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError, VisualDecisionLimits


ACTION_SCHEMA = {'oneOf': [
    {'type':'object', 'properties':{'id':{'const':'ACTION1'}}, 'required':['id'], 'additionalProperties':False},
    {'type':'object', 'properties':{'id':{'const':'ACTION6'}, 'x':{'type':'integer','minimum':0,'maximum':63},
        'y':{'type':'integer','minimum':0,'maximum':63}}, 'required':['id','x','y'], 'additionalProperties':False}]}
VALID = {'action':{'id':'ACTION1'}, 'notes':'Observe what changed.', 'reason':'Test one available action.'}


def frame(color=(23, 47, 201, 255)):
    data = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text('hidden_annotation', 'This must not be forwarded.')
    Image.new('RGBA', (64,64), color).save(data, format='PNG', pnginfo=info)
    return {'frame_png':data.getvalue(), 'width':64, 'height':64}


class Client:
    supports_images = True
    sampling = {'context_size':65536, 'max_tokens':0, 'temperature':.95, 'top_p':.95, 'top_k':16}
    enable_thinking = True
    reasoning_budget_tokens = 16384

    def __init__(self, output=None):
        self.output = json.dumps(VALID) if output is None else output
        self.calls, self.last_metrics = [], {}
        self.stream_closed = False
        self.cancel_during = False

    def stream_chat(self, model, messages, cancel):
        self.calls.append((model, deepcopy(messages)))
        try:
            if self.cancel_during:
                cancel.set()
            yield self.output
            self.last_metrics = {'agent_prompt_tokens':100, 'agent_output_tokens':20}
        finally:
            self.stream_closed = True


def decide(client=None, **kwargs):
    adapter = CachedVisualDecisionAdapter(client or Client(), 'test-model')
    result = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Explore this environment.', **kwargs)
    return adapter, result


def test_default_brief_reason_budget_is_800_without_changing_notes_or_thinking():
    client = Client(json.dumps(dict(VALID, reason='r' * 800)))
    adapter, result = decide(client)
    assert len(result['reason']) == 800
    assert adapter.limits.notes_chars == 4000
    assert client.reasoning_budget_tokens == 16384
    adapter, result = decide(Client(json.dumps(dict(VALID, reason='r' * 801))))
    assert len(result['reason']) == 801
    assert adapter.last_receipt['text_preferences_exceeded']['reason']['retained'] is True


def test_lossless_image_decision_preserves_pixels_and_model_settings_without_hidden_data():
    client = Client()
    settings = deepcopy(client.sampling)
    adapter, result = decide(client)
    assert result == VALID
    assert client.stream_closed and len(client.calls) == 1
    messages = client.calls[0][1]
    assert [x['role'] for x in messages] == ['system','user']
    content = messages[1]['content']
    assert len(content) == 2
    encoded = base64.b64decode(content[-1]['image_url']['url'].split(',',1)[1])
    with Image.open(io.BytesIO(encoded)) as image:
        assert image.format == 'PNG' and image.size == (64,64)
        assert image.getpixel((10,10)) == (23,47,201,255)
        assert 'hidden_annotation' not in image.info
    assert client.sampling == settings and client.enable_thinking and client.reasoning_budget_tokens == 16384
    assert adapter.last_receipt['action_selected'] is True
    assert adapter.last_receipt['metrics']['agent_output_tokens'] == 20


@pytest.mark.parametrize('with_archive', [False, True])
def test_stable_visual_contract_extends_prefix_without_changing_evidence_or_images(monkeypatch, with_archive):
    from pandora import visual_decision
    from pandora.visual_evidence import VisualEvidenceLedger

    ledger = VisualEvidenceLedger() if with_archive else None
    if ledger is not None:
        ledger.start(frame())
    options = {'evidence_ledger': ledger,
               'recent': [{'action': {'id': 'ACTION1'}, 'observation': frame((1, 2, 3, 255))}],
               'notes': 'Earlier observed state.', 'correction': 'Recorded format error.'}
    original_options = deepcopy(options['recent'])
    original_json = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    with monkeypatch.context() as baseline:
        baseline.setattr(visual_decision, 'visual_json', original_json)
        old_client = Client()
        decide(old_client, **options)
    client = Client()
    decide(client, **options)
    old_messages, new_messages = old_client.calls[0][1], client.calls[0][1]
    assert old_messages[0] == new_messages[0]  # same system rules
    old_content, new_content = old_messages[1]['content'], new_messages[1]['content']
    assert old_content[1:] == new_content[1:]  # same image bytes and adjacent labels
    decoder = json.JSONDecoder()
    old_data, old_end = decoder.raw_decode(old_content[0]['text'])
    new_data, new_end = decoder.raw_decode(new_content[0]['text'])
    assert old_data == new_data
    assert old_content[0]['text'][old_end:] == new_content[0]['text'][new_end:]
    assert options['recent'] == original_options
    images = [part for part in new_content if part['type'] == 'image_url']
    assert [_image_pixel(part) for part in images] == [(1, 2, 3, 255), (23, 47, 201, 255)]
    assert ('evidence_summary' in new_data) == with_archive

    changed = dict(options, recent=[{'action': {'id': 'ACTION6', 'x': 4, 'y': 5}}],
                   notes='A later observation.', correction='')
    next_client = Client()
    decide(next_client, **changed)
    next_data, _ = decoder.raw_decode(next_client.calls[0][1][1]['content'][0]['text'])
    before, after = visual_decision.visual_json(new_data), visual_decision.visual_json(next_data)
    common = next(i for i, (a, b) in enumerate(zip(before, after)) if a != b)
    old_before, old_after = original_json(old_data), original_json({key: next_data[key] for key in old_data if key in next_data})
    old_common = next(i for i, (a, b) in enumerate(zip(old_before, old_after)) if a != b)
    assert common > before.index('"response_guidance"')
    assert 'response_limits' not in new_data
    assert 'notes_characters' not in new_data['response_guidance']
    assert common > old_common + len(original_json(new_data['response_shape']))


def test_history_contains_only_bounded_actions_last_prior_image_and_agent_owned_notes():
    recent = [{'action':{'id':'ACTION1'}, 'observation':frame((i,0,0,255))} for i in range(10)]
    original = deepcopy(recent)
    client = Client()
    adapter, _ = decide(client, recent=recent, notes='My saved observations.', correction='Previous output was invalid JSON.')
    content = client.calls[0][1][1]['content']
    data = json.loads(content[0]['text'].split('\nPrior image;',1)[0])
    assert len(data['recent_actions']) == 8 and data['earlier_actions_omitted'] == 2
    assert data['prior_image_precedes_recent_action_index'] == 7
    assert data['notes'] == 'My saved observations.'
    assert len([b for b in content if b['type']=='image_url']) == 2
    assert recent == original
    assert adapter.last_receipt['recent_actions_submitted'] == 8


@pytest.mark.parametrize('output', [
    '```json\n{}\n```', '{} trailing', '{"action":{},"action":{}}',
    json.dumps(dict(VALID, action={'id':'UNAVAILABLE'})),
    json.dumps(dict(VALID, action={'id':'ACTION1', 'code':'run something'})),
    json.dumps(dict(VALID, action={'id':'ACTION6','x':64,'y':0})),
    json.dumps(dict(VALID, action={'id':'ACTION6','x':True,'y':0})),
    '{"action":{"id":"ACTION6","x":NaN,"y":0},"notes":"","reason":""}',
    '{"action":{"id":"ACTION6","x":1e999,"y":0},"notes":"","reason":""}',
    json.dumps(dict(VALID, extra='unauthorized')), json.dumps(dict(VALID, notes=9))])
def test_invalid_output_never_selects_an_action_or_automatically_retries(output):
    client = Client(output)
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert adapter.last_receipt['action_selected'] is False
    assert len(client.calls) == 1 and client.stream_closed


def test_schema_refs_hidden_observations_and_bad_dimensions_fail_before_inference():
    for observation, schema in [(dict(frame(), hidden_state='solution'), ACTION_SCHEMA),
            (dict(frame(), width=32), ACTION_SCHEMA), (frame(), {'$ref':'https://example.com/schema.json'})]:
        client = Client()
        with pytest.raises(VisualDecisionError):
            CachedVisualDecisionAdapter(client, 'test-model').decide(observation, action_schema=schema, goal='Observe.')
        assert not client.calls


def test_explicit_correction_is_next_independent_call_not_a_hidden_repair_loop():
    client = Client('{}')
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError) as rejected:
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    client.output = json.dumps(VALID)
    decision = adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', correction=str(rejected.value))
    assert decision == VALID and len(client.calls) == 2
    assert 'Decision requires exactly actions, notes and reason.' in client.calls[-1][1][1]['content'][0]['text']
    data = json.loads(client.calls[-1][1][1]['content'][0]['text'].split('\nCurrent image.', 1)[0])
    assert data['rejected_response'] == '{}'
    assert data['rejected_response_applied'] is False
    assert data['notes'] == ''


@pytest.mark.parametrize('count', [1, 4])
def test_structured_vision_method_emits_only_canonical_array_and_still_validates_actions(count):
    from jsonschema import Draft202012Validator
    class StructuredClient(Client):
        def stream_structured_chat(self, model, messages, cancel, *, response_schema):
            self.schema = deepcopy(response_schema)
            yield from self.stream_chat(model, messages, cancel)
    selected = {'actions': [{'id': 'ACTION1'} for _ in range(count)],
                'notes': VALID['notes'], 'reason': VALID['reason']}
    client = StructuredClient(json.dumps(selected))
    adapter, result = decide(client)
    assert result == selected
    assert client.schema['required'] == ['actions', 'notes', 'reason']
    assert client.schema['additionalProperties'] is False
    assert client.schema['properties']['notes'] == {'type': 'string'}
    assert client.schema['properties']['actions'] == {'type':'array', 'items':ACTION_SCHEMA, 'minItems':1}
    assert 'action' not in client.schema['properties'] and 'oneOf' not in client.schema
    schema_validator = Draft202012Validator(client.schema)
    assert schema_validator.is_valid(selected) and not schema_validator.is_valid(VALID)
    assert client.calls[0][1][1]['content'][-1]['type'] == 'image_url'
    data = json.loads(client.calls[0][1][1]['content'][0]['text'].split('\nCurrent image.', 1)[0])
    assert set(data['response_shape']) == {'actions', 'notes', 'reason'}
    assert 'response_shapes' not in data
    assert 'Only the listed actions execute' in client.calls[0][1][0]['content']
    assert adapter.last_receipt['output_protocol'] == 'json_schema'
    client.output = json.dumps(dict(VALID, action={'id': 'UNAVAILABLE'}))
    with pytest.raises(VisualDecisionError, match='action schema'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert adapter.last_receipt['action_selected'] is False


def test_legacy_singular_decision_is_preserved_without_inventing_actions_from_prose():
    selected = dict(VALID, reason='Apply this action four times.')
    adapter, decision = decide(Client(json.dumps(selected)))
    assert decision == selected and 'actions' not in decision
    assert adapter.last_receipt['action_selected'] is True


@pytest.mark.parametrize('variant,expected', [('same_pixels', True), ('different_pixels', False), ('different_dimensions', False)])
def test_pixel_equality_compares_only_the_supplied_prior_current_pair(variant, expected):
    # Encoding/metadata can differ while pixels remain equal. Same pixel bytes
    # with different dimensions must not be reported as an equal image.
    encoded = io.BytesIO()
    color = (1,2,3,255) if variant == 'different_pixels' else (23,47,201,255)
    size = (32,128) if variant == 'different_dimensions' else (64,64)
    Image.new('RGBA', size, color).save(encoded, format='PNG', compress_level=0)
    prior = {'frame_png':encoded.getvalue(), 'width':size[0], 'height':size[1]}
    assert prior['frame_png'] != frame()['frame_png']
    client = Client()
    recent = [{'action': {'id':'ACTION1'}, 'observation': prior}]
    adapter, _ = decide(client, recent=recent)
    content = client.calls[0][1][1]['content']
    data = json.loads(content[0]['text'].split('\nPrior image;',1)[0])
    assert data['prior_current_pixels_equal'] is expected
    assert adapter.last_receipt['prior_current_pixels_equal'] is expected
    assert data['prior_image_precedes_recent_action_index'] == 0
    assert len([b for b in content if b['type']=='image_url']) == 2
    assert len(client.calls) == 1
    assert 'not hidden state or task progress' in client.calls[0][1][0]['content']
    if variant == 'different_dimensions':
        assert adapter.last_receipt['prior_image']['rgba_sha256'] == adapter.last_receipt['current_image']['rgba_sha256']


@pytest.mark.parametrize('recent', [[], [{'action': {'id': 'ACTION1'}}]])
def test_pixel_equality_is_omitted_without_a_supplied_prior_image(recent):
    client = Client()
    adapter, _ = decide(client, recent=recent)
    data = json.loads(client.calls[0][1][1]['content'][0]['text'].split('\nCurrent image.',1)[0])
    assert 'prior_current_pixels_equal' not in data
    assert 'prior_current_pixels_equal' not in adapter.last_receipt
    assert 'prior_image_precedes_recent_action_index' not in data


def test_sequence_length_is_model_selected_without_operation_or_default_output_cap():
    selected = {'actions':[{'id':'ACTION1'} for _ in range(1000)], 'notes':'', 'reason':'Inspect after these inputs.'}
    assert len(json.dumps(selected)) > 12000
    adapter, decision = decide(Client(json.dumps(selected)))
    assert decision == selected and adapter.limits.output_chars == 0


@pytest.mark.parametrize('actions', [[], None, {}, [{'id':'ACTION1'}, {'id':'UNAVAILABLE'}]])
def test_invalid_sequences_are_rejected_as_a_whole(actions):
    client = Client(json.dumps({'actions':actions,'notes':'','reason':''}))
    with pytest.raises(VisualDecisionError):
        decide(client)


def test_sequence_receipt_is_explicit_evidence_and_rejects_extra_evaluator_state():
    receipt = {'status':'checkpoint','planned':3,'completed':1,'next_index':1,
               'remaining_actions':[{'id':'ACTION1'},{'id':'ACTION1'}], 'reason':'Controls changed.'}
    client = Client()
    decide(client, execution=receipt)
    text = client.calls[0][1][1]['content'][0]['text']
    assert json.loads(text.split('\nCurrent image.',1)[0])['previous_execution'] == receipt
    with pytest.raises(VisualDecisionError, match='Execution evidence'):
        decide(execution=dict(receipt, hidden_score=100))


@pytest.mark.parametrize('mode', ['standard', 'compact'])
def test_completed_execution_is_history_and_an_empty_rejection_is_not_a_new_plan(mode):
    receipt = dict(status='completed', planned=2, completed=2, next_index=2, remaining_actions=[])
    original = deepcopy(receipt)
    raw = json.dumps(dict(actions=[], notes='REJECTED-NOTE', reason='REJECTED-CLAIM'))
    client = Client(raw)
    adapter = CachedVisualDecisionAdapter(client, 'test-model', workflow=mode)
    args = dict(action_schema=ACTION_SCHEMA, goal='Inspect.', execution=receipt, notes='Committed note.')
    with pytest.raises(VisualDecisionError) as rejected:
        adapter.decide(frame(), **args)
    assert adapter.last_receipt['response_text'] == raw
    assert adapter.last_receipt['response_validation']['allowed_operations'] == ['nonempty actions']
    client.output = json.dumps(dict(actions=[{'id':'ACTION1'}] * 2, notes='', reason='Observe.'))
    result = adapter.decide(frame(), correction=str(rejected.value), **args)
    packet = json.loads(client.calls[-1][1][1]['content'][0]['text'].split('\n', 1)[0])
    assert packet['decision_scope']['goal_completion_verified'] is False
    assert packet['decision_scope']['execution_status_applies_to'] == 'previous_sequence_only'
    assert packet['previous_execution']['completed'] == 2 and receipt == original
    assert ('remaining_actions' in packet['previous_execution']) == (mode == 'standard')
    assert 'REJECTED-' not in str(packet) and packet['notes'] == 'Committed note.'
    assert packet['rejected_response_applied'] is False
    assert 'nonempty' in packet['correction_focus']['instruction'] and len(result['actions']) == 2


def test_format_diagnostics_identify_wrong_keys_and_cannot_leak_to_another_scene():
    client = Client('{"id":"ACTION1"}')
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError) as rejected:
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert adapter.last_receipt['response_validation']['missing_fields'] == ['actions', 'notes', 'reason']
    assert adapter.last_receipt['response_validation']['extra_fields'] == ['id']
    client.output = json.dumps(VALID)
    adapter.decide(frame((1,2,3,255)), action_schema=ACTION_SCHEMA, goal='Observe.', correction=str(rejected.value))
    assert 'rejected_response' not in client.calls[-1][1][1]['content'][0]['text']


@pytest.mark.parametrize('key', ['actions', 'action'])
def test_missing_notes_diagnostics_preserve_canonical_or_legacy_envelope(key):
    value = [{'id':'ACTION1'}] if key == 'actions' else {'id':'ACTION1'}
    client = Client(json.dumps({key:value, 'reason':'Observe.'}))
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError, match=f'exactly {key}, notes and reason'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    diagnostic = adapter.last_receipt['response_validation']
    assert diagnostic['missing_fields'] == ['notes']
    assert diagnostic['extra_fields'] == []
    assert adapter.last_receipt['action_selected'] is False
    assert len(client.calls) == 1


def test_mixed_action_envelopes_are_rejected_with_canonical_diagnostics():
    client = Client(json.dumps(dict(VALID, actions=[VALID['action']])))
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    with pytest.raises(VisualDecisionError, match='exactly actions, notes and reason'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    diagnostic = adapter.last_receipt['response_validation']
    assert diagnostic['missing_fields'] == []
    assert diagnostic['extra_fields'] == ['action']
    assert adapter.last_receipt['action_selected'] is False


def test_cancellation_before_or_during_stream_prevents_actions_and_closes_stream():
    cancel = threading.Event()
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    cancel.set()
    with pytest.raises(VisualDecisionError, match='cancelled'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', cancel=cancel)
    assert not client.calls
    cancel.clear()
    client.cancel_during = True
    with pytest.raises(VisualDecisionError, match='cancelled'):
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.', cancel=cancel)
    assert client.stream_closed and adapter.last_receipt['action_selected'] is False


def test_output_budget_and_text_only_client_fail_without_selecting_actions():
    from pandora.conversation import LocalServiceError
    with pytest.raises(VisualDecisionError, match='vision'):
        CachedVisualDecisionAdapter(SimpleNamespace(supports_images=False), 'text-only')
    client = Client('x'*100)
    adapter = CachedVisualDecisionAdapter(client, 'test-model', limits=VisualDecisionLimits(output_chars=80))
    with pytest.raises(LocalServiceError, match='response budget') as caught:
        adapter.decide(frame(), action_schema=ACTION_SCHEMA, goal='Observe.')
    assert caught.value.failure_kind == 'output_budget'
    assert client.stream_closed and adapter.last_receipt['action_selected'] is False


def test_factory_keeps_profile_settings_and_reuses_caller_owned_server(monkeypatch):
    from pandora import cached_llama
    from pandora.visual_decision import build_visual_planner
    captured = {}
    def client(server, **options):
        captured.update(server=server, **options)
        return Client()
    monkeypatch.setattr(cached_llama, 'CachedLlamaClient', client)
    monkeypatch.setattr(cached_llama, 'cached_projector', lambda model: '/local/projector.gguf')
    from pathlib import Path
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {'qwen35-9b-q4': Path('/local/model.gguf')})
    settings = {'agent_model':'qwen38-27b-ai3', 'agent_context':65536, 'enable_thinking':True,
                'agent_reasoning_budget':16384, 'agent_max_tokens':0, 'agent_temperature':.95,
                'agent_top_p':.95, 'agent_top_k':16, 'agent_min_p':.03, 'reasoning_gpu_device':'cpu',
                'agent_native_threads':8, 'agent_native_batch_threads':12}
    original = deepcopy(settings)
    server = object()
    adapter = build_visual_planner(settings, 'qwen35-9b-q4', server=server)
    assert captured['server'] is server and captured['model_id'] == 'qwen35-9b-q4'
    assert captured['context_size'] == 65536 and captured['reasoning_budget_tokens'] == 16384
    assert captured['temperature'] == .95 and captured['enable_thinking'] is True
    assert captured['max_tokens'] == 0 and captured['min_p'] == .03
    assert captured['threads_batch'] == 12 and settings == original
    assert adapter.model_id == 'qwen35-9b-q4'


def test_9b_projector_is_pinned_to_same_revision_and_local_resolution_only():
    from pandora.cache import SPECS
    from pandora.cached_llama import VISION_PROJECTORS, cached_projector
    from pandora.vision_messages import provider_supports_images
    model = SPECS['qwen35-9b-q4']
    projector = SPECS[VISION_PROJECTORS[model.id]]
    assert projector.repo == model.repo and projector.revision == model.revision
    assert projector.file_bytes == 918166080
    assert projector.sha256 == 'f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f'
    class Cache:
        def resolve(self, identifier):
            assert identifier == projector.id
            from pathlib import Path
            return Path('/local')
    assert cached_projector(model.id, Cache()).name == 'mmproj-F16.gguf'
    assert provider_supports_images('llama_cached', model.id)


def test_temporal_sheet_preserves_every_native_frame_and_final_control_coordinates():
    frames = [frame((i*20,4,7,255)) for i in range(5)]
    client = Client()
    adapter = CachedVisualDecisionAdapter(client, 'test-model')
    adapter.decide(frames[-1], observation_frames=frames, action_schema=ACTION_SCHEMA,
                   goal='Observe.', recent=[{'action':{'id':'ACTION1'},'observation':frame()}])
    content = client.calls[0][1][1]['content']
    data = json.loads(content[0]['text'].split('\nOrdered observation sequence.',1)[0])
    images = [b for b in content if b['type']=='image_url']
    assert len(images) == 2 and data['current_dimensions'] == [64,64]
    assert data['temporal_frames']['frame_count'] == 5
    assert data['prior_image_omitted_for_temporal_sequence'] is True
    assert 'prior_current_pixels_equal' not in data
    assert 'prior_image_precedes_recent_action_index' not in data
    encoded = base64.b64decode(images[0]['image_url']['url'].split(',',1)[1])
    with Image.open(io.BytesIO(encoded)) as sheet:
        for i,cell in enumerate(data['temporal_frames']['cells']):
            assert sheet.getpixel((cell['x']+10,cell['y']+10)) == (i*20,4,7,255)
            assert cell['width'] == cell['height'] == 64
    assert adapter.last_receipt['prior_image'] is None
    assert 'prior_current_pixels_equal' not in adapter.last_receipt


def test_temporal_overflow_or_mismatched_final_frame_rejects_before_inference():
    for frames in ([frame((0,0,0,255)),frame((1,0,0,255))], [frame()]*110):
        client = Client()
        with pytest.raises(VisualDecisionError, match='final temporal frame|paging'):
            CachedVisualDecisionAdapter(client,'test-model').decide(frame(), observation_frames=frames,
                action_schema=ACTION_SCHEMA, goal='Observe.')
        assert not client.calls


def _evidence_data(client):
    content = client.calls[-1][1][1]['content']
    return json.JSONDecoder().raw_decode(content[0]['text'])[0], content


def _image_pixel(block, point=(10, 10)):
    raw = base64.b64decode(block['image_url']['url'].split(',', 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        assert 'hidden_annotation' not in image.info
        return image.getpixel(point)


def _checkpoint_fixture():
    return {'version':1, 'notes':'Hypothesis recorded before the last execution.',
        'final_observation':frame((90, 40, 20, 255)),
        'last_execution':{'status':'checkpoint', 'planned':3, 'completed':2, 'next_index':2,
            'remaining_actions':[{'id':'ACTION1'}], 'reason':'The environment reached a terminal state.'},
        'executed_action_runs':[{'action':{'id':'ACTION1'}, 'count':2}],
        'accepted_action_count':42, 'session_ended':True, 'terminal_observed':True}


def test_batch_reference_and_lossless_prefix_survive_bounded_recent_history():
    runs = [{'action':{'id':'ACTION1'}, 'count':9},
            {'action':{'id':'ACTION6', 'x':3, 'y':7}, 'count':6},
            {'action':{'id':'ACTION6', 'x':4, 'y':7}, 'count':8},
            {'action':{'id':'ACTION1'}, 'count':1}]
    actual = [deepcopy(run['action']) for run in runs for _ in range(run['count'])]
    before = frame((1, 2, 3, 255))
    checkpoint = {'before_observation':before, 'after_observation':frame(), 'executed_action_runs':runs}
    receipt = {'status':'completed', 'planned':24, 'completed':24, 'next_index':24, 'remaining_actions':[]}
    recent = [{'action':action, 'observation':frame((80+i, 0, 0, 255))}
              for i, action in enumerate(actual[-8:])]
    client = Client()
    adapter, _ = decide(client, recent=recent, execution=receipt, sequence_checkpoint=checkpoint,
                        history_actions_omitted=16)
    data, content = _evidence_data(client)
    assert data['recent_actions'] == actual[-8:] and data['earlier_actions_omitted'] == 16
    expanded = [r['action'] for r in data['previous_execution']['executed_action_runs'] for _ in range(r['count'])]
    assert expanded == actual and len(expanded) == 24
    assert data['reference_image_role'] == 'before_previous_sequence'
    assert 'prior_image_precedes_recent_action_index' not in data
    images = [b for b in content if b['type'] == 'image_url']
    assert len(images) == 2 and _image_pixel(images[0]) == (1, 2, 3, 255)
    assert _image_pixel(images[1]) == (23, 47, 201, 255)
    assert adapter.last_receipt['earlier_actions_omitted'] == 16


def test_omission_count_includes_session_and_adapter_truncation():
    recent = [{'action':{'id':'ACTION1'}} for _ in range(12)]
    client = Client()
    adapter, _ = decide(client, recent=recent, history_actions_omitted=100)
    data, _ = _evidence_data(client)
    assert len(data['recent_actions']) == 8
    assert data['earlier_actions_omitted'] == adapter.last_receipt['earlier_actions_omitted'] == 104


def test_batch_reference_and_last_action_temporal_frames_fit_two_native_images():
    reference = frame((1, 2, 3, 255))
    animation = [frame((10, 20, 30, 255)), frame()]
    receipt = {'status':'completed', 'planned':24, 'completed':24, 'next_index':24, 'remaining_actions':[]}
    checkpoint = {'before_observation':reference, 'after_observation':frame(),
                  'executed_action_runs':[{'action':{'id':'ACTION1'}, 'count':24}]}
    client = Client()
    adapter, _ = decide(client, execution=receipt, sequence_checkpoint=checkpoint, observation_frames=animation)
    data, content = _evidence_data(client)
    images = [b for b in content if b['type'] == 'image_url']
    assert len(images) == 2 and data['reference_frame_index'] == 1
    assert data['observation_frames_start_index'] == 2
    assert data['observation_frames_scope'] == 'final_accepted_action_only'
    assert not data['prior_image_omitted_for_temporal_sequence']
    assert data['prior_current_pixels_equal'] is False
    assert data['temporal_frames']['frame_count'] == 3
    for cell, expected in zip(data['temporal_frames']['cells'], [(1,2,3,255), (10,20,30,255), (23,47,201,255)]):
        assert _image_pixel(images[0], (cell['x']+10, cell['y']+10)) == expected
        assert cell['width'] == cell['height'] == 64
    assert adapter.last_receipt['prior_image'] is not None
    assert _image_pixel(images[1]) == (23,47,201,255)


def test_previous_session_feedback_is_labeled_past_experience_not_current_state():
    checkpoint = _checkpoint_fixture()
    client = Client()
    decide(client, previous_session=checkpoint, notes=checkpoint['notes'])
    data, content = _evidence_data(client)
    assert data['reference_image_role'] == 'previous_session_final'
    assert data['previous_session']['last_execution'] == checkpoint['last_execution']
    assert data['previous_session']['executed_action_runs'] == checkpoint['executed_action_runs']
    assert data['notes'] == checkpoint['notes']
    assert 'before the final execution' in data['previous_session']['notes_timing']
    assert 'previous_execution' not in data and data['recent_actions'] == []
    images = [b for b in content if b['type'] == 'image_url']
    assert len(images) == 2
    assert _image_pixel(images[0]) == (90,40,20,255)
    assert _image_pixel(images[1]) == (23,47,201,255)
    assert set(data['previous_session']) == {'session_ended', 'terminal_observed', 'last_execution',
        'executed_action_runs', 'accepted_action_count', 'notes_timing', 'action_encoding'}


def test_zero_action_checkpoint_labels_retained_temporal_frames_without_claiming_execution():
    receipt = {'status':'error', 'planned':1, 'completed':0, 'next_index':0,
               'remaining_actions':[{'id':'ACTION1'}]}
    checkpoint = {'before_observation':frame(), 'after_observation':frame(), 'executed_action_runs':[]}
    client = Client()
    decide(client, execution=receipt, sequence_checkpoint=checkpoint,
           observation_frames=[frame((1,2,3,255)), frame()])
    data, content = _evidence_data(client)
    assert data['observation_frames_scope'] == 'retained_observation_frames_no_action_accepted'
    assert data['previous_execution']['executed_action_runs'] == []
    assert data['prior_current_pixels_equal'] is True
    assert len([b for b in content if b['type'] == 'image_url']) == 2


@pytest.mark.parametrize('field', ['levels_completed', 'score', 'outcome', 'secret'])
def test_checkpoint_evaluator_fields_are_rejected_before_inference(field):
    checkpoint = _checkpoint_fixture()
    checkpoint[field] = 'not model evidence'
    client = Client()
    with pytest.raises(VisualDecisionError, match='Learning checkpoint'):
        decide(client, previous_session=checkpoint)
    assert not client.calls


def test_checkpoint_inconsistency_and_ambiguous_evidence_rejected_before_inference():
    receipt = {'status':'completed', 'planned':2, 'completed':2, 'next_index':2, 'remaining_actions':[]}
    checkpoint = {'before_observation':frame(), 'after_observation':frame(),
                  'executed_action_runs':[{'action':{'id':'ACTION1'}, 'count':2}]}
    bad_count = deepcopy(checkpoint)
    bad_count['executed_action_runs'][0]['count'] = 1
    bad_frame = dict(checkpoint, after_observation=frame((1,2,3,255)))
    cases = [dict(execution=receipt, sequence_checkpoint=bad_count),
             dict(execution=receipt, sequence_checkpoint=bad_frame),
             dict(sequence_checkpoint=checkpoint, previous_session=_checkpoint_fixture()),
             dict(history_actions_omitted=-1)]
    for kwargs in cases:
        client = Client()
        with pytest.raises(VisualDecisionError):
            decide(client, **kwargs)
        assert not client.calls
