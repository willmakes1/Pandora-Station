"""End-to-end evidence checks. Synthetic public pixels and local stubs only."""
import base64
from copy import deepcopy
import json
import threading

from PIL import Image
import pytest

from pandora.observer_comparison import MAX_INCREMENTAL_STEPS, pair_schema
from pandora.trial_models import ImageObserver, OBSERVER_SCHEMA, ObserverReasonerClient
from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_interaction import VisualSession
from test_joint_observer import SequenceObserver, messages, observe, image, pair, continuation, evidence
from test_trial_models import Client as TextClient
from test_observer_incremental import frame, initial, update
from test_observer_inspection import inline
from test_visual_decision import Client
from test_visual_interaction import Environment


def reader(*extra, first=None, compact=True):
    client = SequenceObserver([first or initial(), *extra])
    eye = ImageObserver(client, observer_id='vision', compact_pixels=compact)
    observe(eye, messages(image(), frame(1)))
    return eye


def test_ordered_measured_scene_round_trips_and_never_invents_links():
    eye = reader()
    data = messages(frame(1), frame(2))
    result, metrics = observe(eye, data)
    report, = metrics['agent_vision_observer_comparisons']
    assert report['status'] == 'verified_pixel_comparison'
    assert metrics['agent_vision_observer_calls'] == 0
    assert len(eye.observer.calls) == 1
    assert 'current' in report['evidence'] and 'correspondences' not in report['evidence']
    assert report['evidence']['xywh_before_after_rgb'] == [
        [1, 5, 1, 3, '#ffffff', '#ff0000'], [4, 5, 1, 3, '#ff0000', '#ffffff']]
    assert report['evidence']['current'] == {
        'image_wh': [64, 64], 'base_rgb': '#ff0000', 'rgb_xywh': {'#ffffff': [[2, 5, 3, 3]]}}
    assert all(r['status'] == 'verified_pixel_measurement' for r in metrics['agent_vision_observer_receipts'])
    assert all(isinstance(row['content'], str) for row in result)
    assert 'MEASURED PIXELS' in str(result) and 'current pixels' in str(result)
    assert 'PRIVATE GOAL' in str(result) and 'PRIVATE' not in str(eye.observer.calls)
    report['evidence']['current'].clear()
    again, hit = observe(eye, data)
    assert again == result and hit['agent_vision_observer_cache_hits'] == 1
    assert eye._measured['depth'] == 1


def test_shortcut_requires_a_recent_exact_reference_and_independent_refresh():
    eye = reader(pair())
    for i in range(1, MAX_INCREMENTAL_STEPS + 1):
        _, metrics = observe(eye, messages(frame(i), frame(i + 1)))
        assert metrics['agent_vision_observer_calls'] == 0
        assert eye._measured['depth'] == i
    _, metrics = observe(eye, messages(frame(i + 1), frame(i + 2)))
    assert metrics['agent_vision_observer_calls'] == 1 and eye._measured is None
    assert eye.observer.calls[-1][2] == pair_schema(OBSERVER_SCHEMA)
    assert 'Retained IMAGE' not in str(eye.observer.calls[-1])
    assert eye._current_inventory['depth'] == 0


@pytest.mark.parametrize('case', ['nonadjacent', 'different_role', 'sheet', 'settings', 'after_gap'])
def test_measured_pair_never_crosses_an_observation_boundary(case):
    eye = reader(pair())
    observe(eye, messages(frame(1), frame(2)))
    if case == 'settings':
        eye.observer.sampling = dict(eye.observer.sampling, temperature=.45)
    if case == 'after_gap':
        eye.observer.values.insert(1, initial()['image_2'])
        observe(eye, [{'role':'user', 'content':[{'type':'text','text':'Image'}, image('black')]}])
    role = dict(different_role='previous_session_final',sheet='observation_contact_sheet').get(case, 'before_previous_sequence')
    _, m = observe(eye, messages(frame(4 if case == 'nonadjacent' else 2), frame(3), role=role))
    assert m['agent_vision_observer_calls'] == 1
    assert eye.observer.calls[-1][2] == pair_schema(OBSERVER_SCHEMA)


def test_complex_and_transparent_frames_do_not_use_measured_shortcut():
    from pandora.visual_scene import measure_scene
    from pandora.observer_comparison import prepare_pair, image_roles
    for mode in ('alpha', 'pattern', 'palette', 'large', 'identical'):
        a = Image.new('RGBA', (300, 300) if mode == 'large' else (64,64), 'black')
        if mode == 'alpha':
            a.putpixel((5, 4), (255,255,255,28))
        if mode == 'pattern':
            for i in range(65):
                a.putpixel((2*(i%32), 2*(i//32)), (255,0,0,255))
        if mode == 'palette':
            for i in range(20):
                a.putpixel((2*i, 5), (i,255,0,255))
        b = a.copy()
        if mode != 'identical':
            b.putpixel((7, 9), (255,255,255,255))
        parts = [inline(a), inline(b)]
        _, meta, _ = prepare_pair(parts, image_roles(messages(*parts)[1]['content']))
        assert measure_scene([a,b], meta) is None


def test_text_uses_fresh_read_and_caption_only_delta_needs_refresh():
    first = initial()
    first['image_2']['visible_text'] = ['sign']
    eye = reader(continuation(), first=first)
    _, m = observe(eye, messages(frame(1),frame(2)))
    assert m['agent_vision_observer_calls'] == 1
    assert eye.observer.calls[-1][-1]['required'] == ['image_2','comparison']
    bad = dict(update(), changed=[], keep=[1,2], visible_text=['unrelated caption'])
    eye = reader(bad, pair(), compact=False)
    _, m = observe(eye, messages(frame(1),frame(2)))
    assert m['agent_vision_observer_comparisons'][0]['incremental']['reason'] == 'unresolved_difference'
    assert 'unrelated caption' not in str(m)


def test_mismatch_cannot_be_accepted_as_measured(monkeypatch):
    import pandora.visual_scene as scene
    monkeypatch.setattr(scene, 'exact_rgb_edits', lambda *args: [[0,0,2,3,'#000000','#ffffff']])
    eye = reader(update())
    _, m = observe(eye, messages(frame(1), frame(2)))
    assert m['agent_vision_observer_calls'] == 1
    assert m['agent_vision_observer_comparisons'][0]['incremental']['mode'] == 'update'


def _turn(**kwargs):
    return json.dumps(dict({'actions': [], 'notes': 'test', 'reason': 'inspect'}, **kwargs))


def test_composed_checkpoint_reuses_verified_scene_and_returns_requested_measurement():
    class ChangingFrames(Environment):
        def step(self, action, request_id):
            super().step(action, request_id)
            url = frame(len(self.actions))['image_url']['url']
            self.current['observation']['frame_png'] = base64.b64decode(url.split(',')[1])
            return deepcopy(self.current)

    action = json.loads(_turn(actions=[{'id': 'ACTION1'}]))
    reasoner = TextClient('text', action)
    reasoner.response_schema_in_prompt = True
    observer = SequenceObserver([evidence(), initial()])
    client = ObserverReasonerClient(reasoner, observer, model_id='text',
                                    observer_id='vision', compact_pixels=True)
    env = ChangingFrames()
    session = VisualSession(env, CachedVisualDecisionAdapter(client, 'text', workflow='compact'))
    session.start()
    cancel = threading.Event()
    session.step(cancel)
    session.step(cancel)
    reasoner.value = json.loads(_turn(recall=dict(kind='inspect', operation='measure',
        expr='count(a!=b)', ids=['f2', 'f3'], save_as='private_measurement')))
    assert session.step(cancel)['environment_unchanged']
    assert len(env.actions) == 2
    reasoner.value = action
    session.step(cancel)
    assert len(env.actions) == 3 and len(observer.calls) == 2
    assert len(reasoner.calls) == 4
    _, rows, schema = reasoner.calls[-1]
    assert 'inspect' in json.dumps(schema)
    assert all(isinstance(row['content'], str) for row in rows)
    text = rows[-1]['content']
    data = json.JSONDecoder().raw_decode(text)[0]
    assert data['inspection_names'] == ['private_measurement']
    assert data['recalled_evidence']['items'] == [{'value': 6}]
    assert 'Complete current pixels' in text and 'spatial_changes.xywh_before_after_rgb' in text
    assert text.count(json.dumps(data['spatial_changes']['xywh_before_after_rgb'], separators=(',', ':'))) == 1
    assert 'hidden_annotation' not in text and 'secret' not in text
    assert 'private_measurement' not in str(observer.calls)
    session.close()


@pytest.mark.parametrize('prefix', ['{incomplete', '{}', '{"spatial_changes":{"image_wh":[64,64],"xywh_before_after_rgb":[]}}'])
def test_scene_does_not_omit_edits_for_other_packet_formats(prefix):
    eye = reader()
    rows = messages(frame(1), frame(2))
    rows[-1]['content'][0]['text'] = prefix + '\nReference image: before_previous_sequence.'
    converted, _ = observe(eye, rows)
    assert '[[1,5,1,3,"#ffffff","#ff0000"]' in converted[-1]['content']


def test_session_can_save_measurement_reuse_on_new_pixels_and_act_in_sequence():
    query = dict(kind='inspect', operation='histogram', ids=['f1'], save_as='colors')
    client = Client(_turn(recall=query))
    planner = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    env = Environment()
    session = VisualSession(env, planner)
    session.start()
    cancel = threading.Event()
    first = session.step(cancel)
    assert not env.actions and first['environment_unchanged']
    assert session.evidence.inspection_names == ['colors']
    client.output = _turn(actions=[{'id':'ACTION1'}, {'id':'ACTION1'}])
    session.step(cancel)
    packet = json.JSONDecoder().raw_decode(client.calls[-1][1][-1]['content'][0]['text'])[0]
    assert packet['recalled_evidence']['items'] == [{'pixels':4096,'rgba':'#172fc9ff'}]
    assert packet['inspection_names'] == ['colors'] and len(env.actions)==2
    client.output = _turn(recall=dict(kind='inspect', operation='reuse', name='colors', ids=['f2']))
    session.step(cancel)
    client.output = _turn(actions=[{'id':'ACTION1'}])
    session.step(cancel)
    message = client.calls[-1][1][-1]['content'][0]['text']
    assert '#040506ff' in message and 'hidden_annotation' not in message and 'secret' not in message
    assert len(env.actions) == 3
    session.evidence.start(env.current['observation'])
    assert not session.evidence.inspection_names
    session.close()


@pytest.mark.parametrize('invalid', ['unknown_frame','bad_box','invalid_action','cancel'])
def test_no_scratch_writes_on_rejected_or_cancelled_turn(invalid):
    query = dict(kind='inspect', operation='crop', ids=['f1'], save_as='area')
    if invalid == 'bad_box':
        query['box'] = [10,10,64,64]
    if invalid == 'unknown_frame':
        query['ids'] = ['f2']
    client = Client(_turn(recall=query, actions=[{'id':'invalid'}] if invalid=='invalid_action' else []))
    env = Environment()
    session = VisualSession(env, CachedVisualDecisionAdapter(client, 'test-model', workflow='compact'))
    session.start()
    if invalid == 'cancel':
        client.cancel_during = True
        assert session.step(threading.Event()) is None
    else:
        with pytest.raises(VisualDecisionError):
            session.step(threading.Event())
    assert not session.evidence.inspection_names and not env.actions
    session.close()
