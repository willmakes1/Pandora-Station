import io
import json

from PIL import Image, PngImagePlugin
import pytest

from pandora.visual_evidence import VisualEvidenceLedger


def frame(color=(1, 2, 3, 255), *, annotation=None):
    output = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if annotation:
        info.add_text('private_metadata', annotation)
    Image.new('RGBA', (8, 8), color).save(output, format='PNG', pnginfo=info)
    return {'frame_png': output.getvalue(), 'width': 8, 'height': 8}


def test_accepted_endpoints_are_lossless_and_repeated_pixels_reuse_stable_ids():
    ledger = VisualEvidenceLedger()
    initial, middle = frame(), frame((4, 5, 6, 255))
    assert ledger.start(initial) == 'f1'
    decision = ledger.begin_decision('Unverified hypothesis before either action.')
    action = {'id': 'MOVE', 'vector': [1, 0]}
    assert ledger.record_transition(initial, action, middle, decision_id=decision) == 't1'
    assert ledger.record_transition(middle, action, frame(annotation='DO NOT KEEP'), decision_id=decision) == 't2'
    action['vector'][0] = 999
    summary = ledger.summary(latest_transitions=2, latest_decisions=1)
    assert summary['counts'] == {'frames':2, 'transitions':2, 'decisions':1, 'actions':1, 'starts':1,
                                 'beliefs':0, 'belief_revisions':0, 'observations':3}
    assert summary['current_frame']['id'] == 'f1'
    assert summary['current_frame']['seen_count'] == 2
    assert summary['current_frame']['last_transition_id'] == 't2'
    assert summary['action_usage'] == [{'id':'a1', 'action':{'id':'MOVE','vector':[1,0]}, 'count':2}]
    assert [(row['before_id'], row['after_id']) for row in summary['latest_transitions']] == [('f1','f2'), ('f2','f1')]
    assert all('notes' not in row for row in summary['latest_transitions'])
    saved = summary['latest_decisions'][0]
    assert saved['source'] == 'model' and saved['notes_timing'] == 'pre_execution' and saved['verified'] is False
    assert saved['accepted_actions'] == 2 and saved['first_transition_id'] == 't1' and saved['last_transition_id'] == 't2'
    assert ledger.get_frame('f2') == middle
    with Image.open(io.BytesIO(ledger.get_frame('f1')['frame_png'])) as image:
        assert not image.info and image.getpixel((0,0)) == (1,2,3,255)
    assert 'frame_png' not in json.dumps(summary) and 'DO NOT KEEP' not in json.dumps(summary)


def test_pages_and_selected_ids_are_detached_and_do_not_discard_history():
    ledger = VisualEvidenceLedger()
    observation = frame()
    ledger.start(observation)
    for _ in range(5):
        decision = ledger.begin_decision('Public notes.')
        ledger.record_transition(observation, {'id':'TAP'}, observation, decision_id=decision)
    first = ledger.lookup(limit=2)
    assert [row['id'] for row in first['items']] == ['t1','t2']
    assert first['total'] == 5 and first['next_offset'] == 2
    assert [row['id'] for row in ledger.lookup(offset=2, limit=2)['items']] == ['t3','t4']
    assert ledger.lookup(offset=4, limit=2)['next_offset'] is None
    assert [row['id'] for row in ledger.lookup(ids=['t5','t1'])['items']] == ['t5','t1']
    first['items'][0]['action']['id'] = 'MODIFIED'
    assert ledger.lookup(ids=['t1'])['items'][0]['action'] == {'id':'TAP'}
    pixels = ledger.lookup('frames', ids=['f1'], include_pixels=True)['items'][0]['observation']
    assert pixels == observation
    pixels['width'] = 100
    assert ledger.get_frame('f1')['width'] == 8
    assert ledger.lookup(limit=100)['total'] == 5


def test_new_session_start_preserves_prior_experience_without_inventing_an_action():
    ledger = VisualEvidenceLedger()
    original, other = frame(), frame((7, 8, 9, 255))
    ledger.start(original)
    old_decision = ledger.begin_decision('Earlier hypothesis.')
    ledger.record_transition(original, {'id':'TAP'}, other, decision_id=old_decision)
    assert ledger.start(original) == 'f1'
    summary = ledger.summary()
    assert summary['counts']['starts'] == 2 and summary['counts']['transitions'] == 1
    assert summary['current_start_id'] == 's2' and summary['current_frame']['seen_count'] == 2
    assert ledger.lookup('starts')['items'][1] == {'id':'s2', 'frame_id':'f1', 'after_transition_count':1, 'observation_id':'o3'}
    with pytest.raises(ValueError, match='current session'):
        ledger.record_transition(original, {'id':'TAP'}, original, decision_id=old_decision)
    assert ledger.lookup('decisions', ids=[old_decision])['items'][0]['notes'] == 'Earlier hypothesis.'


def test_default_action_usage_summary_is_paged_without_limiting_retained_operations():
    ledger = VisualEvidenceLedger()
    observation = frame()
    ledger.start(observation)
    decision = ledger.begin_decision('Chosen operations.')
    for x in range(25):
        ledger.record_transition(observation, {'id':'POINT', 'x':x}, observation, decision_id=decision)
    summary = ledger.summary()
    assert len(summary['action_usage']) == 20
    assert summary['action_usage_total'] == 25 and summary['action_usage_omitted'] == 5
    assert summary['counts']['transitions'] == 25
    page = ledger.lookup('actions', offset=20, limit=5)
    assert [item['action']['x'] for item in page['items']] == list(range(20,25))
    assert page['next_offset'] is None


def test_invalid_or_hidden_inputs_are_rejected_without_publishing_records():
    ledger = VisualEvidenceLedger()
    initial, other = frame(), frame((9, 9, 9, 255))
    ledger.start(initial)
    decision = ledger.begin_decision('Public hypothesis.')
    before = ledger.summary()
    for bad in (dict(initial, outcome='win'), dict(initial, width=True)):
        with pytest.raises(ValueError):
            ledger.record_transition(initial, {'id':'TAP'}, bad, decision_id=decision)
    with pytest.raises(ValueError, match='before observation'):
        ledger.record_transition(other, {'id':'TAP'}, initial, decision_id=decision)
    for action in ({'id':'TAP', 'value':float('nan')}, {'id':'TAP', 'value':b'RAW'}, {1:'bad key'}):
        with pytest.raises(ValueError):
            ledger.record_transition(initial, action, other, decision_id=decision)
    assert ledger.summary() == before
    for kwargs in ({'limit':0}, {'ids':['missing']}, {'offset':True}, {'include_pixels':True}):
        with pytest.raises(ValueError):
            ledger.lookup(**kwargs)


def test_bundle_joins_notes_once_with_ordered_transition_and_image_pages():
    ledger = VisualEvidenceLedger()
    a, b, c = frame(), frame((4,5,6,255)), frame((7,8,9,255))
    ledger.start(a)
    first = ledger.begin_decision('First unverified claim.')
    ledger.record_transition(a, {'id':'A'}, b, decision_id=first)
    ledger.record_transition(b, {'id':'B'}, a, decision_id=first)
    second = ledger.begin_decision('Second unverified claim.')
    ledger.record_transition(a, {'id':'C'}, c, decision_id=second)
    page = ledger.lookup('bundles', ids=[second, first, 't1'], limit=2, image_limit=1)
    assert page['total'] == 3 and page['next_offset'] == 2
    assert [row['id'] for row in page['items']] == ['t1','t2']
    assert [row['id'] for row in page['decisions']] == [first]
    assert page['frame_ids'] == ['f1','f2'] and page['images']['ids'] == ['f1']
    assert page['images']['next_offset'] == 1 and page['images']['total'] == 2
    same_page_next_image = ledger.lookup('bundles', ids=[first], limit=2, image_offset=1, image_limit=1)
    assert same_page_next_image['images']['ids'] == ['f2']
    tail = ledger.lookup('bundles', ids=[second, first], offset=2, limit=2, image_ids=['f3'], image_limit=1)
    assert [row['id'] for row in tail['items']] == ['t3']
    assert [row['id'] for row in tail['decisions']] == [second]
    assert tail['next_offset'] is None and tail['images']['ids'] == ['f3']
    assert tail['images']['explicit_selection'] is True
    assert 'frame_png' not in json.dumps(tail)
    tail['decisions'][0]['notes'] = 'Changed caller copy.'
    assert ledger.lookup('decisions', ids=[second])['items'][0]['notes'] == 'Second unverified claim.'
    complete = ledger.lookup('bundles', ids=[first,second])
    assert complete['images']['ids'] == ['f1','f3']
    assert complete['images']['candidate_ids'] == ['f1','f3','f2']
    assert complete['images']['next_offset'] == 2


def test_bundle_handles_read_only_decision_and_rejects_unrelated_image_selection():
    ledger = VisualEvidenceLedger()
    a, b = frame(), frame((4,5,6,255))
    ledger.start(a)
    reader = ledger.begin_decision('Read-only conclusion, still unverified.')
    mover = ledger.begin_decision('Another choice.')
    ledger.record_transition(a, {'id':'A'}, b, decision_id=mover)
    page = ledger.lookup('bundles', ids=[reader], image_limit=0)
    assert page['total'] == 0 and page['items'] == []
    assert [row['id'] for row in page['decisions']] == [reader]
    assert page['frame_ids'] == ['f1'] and page['images']['ids'] == []
    assert page['images']['total'] == 1 and page['images']['next_offset'] == 0
    for kwargs in ({'ids':['unknown']}, {'ids':[reader], 'image_ids':['f2']},
                   {'ids':[mover], 'image_limit':-1}, {'ids':[mover], 'image_offset':True}):
        with pytest.raises(ValueError):
            ledger.lookup('bundles', **kwargs)


def test_bundle_image_error_explains_selected_page_without_changing_evidence():
    ledger = VisualEvidenceLedger()
    a, b, c = frame(), frame((4,5,6,255)), frame((7,8,9,255))
    ledger.start(a)
    decision = ledger.begin_decision('Public claim.')
    ledger.record_transition(a, {'id':'A'}, b, decision_id=decision)
    ledger.record_transition(b, {'id':'B'}, c, decision_id=decision)
    before = ledger.summary()
    with pytest.raises(ValueError, match='offset/limit page transitions') as caught:
        ledger.lookup('bundles', ids=[decision], limit=1, image_ids=['f3'])
    detail = json.loads(str(caught.value)[str(caught.value).index('{'):])
    assert detail['available_frame_ids'] == ['f1', 'f2']
    assert detail['invalid_image_ids'] == ['f3']
    assert (detail['offset'], detail['limit'], detail['total_transitions'], detail['next_offset']) == (0,1,2,1)
    assert detail['available_frame_ids_omitted'] == detail['invalid_image_id_values_omitted'] == 0
    assert caught.value.diagnostic == detail
    assert detail['suggested_recall'] == {'kind': 'frames', 'ids': ['f3'], 'offset': 0, 'limit': 2}
    assert ledger.lookup(**detail['suggested_recall'])['items'][0]['id'] == 'f3'
    assert ledger.summary() == before
    # The requested frame remains available, but not through the wrong page.
    assert ledger.lookup('bundles', ids=[decision], offset=1, limit=1,
                         image_ids=['f3'])['images']['ids'] == ['f3']
    assert ledger.lookup('frames', ids=['f3'])['items'][0]['id'] == 'f3'
    with pytest.raises(ValueError, match='kind:frames.*offset/limit.*omit image_ids'):
        ledger.lookup('frames', ids=['f3'], image_limit=1)


def test_bundle_image_diagnostics_bound_metadata_and_never_echo_arbitrary_values():
    ledger = VisualEvidenceLedger()
    previous = frame()
    ledger.start(previous)
    decision = ledger.begin_decision('Public claim.')
    for index in range(40):
        current = frame((index + 10, 0, 0, 255))
        ledger.record_transition(previous, {'id':'A'}, current, decision_id=decision)
        previous = current
    bad = ['f999'] * 20 + ['private text' * 500, {'private': 'value'}]
    with pytest.raises(ValueError) as caught:
        ledger.lookup('bundles', ids=[decision], limit=40, image_ids=bad)
    error = str(caught.value)
    detail = json.loads(error[error.index('{'):])
    assert len(detail['available_frame_ids']) == 32
    assert detail['available_frame_ids_omitted'] == 9
    assert len(detail['invalid_image_ids']) == 16
    assert detail['invalid_image_id_values_omitted'] == 6
    assert 'suggested_recall' not in detail
    assert len(error) < 1500 and 'private' not in error and 'Public claim' not in error


def test_beliefs_are_model_authored_versioned_and_linked_to_public_evidence():
    ledger = VisualEvidenceLedger()
    a, b = frame(), frame((4,5,6,255))
    ledger.start(a)
    prior = ledger.begin_decision('Earlier test.')
    ledger.record_transition(a, {'id':'A'}, b, decision_id=prior)
    update = {'claim':'A may change the picture.', 'status':'hypothesis', 'support':['f1','t1',prior],
              'counter':[], 'confidence':0.4}
    before = ledger.summary()
    clean = ledger.validate_belief_updates([update])
    assert ledger.summary() == before
    created = ledger.begin_decision('Save a hypothesis.', belief_updates=clean)
    update['support'].append('unknown')
    row = ledger.lookup('beliefs', ids=['b1'])['items'][0]
    assert row['source'] == 'model' and row['verified'] is False
    assert row['revision_id'] == 'b1:r1' and row['authored_in_decision'] == created
    assert row['support'] == ['f1','t1',prior]
    assert ledger.lookup('decisions', ids=[created])['items'][0]['belief_updates'] == [
        {'id':'b1', 'revision':1, 'revision_id':'b1:r1'}]
    revised = ledger.begin_decision('Revise the claim.', belief_updates=[
        {'id':'b1','claim':'The earlier claim is not established.','status':'contradicted','counter':['t1']}])
    current = ledger.lookup('beliefs', ids=['b1'])['items'][0]
    assert current['revision'] == 2 and current['authored_in_decision'] == revised
    assert current['support'] == ['f1','t1',prior] and current['counter'] == ['t1'] and current['verified'] is False
    history = ledger.lookup('belief_revisions')['items']
    assert [item['revision_id'] for item in history] == ['b1:r1','b1:r2']
    assert history[0]['claim'] == 'A may change the picture.'
    current['counter'].clear()
    assert ledger.summary()['latest_beliefs'][0]['counter'] == ['t1']
    ledger.begin_decision('Retire explicitly.', belief_updates=[
        {'id':'b1','claim':'Retired model claim.','status':'retired','support':[],'counter':[]}])
    assert ledger.lookup('beliefs', ids=['b1'])['items'][0]['support'] == []
    assert ledger.lookup('belief_revisions', ids=['b1:r2'])['items'][0]['support'] == ['f1','t1',prior]


def test_invalid_belief_set_cannot_partially_publish_notes_or_revisions():
    ledger = VisualEvidenceLedger()
    ledger.start(frame())
    valid = {'claim':'A model claim.', 'status':'supported', 'support':['f1']}
    for bad in (dict(valid, support=['missing']), dict(valid, confidence=float('nan')),
                dict(valid, verified=True), dict(valid, id='b99'), dict(valid, status='machine_verified')):
        before = ledger.summary()
        with pytest.raises(ValueError):
            ledger.begin_decision('Must not be committed.', belief_updates=[valid,bad])
        assert ledger.summary() == before
    ledger.begin_decision('Valid commit.', belief_updates=[valid])
    before = ledger.summary()
    with pytest.raises(ValueError):
        ledger.begin_decision('Duplicate revision.', belief_updates=[dict(valid,id='b1'),dict(valid,id='b1')])
    assert ledger.summary() == before
    ledger.start(frame())
    assert ledger.lookup('beliefs', ids=['b1'])['items'][0]['status'] == 'supported'
    assert ledger.lookup('beliefs', ids=['b1'])['items'][0]['verified'] is False


def test_batch_feedback_distinguishes_equal_endpoints_from_changed_intermediate_pixels():
    ledger = VisualEvidenceLedger()
    a, b = frame(), frame((4,5,6,255))
    ledger.start(a)
    decision = ledger.begin_decision('A sequence.')
    ledger.record_transition(a, {'id':'A'}, b, decision_id=decision)
    ledger.record_transition(b, {'id':'B'}, a, decision_id=decision)
    ledger.record_transition(a, {'id':'B'}, a, decision_id=decision)
    feedback = ledger.last_batch_feedback(transition_limit=2)
    assert feedback['endpoint_pixels_equal'] is True
    assert feedback['any_step_pixels_changed'] is True
    assert feedback['any_intermediate_pixels_differ_from_start'] is True
    assert feedback['changed_transition_count'] == 2 and feedback['unchanged_transition_count'] == 1
    assert feedback['transition_ids'] == ['t1','t2'] and feedback['next_offset'] == 2
    assert feedback['recall'] == {'kind':'bundles','ids':[decision],'offset':0,'limit':2}
    ledger.begin_decision('Read-only retrieval.')
    assert ledger.last_batch_feedback(transition_limit=2) == feedback
    unchanged = ledger.begin_decision('Unchanged pixels do not establish world semantics.')
    ledger.record_transition(a, {'id':'B'}, a, decision_id=unchanged)
    assert ledger.last_batch_feedback()['any_step_pixels_changed'] is False
    ledger.start(a)
    assert ledger.last_batch_feedback() is None
    assert ledger.last_batch_feedback(decision)['transition_count'] == 3
