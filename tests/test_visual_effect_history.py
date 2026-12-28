"""A purely synthetic display and scripted model. No trial or external data."""
from copy import deepcopy
import json

import pytest

from pandora.visual_decision import CachedVisualDecisionAdapter, VisualDecisionError
from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_visual_changes import frame
from tests.test_visual_decision import Client, ACTION_SCHEMA
from tests.test_visual_evidence_integration import output, request_data


def record(ledger, before, action, after):
    ledger.record_transition(before, action, after, decision_id=ledger.begin_decision(''))


@pytest.mark.parametrize('workflow', ['compact', 'standard'])
def test_approximate_return_has_a_valid_optional_comparison_without_claims_or_dispatch(workflow):
    ledger = VisualEvidenceLedger()
    mark = [(i, 10) for i in range(16)]
    images = [frame(), frame(mark), frame([(19, 2)]), frame(mark + [(19, 2)]),
              frame([(19, 2), (19, 3)])]
    ledger.start(images[0])
    a, b = {'id': 'ACTION1'}, {'id': 'ACTION6', 'x': 0, 'y': 1}
    for i, op in enumerate((a, b, a, b)):
        record(ledger, images[i], op, images[i+1])
    before = ledger.summary(latest_transitions=4)
    client = Client(output())
    planner = CachedVisualDecisionAdapter(client, 'test-model', workflow=workflow)
    kwargs = dict(action_schema=ACTION_SCHEMA, goal='Review the display.', evidence_ledger=ledger)
    planner.decide(images[-1], **kwargs)
    packet = request_data(client)
    effects = packet['effect_history']
    assert effects['repeated_inputs'] == dict(first='t1', last='t4', period=2)
    assert effects['action_id'] == 'a2' and effects['changed_pixels'] == {'t2': 17, 't4': 17}
    comparison = effects['optional_recall']
    assert comparison == {'kind': 'inspect', 'operation': 'compare', 'ids': ['f3', 'f5']}
    assert ledger.lookup(**comparison)['changed_pixels'] == 1
    assert ledger.experience.project([a], ledger.current_frame_id)['matched_prefix'] == 0
    assert planner.last_receipt['spatial_summary']['effect_history_shown']
    assert ledger.summary(latest_transitions=4) == before and len(client.calls) == 1
    assert not packet['working_memory']['items'] and 'levels_completed' not in json.dumps(packet)
    client.output = output([], recall=comparison)
    assert planner.decide(images[-1], **kwargs)['actions'] == []
    client.output = output([], recall=dict(comparison, ids=['f3', 'f999']))
    with pytest.raises(VisualDecisionError):
        planner.decide(images[-1], **kwargs)
    assert ledger.summary(latest_transitions=4) == before
    ledger.start(images[-1])
    assert ledger.experience.effect_history(ledger.spatial_feedback()) is None


def test_measurements_keep_exceptions_and_distinguish_parameter_values():
    ledger = VisualEvidenceLedger()
    pixels = [(i, 4) for i in range(8)]
    frames = [frame([(x+n, y) for x, y in pixels]) for n in (0, 2, 3, 4, 5)]
    ledger.start(frames[0])
    a = {'id': 'ACTION6', 'x': 0, 'y': 1}
    for i, op in enumerate((a, dict(a, x=1), a, a)):
        record(ledger, frames[i], op, frames[i+1])
        if i == 1:
            assert not ledger.experience.effect_history(ledger.spatial_feedback())
    history = ledger.experience.effect_history(ledger.spatial_feedback())
    assert history['changed_pixels'] == {'t1': 4, 't4': 2}
    assert history['observed_mask_shifts_rgb_dx_dy']['t1'] == [['#0f14f5', 2, 0]]
    saved = deepcopy(history)
    history['observed_mask_shifts_rgb_dx_dy']['t1'].clear()
    assert ledger.experience.effect_history(ledger.spatial_feedback()) == saved


def test_optional_comparisons_yield_before_evidence_without_another_inference(monkeypatch):
    from pandora import conversation
    ledger = VisualEvidenceLedger()
    first, second, final = frame(), frame([(n, 5) for n in range(12)]), frame([(0, 1)])
    ledger.start(first)
    record(ledger, first, {'id': 'ACTION1'}, second)
    record(ledger, second, {'id': 'ACTION1'}, final)
    seen = []

    def fit(messages, **kwargs):
        packet, _ = json.JSONDecoder().raw_decode(messages[1]['content'][0]['text'])
        seen.append(packet)
        if 'effect_history' in packet or 'near_return' in packet['spatial_changes']:
            raise conversation.LocalServiceError('Full.', failure_kind='context')
        return messages

    monkeypatch.setattr(conversation, 'bounded_messages', fit)
    client = Client(output())
    planner = CachedVisualDecisionAdapter(client, 'test-model', workflow='compact')
    planner.decide(final, action_schema=ACTION_SCHEMA, goal='Review.', evidence_ledger=ledger)
    assert len(client.calls) == 1 and 'effect_history' in seen[0]
    assert seen[0]['evidence_summary'] == seen[-1]['evidence_summary']
    assert 'near_return' in ledger.spatial_feedback()
    assert 'effect_history_shown' not in planner.last_receipt['spatial_summary']
