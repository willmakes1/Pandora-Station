from copy import deepcopy

from pandora.reasoning_labels import generation_effort_label, workflow_reasoning_label


def test_workflow_reconsider_does_not_imply_high_effort():
    event = {'next_reasoning': 'deep', 'decision_support': {'requested_effort': 'low'}}
    original = deepcopy(event)
    assert workflow_reasoning_label(event['next_reasoning']) == 'Reconsider'
    assert generation_effort_label(event) == 'Low'
    assert event == original
    assert generation_effort_label({'next_reasoning': 'deep'}) == '—'


def test_actual_request_wins_over_ceiling_or_workflow_route():
    event = {'decision_support': {'requested_effort': 'high'}, 'metrics': {
        'agent_reasoning_effort': 'high', 'agent_request_controls': {'thinking': False}}}
    assert generation_effort_label(event) == 'Off'
    event['metrics']['agent_request_controls'] = {'thinking': True, 'effort': 'low'}
    assert generation_effort_label(event) == 'Low'


def test_dory_loop_depth_is_not_a_thinking_effort():
    event = {'metrics': {'agent_dory_loops': 4, 'agent_request_controls': {
        'thinking': False, 'loops': 2}}, 'decision_support': {'requested_effort': 'high'}}
    assert generation_effort_label(event) == 'Thinking off · 2 loops'
    event['metrics']['agent_request_controls']['thinking'] = True
    assert generation_effort_label(event) == 'Thinking on · 2 loops'


def test_missing_controls_do_not_borrow_effort_from_another_model():
    assert generation_effort_label({'model': 'lfm25-350m-q8-0', 'metrics': {}}) == '—'
    assert generation_effort_label({'reasoning_controls': {'thinking': True}}) == 'Thinking on'
