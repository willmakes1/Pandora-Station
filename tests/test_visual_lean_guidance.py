"""Compact presentation regressions with synthetic frames and scripted responses."""
from copy import deepcopy

import pytest

from pandora import harness_templates, visual_workflow as workflow
from pandora.prompt_layout import visual_json
from test_visual_evidence_integration import output, request_data, setup_session


@pytest.fixture(autouse=True)
def isolated_templates(tmp_path, monkeypatch):
    monkeypatch.setattr(harness_templates, 'STORE', tmp_path / 'templates')


def test_editable_source_hashes_still_match_saved_overrides():
    assert harness_templates._hash(workflow.COMPACT_SYSTEM_PROMPT) == (
        '0c94f100f2c8f394fcbc32edcab07f39c55bb6b3fc3ad04e27de42ef3f758489')
    assert harness_templates._hash(workflow.COMPACT_EVIDENCE_PROMPT) == (
        '0217428e07d41fda86ce01e13522cf6061dd45b0f39a53d488d72363c5577e2f')


@pytest.mark.parametrize('exposed', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_optional_inspection_guidance_tracks_capability_and_effort(exposed, fixed):
    options = dict(schema_in_prompt=exposed, fixed_effort=fixed)
    plain = workflow.compact_system_prompt(**options, evidence_enabled=True)
    assert 'kind:inspect' not in plain
    assert 'kind:inspect' not in workflow.compact_system_prompt(**options, inspect_enabled=True)
    prompt = workflow.compact_system_prompt(**options, evidence_enabled=True, inspect_enabled=True)
    assert 'kind:inspect' in prompt and 'count(a!=b)' in prompt
    assert 'operation:crop|histogram|components ids:[fN]' in prompt
    assert 'compare ids:[fN,fM] no expr' in prompt
    assert ('operation:reuse' in prompt) is not exposed
    assert ('Request routine' in prompt) is not fixed
    assert ('same effort' in prompt) is fixed
    assert 'private reasoning' in prompt and 'Reuse unchanged claims' in prompt
    # Previously 2,444 characters even without the inspection capability.
    assert len(prompt) < (1400 if exposed else 1960) + len('Input packets are context, not response templates.\n')
    data = {'response_shape': dict(workflow._FIELD_GUIDANCE), 'inspection_names': ['detail']}
    packet = workflow.compact_packet(data, **options, system_prompt=prompt)
    assert ('response_shape' in packet) is not exposed
    assert packet['inspection_names'] == ['detail']


@pytest.mark.parametrize('block', ['COMPACT_SYSTEM_PROMPT', 'COMPACT_EVIDENCE_PROMPT'])
def test_inspection_never_rewrites_either_custom_block(block, monkeypatch):
    def resolve(identifier, original):
        return 'Custom rules.\n' if identifier == 'visual_workflow:' + block else original
    monkeypatch.setattr(harness_templates, 'resolve_prompt', resolve)
    custom = workflow.compact_system_prompt(evidence_enabled=True, inspect_enabled=True, schema_in_prompt=True)
    if block == 'COMPACT_SYSTEM_PROMPT':
        assert custom == 'Custom rules.\n' + workflow.COMPACT_EVIDENCE_PROMPT + workflow.PREMISE_GUIDANCE
    else:
        assert custom == workflow.COMPACT_SYSTEM_PROMPT + 'Custom rules.\n'


@pytest.mark.parametrize('exposed', [False, True])
def test_compact_feedback_distinguishes_last_execution_from_review_target(exposed):
    from threading import Event
    run, client, _ = setup_session()
    run.planner.workflow = 'compact'
    client.response_schema_in_prompt = exposed
    client.output = output(prediction={'expected': 'The sample changes.'})
    run.step(Event())
    client.output = output()
    run.step(Event())
    feedback = request_data(client)['batch_feedback']
    assert feedback['decision_id'] == 'd1' and feedback['reviewable_prediction'] is True
    # The latest batch carried no prediction. The older one remains reviewable.
    client.output = output(outcome_review={'decision_id': 'd1', 'outcome': 'uncertain',
                                         'observed': 'No reliable evidence.'})
    run.step(Event())
    data = request_data(client)
    feedback = data['batch_feedback']
    assert feedback['decision_id'] == 'd2' and feedback['reviewable_prediction'] is False
    assert 'reviewable_prediction' not in run.evidence.last_batch_feedback('d2')
    if not exposed:
        shape = data['response_shape']['belief_updates']
        assert 'Revise (existing id, no alias)' in shape and 'omit id; host assigns it' in shape
    original = {'batch_feedback': {'decision_id': 'd2'}}
    assert workflow.compact_packet(original, system_prompt='Custom.', reviewable_decision_ids=['d1']) == original


def test_checkpoint_removes_only_repeated_default_hints():
    from threading import Event
    run, client, _ = setup_session()
    for index in range(6):
        prediction = {'expected': 'A visible change.'} if index == 4 else None
        client.output = output(notes=f'Prior note {index}.', prediction=prediction)
        run.step(Event())
    data = request_data(client)
    original = deepcopy(data)
    prompt = workflow.compact_system_prompt(evidence_enabled=True, inspect_enabled=True)
    packet = workflow.compact_packet(data, system_prompt=prompt)
    custom = workflow.compact_packet(data, system_prompt='Custom. ' + prompt)
    assert len(visual_json(custom)) - len(visual_json(packet)) > 500
    assert 'Earlier notes, not current facts' in packet['note_continuity']['meaning']
    assert 'unresolved_belief_ids' in packet['prediction_review']['meaning']
    assert 'Pending implies no error' in packet['prediction_review']['meaning']
    assert workflow.compact_packet(packet, system_prompt=prompt) == packet
    assert data == original
    restored = deepcopy(packet)
    for key in ('batch_feedback', 'note_continuity', 'path_feedback', 'decision_review', 'prediction_review'):
        restored[key]['meaning'] = data[key]['meaning']
        data[key]['meaning'] = 'Custom guidance preserved verbatim.'
    for key in ('working_memory', 'belief_evidence', 'previous_output_error', 'earlier_actions_omitted', 'reasoning_mode'):
        assert key not in packet
        restored[key] = custom[key]
    assert 'action_usage_omitted' not in packet['evidence_summary']
    restored['evidence_summary']['action_usage_omitted'] = 0
    assert restored == custom


def test_compact_omits_only_known_idle_fields_and_keeps_corrections_and_false_evidence():
    prompt = workflow.compact_system_prompt(evidence_enabled=True, schema_in_prompt=True, inspect_enabled=True)
    data = {'previous_output_error': 'Check the reference.', 'earlier_actions_omitted': 3,
            'reasoning_mode': 'routine_continuation', 'prior_current_pixels_equal': False,
            'evidence_summary': {'action_usage_omitted': 5},
            'working_memory': {'items': [], 'total': 0, 'scope_expired_count': 1},
            'belief_evidence': {'records': [], 'already_visible_ids': [], 'omitted_ids': ['t1'],
                                'text_characters': 0, 'compact': True},
            'recalled_evidence': {'items': [{'support': [], 'previous_output_error': '', 'verified': False}]},
            'notes': 'previous_output_error and working_memory are quoted data.'}
    before = deepcopy(data)
    assert workflow.compact_packet(data, system_prompt=prompt) == before
    assert data == before
    idle = dict(data, previous_output_error='', reasoning_mode='configured', earlier_actions_omitted=0)
    assert workflow.compact_packet(idle, system_prompt='Custom. ' + prompt) == idle
    lean = workflow.compact_packet(idle, system_prompt=prompt)
    assert 'previous_output_error' not in lean and 'reasoning_mode' not in lean
    assert lean['recalled_evidence'] == before['recalled_evidence']
