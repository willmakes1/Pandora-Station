"""Offline checks for localized visual updates and independent re-observation."""
import base64
from copy import deepcopy
import io
import json

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from pandora import harness_templates as templates
from pandora.conversation import LocalServiceError
from pandora.observer_comparison import (
    MAX_INCREMENTAL_STEPS, PAIR_CONTINUATION_PROMPT, PAIR_INCREMENTAL_PROMPT, PAIR_PROMPT,
    pair_schema, validate_pair_references,
)
from pandora.trial_models import ImageObserver, OBSERVER_SCHEMA
from test_joint_observer import SequenceObserver, continuation, image, messages, observe, pair


def frame(x):
    pixels = Image.new('RGBA', (64, 64), 'red')
    pixels.paste('white', (x, 5, x + 3, 8))
    out = io.BytesIO()
    pixels.save(out, format='PNG')
    return {'type': 'image_url', 'image_url': {
        'url': 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()}}


def initial():
    result = pair()
    result['image_2']['elements'].append({'label': 'dot', 'appearance': 'white', 'position': 'x=1'})
    result['image_2']['uncertainties'] = ['prior only']
    return result


def update(x=2):
    return dict(refresh=False, description='White dot on red.', keep=[1], removed=[], added=[],
                visible_text=[], uncertainties=[], changed=[dict(id=2, label='dot', appearance='white',
                position=f'x={x}', visible_evidence=f'x={x-1} to x={x}')])


def started(*values, max_images=2, client=SequenceObserver):
    observer = client([initial(), *values])
    observer.max_images = max_images
    perception = ImageObserver(observer, observer_id='vision')
    observe(perception, messages(image(), frame(1)))
    return perception


def test_incremental_both_images_complete_current_receipts_and_cache():
    perception = started(update(), update(3))
    rows = messages(frame(1), frame(2))
    result, metrics = observe(perception, rows)
    _, request, schema = perception.observer.calls[1]
    assert request[0]['content'] == PAIR_INCREMENTAL_PROMPT
    assert len([item for item in request[1]['content'] if item['type'] == 'image_url']) == 2
    assert 'complete original at top left' in request[1]['content'][0]['text']
    assert '"id":2' in request[1]['content'][0]['text'] and 'PRIVATE' not in str(request)
    Draft202012Validator.check_schema(schema)
    # The provider can only name IDs in this exact reference inventory.
    for invalid in (dict(update(), keep=[0]), dict(update(), removed=[3]),
                    dict(update(), changed=[dict(update()['changed'][0], id=3)])):
        assert not Draft202012Validator(schema).is_valid(invalid)
    before, after = [item['evidence'] for item in metrics['agent_vision_observer_receipts']]
    assert before == initial()['image_2']
    assert after['elements'][0] == before['elements'][0]
    assert after['elements'][1] == dict(label='dot', appearance='white', position='x=2')
    assert after['uncertainties'] == [] and after['description'] == update()['description']
    comparison = metrics['agent_vision_observer_comparisons'][0]
    assert comparison['inspection_views'] is True
    assert comparison['pixel_check'] == {'changed_rgba_pixels': 6}
    assert 'MEASURED PIXELS' in str(result) and 'inspection_views' not in str(result)
    assert comparison['incremental'] == {'mode': 'update', 'depth': 1}
    assert comparison['evidence']['correspondences'] == [
        dict(image_1_label='dot', image_2_label='dot', change='changed', visible_evidence='x=1 to x=2')]
    complete = dict(image_1=before, image_2=after, comparison=comparison['evidence'])
    Draft202012Validator(pair_schema(OBSERVER_SCHEMA)).validate(complete)
    validate_pair_references(complete)
    assert 'incremental' not in str(result) and '"keep"' not in str(result)
    assert metrics['agent_vision_observer_calls'] == 1
    repeat, hit = observe(perception, rows)
    assert repeat == result and hit['agent_vision_observer_calls'] == 0
    _, next_metrics = observe(perception, messages(frame(2), frame(3)))
    assert next_metrics['agent_vision_observer_receipts'][0]['evidence'] == after
    assert next_metrics['agent_vision_observer_comparisons'][0]['incremental']['depth'] == 2


def test_add_and_remove_explicit_no_invented_identity_or_text():
    added = [dict(label='patch', appearance='white', position='left')]
    perception = started(dict(update(), changed=[], removed=[2], added=added, visible_text=['A']))
    _, metrics = observe(perception, messages(frame(1), frame(2)))
    current = metrics['agent_vision_observer_receipts'][1]['evidence']
    assert current['elements'] == [initial()['image_2']['elements'][0], *added]
    assert current['visible_text'] == ['A']
    assert metrics['agent_vision_observer_comparisons'][0]['evidence']['correspondences'] == []


@pytest.mark.parametrize('patch', [
    dict(refresh=True), dict(keep=[]), dict(keep=[2]), dict(keep=[3]), dict(keep=[True]),
    dict(keep=[1.0]), dict(removed=[1]), dict(changed=[], keep=[1, 2]), dict(extra='rejected'),
    dict(changed=[dict(update()['changed'][0], position='x=1')]),
    dict(added=[dict(label='dot', appearance='unknown', position='right')]),
    dict(added=[dict(label='new', appearance='white', position='top')]*2),
])
def test_inconclusive_or_invalid_update_uses_one_clean_full_retry(patch):
    bad = dict(update(), description='discarded text', **patch)
    perception = started(bad, pair())
    result, metrics = observe(perception, messages(frame(1), frame(2)))
    _, request, schema = perception.observer.calls[-1]
    assert len(perception.observer.calls) == 3 and metrics['agent_vision_observer_calls'] == 2
    assert schema == pair_schema(OBSERVER_SCHEMA) and request[0]['content'] == PAIR_PROMPT
    assert 'discarded text' not in str((request, result, metrics))
    assert 'prior only' not in str(request) and 'PRIVATE' not in str(request)
    record = metrics['agent_vision_observer_comparisons'][0]
    assert record['incremental']['mode'] == 'refresh' and not record['reference_inventory']['retained']
    assert metrics['agent_vision_observer_receipts'][1]['evidence'] == pair()['image_2']


@pytest.mark.parametrize('refresh', [False, True])
def test_fresh_pair_can_repair_only_the_comparison_after_a_failed_update(refresh):
    bad = pair()
    bad['image_1']['elements'][0]['label'] = 'first'
    bad['image_2']['elements'][0]['label'] = 'second'
    bad['comparison']['correspondences'][0]['image_1_label'] = 'UNKNOWN_SENTINEL'
    fixed = pair()['comparison']
    fixed['correspondences'][0].update(image_1_label='first', image_2_label='second')
    rejected = dict(update(), keep=[], refresh=refresh, description='REJECTED_SENTINEL')
    perception = started(rejected, bad, fixed)
    rows = messages(frame(1), frame(2))
    result, metrics = observe(perception, rows)
    assert metrics['agent_vision_observer_calls'] == 3
    assert metrics['agent_vision_observer_correction_attempts'] == 2
    _, fresh, _ = perception.observer.calls[-2]
    _, repair, schema = perception.observer.calls[-1]
    assert repair[1]['content'][1:] == fresh[1]['content'][1:]
    assert 'complete original at top left' not in str(repair)
    assert 'prior only' not in str(repair) and 'PRIVATE' not in str(repair)
    assert 'UNKNOWN_SENTINEL' not in str((repair, result, metrics))
    assert 'REJECTED_SENTINEL' not in str((repair, result, metrics))
    fields = schema['properties']['correspondences']['items']['properties']
    assert fields['image_1_label']['enum'] == ['first']
    assert fields['image_2_label']['enum'] == ['second']
    assert [r['evidence'] for r in metrics['agent_vision_observer_receipts']] == [bad['image_1'], bad['image_2']]
    record = metrics['agent_vision_observer_comparisons'][0]
    assert record['evidence'] == fixed and not record['reference_inventory']['retained']
    assert record['incremental']['mode'] == 'refresh' and perception._current_inventory['depth'] == 0
    again, cached = observe(perception, rows)
    assert again == result and cached['agent_vision_observer_calls'] == 0


def test_failed_comparison_repair_after_refresh_stops_and_retains_both_errors():
    bad = pair()
    bad['comparison']['correspondences'][0]['image_2_label'] = 'unknown'
    perception = started(dict(update(), keep=[]), bad, bad['comparison'], pair())
    before = deepcopy(perception._comparisons)
    inventory = deepcopy(perception._current_inventory)
    with pytest.raises(LocalServiceError) as problem:
        observe(perception, messages(frame(1), frame(2)))
    metrics = problem.value.metrics
    assert metrics['agent_vision_observer_calls'] == 3
    assert metrics['agent_schema_diagnostic']['validator'] == 'enum'
    assert metrics['agent_vision_observer_original_error']['reason'] == 'incomplete_or_conflicting_ids'
    assert metrics['agent_vision_observer_refresh_error']['reason'] == 'unknown_image_label'
    assert metrics['agent_vision_observer_correction_mode'] == 'comparison_only'
    assert 'unknown_image_label' in str(problem.value) and 'incomplete_or_conflicting_ids' in str(problem.value)
    assert perception._comparisons == before and perception._current_inventory == inventory


def test_cancel_during_refreshed_comparison_repair_does_not_commit_evidence():
    from threading import Event

    cancel = Event()
    class CancelRepair(SequenceObserver):
        def stream_structured_chat(self, *args, **kwargs):
            yield from super().stream_structured_chat(*args, **kwargs)
            if len(self.calls) == 4:
                cancel.set()

    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'undeclared'
    perception = started(dict(update(), keep=[]), bad, pair()['comparison'], client=CancelRepair)
    before = deepcopy(perception._comparisons)
    inventory = deepcopy(perception._current_inventory)
    result, metrics = observe(perception, messages(frame(1), frame(2)), cancel)
    assert result is None and metrics['agent_finish_reason'] == 'cancelled'
    assert metrics['agent_vision_observer_calls'] == 3
    assert perception._comparisons == before and perception._current_inventory == inventory


@pytest.mark.parametrize('problem', ['duplicate', 'malformed', 'unsupported'])
def test_invalid_fresh_inventory_or_unsupported_schema_never_enables_a_third_full_read(problem, monkeypatch):
    bad = pair()
    if problem == 'duplicate':
        bad['image_1']['elements'] *= 2
    elif problem == 'malformed':
        del bad['image_2']
    else:
        bad['comparison']['correspondences'][0]['image_1_label'] = 'unknown'
        def unsupported(*args):
            raise ValueError('Unsupported shape')
        monkeypatch.setattr('pandora.observer_comparison.comparison_correction_schema', unsupported)
    perception = started(dict(update(), keep=[]), bad, pair())
    before = deepcopy(perception._comparisons)
    with pytest.raises(LocalServiceError) as failure:
        observe(perception, messages(frame(1), frame(2)))
    assert failure.value.metrics['agent_vision_observer_calls'] == 2
    assert len(perception.observer.calls) == 3 and perception._comparisons == before


def test_incomplete_stream_never_attempts_a_refresh():
    class Truncated(SequenceObserver):
        def stream_structured_chat(self, *args, **kwargs):
            yield from super().stream_structured_chat(*args, **kwargs)
            if len(self.calls) == 2:
                self.last_metrics['agent_finish_reason'] = 'length'
    perception = started(update(), pair(), client=Truncated)
    with pytest.raises(LocalServiceError) as problem:
        observe(perception, messages(frame(1), frame(2)))
    assert problem.value.failure_kind == 'incomplete_stream' and len(perception.observer.calls) == 2


def test_periodic_full_reassessment_without_inventory():
    perception = started(*(update(i + 2) for i in range(MAX_INCREMENTAL_STEPS)), pair())
    for i in range(1, MAX_INCREMENTAL_STEPS + 2):
        observe(perception, messages(frame(i), frame(i + 1)))
    assert len(perception.observer.calls) == MAX_INCREMENTAL_STEPS + 2
    assert perception.observer.calls[-1][2] == pair_schema(OBSERVER_SCHEMA)
    assert 'Retained IMAGE' not in str(perception.observer.calls[-1][1])
    assert perception._current_inventory['depth'] == 0


def test_refreshed_reference_prevents_reusing_old_update_for_same_pair():
    refreshed = initial()
    refreshed['image_2']['elements'][0]['appearance'] = 'red background'
    perception = started(update(), refreshed, update())
    rows = messages(frame(1), frame(2))
    observe(perception, rows)
    observe(perception, messages(image('black'), frame(1)))
    _, metrics = observe(perception, rows)
    assert metrics['agent_vision_observer_cache_hits'] == 0
    assert metrics['agent_vision_observer_receipts'][1]['evidence']['elements'][0]['appearance'] == 'red background'


def test_custom_continuation_and_sheet_transport_preserve_previous_contract():
    entry = dict(id='observer_comparison:PAIR_CONTINUATION_PROMPT', kind='prompt',
                 source_hash=templates._hash(PAIR_CONTINUATION_PROMPT), original=PAIR_CONTINUATION_PROMPT,
                 value=PAIR_CONTINUATION_PROMPT + ' CUSTOM')
    with templates.snapshot_scope(dict(revision=1, sha256=templates._hash([entry]), entries=[entry])):
        custom = started(continuation())
        observe(custom, messages(frame(1), frame(2)))
        assert 'CUSTOM' in custom.observer.calls[-1][1][0]['content']
    sheet = started(continuation(), max_images=1)
    observe(sheet, messages(frame(1), frame(2)))
    assert sheet.observer.calls[-1][2]['required'] == ['image_2', 'comparison']
