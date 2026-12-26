"""Synthetic image pairs only: no inference servers, game logic or live state."""
import base64
from copy import deepcopy
import io
import json
import threading

from PIL import Image
import pytest

from pandora.conversation import LocalServiceError
from pandora.observer_comparison import image_roles, prepare_pair
from pandora.trial_models import ImageObserver, ObserverReasonerClient, OBSERVER_SCHEMA


class Client:
    """Offline provider fixture; keep this distributable check self-contained."""
    def __init__(self, model, value, vision=False):
        self.model_id = model
        self.value = value
        self.supports_images = vision
        self.sampling = {'context_size': 32768, 'max_tokens': 0}
        self.enable_thinking = True
        self.calls = []
        self.last_metrics = {}

    def stream_structured_chat(self, model, messages, cancel, *, response_schema):
        self.calls.append((model, deepcopy(messages), deepcopy(response_schema)))
        self.last_metrics = {'agent_total_seconds': 1, 'agent_output_tokens': 20}
        yield json.dumps(self.value)


def image(color='blue', size=(64, 64)):
    out = io.BytesIO()
    Image.new('RGBA', size, color).save(out, format='PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode()}}


def messages(first=None, second=None, role='before_previous_sequence'):
    return [{'role': 'system', 'content': 'PRIVATE GOAL SENTINEL'}, {'role': 'user', 'content': [
        {'type': 'text', 'text': 'PRIVATE TASK SENTINEL\nReference image: ' + role + '.'}, first or image(),
        {'type': 'text', 'text': 'Current image. Select the next action sequence from this observation.'}, second or image('red')]}]


def evidence(label='square'):
    return {'description': 'Colored square.', 'elements': [{'label': label, 'appearance': 'solid',
        'position': 'estimated bbox 0,0,1,1'}], 'visible_text': [], 'uncertainties': []}


def pair():
    return {'image_1': evidence(), 'image_2': evidence(), 'comparison': {'correspondences': [{
        'image_1_label': 'square', 'image_2_label': 'square', 'change': 'changed',
        'visible_evidence': 'Color differs.'}], 'uncertainties': []}}


def observe(perception, rows, cancel=None):
    return perception.observe_messages(rows, cancel or threading.Event(), sampling={'context_size': 32768})


def test_pixel_regions_reach_observer_and_reasoner_without_task_leakage_or_extra_calls():
    first = Image.new('RGBA', (64, 64), 'blue')
    second = first.copy()
    second.putpixel((9, 12), (255, 255, 255, 255))
    def inline(pixels):
        encoded = io.BytesIO()
        pixels.save(encoded, format='PNG')
        return {'type': 'image_url', 'image_url': {
            'url': 'data:image/png;base64,' + base64.b64encode(encoded.getvalue()).decode()}}
    rows = messages(inline(first), inline(second))
    original = deepcopy(rows)
    value = pair()
    value['comparison']['correspondences'][0]['change'] = 'uncertain'
    value['comparison']['uncertainties'] = ['The small pixel difference is unresolved.']
    observer = Client('vision', value, True)
    perception = ImageObserver(observer, observer_id='vision')
    converted, metrics = observe(perception, rows)
    expected = {'basis': 'decoded_rgba_pixels', 'regions_xywh': [[9, 12, 1, 1]]}
    request = observer.calls[0][1]
    presentation = json.JSONDecoder().raw_decode(request[1]['content'][0]['text'].split(': ', 1)[1])[0]
    assert presentation['pixel_difference'] == expected
    assert 'PRIVATE' not in str(request)
    comparison_text = converted[-1]['content'].split(
        'IMAGE COMPARISON (model interpretation, not verified world effects): ', 1)[1]
    comparison = json.loads(comparison_text)
    assert comparison['pixel_difference'] == expected
    assert comparison['evidence'] == value['comparison']  # No invented interpretation.
    assert metrics['agent_vision_observer_comparisons'][0]['pixel_difference'] == expected
    assert rows == original and len(observer.calls) == 1
    again, cached = observe(perception, rows)
    assert again == converted and len(observer.calls) == 1
    assert cached['agent_vision_observer_cache_hits'] == 1


@pytest.mark.parametrize('reader_images', [1, 2])
def test_pair_is_one_atomic_call_with_native_pixels_roles_and_exact_receipts(reader_images):
    rows = messages()
    before = deepcopy(rows)
    observer = Client('vision', pair(), True)
    observer.max_images = reader_images
    perception = ImageObserver(observer, observer_id='vision')
    converted, metrics = observe(perception, rows)
    assert rows == before and len(observer.calls) == 1
    request = observer.calls[0][1]
    assert 'PRIVATE' not in str(request)
    assert 'sha256' not in str(request) and 'joint-visible-evidence-v1' not in str(request)
    assert 'before_previous_sequence' in str(request) and 'current_observation' in str(request)
    parts = [p for p in request[-1]['content'] if p['type'] == 'image_url']
    assert len(parts) == reader_images
    receipt = metrics['agent_vision_observer_comparisons'][0]
    if reader_images == 1:
        assert receipt['sheet']['native_pixels_preserved']
        with Image.open(io.BytesIO(base64.b64decode(parts[0]['image_url']['url'].split(',')[1]))) as sheet:
            for cell, source in zip(receipt['sheet']['cells'], (rows[-1]['content'][1], rows[-1]['content'][3])):
                with Image.open(io.BytesIO(base64.b64decode(source['image_url']['url'].split(',')[1]))) as original:
                    assert sheet.crop((cell['x'], cell['y'], cell['x'] + cell['width'], cell['y'] + cell['height'])).tobytes() == original.tobytes()
    else:
        assert parts == [rows[-1]['content'][1], rows[-1]['content'][3]]
        assert receipt['transport'] == 'native_two_images'
    assert [r['image_sha256'] for r in metrics['agent_vision_observer_receipts']] == [r['image_sha256'] for r in receipt['images']]
    assert all(isinstance(r['content'], str) for r in converted)
    assert 'IMAGE COMPARISON' in converted[-1]['content']
    assert not perception._observations  # Joint facts never masquerade as standalone observations.


def test_cache_keys_both_ordered_images_and_presentation_roles():
    observer = Client('vision', pair(), True)
    perception = ImageObserver(observer, observer_id='vision')
    first, _ = observe(perception, messages())
    first[-1]['content'] = 'tampered output'
    again, metrics = observe(perception, messages())
    assert len(observer.calls) == 1 and metrics['agent_vision_observer_cache_hits'] == 1
    assert 'tampered' not in str(again)
    observe(perception, messages(image('red'), image()))
    observe(perception, messages(role='previous_session_final'))
    observe(perception, messages(second=image('green')))
    assert len(observer.calls) == 4
    observer.value = evidence()
    observe(perception, [{'role': 'user', 'content': [{'type': 'text', 'text': 'Image'}, image()]}])
    assert len(observer.calls) == 5 and observer.calls[-1][2] == OBSERVER_SCHEMA


def test_contact_sheet_keeps_inner_reference_and_current_cell_semantics():
    rows = messages()
    rows[-1]['content'][0]['text'] = json.dumps({'goal': 'SECRET', 'displayed_evidence': {
        'before_cell': 1, 'history_cells': [2, 3], 'current_cell': 4}}) + '\n' + (
        'Contact sheet: reference at displayed_evidence.before_cell when present; historical images at history_cells; '
        'last cell is current. Cell numbers are display positions, not observation IDs.')
    observer = Client('vision', pair(), True)
    _, metrics = observe(ImageObserver(observer, observer_id='vision'), rows)
    role = metrics['agent_vision_observer_receipts'][0]['input_role']
    assert role == {'role': 'reference_history_current_contact_sheet', 'reference_cell': 1, 'current_cell': 4}
    assert 'SECRET' not in str(observer.calls)
    assert 'whole sheet as one moment' in observer.calls[0][1][0]['content']


def test_identical_inputs_are_explicit_and_still_have_two_separate_identities():
    value = pair()
    value['comparison']['correspondences'][0]['change'] = 'unchanged'
    _, metrics = observe(ImageObserver(Client('vision', value, True), observer_id='vision'), messages(image(), image()))
    assert metrics['agent_vision_observer_comparisons'][0]['same_pixels'] is True
    assert [r['joint_image_index'] for r in metrics['agent_vision_observer_receipts']] == [1, 2]


@pytest.mark.parametrize('problem', ['missing_image', 'wrong_type', 'bad_reference', 'bad_reference_first',
                                    'duplicate_label', 'empty_label', 'duplicate_json', 'incomplete'])
def test_invalid_joint_evidence_never_reaches_reasoner_or_cache(problem):
    value = pair()
    value['image_1']['description'] = 'PRIVATE_DESCRIPTION_SENTINEL'
    if problem == 'missing_image':
        del value['image_2']
    elif problem == 'wrong_type':
        value['image_2']['description'] = 17
    elif problem == 'bad_reference':
        value['comparison']['correspondences'][0]['image_2_label'] = 'PRIVATE_LABEL_SENTINEL'
    elif problem == 'bad_reference_first':
        value['comparison']['correspondences'][0]['image_1_label'] = 'PRIVATE_LABEL_SENTINEL'
    elif problem == 'duplicate_label':
        value['image_1']['elements'][0]['label'] = 'PRIVATE_LABEL_SENTINEL'
        value['image_1']['elements'] *= 2
    elif problem == 'empty_label':
        value['image_2']['elements'][0]['label'] = '  '
    class Invalid(Client):
        def stream_structured_chat(self, *args, **kwargs):
            self.attempts = getattr(self, 'attempts', 0) + 1
            if problem == 'duplicate_json':
                yield '{"PRIVATE_RESPONSE_SENTINEL":{},"PRIVATE_RESPONSE_SENTINEL":{}}'
            elif problem == 'incomplete':
                yield '{"PRIVATE_RESPONSE_SENTINEL":\n'
            else:
                if self.attempts == 2 and problem in ('bad_reference', 'bad_reference_first'):
                    self.value = self.value['comparison']
                yield from super().stream_structured_chat(*args, **kwargs)
    reasoner = Client('text', {})
    observer = Invalid('vision', value, True)
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    with pytest.raises(LocalServiceError) as error:
        list(composed.stream_structured_chat('text', messages(), threading.Event(), response_schema={}))
    assert error.value.failure_kind == 'observer_response_format'
    reference_failure = problem in ('bad_reference', 'bad_reference_first', 'duplicate_label', 'empty_label')
    assert observer.attempts == (2 if reference_failure else 1) and not reasoner.calls
    assert not composed.perception._comparisons and not composed.perception._observations
    diagnostic = error.value.metrics['agent_schema_diagnostic']
    assert 'PRIVATE' not in str(error.value) + json.dumps(diagnostic)
    if problem in ('duplicate_json', 'incomplete'):
        assert diagnostic['category'] == 'invalid_json' and diagnostic['phase'] == 'parse'
        assert diagnostic['validator'] == 'json' and diagnostic['path'] == []
        if problem == 'incomplete':
            assert diagnostic['line'] == 2 and diagnostic['column'] == 1
    elif problem in ('missing_image', 'wrong_type'):
        assert diagnostic['category'] == 'schema_violation' and diagnostic['phase'] == 'schema'
        assert diagnostic['validator'] == ('required' if problem == 'missing_image' else 'type')
        assert diagnostic['path'] == ([] if problem == 'missing_image' else ['image_2', 'description'])
        assert diagnostic['schema_path']
    elif problem in ('bad_reference', 'bad_reference_first'):
        field = 'image_2_label' if problem == 'bad_reference' else 'image_1_label'
        assert diagnostic['category'] == 'schema_violation' and diagnostic['validator'] == 'enum'
        assert diagnostic['path'] == ['comparison', 'correspondences', 0, field]
        assert error.value.metrics['agent_vision_observer_correction_attempts'] == 1
    else:
        expected = {
            'duplicate_label': (['image_1', 'elements', 1, 'label'], 'duplicate_label'),
            'empty_label': (['image_2', 'elements', 0, 'label'], 'empty_label'),
            'bad_reference': (['comparison', 'correspondences', 0, 'image_2_label'], 'unknown_image_label'),
            'bad_reference_first': (['comparison', 'correspondences', 0, 'image_1_label'], 'unknown_image_label'),
        }
        path, reason = expected[problem]
        assert diagnostic == {'validator': 'image_label_reference', 'category': 'evidence_reference',
                              'phase': 'reference', 'path': path, 'reason': reason}
        assert error.value.metrics['agent_vision_observer_correction_attempts'] == 1


def test_unsupported_custom_repair_shape_retains_full_validation_and_one_attempt(monkeypatch):
    import pandora.observer_comparison as comparison
    def unsupported(*args):
        raise ValueError('Custom schema needs the complete object.')
    monkeypatch.setattr(comparison, 'comparison_correction_schema', unsupported)
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'undeclared'
    class Corrected(Client):
        def stream_structured_chat(self, *args, **kwargs):
            self.value = bad if not self.calls else pair()
            yield from super().stream_structured_chat(*args, **kwargs)
    observer = Corrected('vision', bad, True)
    perception = ImageObserver(observer, observer_id='vision')
    result, _ = observe(perception, messages())
    assert result and len(observer.calls) == 2 and len(perception._comparisons) == 1
    assert observer.calls[0][2] == observer.calls[1][2]


def test_reference_correction_freezes_images_and_constrains_labels_before_caching():
    from pandora.agent_runtime import current_planning_reasoning, planning_reasoning
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'UNDECLARED_LABEL'
    class Corrected(Client):
        def stream_structured_chat(self, *args, **kwargs):
            assert current_planning_reasoning() is False
            self.value = bad if not self.calls else pair()['comparison']
            yield from super().stream_structured_chat(*args, **kwargs)
    observer = Corrected('vision', bad, True)
    reasoner = Client('text', {'actions': []})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    rows, before = messages(), messages()
    with planning_reasoning(True):
        result = ''.join(composed.stream_structured_chat('text', rows, threading.Event(), response_schema={}))
        assert current_planning_reasoning() is True
    assert json.loads(result) == {'actions': []} and len(reasoner.calls) == 1
    assert rows == before and len(observer.calls) == 2
    first, correction = observer.calls
    assert correction[0] == first[0]
    assert set(correction[2]['properties']) == {'correspondences', 'uncertainties'}
    match = correction[2]['properties']['correspondences']['items']['properties']
    assert match['image_1_label']['enum'] == match['image_2_label']['enum'] == ['square']
    assert correction[1][:2] == first[1]  # Pixels, presentation roles and system prompt unchanged.
    assert json.loads(correction[1][2]['content']) == bad
    assert 'unknown_image_label' in correction[1][3]['content']
    assert 'PRIVATE' not in str(observer.calls)
    assert 'UNDECLARED_LABEL' not in str(reasoner.calls)
    receipts = composed.last_metrics['agent_vision_observer_receipts']
    assert receipts[0]['evidence'] == bad['image_1'] and receipts[1]['evidence'] == bad['image_2']
    assert composed.last_metrics['agent_vision_observer_correction_attempts'] == 1
    assert len(composed.perception._comparisons) == 1 and not composed.perception._observations
    list(composed.stream_structured_chat('text', rows, threading.Event(), response_schema={}))
    assert len(observer.calls) == 2 and len(reasoner.calls) == 2
    assert composed.last_metrics['agent_vision_observer_cache_hits'] == 1
    assert 'agent_vision_observer_correction_attempts' not in composed.last_metrics


@pytest.mark.parametrize('result', ['schema_failure', 'incomplete', 'provider_failure', 'cancelled',
                                   'invented_label', 'full_replacement', 'truncated_finish'])
def test_correction_failure_never_reaches_reasoner_or_cache(result):
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'missing'
    cancel = threading.Event()
    class StillInvalid(Client):
        def stream_structured_chat(self, *args, **kwargs):
            if not self.calls:
                yield from super().stream_structured_chat(*args, **kwargs)
                return
            self.calls.append((args[0], deepcopy(args[1]), kwargs['response_schema']))
            if result == 'schema_failure':
                yield '{}'
            elif result == 'incomplete':
                yield '{'
            elif result == 'provider_failure':
                raise LocalServiceError('Server unavailable.', failure_kind='connection')
            elif result == 'invented_label':
                yield json.dumps(bad['comparison'])
            elif result == 'full_replacement':
                yield json.dumps(pair())
            elif result == 'truncated_finish':
                yield json.dumps(pair()['comparison'])
                self.last_metrics['agent_finish_reason'] = 'length'
            else:
                yield json.dumps(pair())
                cancel.set()
    observer = StillInvalid('vision', bad, True)
    reasoner = Client('text', {})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    if result == 'cancelled':
        assert list(composed.stream_structured_chat('text', messages(), cancel, response_schema={})) == []
    else:
        with pytest.raises(LocalServiceError) as raised:
            list(composed.stream_structured_chat('text', messages(), cancel, response_schema={}))
        original = composed.last_metrics['agent_vision_observer_original_error']
        assert original == {'validator': 'image_label_reference', 'category': 'evidence_reference',
                            'phase': 'reference', 'path': ['comparison', 'correspondences', 0, 'image_1_label'],
                            'reason': 'unknown_image_label'}
        assert composed.last_metrics['agent_vision_observer_correction_mode'] == 'comparison_only'
        assert raised.value.metrics['agent_vision_observer_original_error'] == original
        assert 'Original observer error (comparison_only correction)' in str(raised.value)
        assert 'unknown_image_label' in str(raised.value)
    assert len(observer.calls) == 2 and not reasoner.calls
    assert not composed.perception._comparisons and not composed.perception._observations


@pytest.mark.parametrize('mode', ['full_observation', 'comparison_only'])
def test_repeating_correction_retains_original_error_without_payloads_or_stale_diagnostics(mode):
    from pandora.inference_failures import classify_inference_failure
    bad = pair()
    bad['image_1']['description'] = 'PRIVATE_DESCRIPTION_SENTINEL'
    if mode == 'full_observation':
        bad['image_1']['elements'][0]['label'] = 'PRIVATE_LABEL_SENTINEL'
        bad['image_1']['elements'] *= 2
        original_path, original_reason = ['image_1', 'elements', 1, 'label'], 'duplicate_label'
    else:
        bad['comparison']['correspondences'][0]['image_1_label'] = 'PRIVATE_LABEL_SENTINEL'
        original_path = ['comparison', 'correspondences', 0, 'image_1_label']
        original_reason = 'unknown_image_label'
    closed = []
    class RepeatingCorrection(Client):
        def stream_structured_chat(self, *args, **kwargs):
            if len(self.calls) != 1:
                if self.calls:
                    self.value = pair()
                yield from super().stream_structured_chat(*args, **kwargs)
                return
            self.calls.append((args[0], deepcopy(args[1]), kwargs['response_schema']))
            self.last_metrics = {}
            record = json.dumps({'image_1_label': 'square', 'image_2_label': 'square',
                'change': 'unchanged', 'visible_evidence': 'PRIVATE_REPEATED_DESCRIPTION_SENTINEL'})
            try:
                yield '{"correspondences":['
                for index in range(20):
                    yield (',' if index else '') + record
                pytest.fail('Repetition guard failed to stop correction')
            finally:
                closed.append(True)
    observer = RepeatingCorrection('vision', bad, True)
    reasoner = Client('text', {'ok': True})
    composed = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    with pytest.raises(LocalServiceError) as raised:
        list(composed.stream_structured_chat('text', messages(), threading.Event(), response_schema={}))
    failure = raised.value
    metrics = composed.last_metrics
    assert metrics['agent_vision_observer_original_error'] == {
        'validator': 'image_label_reference', 'category': 'evidence_reference', 'phase': 'reference',
        'path': original_path, 'reason': original_reason}
    assert metrics['agent_vision_observer_correction_mode'] == mode
    assert metrics['agent_vision_observer_correction_attempts'] == 1
    assert metrics['agent_repetition_diagnostic']['repetitions'] == 8
    assert metrics['agent_finish_reason'] == 'repetition'
    assert failure.failure_kind == 'repetition'
    assert not classify_inference_failure(failure).retry_same_request
    assert 'PRIVATE' not in str(failure) + json.dumps(metrics)
    assert original_reason in str(failure) and mode in str(failure)
    assert closed == [True] and len(observer.calls) == 2 and not reasoner.calls
    assert not composed.perception._comparisons and not composed.perception._observations
    # A separate, successful request must not inherit this failure's context.
    list(composed.stream_structured_chat('text', messages(), threading.Event(), response_schema={}))
    assert len(observer.calls) == 3 and len(reasoner.calls) == 1
    assert 'agent_vision_observer_original_error' not in composed.last_metrics
    assert 'agent_vision_observer_correction_mode' not in composed.last_metrics


@pytest.mark.parametrize('finish', ['length', 'cancelled', 'repetition', 'incomplete_stream'])
def test_reference_failure_with_incomplete_finish_is_not_corrected(finish):
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'missing'
    class Unfinished(Client):
        def stream_structured_chat(self, *args, **kwargs):
            yield from super().stream_structured_chat(*args, **kwargs)
            self.last_metrics['agent_finish_reason'] = finish
    observer = Unfinished('vision', bad, True)
    perception = ImageObserver(observer, observer_id='vision')
    with pytest.raises(LocalServiceError):
        observe(perception, messages())
    assert len(observer.calls) == 1 and not perception._comparisons


def test_cancellation_after_reference_rejection_does_not_start_correction(monkeypatch):
    import pandora.observer_comparison as comparison
    cancel = threading.Event()
    original = comparison.validate_pair_references
    def cancel_during_validation(value):
        cancel.set()
        original(value)
    monkeypatch.setattr(comparison, 'validate_pair_references', cancel_during_validation)
    bad = pair()
    bad['comparison']['correspondences'][0]['image_1_label'] = 'missing'
    observer = Client('vision', bad, True)
    perception = ImageObserver(observer, observer_id='vision')
    result, metrics = observe(perception, messages(), cancel)
    assert result is None and len(observer.calls) == 1 and not perception._comparisons
    assert metrics['agent_finish_reason'] == 'cancelled'


def test_cancellation_discards_complete_or_partial_pair_without_forwarding():
    cancel = threading.Event()
    class Cancelled(Client):
        def stream_structured_chat(self, *args, **kwargs):
            yield json.dumps(self.value)
            cancel.set()
    observer = Cancelled('vision', pair(), True)
    perception = ImageObserver(observer, observer_id='vision')
    result, metrics = observe(perception, messages(), cancel)
    assert result is None and not perception._comparisons
    assert metrics['agent_vision_observer_receipts'] == []
    assert metrics['agent_finish_reason'] == 'cancelled'


def test_large_pair_preserves_two_native_images_without_resize():
    rows = messages(image(size=(768, 768)), image('red', (768, 768)))
    observer = Client('vision', pair(), True)
    _, metrics = observe(ImageObserver(observer, observer_id='vision'), rows)
    parts = [p for p in observer.calls[0][1][-1]['content'] if p['type'] == 'image_url']
    assert parts == [rows[-1]['content'][1], rows[-1]['content'][3]]
    assert metrics['agent_vision_observer_comparisons'][0]['transport'] == 'native_two_images'


def test_webp_pair_uses_lossless_native_pixels_and_preserves_source_identity():
    out = io.BytesIO()
    Image.new('RGB', (768, 768), 'blue').save(out, format='WEBP', lossless=True)
    source = {'type': 'image_url', 'image_url': {'url': 'data:image/webp;base64,' + base64.b64encode(out.getvalue()).decode()}}
    observer = Client('vision', pair(), True)
    _, metrics = observe(ImageObserver(observer, observer_id='vision'), messages(source, image('red', (768, 768))))
    first = observer.calls[0][1][-1]['content'][1]
    assert first['image_url']['url'].startswith('data:image/png;base64,')
    with Image.open(io.BytesIO(base64.b64decode(first['image_url']['url'].split(',')[1]))) as decoded:
        assert decoded.size == (768, 768) and decoded.getpixel((0, 0)) == (0, 0, 255, 255)
    import hashlib
    assert metrics['agent_vision_observer_receipts'][0]['image_sha256'] == hashlib.sha256(out.getvalue()).hexdigest()


def test_large_pair_single_image_reader_falls_back_without_losing_either_image():
    observer = Client('vision', evidence(), True)
    observer.max_images = 1
    result, metrics = observe(ImageObserver(observer, observer_id='vision'), messages(image(size=(768, 768)), image('red', (768, 768))))
    assert len(observer.calls) == 2 and len(metrics['agent_vision_observer_receipts']) == 2
    assert metrics['agent_vision_observer_comparisons'][0]['status'] == 'joint_comparison_unavailable'
    assert 'JOINT COMPARISON UNAVAILABLE' in result[-1]['content']


def test_schema_injection_capability_comes_from_reasoner_not_observer():
    reasoner, observer = Client('text', {}), Client('vision', pair(), True)
    observer.response_schema_in_prompt = True
    wrapped = ObserverReasonerClient(reasoner, observer, model_id='text', observer_id='vision')
    assert wrapped.response_schema_in_prompt is False
    reasoner.response_schema_in_prompt = True
    assert wrapped.response_schema_in_prompt is True
