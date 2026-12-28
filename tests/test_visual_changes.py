"""Synthetic public image pairs, independent of any environment or task."""
import io
import json

from PIL import Image
import pytest

from pandora.visual_changes import compare_frames
from pandora.visual_evidence import VisualEvidenceLedger


def frame(points=(), *, size=(48, 32), color=(15, 20, 245, 255)):
    image = Image.new('RGBA', size, (0, 0, 0, 255))
    for xy in points:
        image.putpixel(xy, color)
    data = io.BytesIO()
    image.save(data, format='PNG')
    return {'frame_png': data.getvalue(), 'width': size[0], 'height': size[1]}


def test_exact_color_mask_translation_and_ambiguous_partial_change():
    source = [(x, y) for x in range(3, 7) for y in range(5, 8)]
    target = [(x + 2, y - 1) for x, y in source]
    delta = compare_frames(frame(source), frame(target))
    assert delta['changed_pixels'] == 16
    assert delta['color_mask_shifts'] == [{'rgb': '#0f14f5', 'pixels': 12, 'dx': 2, 'dy': -1}]
    assert 'color_mask_shifts' not in compare_frames(frame(source), frame(target[:-1]))
    assert 'color_mask_shifts' not in compare_frames(frame(source+[(45, 3)]), frame(target+[(45, 3)]))


def test_bounded_regions_cover_disconnected_and_alpha_only_changes():
    points = [(3, 4), (7, 6), (12, 8), (12, 10), (40, 5), (45, 20), (44, 30)]
    delta = compare_frames(frame(), frame(points, color=(0, 0, 0, 254)))
    assert delta['changed_pixels'] == len(points) and not delta['small_local_change']
    assert 1 < len(delta['regions_xywh']) <= 4
    for px, py in points:
        assert any(x <= px < x+w and y <= py < y+h for x, y, w, h in delta['regions_xywh'])
    json.dumps(delta)


def test_transient_changes_are_separate_from_batch_endpoints_and_scope():
    ledger = VisualEvidenceLedger()
    a, b, c = frame(), frame([(4, 5)]), frame([(13, 10)])
    ledger.start(a)
    assert ledger.spatial_feedback() is None
    d = ledger.begin_decision('')
    for before, after in [(a, b), (b, b), (b, a)]:
        ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=d)
    report = ledger.spatial_feedback()
    assert report['changed_pixels'] == 0 and not report['small_local_change']
    assert report['before_id'] == report['after_id'] == 'f1'
    assert report['within_batch'] == dict(steps=3, small_local_steps=2, unchanged_steps=1, small_local_tail=1)
    assert report['recurring_local']['matching_steps'] == 2
    report['within_batch'].clear()
    assert ledger.spatial_feedback()['within_batch']['steps'] == 3
    assert ledger.get_frame('f2') == b
    ledger.record_transition(a, {'id': 'TEST'}, c, decision_id=ledger.begin_decision(''))
    report = ledger.spatial_feedback()
    assert report['small_local_change'] and report['regions_xywh'] == [[13, 10, 1, 1]]
    assert report['within_batch']['steps'] == 1
    assert report['recurring_local'] == dict(window_steps=4, matching_steps=3, box_wh=[1, 1],
                                             changed_pixels=1, area_xywh=[4, 5, 10, 6])
    ledger.start(a)
    assert ledger.spatial_feedback() is None
    ledger.record_transition(a, {'id': 'TEST'}, b, decision_id=ledger.begin_decision(''))
    assert 'recurring_local' not in ledger.spatial_feedback()


def test_no_inference_across_resize_and_only_valid_public_images():
    a, b = frame(), frame(size=(32, 48))
    assert compare_frames(a, b) == dict(comparable=False, before_wh=[48, 32], after_wh=[32, 48])
    for bad in (dict(a, private='secret'), dict(a, width=42), dict(a, frame_png=b'invalid')):
        with pytest.raises(ValueError):
            compare_frames(a, bad)
    native = frame(size=(1280, 800))
    with pytest.raises(ValueError):
        compare_frames(native, native)
    with pytest.raises(ValueError):
        compare_frames(a, a, native_preview=True)
    assert compare_frames(native, native, native_preview=True)['changed_pixels'] == 0


def test_long_sparse_tail_reports_full_extent_across_batches_and_resets():
    ledger = VisualEvidenceLedger()
    before = frame()
    ledger.start(before)
    decision = ledger.begin_decision('')
    points = [(1, 2), (43, 28)]  # An unrelated, wide change before the run.
    after = frame(points)
    ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=decision)
    start = ledger.current_frame_id
    for i in range(20):
        if i == 17:
            decision = ledger.begin_decision('')
        before = after
        points.extend([(2*i, 8), (2*i+1, 8)])
        if i % 2:
            points.extend([(2*i, 9), (2*i+1, 9)])
        after = frame(points)
        ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=decision)
    report = ledger.spatial_feedback()
    assert report['within_batch']['steps'] == 3
    assert report['localized_tail'] == dict(steps=20, from_frame=start,
        only_changes_xywh=[0, 8, 40, 2], pixels_per_step_range=[2, 4])
    assert report['changed_pixels'] == 10
    report['localized_tail']['only_changes_xywh'].clear()
    assert ledger.spatial_feedback()['localized_tail']['only_changes_xywh'] == [0, 8, 40, 2]
    ledger.start(after)
    ledger.record_transition(after, {'id': 'TEST'}, before, decision_id=ledger.begin_decision(''))
    assert 'localized_tail' not in ledger.spatial_feedback()


def test_matching_edit_sizes_alone_do_not_establish_a_local_tail():
    ledger = VisualEvidenceLedger()
    before = frame()
    ledger.start(before)
    decision = ledger.begin_decision('')
    points = []
    for xy in [(1, 1), (45, 30), (3, 1), (42, 30)]:
        points.append(xy)
        after = frame(points)
        ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=decision)
        before = after
    report = ledger.spatial_feedback()
    assert report['recurring_local']['matching_steps'] == 4
    assert 'localized_tail' not in report
    for xy in [(41, 29), (40, 28)]:
        points.append(xy)
        after = frame(points)
        ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=decision)
        before = after
    assert ledger.spatial_feedback()['localized_tail']['steps'] == 3
    ledger.record_transition(after, {'id': 'TEST'}, frame(size=(49, 32)), decision_id=decision)
    assert 'localized_tail' not in ledger.spatial_feedback()
