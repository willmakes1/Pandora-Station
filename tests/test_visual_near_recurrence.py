"""Synthetic public images, without an environment or a model."""
from unittest.mock import patch

from pandora import visual_changes as changes
from pandora.visual_evidence import VisualEvidenceLedger
from tests.test_visual_changes import frame


def test_advisory_near_return_across_decisions_without_exact_reuse():
    ledger = VisualEvidenceLedger()
    a = frame()
    b = frame([(i, i) for i in range(24)])
    c = frame([(1, 1), (34, 5)], color=(0, 0, 0, 254))
    ledger.start(a)
    for before, after in [(a, b), (b, c)]:
        ledger.record_transition(before, {'id': 'TEST'}, after, decision_id=ledger.begin_decision(''))
    info = ledger.spatial_feedback()
    assert info['near_return'] == dict(prior_id='f1', steps_ago=2, different_pixels=2, total_pixels=1536,
                                       bounds_xywh=[1, 1, 34, 5])
    assert ledger.current_frame_id == 'f3' and info['changed_pixels'] == 25
    assert ledger.repetition_feedback() is None
    info['near_return'].clear()
    assert ledger.spatial_feedback()['near_return']['prior_id'] == 'f1'
    ledger.start(b)
    ledger.record_transition(b, {'id': 'TEST'}, c, decision_id=ledger.begin_decision(''))
    assert 'near_return' not in ledger.spatial_feedback()


def test_single_step_reuses_decoded_detail_and_multiple_steps_compare_endpoints():
    frames = {'a': frame([(x, 2) for x in range(3, 10)]),
              'b': frame([(x, 3) for x in range(3, 10)]),
              'c': frame([(x, 4) for x in range(3, 10)])}
    tracker = changes.SpatialChanges()
    with patch.object(changes, '_pixels', wraps=changes._pixels) as decode:
        single = tracker.observe('one', 'a', 'b', frames)
        assert single['color_mask_shifts'][0]['dy'] == 1
        single.clear()
        first = tracker.feedback(frames)
        first['regions_xywh'].clear()
        assert tracker.feedback(frames)['regions_xywh']
        assert decode.call_count == 2
        second = tracker.observe('one', 'b', 'c', frames)
        assert second['changed_pixels'] == 14 and 'color_mask_shifts' not in second
        assert tracker.feedback(frames)['color_mask_shifts'][0]['dy'] == 2
        assert decode.call_count == 6


def test_overlapping_reversals_unchanged_frames_and_exact_suppression():
    square = [(x, y) for x in range(4) for y in range(5)]
    frames = {'a': frame(), 'b': frame(square), 'c': frame(square, color=(1, 3, 5, 255)),
              'd': frame([(1, 1)])}
    tracker = changes.SpatialChanges()
    for start, end in zip('abbc', 'bbcd'):
        tracker.observe('one', start, end, frames)
    assert tracker.feedback(frames)['near_return'] == dict(
        prior_id='a', steps_ago=4, different_pixels=1, total_pixels=1536, bounds_xywh=[1, 1, 1, 1])
    tracker.observe('two', 'd', 'a', frames)
    assert 'near_return' not in tracker.feedback(frames)
    tracker.observe('three', 'a', 'a', frames)
    assert 'near_return' not in tracker.feedback(frames)


def test_no_cross_scope_resize_dense_redraw_or_gradual_drift_match():
    tracker = changes.SpatialChanges()
    frames = {n: frame([(i, 0) for i in range(n)]) for n in range(7)}
    for i in range(6):
        tracker.observe('x', i, i+1, frames)
        assert 'near_return' not in tracker.feedback(frames)
    frames.update(other=frame(size=(32, 48)), large=frame(size=(80, 80)),
                  full=frame([(x, y) for x in range(80) for y in range(80)], size=(80, 80)))
    assert tracker.observe('y', 6, 'other', frames)['comparable'] is False
    assert not tracker._edits and 'near_return' not in tracker.feedback(frames)
    tracker.observe('z', 0, 6, frames)
    tracker.observe('z', 5, 1, frames)
    assert 'near_return' not in tracker.feedback(frames)
    tracker.observe('z', 'large', 'full', frames)
    assert not tracker._edits
