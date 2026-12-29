"""Pure mailbox checks: no Qt, models, files or live application."""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from pandora.rehearsal_preview_mailbox import PreviewMailbox


class NoCopy(dict):
    def __deepcopy__(self, memo):
        raise AssertionError('Rejected or disabled events must not be copied.')


def test_parallel_branches_coalesce_independently_under_one_notice():
    box = PreviewMailbox(max_frames=2)
    box.bind('run')
    assert box.offer('run', {'request_id': 'a', 'frame': 1})
    assert not box.offer('run', {'request_id': 'b', 'frame': 2})
    assert not box.offer('run', {'request_id': 'a', 'frame': 3})
    values = box.take_all('run')
    assert {v['request_id']: v['frame'] for v in values} == {'a': 3, 'b': 2}
    assert box.take_all('run') == ()
    for index in range(20):
        box.offer('run', {'request_id': str(index), 'frame': index})
    assert [v['frame'] for v in box.take_all('run')] == [18, 19]


def test_unbound_and_none_tokens_cannot_queue_or_copy_frames():
    box = PreviewMailbox()
    assert not box.offer(None, NoCopy())
    assert not box.offer('run', NoCopy())
    box.bind('run')
    assert box.offer('run', {'frame': 1})
    assert not box.offer(None, NoCopy())
    assert box.take(None) is None
    assert box.take('run') == {'frame': 1}


def test_latest_frame_coalesces_to_one_notification_with_detached_metadata():
    box = PreviewMailbox()
    box.bind('run')
    pixels = bytes(range(255))
    original = {'frame_png': pixels, 'origin': {'step': 1}}
    assert box.offer('run', original)
    original['origin']['step'] = 99
    event = box.take('run')
    assert event['origin'] == {'step': 1} and event['frame_png'] is pixels
    assert box.take('run') is None
    for index in range(1000):
        assert box.offer('run', {'frame': index}) is (index == 0)
    assert box.take('run') == {'frame': 999}
    assert box.take('run') is None
    assert box.offer('run', {'frame': 1000})


def test_stale_token_cannot_replace_or_drain_current_notification():
    box = PreviewMailbox()
    box.bind('old')
    assert box.offer('old', {'frame': 'old'})
    box.bind('new')
    assert box.offer('new', {'frame': 'new'})
    assert not box.offer('old', NoCopy())
    assert box.take('old') is None
    assert not box.offer('new', {'frame': 'newest'})
    assert box.take('new') == {'frame': 'newest'}


def test_disable_drops_frame_but_pending_notice_survives_reenable():
    box = PreviewMailbox()
    box.bind('run')
    assert box.offer('run', {'frame': 1})
    box.set_enabled(False)
    assert not box.offer('run', NoCopy())
    box.set_enabled(True)
    assert not box.offer('run', {'frame': 2})
    assert box.take('run') == {'frame': 2}
    assert box.offer('run', {'frame': 3})


def test_pending_notice_taken_while_disabled_allows_later_notification():
    box = PreviewMailbox()
    box.bind('run')
    assert box.offer('run', {'frame': 1})
    box.set_enabled(False)
    assert box.take('run') is None
    box.set_enabled(True)
    assert box.offer('run', {'frame': 2})
    assert box.take('run') == {'frame': 2}


def test_bind_disabled_and_clear_release_frames_and_invalidate_tokens():
    box = PreviewMailbox()
    box.bind('run', enabled=False)
    assert not box.offer('run', NoCopy())
    box.set_enabled(True)
    assert box.offer('run', {'frame': 1})
    box.clear()
    assert box.take('run') is None
    assert not box.offer('run', NoCopy())
    box.set_enabled(True)
    assert not box.offer(None, NoCopy())
    box.bind('next')
    assert box.offer('next', {'frame': 2})


def test_concurrent_producers_keep_one_pending_notification_and_one_complete_event():
    box = PreviewMailbox()
    box.bind('run')
    barrier = threading.Barrier(8)

    def produce(index):
        barrier.wait()
        return box.offer('run', {'frame': index, 'origin': {'step': index}})

    with ThreadPoolExecutor(max_workers=8) as pool:
        notices = list(pool.map(produce, range(8)))
    assert sum(notices) == 1
    event = box.take('run')
    assert event['frame'] in range(8) and event['origin']['step'] == event['frame']
    assert box.take('run') is None
    assert box.offer('run', {'frame': 'after'})


@pytest.mark.parametrize('invalid', [None, 1, 'false'])
def test_enable_controls_require_booleans_without_discarding_current_frame(invalid):
    box = PreviewMailbox()
    box.bind('run')
    assert box.offer('run', {'frame': 1})
    with pytest.raises(ValueError):
        box.set_enabled(invalid)
    with pytest.raises(ValueError):
        box.bind('new', invalid)
    assert box.take('run') == {'frame': 1}
