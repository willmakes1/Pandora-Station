from random import Random
from threading import Event

import pytest

from tools.dory_strata.self_draft import AdaptiveDraftWindow, draft_tokens


class Sessions:
    """Replay known target draws, checking the causal prefix on every draw."""

    def __init__(self, draws, proposals=(), depth=1):
        self.draft_count = depth
        self.draws = list(draws)
        self.proposals = iter(proposals)
        self.target = []
        self.batch = []
        self.calls = []
        self.commits = []
        self.draw_count = 0
        self.totals = []
        self.windows = []

    def _draw(self):
        assert self.target + self.batch == self.draws[:self.draw_count]
        self.draw_count += 1
        return self.draws[self.draw_count - 1]

    def sample(self):
        self.calls.append('sample')
        assert not self.batch
        return self._draw()

    def draft(self, token):
        self.calls.append('draft')
        assert token != 99 and len(self.batch) < getattr(self, 'draft_capacity', self.draft_count)
        if self.batch:
            assert token == self.guess
        self.batch.append(token)
        self.guess = next(self.proposals)
        return self.guess

    def verify(self, last, count):
        self.calls.append('verify')
        assert last == self.guess and count == len(self.batch)
        self.windows.append(count)
        self.rows = self.batch + [last]
        self.batch = []

    def draw(self, index):
        self.calls.append('draw')
        assert index == len(self.batch)
        self.batch.append(self.rows[index])
        return self._draw()

    def commit(self, kept):
        self.calls.append('commit')
        assert 1 <= kept <= len(self.rows)
        self.commits.append(kept)
        self.target.extend(self.rows[:kept])
        assert self.target == self.draws[:len(self.target)]
        self.batch = []

    def stats(self, proposed, accepted):
        self.totals.append((proposed, accepted))


@pytest.mark.parametrize('expected,drafts,limit,stats', [
    ([], [], 0, (0, 0)),
    ([5], [], 1, (0, 0)),
    ([99], [], 20, (0, 0)),
    ([1, 2], [2], 2, (1, 1)),
    ([1, 2], [99], 2, (1, 0)),
    ([1, 99], [99], 9, (1, 1)),
    ([1, 99], [2], 9, (1, 0)),
    ([1, 2, 3, 4, 5], [2, 4], 5, (2, 2)),
    ([1, 0, 3, 4, 5, 6, 99], [99, 2, 4, 6], 10, (4, 2)),
    ([1, 2, 3, 4, 5], [7, 7, 7, 7], 5, (4, 0)),
])
def test_dory_self_draft_preserves_target_draws(expected, drafts, limit, stats):
    api = Sessions(expected, drafts)
    assert list(draft_tokens(api, [10], limit, Event(), 99)) == expected
    assert api.totals == [stats]
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('depth,expected,guesses,stats,commits', [
    (3, [1, 2, 3, 4, 5, 6, 7], [2, 3, 4, 6, 7], (5, 5), [4]),
    (3, [1, 2, 0, 4, 5, 6], [2, 9, 9, 4, 5, 6], (6, 4), [2]),
    (4, [1, 2, 3, 4, 5, 6], [2, 3, 4, 7, 6], (5, 4), [4]),
    (4, [1, 99], [2, 3, 4, 5], (4, 0), []),
    (3, [1, 2, 99], [2, 99], (2, 2), []),
    (4, [1, 2, 3, 4], [99, 3, 4], (3, 2), [1]),
    (2, [1, 2], [0], (1, 0), []),
])
def test_partial_batches(depth, expected, guesses, stats, commits):
    limit = 30 if expected[-1] == 99 else len(expected)
    api = Sessions(expected, guesses, depth)
    assert list(draft_tokens(api, [], limit, Event(), 99)) == expected
    assert api.commits == commits
    assert api.totals == [stats]
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
def test_seeded_sequence_consumes_one_target_draw_per_token(depth):
    target, draft = Random(122), Random(23)
    expected = [target.randrange(3) for _ in range(47)]
    api = Sessions(expected, (draft.randrange(3) for _ in range(47 * depth)), depth)
    assert list(draft_tokens(api, [], 47, Event(), 99)) == expected
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('depth', [0, 5, True, 2.0])
def test_invalid_depth_rejected_before_sampling(depth):
    api = Sessions([1], depth=depth)
    with pytest.raises(ValueError, match='draft count'):
        list(draft_tokens(api, [], 1, Event(), 99))
    assert not api.calls and api.totals == [(0, 0)]


@pytest.mark.parametrize('stop_after', ['sample', 'draft', 'verify', 'draw', 'commit'])
def test_dory_cancellation_stops_after_current_operation(stop_after):
    cancel = Event()
    api = Sessions([1, 2, 3, 4], [2, 3], 2)
    operation = getattr(api, stop_after)

    def stop(*args):
        result = operation(*args)
        cancel.set()
        return result

    setattr(api, stop_after, stop)
    result = list(draft_tokens(api, [10], 4, cancel, 99))
    assert api.calls[-1] == stop_after
    assert result == ([] if stop_after == 'sample' else [1, 2, 3] if stop_after == 'commit' else [1])
    assert api.totals == [(2 * api.calls.count('verify'), 2 if stop_after == 'commit' else 0)]


def test_dory_consumer_stops_before_next_draft():
    api = Sessions([1, 2], [2, 3, 4], 3)
    gen = draft_tokens(api, [10], 8, Event(), 99)
    assert next(gen) == 1
    assert next(gen) == 2
    gen.close()
    assert api.calls[-1] == 'draw'
    assert api.totals == [(3, 1)]


class AdaptiveSessions(Sessions):
    def __init__(self, draws, maximum=16, misses=None):
        super().__init__(draws, depth=3)
        self.adaptive_draft = True
        self.draft_window_max = self.draft_capacity = maximum
        self.misses = misses or {}
        self.proposals = self._guesses()

    def _guesses(self):
        while True:
            position = len(self.target) + len(self.batch)
            if self.misses.get(len(self.windows)) == len(self.batch) - 1:
                yield 98
            else:
                yield self.draws[position] if position < len(self.draws) else 99


@pytest.mark.parametrize('maximum', [4, 8, 16])
def test_adaptive_grows_only_after_two_full_matches_and_preserves_target_draws(maximum):
    expected = [n % 17 for n in range(240)]
    api = AdaptiveSessions(expected, maximum)
    assert list(draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert api.windows[:4] == [3, 3, 4, 4]
    assert max(api.windows) == maximum
    assert api.draw_count == len(expected)
    assert api.totals[0][0] == api.totals[0][1]


@pytest.mark.parametrize('miss,following', [(0, 1), (1, 2), (2, 2)])
def test_adaptive_rejection_reduces_window_without_consuming_invalid_prefix_draws(miss, following):
    expected = [n % 17 for n in range(30)]
    api = AdaptiveSessions(expected, misses={0: miss})
    assert list(draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert api.windows[:2] == [3, following]
    assert api.draw_count == len(expected)


def test_adaptive_wide_rejection_restores_prefix_then_can_grow_again():
    expected = [n % 17 for n in range(180)]
    api = AdaptiveSessions(expected, misses={8: 0})
    assert list(draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert api.windows[:10] == [3, 3, 4, 4, 6, 6, 8, 8, 12, 1]
    assert max(api.windows[10:]) >= 8
    assert api.draw_count == len(expected)


def test_adaptive_random_misses_preserve_all_seeded_target_draws():
    target, drafts = Random(12), Random(51)
    expected = [target.randrange(3) for _ in range(200)]
    api = AdaptiveSessions(expected)
    api.proposals = (drafts.randrange(3) for _ in range(3200))
    assert list(draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('limit', [0, 1, 2, 3, 4, 8, 17, 64])
def test_adaptive_respects_output_budget(limit):
    expected = [n % 17 for n in range(limit)]
    api = AdaptiveSessions(expected)
    assert list(draft_tokens(api, [], limit, Event(), 99)) == expected
    assert api.draw_count == limit


@pytest.mark.parametrize('expected,misses', [([99], {}), ([1, 99], {}),
                                            ([1, 2, 99], {}), ([1, 99], {0: 0})])
def test_adaptive_eos_is_not_drafted_past_or_emitted_twice(expected, misses):
    api = AdaptiveSessions(expected, misses=misses)
    assert list(draft_tokens(api, [], 40, Event(), 99)) == expected
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('stop_after', ['sample', 'draft', 'verify', 'draw', 'commit'])
def test_adaptive_cancellation_does_not_start_another_operation(stop_after):
    api = AdaptiveSessions(list(range(80)))
    cancel = Event()
    operation = getattr(api, stop_after)

    def stop(*args):
        result = operation(*args)
        cancel.set()
        return result

    setattr(api, stop_after, stop)
    output = list(draft_tokens(api, [], 80, cancel, 99))
    assert output == list(range(len(output)))
    assert api.calls[-1] == stop_after
    assert len(api.totals) == 1


def test_adaptive_ignores_truncated_success_and_resets_each_generation():
    window = AdaptiveDraftWindow(16)
    window.observe(3, 3)
    window.observe(2, 2)
    window.observe(3, 3)
    assert window.depth == 3
    window.observe(3, 3)
    assert window.depth == 4
    for _ in range(2):
        api = AdaptiveSessions(list(range(80)))
        assert list(draft_tokens(api, [], 80, Event(), 99)) == list(range(80))
        assert api.windows[:2] == [3, 3]


@pytest.mark.parametrize('maximum', [0, 3, 17, True, 8.0])
def test_adaptive_invalid_ceiling_rejected_before_target_draw(maximum):
    api = AdaptiveSessions([1], maximum)
    with pytest.raises(ValueError, match='adaptive draft maximum'):
        list(draft_tokens(api, [], 1, Event(), 99))
    assert not api.calls and api.totals == [(0, 0)]
