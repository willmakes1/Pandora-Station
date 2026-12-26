from random import Random
from threading import Event

import pytest

from tools.dory_strata.self_draft import ParallelDraftBudget, parallel_draft_tokens
from test_dory_self_draft import Sessions


class ParallelSessions(Sessions):
    def __init__(self, draws, depth=3, width=64, misses=None, random_guesses=False):
        super().__init__(draws, depth=depth)
        self.parallel_window = width
        self.blocks, self.seeds = [], []
        self.misses = misses or {}
        self.random = Random(33) if random_guesses else None
        self.proposals = self._fixed_guesses()
        self.draft_lag = self.catchups = 0
        self.mode = None

    def _fixed_guesses(self):
        while True:
            pos = len(self.target) + len(self.batch)
            yield self.random.randrange(5) if self.random else self.draws[pos] if pos < len(self.draws) else 99

    def draft(self, token):
        if not self.batch:
            assert self.draft_lag in (0, 1)
            self.draft_lag = 0
        return super().draft(token)

    def verify(self, last, count):
        self.mode = 'fixed'
        return super().verify(last, count)

    def commit(self, kept):
        super().commit(kept)
        self.draft_lag = int(self.mode == 'fixed' and kept == len(self.rows))

    def parallel_propose(self, anchor, seeds, passes):
        self.calls.append('parallel_propose')
        assert not self.batch and self.target == self.draws[:self.draw_count - 1]
        assert anchor == self.draws[self.draw_count - 1] and passes == 2
        assert self.draft_lag in (0, 1)
        self.catchups += self.draft_lag
        self.draft_lag = 0
        count = len(seeds)
        assert 0 < count <= self.parallel_window
        values = [self.random.randrange(5) if self.random else
                  self.draws[i] if i < len(self.draws) else 99
                  for i in range(self.draw_count, self.draw_count + count)]
        miss = self.misses.get(len(self.blocks))
        if miss is not None and miss < count:
            values[miss] = 98
        self.blocks.append(count)
        self.seeds.append(list(seeds))
        return values

    def parallel_verify(self, anchor, guesses):
        self.calls.append('parallel_verify')
        assert not self.batch and 0 < len(guesses) <= self.draft_count
        assert self.target == self.draws[:self.draw_count - 1]
        assert anchor == self.draws[self.draw_count - 1]
        assert self.draft_lag == 0
        self.mode = 'parallel'
        self.rows = [anchor] + guesses
        self.windows.append(len(guesses))


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
@pytest.mark.parametrize('width', [16, 32, 64])
def test_parallel_refines_wide_block_but_verifies_small_exact_prefix(depth, width):
    expected = [i % 23 for i in range(500)]
    api = ParallelSessions(expected, depth, width)
    assert list(parallel_draft_tokens(api, [14, 15], len(expected), Event(), 99)) == expected
    assert api.blocks[:6] == [4, 4, 8, 8, 16, 16]
    assert max(api.blocks) == width and max(api.windows) == depth
    assert api.draw_count == len(expected)
    assert len(api.blocks) < len(api.windows)
    assert api.totals[0][0] == api.totals[0][1]


@pytest.mark.parametrize('block,miss', [(0, 0), (0, 1), (0, 2), (0, 3), (4, 8), (8, 63)])
def test_rejection_never_commits_a_conditionally_invalid_guess(block, miss):
    expected = [i % 23 for i in range(500)]
    api = ParallelSessions(expected, misses={block: miss})
    assert list(parallel_draft_tokens(api, [10], len(expected), Event(), 99)) == expected
    assert len(api.blocks) >= 2 and api.draw_count == len(expected)
    assert api.target == expected[:len(api.target)]


def test_bad_windows_back_off_then_retire_without_repeating_large_refinements():
    expected = [i % 23 for i in range(500)]
    api = ParallelSessions(expected, misses={0: 0, 1: 0, 2: 0})
    assert list(parallel_draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert api.blocks == [4, 4, 4]
    positions = [i for i, call in enumerate(api.calls) if call == 'parallel_propose']
    assert [api.calls[a:b].count('verify') for a, b in zip(positions, positions[1:])] == [4, 8]
    assert api.catchups == 2  # Complete fixed batches leave one row to catch up.
    assert api.draw_count == len(expected)
    assert api.calls[positions[-1]:].count('verify') > 8


def test_growth_requires_consumed_windows_not_only_successful_small_batches():
    # Each 4-position window verifies three guesses, then the next target
    # anchor rejects the fourth. A high three-token acceptance rate must not
    # grow the proposal window or retire otherwise useful late-miss probes.
    expected = [i % 23 for i in range(140)]
    api = ParallelSessions(expected, misses={i: 3 for i in range(100)})
    assert list(parallel_draft_tokens(api, [], len(expected), Event(), 99)) == expected
    assert len(api.blocks) > 3 and max(api.blocks) == 4


def test_truncated_windows_do_not_earn_growth_and_budget_is_request_local():
    budget = ParallelDraftBudget(64)
    budget.finish(4, 4)
    budget.finish(2, 2)
    budget.finish(4, 4)
    assert budget.width == 4
    budget.finish(4, 4)
    assert budget.width == 8
    for _ in range(3):
        budget.finish(4, 0, rejected=True)
    assert budget.retired and not budget.available
    assert ParallelDraftBudget(64).available


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
def test_parallel_preserves_seeded_target_draws_with_arbitrary_proposals(depth):
    rng = Random(107)
    expected = [rng.randrange(5) for _ in range(75)]
    api = ParallelSessions(expected, depth, random_guesses=True)
    assert list(parallel_draft_tokens(api, [10], len(expected), Event(), 99)) == expected
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('expected,limit,misses', [
    ([], 0, {}), ([1], 1, {}), ([99], 20, {}), ([1, 99], 20, {}),
    ([1, 99], 20, {0: 0}), ([1, 2, 99], 20, {}),
    ([1, 2], 2, {0: 0}), ([1, 2, 3, 4, 99], 20, {}),
])
def test_parallel_eos_and_output_boundary(expected, limit, misses):
    api = ParallelSessions(expected, misses=misses)
    assert list(parallel_draft_tokens(api, [], limit, Event(), 99)) == expected
    assert api.draw_count == len(expected)


@pytest.mark.parametrize('stop_after', ['sample', 'parallel_propose', 'parallel_verify', 'draw', 'commit'])
def test_parallel_cancellation_never_starts_another_operation(stop_after):
    api = ParallelSessions(list(range(80)))
    cancel = Event()
    operation = getattr(api, stop_after)

    def stop(*args):
        result = operation(*args)
        cancel.set()
        return result

    setattr(api, stop_after, stop)
    output = list(parallel_draft_tokens(api, [10], 80, cancel, 99))
    assert output == list(range(len(output)))
    assert api.calls[-1] == stop_after
    assert len(api.totals) == 1


@pytest.mark.parametrize('stop_after', ['draft', 'verify'])
def test_cancellation_in_fixed_fallback_stops_before_another_operation(stop_after):
    api = ParallelSessions(list(range(80)), misses={0: 0})
    cancel = Event()
    operation = getattr(api, stop_after)

    def stop(*args):
        result = operation(*args)
        cancel.set()
        return result

    setattr(api, stop_after, stop)
    output = list(parallel_draft_tokens(api, [10], 80, cancel, 99))
    assert output == list(range(len(output)))
    assert api.calls[-1] == stop_after and len(api.totals) == 1


@pytest.mark.parametrize('width', [0, 8, 128, True, 64.0])
def test_parallel_invalid_window_fails_before_target_sampling(width):
    api = ParallelSessions([1], width=width)
    with pytest.raises(ValueError, match='parallel window'):
        list(parallel_draft_tokens(api, [10], 1, Event(), 99))
    assert not api.calls and api.totals == [(0, 0)]


class BatchedParallelSessions(ParallelSessions):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batches = []

    def draft_many(self, anchor, count, eos):
        self.batches.append((anchor, count))
        guesses = []
        last = anchor
        for _ in range(count):
            last = self.draft(last)
            guesses.append(last)
            if last == eos:
                break
        self.calls.append('draft_many')
        return guesses


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
def test_parallel_fixed_fallback_uses_native_batch_without_changing_target_draws(depth):
    expected = [i % 23 for i in range(100)]
    options = dict(depth=depth, misses={0: 0, 1: 0, 2: 0})
    api = BatchedParallelSessions(expected, **options)
    baseline = ParallelSessions(expected, **options)
    assert list(parallel_draft_tokens(api, [], 100, Event(), 99)) == expected
    assert list(parallel_draft_tokens(baseline, [], 100, Event(), 99)) == expected
    assert api.draw_count == baseline.draw_count == len(expected)
    assert api.commits == baseline.commits and api.totals == baseline.totals
    assert len(api.batches) == api.calls.count('verify') > 0
    assert all(1 <= count <= depth for _, count in api.batches)


def test_parallel_cancellation_after_native_batch_does_not_verify_it():
    api = BatchedParallelSessions(list(range(80)), misses={0: 0})
    cancel = Event()
    batch = api.draft_many

    def stop(*args):
        guesses = batch(*args)
        cancel.set()
        return guesses

    api.draft_many = stop
    output = list(parallel_draft_tokens(api, [], 80, cancel, 99))
    assert output == list(range(len(output)))
    assert api.calls[-1] == 'draft_many'
    assert not api.calls.count('verify') and len(api.batches) == 1
