"""Synthetic causal/RNG ledger tests; no models, games or user settings."""
from random import Random
from threading import Event
from unittest.mock import Mock

import pytest

from tools.dory_strata.lookup_draft import TokenLookup, lookup_tokens
from tools.dory_strata import server
from test_dory_adaptive_server import fake_native, options
from test_dory_continuation import NativeSessions, engine_fixture


class LookupSessions:
    def __init__(self, prompt, draws, count=3):
        self.prompt, self.draws = list(prompt), list(draws)
        self.history = list(prompt)
        self.draft_count = count
        self.draw_count = 0
        self.rows, self.index, self.batches, self.totals = [], 0, [], []
        self.direct = 0

    def sample(self):
        assert not self.rows
        assert self.history == self.prompt + self.draws[:self.draw_count]
        self.draw_count += 1
        return self.draws[self.draw_count - 1]

    def _eval(self, tokens):
        assert not self.rows and len(tokens) == 1
        self.history += tokens
        self.direct += 1
        assert self.history == self.prompt + self.draws[:self.draw_count]

    def lookup_verify(self, anchor, guesses):
        assert not self.rows
        assert self.history + [anchor] == self.prompt + self.draws[:self.draw_count]
        self.rows, self.index = [anchor] + list(guesses), 0
        self.batches.append(list(guesses))

    def draw(self, index):
        assert index == self.index
        assert self.history + self.rows[:index + 1] == self.prompt + self.draws[:self.draw_count]
        self.index += 1
        self.draw_count += 1
        return self.draws[self.draw_count - 1]

    def commit(self, kept):
        self.history += self.rows[:kept]
        self.rows = []
        assert self.history == (self.prompt + self.draws)[:len(self.history)]

    def stats(self, proposed, accepted):
        self.totals.append((proposed, accepted))


@pytest.mark.parametrize('count', [1, 2, 3, 4])
def test_lookup_reuses_complete_history_continuations(count):
    index = TokenLookup(list(range(12)) + list(range(4)), count)
    assert index.propose(count) == list(range(4, 4 + count))
    assert index.propose(1) == [4]
    assert TokenLookup([1, 2, 3, 4], count).propose(count) == []


@pytest.mark.parametrize('count', [1, 2, 3, 4])
@pytest.mark.parametrize('mode', ['match', 'first_miss', 'later_miss', 'random', 'eos', 'no_match'])
def test_lookup_emits_only_the_causal_target_sequence(count, mode):
    prompt = list(range(12)) + [0, 1, 2]
    expected = list(range(3, 12)) * 3
    if mode == 'first_miss':
        expected[1] = 88
    elif mode == 'later_miss':
        expected[2] = 88
    elif mode == 'random':
        rng = Random(33)
        expected = [3] + [rng.randrange(12) for _ in range(40)]
    elif mode == 'eos':
        expected = [3, 4, 99]
    elif mode == 'no_match':
        prompt = [77]
        expected = list(range(20))
    api = LookupSessions(prompt, expected, count)
    assert list(lookup_tokens(api, prompt, len(expected), Event(), 99)) == expected
    assert api.draw_count == len(expected)
    offered, accepted = api.totals[0]
    assert 0 <= accepted <= offered
    if mode == 'match':
        assert api.batches and accepted
    if mode == 'no_match':
        assert not api.batches and api.direct == len(expected) - 1


def test_lookup_prefers_longer_match_and_does_not_share_other_requests():
    long = list(range(8))
    index = TokenLookup(long + [40, 41, 42] + [90] + long[4:] + [50, 51, 52] + long, 3)
    assert index.propose(3) == [40, 41, 42]
    assert TokenLookup(long, 3).propose(3) == []


def test_lookup_stops_proposals_at_eos_and_never_uses_rejected_tokens_as_history():
    prompt = [0, 1, 2, 3, 4, 99, 88, 0, 1, 2]
    api = LookupSessions(prompt, [3, 4, 99], 3)
    assert list(lookup_tokens(api, prompt, 20, Event(), 99)) == [3, 4, 99]
    assert api.batches == [[4, 99]]


@pytest.mark.parametrize('stop', ['sample', '_eval', 'lookup_verify', 'draw', 'commit'])
def test_lookup_cancellation_starts_no_more_operations(stop):
    cancel = Event()
    prompt = list(range(12)) + [0, 1, 2]
    api = LookupSessions(prompt, list(range(3, 24)), 3)
    operation = getattr(api, stop)
    def cancel_after(*args):
        result = operation(*args)
        cancel.set()
        return result
    setattr(api, stop, cancel_after)
    output = list(lookup_tokens(api, prompt, 21, cancel, 99))
    assert output == list(range(3, 3 + len(output)))
    assert len(api.totals) == 1


@pytest.mark.parametrize('count', [0, 5, True, 2.5])
def test_lookup_invalid_batch_is_rejected_before_sampling(count):
    api = LookupSessions([], [1], count)
    with pytest.raises(ValueError, match='lookup batch'):
        list(lookup_tokens(api, [], 1, Event(), 99))
    assert api.draw_count == 0


@pytest.mark.parametrize('loops', [1, 2, 3, 4])
def test_native_lookup_constructs_no_neural_drafter(monkeypatch, loops):
    lib, constructor = fake_native(monkeypatch)
    lib.ds_create_lookup = Mock(return_value=123)
    lib.ds_lookup_verify = Mock(return_value=0)
    lib.ds_settle = Mock(return_value=0)
    engine = server.NativeEngine(options(loops=loops, self_draft=False, lookup_draft=True))
    assert engine.lookup_draft and not engine.self_draft and not engine.parallel_draft
    assert engine.draft_tokens is lookup_tokens
    assert engine.draft_capacity == engine.draft_count == 3
    lib.ds_create_lookup.assert_called_once_with(loops, 98304, 3)
    lib.ds_create_multi.assert_not_called()
    engine.close()


def test_lookup_requires_new_binary_before_loading_model(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    with pytest.raises(RuntimeError, match='Lookup Drafting needs a rebuilt'):
        server.NativeEngine(options(self_draft=False, lookup_draft=True))
    constructor.assert_not_called()
    lib.ds_create_multi.assert_not_called()


@pytest.mark.parametrize('change', [dict(lookup_draft='yes'), dict(self_draft=True),
                                  dict(adaptive_draft=True), dict(parallel_draft=True)])
def test_lookup_incompatible_controls_rejected_before_native_load(monkeypatch, change):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    values = dict(self_draft=False, lookup_draft=True)
    values.update(change)
    with pytest.raises(ValueError):
        server.NativeEngine(options(**values))
    load.assert_not_called()


@pytest.mark.parametrize('loops', [1, 4])
@pytest.mark.parametrize('stop_after', range(1, 7))
@pytest.mark.parametrize('mismatch', [False, True])
def test_lookup_stream_boundaries_keep_exact_prefix_for_continuation(loops, stop_after, mismatch):
    outputs = list(range(3, 24))
    if mismatch:
        outputs[2] = 88
    engine, backend = engine_fixture(outputs=outputs)
    engine.lookup_draft, engine.self_draft = True, False
    engine.draft_tokens = lookup_tokens
    engine.request.loops = engine.active_loops = loops
    def verify(ctx, anchor, guesses, count):
        backend.verified = [anchor] + list(guesses)[:count]
        backend.drawn = 0
        return 0
    engine.lib.ds_lookup_verify = verify
    prompt = list(range(12)) + [0, 1, 2]
    stream = engine.generate(prompt, 20, {}, Event())
    emitted = [next(stream) for _ in range(stop_after)]
    stream.close()
    assert emitted == outputs[:stop_after]
    assert backend.consumed == prompt + emitted[:-1]
    assert engine.owner is engine.request.identity
    backend.prefills.clear()
    continuation = prompt + emitted + [80]
    list(engine.generate(continuation, 1, {}, Event()))
    assert backend.prefills == [[emitted[-1], 80]]
    assert backend.resumes[-1] == (loops, len(prompt) + stop_after - 1)
    assert not backend.single_drafts and not backend.batches
