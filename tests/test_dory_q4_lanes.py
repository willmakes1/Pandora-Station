"""Causal-prefix, sampling and stream-boundary checks without models or GPUs."""
from threading import Event
from unittest.mock import Mock

import pytest

from tools.dory_strata import q4_lanes, server
from test_dory_adaptive_server import fake_native, options


class LaneSessions:
    def __init__(self, prompt, outputs, lanes=3, lookahead=4):
        self.prompt, self.outputs = list(prompt), list(outputs)
        self.history = list(prompt)
        self.lane_count, self.lookahead = lanes, lookahead
        self.rng = 0
        self.rows = None
        self.selected = []
        self.batches = []
        self.commits = []
        self.direct = 0

    def sample(self):
        assert self.rows is None
        assert self.history == self.prompt + self.outputs[:self.rng]
        token = self.outputs[self.rng]
        self.rng += 1
        return token

    def _eval(self, tokens):
        assert self.rows is None
        self.history += tokens
        self.direct += 1
        assert self.history == self.prompt + self.outputs[:self.rng]

    def lanes_evaluate(self, anchor, rows):
        assert self.rows is None
        assert self.history + [anchor] == self.prompt + self.outputs[:self.rng]
        self.anchor, self.rows = anchor, rows
        self.base_rng = self.rng
        self.selected = []
        self.batches.append(rows)
        # These guesses need not be good: only later target draws authorize
        # output. Return deliberately imperfect refinements for the pool.
        return [[(token + 7) % 80 for token in row] for row in rows]

    def lanes_draw(self, lane, index):
        assert index == len(self.selected)
        assert self.rows[lane][:index] == self.selected
        assert self.history + [self.anchor] + self.rows[lane][:index] == (
            self.prompt + self.outputs[:self.rng])
        token = self.outputs[self.rng]
        self.rng += 1
        self.selected.append(token)
        return token

    def lanes_commit(self, lane, kept, settling=False):
        assert self.rows is not None
        assert self.rows[lane][:max(0, kept - 1)] == self.selected[:max(0, kept - 1)]
        if kept:
            self.history += [self.anchor] + self.rows[lane][:kept - 1]
        if settling:
            self.rng = self.base_rng + kept
        self.rows = None
        self.commits.append((lane, kept, settling))
        assert self.history == (self.prompt + self.outputs)[:len(self.history)]

    def stats(self, offered, accepted):
        self.totals = offered, accepted


def scripted_proposals(monkeypatch, api, mode):
    original = q4_lanes.LaneProposals.candidates
    def rows(self, count):
        if mode == 'natural':
            return original(self, count)
        correct = api.outputs[api.rng:api.rng + count]
        candidates = [correct.copy() for _ in range(self.lanes)]
        if mode == 'miss':
            for row in candidates:
                row[0] = 88
        elif mode == 'switch':
            for index, row in enumerate(candidates[:-1]):
                row[min(index, count - 1)] = 88
        return candidates
    monkeypatch.setattr(q4_lanes.LaneProposals, 'candidates', rows)


@pytest.mark.parametrize('lanes,depth', [(2, 1), (2, 4), (3, 8), (4, 16)])
@pytest.mark.parametrize('mode', ['match', 'miss', 'switch', 'natural'])
def test_lanes_emit_only_authoritative_target_prefix(monkeypatch, lanes, depth, mode):
    prompt = [1, 2, 3, 4, 5, 1, 2]
    outputs = list(range(3, 73))
    api = LaneSessions(prompt, outputs, lanes, depth)
    scripted_proposals(monkeypatch, api, mode)
    emitted = list(q4_lanes.lane_tokens(api, prompt, len(outputs), Event(), 99))
    assert emitted == outputs
    assert api.rng == len(outputs)
    assert api.history == prompt + outputs[:-1]
    assert api.rows is None
    assert 0 <= api.totals[1] <= api.totals[0]
    if mode == 'switch' and depth > 1:
        assert any(lane > 0 for lane, _, _ in api.commits)
    if mode == 'miss':
        assert api.direct > 0


@pytest.mark.parametrize('stop_after', range(1, 9))
@pytest.mark.parametrize('mode', ['match', 'miss', 'switch'])
def test_lanes_close_at_each_yield_keeps_exact_input_and_rng(monkeypatch, stop_after, mode):
    prompt, outputs = [1, 2], list(range(10, 60))
    api = LaneSessions(prompt, outputs)
    scripted_proposals(monkeypatch, api, mode)
    stream = q4_lanes.lane_tokens(api, prompt, 40, Event(), 99)
    emitted = [next(stream) for _ in range(stop_after)]
    stream.close()
    assert emitted == outputs[:stop_after]
    assert api.history == prompt + emitted[:-1]
    assert api.rng == stop_after
    assert api.rows is None


@pytest.mark.parametrize('stop', ['lanes_evaluate', 'lanes_draw'])
def test_lanes_cancel_after_native_operation_does_not_consume_undelivered_draw(monkeypatch, stop):
    cancel = Event()
    prompt, outputs = [1, 2], list(range(10, 60))
    api = LaneSessions(prompt, outputs)
    scripted_proposals(monkeypatch, api, 'switch')
    operation = getattr(api, stop)
    def cancel_after(*args):
        result = operation(*args)
        cancel.set()
        return result
    setattr(api, stop, cancel_after)
    assert list(q4_lanes.lane_tokens(api, prompt, 40, cancel, 99)) == [10, 11, 12]
    assert api.rng == 3
    assert api.history == prompt + outputs[:2] and api.rows is None


def test_lanes_eos_stops_and_pool_is_request_local(monkeypatch):
    prompt, outputs = [1, 2], [10, 11, 12, 13, 99, 14]
    api = LaneSessions(prompt, outputs, lookahead=2)
    scripted_proposals(monkeypatch, api, 'match')
    assert list(q4_lanes.lane_tokens(api, prompt, 20, Event(), 99)) == outputs[:5]
    assert api.batches and api.history == prompt + outputs[:4]
    first = q4_lanes.LaneProposals([1, 2, 3, 4], 2, 4)
    first.refine([[3, 4, 5, 6]], [[3, 4, 5, 6]])
    assert first.pool
    assert not q4_lanes.LaneProposals(prompt, 2, 4).pool


def test_unseen_suffix_uses_direct_decode_without_invented_proposals():
    proposals = q4_lanes.LaneProposals(list(range(20)), 4, 16)
    assert proposals.candidates(16) == []
    api = LaneSessions(list(range(20)), list(range(20, 50)), 4, 16)
    assert list(q4_lanes.lane_tokens(api, api.prompt, 30, Event(), 99)) == api.outputs
    assert not api.batches and api.direct == 29


def test_short_observed_continuation_is_not_padded_or_duplicated():
    proposals = q4_lanes.LaneProposals([7] * 5, 4, 16)
    assert proposals.candidates(16) == [[7]]


def test_short_weaker_match_does_not_shorten_stronger_long_match():
    prefix, continuation = list(range(1, 9)), list(range(41, 57))
    history = prefix + continuation + [101] + prefix[-4:] + [999] + prefix
    proposals = q4_lanes.LaneProposals(history, 4, 16)
    assert proposals.candidates(16)[0] == continuation
    assert all(len(row) == 16 for row in proposals.candidates(16))


def test_refinement_keeps_predictions_with_their_actual_conditioning_prefix():
    prefix = list(range(1, 9))
    proposals = q4_lanes.LaneProposals(prefix, 4, 16)
    proposals.refine([[10, 11, 12]], [[20, 21, 22]])
    assert list(proposals.pool[tuple(prefix)]) == [(20,)]
    assert list(proposals.pool[tuple((prefix + [10])[-8:])]) == [(21,)]
    assert proposals.candidates(16) == [[20]]
    proposals = q4_lanes.LaneProposals(prefix, 4, 16)
    proposals.refine([[10, 11, 12]], [[10, 11, 42]])
    assert list(proposals.pool[tuple(prefix)]) == [(10, 11, 42)]


def test_observed_survival_promotes_useful_candidate_without_discarding_alternatives():
    prefix = list(range(1, 9))
    useful, recent = [20, 21, 22, 23], [30, 31, 32, 33]
    history = prefix + useful + [90] + prefix + recent + [91] + prefix
    proposals = q4_lanes.LaneProposals(history, 4, 16)
    before = proposals.candidates(4)
    assert before[:2] == [recent, useful]
    proposals.observe(tuple(prefix), before, useful)
    assert proposals.candidates(4)[:2] == [useful, recent]
    # A fresh request has no previous request's survival preferences.
    fresh = q4_lanes.LaneProposals(history, 4, 16)
    assert fresh.candidates(4) == before and not fresh.survival


def test_survival_stops_scoring_at_first_causal_disagreement():
    proposals = q4_lanes.LaneProposals([], 4, 16)
    context = tuple(range(8))
    row = [10, 20, 30, 40]
    proposals.observe(context, [row], [99, 20, 30, 40])
    successes, trials = proposals.survival[(context, tuple(row))]
    assert (successes, trials) == (1.5, 4.)
    # Later matching tokens do not turn a wrong first token into a useful path.
    assert successes / trials < .5
    for i in range(700):
        proposals.observe((i,), [row], [99])
    assert len(proposals.survival) == 512


def test_long_refinement_preserves_suffix_conditioning_and_stops_before_false_path():
    prefix = list(range(1, 9))
    inputs = list(range(20, 84))
    outputs = inputs.copy()
    outputs[31] = 900
    proposals = q4_lanes.LaneProposals(prefix, 4, 128)
    proposals.refine([inputs], [outputs])
    assert list(proposals.pool[tuple(prefix)]) == [tuple(outputs[:32])]
    assert list(proposals.pool[tuple(inputs[23:31])]) == [(900,)]
    assert list(proposals.pool[tuple(inputs[24:32])]) == [tuple(outputs[32:])]


def test_costly_rounds_back_off_even_when_a_token_is_accepted():
    budget = q4_lanes.LaneBudget(4, 16)
    budget.lanes, budget.depth = 4, 16
    budget.observe_direct(.01)
    budget.observe_batch(.1, 1, 4, 16)
    assert (budget.lanes, budget.depth, budget.cooldown) == (2, 1, 2)
    budget.observe_batch(.1, 1, 2, 4)
    assert budget.lanes == 1 and budget.cooldown == 4
    assert not budget.ready()
    assert budget.cooldown == 3


def test_profitable_rounds_grow_without_exceeding_user_ceilings():
    budget = q4_lanes.LaneBudget(4, 16)
    budget.observe_direct(.01)
    for _ in range(8):
        budget.observe_batch(.01, budget.depth, budget.lanes, budget.depth)
    assert budget.depth == 16 and budget.cooldown == 0
    for _ in range(8):
        budget.observe_batch(.01, 3, budget.lanes, 16)
    assert budget.lanes == 4 and budget.depth == 16


def test_full_acceptance_still_backs_off_when_slower_than_direct():
    budget = q4_lanes.LaneBudget(4, 16)
    budget.observe_direct(.01)
    budget.observe_batch(.1, 4, 2, 4)
    assert budget.cooldown > 0 and budget.depth < 4


def test_consumer_pause_is_excluded_from_adaptive_cost(monkeypatch):
    clock, costs = [0.], []
    monkeypatch.setattr(q4_lanes, 'perf_counter', lambda: clock[0])
    api = LaneSessions([1, 2, 3, 4], list(range(10, 60)), 4, 16)
    api.lane_diagnostics = True
    api.lane_stats = Mock()
    scripted_proposals(monkeypatch, api, 'match')
    for name, seconds in (('sample', .005), ('_eval', .005),
                          ('lanes_evaluate', .005), ('lanes_draw', .001),
                          ('lanes_commit', .001)):
        operation = getattr(api, name)
        def timed(*args, operation=operation, seconds=seconds):
            result = operation(*args)
            clock[0] += seconds
            return result
        setattr(api, name, timed)
    observe = q4_lanes.LaneBudget.observe_batch
    def record(self, seconds, *args):
        costs.append(seconds)
        observe(self, seconds, *args)
    monkeypatch.setattr(q4_lanes.LaneBudget, 'observe_batch', record)
    emitted = []
    for token in q4_lanes.lane_tokens(api, api.prompt, 40, Event(), 99):
        emitted.append(token)
        clock[0] += 100  # Slow UI/network consumer, not decoding work.
    assert emitted == api.outputs[:40]
    assert costs and all(0 < seconds < .1 for seconds in costs)
    assert max(len(rows[0]) for rows in api.batches) >= 8
    api.lane_stats.assert_called_once()
    metrics = api.lane_stats.call_args.args[0]
    assert metrics['batches'] == len(api.batches)
    assert metrics['direct_steps'] == api.direct
    assert sum(metrics['depth_counts'].values()) == metrics['batches']
    assert sum(metrics['lane_counts'].values()) == metrics['batches']
    assert sum(metrics['accepted_prefix_counts'].values()) == metrics['batches']
    assert metrics['batch_seconds'] < 1 and metrics['direct_seconds'] < 1
    assert (metrics['proposed_tokens'], metrics['accepted_tokens']) == api.totals


def test_optional_diagnostics_are_disabled_by_default(monkeypatch):
    api = LaneSessions([1, 2], list(range(10, 60)))
    api.lane_stats = Mock()
    scripted_proposals(monkeypatch, api, 'match')
    assert list(q4_lanes.lane_tokens(api, api.prompt, 20, Event(), -1)) == api.outputs[:20]
    api.lane_stats.assert_not_called()


@pytest.mark.parametrize('stop_after', [3, 4, 6])
def test_partial_batch_diagnostics_preserve_stream_close(monkeypatch, stop_after):
    api = LaneSessions([1, 2], list(range(10, 60)))
    api.lane_diagnostics = True
    api.lane_stats = Mock()
    scripted_proposals(monkeypatch, api, 'match')
    stream = q4_lanes.lane_tokens(api, api.prompt, 20, Event(), -1)
    got = [next(stream) for _ in range(stop_after)]
    stream.close()
    assert api.history == api.prompt + got[:-1]
    assert api.rng == stop_after
    metrics = api.lane_stats.call_args.args[0]
    assert sum(metrics['accepted_prefix_counts'].values()) == metrics['batches']
    assert (metrics['proposed_tokens'], metrics['accepted_tokens']) == api.totals


@pytest.mark.parametrize('loops', [1, 2, 3, 4])
@pytest.mark.parametrize('context', [98304, 128000])
def test_native_q4_mode_loads_cached_asset_with_separate_constructor(monkeypatch, loops, context):
    lib, constructor = fake_native(monkeypatch)
    for name in ('create_q4_lanes', 'lanes_evaluate', 'lanes_draw', 'lanes_commit', 'settle'):
        setattr(lib, 'ds_' + name, Mock(return_value=123 if name == 'create_q4_lanes' else 0))
    engine = server.NativeEngine(options(loops=loops, ctx_size=context, self_draft=False,
                                         q4_lanes=True, lanes=3, lookahead=8))
    assert engine.q4_lanes and engine.draft_tokens is q4_lanes.lane_tokens
    assert not engine.self_draft and not engine.lookup_draft
    assert engine.draft_count == 0
    lib.ds_create_q4_lanes.assert_called_once_with(loops, context, 3, 8)
    lib.ds_create_multi.assert_not_called()
    engine.close()


def test_q4_mode_requires_new_binary_before_model_load(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    with pytest.raises(RuntimeError, match='Shared Q4 lanes needs a rebuilt'):
        server.NativeEngine(options(self_draft=False, q4_lanes=True))
    constructor.assert_not_called()


@pytest.mark.parametrize('change', [dict(q4_lanes='yes'), dict(lanes=True), dict(lanes=5),
                                  dict(lookahead=129), dict(lookahead=0), dict(self_draft=True),
                                  dict(parallel_draft=True),
                                  dict(adaptive_draft=True)])
def test_invalid_q4_controls_fail_before_native_load(monkeypatch, change):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    values = dict(self_draft=False, q4_lanes=True)
    values.update(change)
    with pytest.raises(ValueError):
        server.NativeEngine(options(**values))
    load.assert_not_called()


@pytest.mark.parametrize('loops', [1, 2, 3, 4])
def test_shared_lookup_uses_one_shared_verifier(monkeypatch, loops):
    lib, _ = fake_native(monkeypatch)
    for name in ('create_q4_lanes', 'lanes_evaluate', 'lanes_draw', 'lanes_commit',
                 'settle', 'create_lookup', 'lookup_verify'):
        setattr(lib, 'ds_' + name, Mock(return_value=123 if name.startswith('create') else 0))
    engine = server.NativeEngine(options(self_draft=False, q4_lanes=True,
        lookup_draft=True, loops=loops, lanes=4, lookahead=16, draft_tokens=3))
    assert engine.q4_lanes and engine.lookup_draft and not engine.self_draft
    assert engine.draft_tokens is q4_lanes.lane_tokens
    lib.ds_create_q4_lanes.assert_called_once_with(loops, 98304, 4, 16)
    lib.ds_create_lookup.assert_not_called()
    lib.ds_create_multi.assert_not_called()
    engine.close()
