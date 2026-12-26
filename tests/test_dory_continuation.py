"""CPU-only streaming-boundary checks: no model, settings or CUDA loads."""
from threading import Event, Lock
from types import SimpleNamespace

import pytest

from tools.dory_strata.server import NativeEngine
from tools.dory_strata.self_draft import draft_tokens


class NativeSessions:
    """A causal token ledger standing in for native recurrent/KV state."""

    def __init__(self, outputs=None, substitutions=None):
        self.outputs = list(outputs or range(10, 50))
        self.substitutions = substitutions or {}
        self.draw_count = 0
        self.consumed, self.proposal_inputs, self.verified = [], [], []
        self.drawn = 0
        self.checkpoints = {}
        self.prefills, self.resumes, self.settles = [], [], []
        self.batches, self.single_drafts, self.commit_sizes = [], [], []
        self.settle_result = None
        self.fail_draw = False

    def ds_error(self):
        return b'isolated native failure'

    def ds_reset(self, ctx, seed, temp, top_p, min_p, top_k, loops, resume):
        self.resumes.append((loops, resume))
        if resume:
            assert resume == len(self.consumed)
            assert not self.proposal_inputs and not self.verified
        else:
            self.consumed, self.proposal_inputs, self.verified = [], [], []
        return 0

    def ds_prefill(self, ctx, ids, count, final):
        tokens = list(ids)[:count]
        self.prefills.append(tokens)
        self.consumed.extend(tokens)
        return 0

    def ds_eval(self, ctx, ids, count):
        return self.ds_prefill(ctx, ids, count, True)

    def ds_sync(self, ctx):
        return 0

    def ds_checkpoint(self, ctx, buffer, size):
        if buffer is not None:
            self.checkpoints[id(buffer)] = list(self.consumed)
        return 8

    def ds_restore(self, ctx, buffer, size, keep):
        self.consumed = list(self.checkpoints[id(buffer)][:keep])
        self.proposal_inputs, self.verified = [], []
        return keep

    def _target_draw(self):
        token = self.outputs[self.draw_count]
        self.draw_count += 1
        return token

    def ds_sample(self, ctx):
        assert not self.proposal_inputs and not self.verified
        return self._target_draw()

    def _proposal(self, token):
        self.proposal_inputs.append(token)
        return self.substitutions.get(token, token + 1)

    def ds_draft(self, ctx, token):
        self.single_drafts.append(token)
        return self._proposal(token)

    def ds_draft_many(self, ctx, anchor, count, eos, out):
        self.batches.append((anchor, count, eos))
        token = anchor
        for index in range(count):
            token = self._proposal(token)
            out[index] = token
            if token == eos:
                return index + 1
        return count

    def ds_verify(self, ctx, last, count):
        assert count == len(self.proposal_inputs)
        self.verified = self.proposal_inputs + [last]
        self.drawn = 0
        return 0

    def ds_draw(self, ctx, index):
        assert index == self.drawn
        self.drawn += 1
        if self.fail_draw:
            return -1
        return self._target_draw()

    def ds_commit(self, ctx, kept):
        assert 1 <= kept <= len(self.verified)
        self.commit_sizes.append(kept)
        self.consumed.extend(self.verified[:kept])
        self.proposal_inputs, self.verified = [], []
        return 0

    def ds_settle(self, ctx, keep):
        self.settles.append(keep)
        if self.settle_result is not None:
            return self.settle_result
        available = self.consumed + self.verified
        assert len(self.consumed) <= keep <= len(available)
        self.consumed = available[:keep]
        self.proposal_inputs, self.verified = [], []
        return keep


def engine_fixture(*, outputs=None, substitutions=None, settle=True, batch=True):
    backend = NativeSessions(outputs, substitutions)
    omitted = set()
    if not settle:
        omitted.add('ds_settle')
    if not batch:
        omitted.add('ds_draft_many')
    engine = NativeEngine.__new__(NativeEngine)
    engine.ctx = object()
    engine.lib = SimpleNamespace(**{
        name: getattr(backend, name) for name in dir(backend)
        if name.startswith('ds_') and name not in omitted
    })
    engine.self_draft = True
    engine.draft_count = engine.draft_capacity = 3
    engine.draft_tokens = draft_tokens
    engine.max_context, engine.active_loops = 98304, 4
    engine.tokens = range(128)
    engine.special_ids = {'eos': 99}
    engine.points, engine.last = {}, {}
    engine.owner, engine.lock = None, Lock()
    engine.request = SimpleNamespace(loops=4, cache=True, identity=object(), prefix=[])
    return engine, backend


@pytest.mark.parametrize('stop_after', range(1, 8))
@pytest.mark.parametrize('substitutions', [{}, {10: 77}, {11: 77}])
def test_every_stream_yield_resumes_without_replaying_reasoning(stop_after, substitutions):
    engine, backend = engine_fixture(substitutions=substitutions)
    prompt = [1, 2, 3]
    stream = engine.generate(prompt, 20, {}, Event())
    emitted = [next(stream) for _ in range(stop_after)]
    stream.close()
    prefix = prompt + emitted[:-1]
    assert emitted == list(range(10, 10 + stop_after))
    assert backend.consumed == prefix
    assert backend.settles == [len(prefix)]
    assert engine.request.prefix == prefix
    assert engine.owner is engine.request.identity
    backend.prefills.clear()
    continuation = prompt + emitted + [80, 81]
    assert len(list(engine.generate(continuation, 1, {}, Event()))) == 1
    assert backend.resumes[-1] == (4, len(prefix))
    assert backend.prefills == [[emitted[-1], 80, 81]]
    assert engine.last['reused'] == len(prefix)
    assert engine.last['prompt_read'] == 3


@pytest.mark.parametrize('change', ['identity', 'prefix', 'loops'])
def test_live_continuation_never_crosses_request_prefix_or_loop_identity(change):
    engine, backend = engine_fixture()
    prompt = [1, 2, 3]
    stream = engine.generate(prompt, 12, {}, Event())
    emitted = [next(stream), next(stream)]
    stream.close()
    continuation = prompt + emitted + [80]
    if change == 'identity':
        engine.request.identity = object()
    elif change == 'prefix':
        continuation[0] = 4
    else:
        engine.request.loops = 2
    backend.prefills.clear()
    list(engine.generate(continuation, 1, {}, Event()))
    assert backend.resumes[-1] == (engine.request.loops, 0)
    assert backend.prefills == [continuation]


@pytest.mark.parametrize('outputs,limit', [([10], 1), ([10, 11, 12, 13], 4),
                                         ([99], 12), ([98, 99], 12)])
def test_output_limit_and_eos_leave_a_valid_consumed_prefix(outputs, limit):
    engine, backend = engine_fixture(outputs=outputs)
    prompt = [1, 2, 3]
    assert list(engine.generate(prompt, limit, {}, Event())) == outputs
    assert backend.consumed == prompt + outputs[:-1]
    assert engine.request.prefix == backend.consumed
    assert engine.owner is engine.request.identity
    assert backend.draw_count == len(outputs)


def test_cancellation_drops_reuse_without_settling_speculative_state():
    engine, backend = engine_fixture()
    cancel = Event()
    stream = engine.generate([1, 2, 3], 12, {}, cancel)
    assert next(stream) == 10
    assert next(stream) == 11
    cancel.set()
    stream.close()
    assert not backend.settles
    assert engine.owner is None and not engine.points


def test_native_generation_error_drops_reuse_without_settling():
    engine, backend = engine_fixture()
    backend.fail_draw = True
    with pytest.raises(RuntimeError, match='isolated native failure'):
        list(engine.generate([1, 2, 3], 12, {}, Event()))
    assert not backend.settles
    assert engine.owner is None and not engine.points


@pytest.mark.parametrize('returned', [-1, 0, 100])
def test_failed_or_inexact_settle_never_advertises_live_prefix(returned):
    engine, backend = engine_fixture()
    backend.settle_result = returned
    stream = engine.generate([1, 2, 3], 12, {}, Event())
    assert next(stream) == 10
    stream.close()
    assert engine.owner is None and not engine.points


def test_old_binary_keeps_conservative_prefill_fallback():
    engine, backend = engine_fixture(settle=False, batch=False)
    stream = engine.generate([1, 2, 3], 12, {}, Event())
    emitted = [next(stream), next(stream)]
    stream.close()
    assert engine.owner is None
    assert not backend.settles
    backend.prefills.clear()
    continuation = [1, 2, 3] + emitted + [80]
    list(engine.generate(continuation, 1, {}, Event()))
    assert backend.prefills == [continuation]
    assert backend.resumes[-1] == (4, 0)


def test_native_draft_batch_matches_target_sequence_and_budget():
    engine, backend = engine_fixture()
    assert list(engine.generate([1, 2, 3], 7, {}, Event())) == list(range(10, 17))
    assert backend.batches == [(10, 3, 99), (14, 2, 99)]
    assert not backend.single_drafts
    assert backend.draw_count == 7
    assert engine.last['drafts_offered'] == engine.last['drafts_accepted'] == 5


def test_native_draft_batch_stops_at_eos():
    engine, backend = engine_fixture(outputs=[97, 98, 99])
    assert list(engine.generate([1, 2, 3], 12, {}, Event())) == [97, 98, 99]
    assert backend.batches == [(97, 3, 99)]
    assert backend.draw_count == 3
    assert engine.last['drafts_offered'] == engine.last['drafts_accepted'] == 2


def test_wide_legacy_adaptive_batch_keeps_the_sequential_path():
    engine, backend = engine_fixture()
    assert engine.draft_many(10, 8, 99) is None
    assert not backend.batches


def test_parallel_mode_does_not_advertise_fixed_draft_settlement():
    engine, backend = engine_fixture()
    engine.parallel_draft = True
    stream = engine.generate([1, 2, 3], 12, {}, Event())
    next(stream)
    stream.close()
    assert engine.owner is None and not backend.settles


@pytest.mark.parametrize('stop_after', [1, 2, 3])
def test_one_loop_request_reuses_live_prefix_with_draft_capacity(stop_after):
    # Auto loops can select one loop on a worker provisioned for LoopDraft.
    # No speculation happens in this request, so no settlement is necessary.
    engine, backend = engine_fixture()
    engine.request.loops = 1
    prompt = [1, 2, 3]
    stream = engine.generate(prompt, 12, {}, Event())
    emitted = [next(stream) for _ in range(stop_after)]
    stream.close()
    prefix = prompt + emitted
    assert backend.consumed == engine.request.prefix == prefix
    assert engine.owner is engine.request.identity
    assert not backend.settles and not backend.batches

    backend.prefills.clear()
    list(engine.generate(prefix + [80, 81], 1, {}, Event()))
    assert backend.resumes[-1] == (1, len(prefix))
    assert backend.prefills == [[80, 81]]
    assert engine.last['reused'] == len(prefix)


def test_one_loop_live_prefix_is_not_reused_after_target_depth_changes():
    engine, backend = engine_fixture()
    engine.request.loops = 1
    stream = engine.generate([1, 2, 3], 12, {}, Event())
    emitted = [next(stream)]
    stream.close()
    engine.request.loops = 4
    backend.prefills.clear()
    continuation = [1, 2, 3] + emitted + [80]
    list(engine.generate(continuation, 1, {}, Event()))
    assert backend.resumes[-1] == (4, 0)
    assert backend.prefills == [continuation]
