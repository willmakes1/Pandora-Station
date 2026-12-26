"""Wide speculation must preserve requested model settings and causal output."""
from threading import Event
from unittest.mock import Mock

import pytest

from pandora import dory_runtime
from pandora.cache import DORY2_MODEL_ID
from tools.dory_strata import q4_lanes, server
from test_dory_adaptive_server import fake_native, options
from test_dory_q4_controls import health
from test_dory_q4_lanes import LaneSessions, scripted_proposals


def native(monkeypatch, fitted):
    lib, constructor = fake_native(monkeypatch)
    for name in ('create_q4_lanes', 'lanes_evaluate', 'lanes_draw', 'lanes_commit', 'settle'):
        setattr(lib, 'ds_' + name, Mock(return_value=123 if name == 'create_q4_lanes' else 0))
    lib.ds_q4_lookahead = Mock(return_value=fitted)
    return lib, constructor


@pytest.mark.parametrize('lanes,requested,fitted', [(4, 128, 64), (2, 128, 128), (4, 64, 32), (4, 16, 16)])
def test_native_fit_only_changes_effective_speculation(monkeypatch, lanes, requested, fitted):
    lib, _ = native(monkeypatch, fitted)
    engine = server.NativeEngine(options(self_draft=False, q4_lanes=True,
        loops=1, ctx_size=98304, lanes=lanes, lookahead=requested))
    assert engine.requested_lookahead == requested and engine.lookahead == fitted
    assert engine.lane_count == lanes and engine.max_context == 98304
    lib.ds_create_q4_lanes.assert_called_once_with(1, 98304, lanes, requested)
    engine.close()


@pytest.mark.parametrize('requested,fitted', [(128, 0), (64, 128), (128, 128), (16, 8)])
def test_invalid_native_fit_closes_worker(monkeypatch, requested, fitted):
    lib, _ = native(monkeypatch, fitted)
    with pytest.raises(RuntimeError, match='invalid fitted lookahead'):
        server.NativeEngine(options(self_draft=False, q4_lanes=True, lanes=4, lookahead=requested))
    lib.ds_close.assert_called_once_with(123)


def test_wide_mode_rejects_older_dll_before_loading_weights(monkeypatch):
    lib, constructor = native(monkeypatch, 64)
    del lib.ds_q4_lookahead
    with pytest.raises(RuntimeError, match='Wide Q4 lookahead needs a rebuilt'):
        server.NativeEngine(options(self_draft=False, q4_lanes=True, lanes=4, lookahead=64))
    constructor.assert_not_called()


@pytest.mark.parametrize('effective', [None, True, 0, 129, 128])
def test_health_rejects_missing_invalid_or_oversized_effective_batch(effective):
    record = health(lanes=4, lookahead=128)
    if effective is not None:
        record['effective_lookahead'] = effective
    with pytest.raises(ValueError, match='fitted lookahead'):
        dory_runtime.validate_health(record, context=98304, alias=DORY2_MODEL_ID,
            loops=1, native=True, q4_lanes=True, lanes=4, lookahead=128)


def test_health_keeps_requested_identity_while_allowing_valid_gpu_fit():
    record = dict(health(lanes=4, lookahead=128), effective_lookahead=64)
    dory_runtime.validate_health(record, context=98304, alias=DORY2_MODEL_ID,
        loops=1, native=True, q4_lanes=True, lanes=4, lookahead=128)
    with pytest.raises(ValueError, match='lookahead'):
        dory_runtime.validate_health(record, context=98304, alias=DORY2_MODEL_ID,
            loops=1, native=True, q4_lanes=True, lanes=4, lookahead=64)


@pytest.mark.parametrize('depth', [24, 32, 48, 64, 96, 128])
def test_long_causal_prefix_and_stream_close_remain_exact(monkeypatch, depth):
    prompt = [1, 2, 3, 4]
    outputs = list(range(10, 800))
    api = LaneSessions(prompt, outputs, lanes=2, lookahead=depth)
    scripted_proposals(monkeypatch, api, 'match')
    # Force profitable timings only in this policy fixture to reach the cap;
    # separate tests retain actual-cost backoff semantics.
    original = q4_lanes.LaneBudget.observe_batch
    def profitable(self, seconds, accepted, lanes, count):
        self.direct_seconds = 1.
        return original(self, .001, accepted, lanes, count)
    monkeypatch.setattr(q4_lanes.LaneBudget, 'observe_batch', profitable)
    stream = q4_lanes.lane_tokens(api, prompt, 750, Event(), -1)
    got = [next(stream) for _ in range(700)]
    stream.close()
    assert got == outputs[:700]
    assert max(len(batch[0]) for batch in api.batches) == depth
    api._eval([got[-1]])
    assert api.sample() == outputs[700]
