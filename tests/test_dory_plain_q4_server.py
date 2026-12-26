"""Plain Q4 selects the same quantized target without allocating lane state."""
from unittest.mock import Mock

import pytest

from tools.dory_strata import server
from test_dory_adaptive_server import fake_native, options


@pytest.mark.parametrize('loops,context', [(1,98304), (4,98304), (1,128000)])
def test_plain_q4_uses_separate_constructor_without_drafting(monkeypatch, loops, context):
    lib, _ = fake_native(monkeypatch)
    lib.ds_create_q4 = Mock(return_value=123)
    engine = server.NativeEngine(options(self_draft=False, plain_q4=True,
                                          loops=loops, ctx_size=context))
    assert engine.plain_q4 and not engine.q4_lanes and not engine.self_draft
    assert engine.lane_count == engine.lookahead == engine.draft_count == 0
    assert engine.max_context == context and engine.active_loops == loops
    lib.ds_create_q4.assert_called_once_with(loops, context)
    lib.ds_create_multi.assert_not_called()
    engine.close()


def test_plain_q4_requires_new_dll_before_loading_model(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    with pytest.raises(RuntimeError, match='Plain Q4 needs a rebuilt'):
        server.NativeEngine(options(self_draft=False, plain_q4=True))
    constructor.assert_not_called()


@pytest.mark.parametrize('conflict', ['q4_lanes', 'self_draft',
                                      'adaptive_draft', 'parallel_draft'])
def test_plain_q4_rejects_other_modes_before_loading(monkeypatch, conflict):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    args = dict(self_draft=False, plain_q4=True)
    args[conflict] = True
    with pytest.raises(ValueError, match='Q4'):
        server.NativeEngine(options(**args))
    load.assert_not_called()


@pytest.mark.parametrize('value', [1, 'true', None])
def test_plain_q4_flag_is_strict(monkeypatch, value):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    with pytest.raises(ValueError, match='Plain Q4'):
        server.NativeEngine(options(self_draft=False, plain_q4=value))
    load.assert_not_called()


@pytest.mark.parametrize('loops', [1, 2, 3, 4])
@pytest.mark.parametrize('count', [1, 4])
def test_q4_lookup_uses_quantized_target_and_no_neural_drafter(monkeypatch, loops, count):
    lib, _ = fake_native(monkeypatch)
    for name in ('create_q4', 'create_q4_lookup', 'create_lookup', 'lookup_verify', 'settle'):
        setattr(lib, 'ds_' + name, Mock(return_value=123 if name.startswith('create') else 0))
    engine = server.NativeEngine(options(self_draft=False, plain_q4=True,
        lookup_draft=True, loops=loops, draft_tokens=count))
    assert engine.plain_q4 and engine.lookup_draft and not engine.self_draft
    assert not engine.q4_lanes and engine.draft_count == count
    lib.ds_create_q4_lookup.assert_called_once_with(loops, 98304, count)
    lib.ds_create_q4.assert_not_called()
    lib.ds_create_lookup.assert_not_called()
    lib.ds_create_multi.assert_not_called()
    engine.close()


def test_q4_lookup_requires_new_constructor_before_model_load(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    lib.ds_create_q4 = Mock(return_value=123)
    with pytest.raises(RuntimeError, match='rebuilt'):
        server.NativeEngine(options(self_draft=False, plain_q4=True, lookup_draft=True))
    constructor.assert_not_called()
    lib.ds_create_q4.assert_not_called()
