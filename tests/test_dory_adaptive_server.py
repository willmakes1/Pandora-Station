from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.dory_strata import native_model, server


def options(**changes):
    return SimpleNamespace(**dict(dict(cpu=False, last_loop_kv=False, kv_type='q8_0',
        loops=4, ctx_size=98304, self_draft=True, draft_tokens=3,
        prompt_cache=True, model=Path(__file__), bin=Path('unused')), **changes))


def fake_native(monkeypatch, capacity=None):
    lib = SimpleNamespace(ds_create_multi=Mock(return_value=123),
                          ds_ready=Mock(return_value=0), ds_close=Mock())
    if capacity is not None:
        lib.ds_max_draft_tokens = Mock(return_value=capacity)
    monkeypatch.setattr(server, '_load', lambda *args, **kwargs: lib)
    vocab = SimpleNamespace(tokens=range(12), special_ids={'eos': 11}, control_tokens=[],
                            encode=Mock(), decode=Mock(), token_bytes=Mock(), upload=Mock())
    constructor = Mock(return_value=vocab)
    monkeypatch.setattr(native_model, 'NativeModel', constructor)
    return lib, constructor


def test_fixed_legacy_configuration_does_not_require_new_binary_or_reserve_larger_buffers(monkeypatch):
    lib, _ = fake_native(monkeypatch)
    engine = server.NativeEngine(options())
    assert (engine.self_draft, engine.draft_count, engine.adaptive_draft,
            engine.draft_window_max, engine.draft_capacity) == (True, 3, False, 0, 3)
    lib.ds_create_multi.assert_called_once_with(4, 98304, 3)
    engine.close()


@pytest.mark.parametrize('maximum', [4, 8, 16])
def test_adaptive_reserves_ceiling_but_retains_fixed_user_setting_for_identity(monkeypatch, maximum):
    lib, _ = fake_native(monkeypatch, 16)
    engine = server.NativeEngine(options(adaptive_draft=True, draft_window_max=maximum))
    assert engine.adaptive_draft and engine.draft_count == 3
    assert engine.draft_window_max == engine.draft_capacity == maximum
    lib.ds_create_multi.assert_called_once_with(4, 98304, maximum)
    engine.close()


@pytest.mark.parametrize('capacity', [None, 4])
def test_adaptive_rejects_old_binary_before_model_load(monkeypatch, capacity):
    lib, constructor = fake_native(monkeypatch, capacity)
    with pytest.raises(RuntimeError, match='rebuilt Dory CUDA engine'):
        server.NativeEngine(options(adaptive_draft=True, draft_window_max=8))
    constructor.assert_not_called()
    lib.ds_create_multi.assert_not_called()


def test_single_loop_does_not_allocate_or_report_adaptive_drafting(monkeypatch):
    lib, _ = fake_native(monkeypatch)
    engine = server.NativeEngine(options(loops=1, adaptive_draft=True, draft_window_max=16))
    assert not engine.self_draft and not engine.adaptive_draft
    assert engine.draft_count == engine.draft_window_max == engine.draft_capacity == 0
    lib.ds_create_multi.assert_called_once_with(1, 98304, 0)
    engine.close()


@pytest.mark.parametrize('changes', [dict(adaptive_draft='true'),
    dict(adaptive_draft=True, self_draft=False), dict(draft_window_max=17),
    dict(draft_window_max=True), dict(draft_window_max=8.0), dict(draft_tokens=16)])
def test_invalid_draft_controls_fail_before_loading_any_native_code(monkeypatch, changes):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    with pytest.raises(ValueError):
        server.NativeEngine(options(**changes))
    load.assert_not_called()
