from unittest.mock import Mock

import pytest

from tools.dory_strata import server
from test_dory_adaptive_server import fake_native, options


def parallel_native(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    lib.ds_parallel_window = Mock(return_value=64)
    lib.ds_enable_parallel = Mock(return_value=0)
    lib.ds_parallel_propose = Mock(return_value=0)
    lib.ds_parallel_verify = Mock(return_value=0)
    return lib, constructor


@pytest.mark.parametrize('width', [16, 32, 64])
def test_parallel_keeps_small_rollback_capacity_and_enables_before_upload(monkeypatch, width):
    lib, constructor = parallel_native(monkeypatch)
    calls = Mock()
    calls.attach_mock(lib.ds_enable_parallel, 'enable')
    calls.attach_mock(constructor.return_value.upload, 'upload')
    calls.attach_mock(lib.ds_ready, 'ready')
    engine = server.NativeEngine(options(parallel_draft=True, parallel_window=width))
    assert engine.parallel_draft and engine.parallel_window == width
    assert engine.draft_capacity == engine.draft_count == 3
    lib.ds_create_multi.assert_called_once_with(4, 98304, 3)
    assert [call[0] for call in calls.mock_calls] == ['enable', 'upload', 'ready']
    lib.ds_enable_parallel.assert_called_once_with(123, width)
    engine.close()


def test_parallel_rejects_old_binary_before_model_load(monkeypatch):
    lib, constructor = fake_native(monkeypatch)
    with pytest.raises(RuntimeError, match='rebuilt Dory CUDA engine'):
        server.NativeEngine(options(parallel_draft=True))
    constructor.assert_not_called()
    lib.ds_create_multi.assert_not_called()


def test_parallel_single_loop_stays_non_speculative_without_new_binary(monkeypatch):
    lib, _ = fake_native(monkeypatch)
    engine = server.NativeEngine(options(loops=1, parallel_draft=True))
    assert not engine.parallel_draft and engine.parallel_window == 0
    assert engine.draft_capacity == 0
    lib.ds_create_multi.assert_called_once_with(1, 98304, 0)
    engine.close()


@pytest.mark.parametrize('changes', [dict(parallel_draft='true'),
    dict(parallel_draft=True, adaptive_draft=True),
    dict(parallel_draft=True, self_draft=False), dict(parallel_window=128),
    dict(parallel_window=True), dict(parallel_window=64.0)])
def test_invalid_parallel_controls_fail_before_loading_native_code(monkeypatch, changes):
    load = Mock()
    monkeypatch.setattr(server, '_load', load)
    with pytest.raises(ValueError):
        server.NativeEngine(options(**changes))
    load.assert_not_called()
