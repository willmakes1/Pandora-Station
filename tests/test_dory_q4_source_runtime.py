"""Direct Q4 source precision survives routing independently of drafting controls."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import cached_llama, config, dory_runtime
from pandora.cache import DORY2_Q4_MODEL_ID
from tools.dory_strata import server
from test_dory_adaptive_server import fake_native, options
from test_dory_plain_q4_runtime import health


@pytest.mark.parametrize('shared,lookup', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('loops', [1, 4])
def test_direct_source_launch_is_intrinsically_q4_and_offline(shared, lookup, loops):
    launch = dory_runtime.hybrid_launch(Path('python'), Path('local.gguf'), port=34567,
        context=98304, gpu=True, threads=8, threads_batch=12, loops=loops,
        alias=DORY2_Q4_MODEL_ID, secret='fixture', env={'HF_HUB_OFFLINE': '0'},
        native=True, q4_lanes=shared, lookup_draft=lookup, draft_tokens=3)
    assert ('--plain-q4' in launch.command) == (not shared)
    assert ('--q4-lanes' in launch.command) == shared
    assert ('--lookup-draft' in launch.command) == lookup
    assert '--self-draft' not in launch.command
    assert launch.env['HF_HUB_OFFLINE'] == launch.env['TRANSFORMERS_OFFLINE'] == '1'
    assert 'local.gguf' in launch.command


@pytest.mark.parametrize('shared,lookup', [(False, False), (False, True), (True, False), (True, True)])
def test_settings_client_and_health_agree_on_direct_source(monkeypatch, shared, lookup):
    monkeypatch.setattr(cached_llama, 'cached_models', lambda: {})
    monkeypatch.setattr(dory_runtime, 'native_available', lambda: True)
    settings = dict(config.DEFAULTS, agent_provider='llama_cached', agent_model=DORY2_Q4_MODEL_ID,
        agent_model_engines={DORY2_Q4_MODEL_ID: 'strata_dory'}, dory_loops=4,
        agent_dory_plain_q4=False, agent_dory_q4_lanes=shared, agent_dory_lookup_draft=lookup,
        agent_dory_lane_count=4, agent_dory_lookahead=16, agent_dory_draft_tokens=3)
    runtime = cached_llama.cached_runtime_options(settings)
    assert runtime['dory_plain_q4'] == (not shared)
    client = cached_llama.CachedLlamaClient(SimpleNamespace(), model_id=DORY2_Q4_MODEL_ID,
        context_size=98304, gpu=True, threads=8, **runtime)
    assert client.options['dory_plain_q4'] == (not shared)
    assert client.options['context_size'] == 98304 and client.options['dory_loops'] == 4
    mode = ('shared_q4_lookup' if lookup else 'shared_q4') if shared else ('lookup_q4' if lookup else 'plain_q4')
    row = health(mode, loops=4) | {'model': DORY2_Q4_MODEL_ID, 'weight_format': 'q4_k_m'}
    kwargs = dict(context=98304, alias=DORY2_Q4_MODEL_ID, loops=4, native=True,
                  q4_lanes=shared, lookup_draft=lookup, lanes=4, lookahead=16, draft_tokens=3)
    dory_runtime.validate_health(row, **kwargs)
    for precision in ('q4_0-derived', 'q8_0'):
        with pytest.raises(ValueError, match='weight_format'):
            dory_runtime.validate_health(row | {'weight_format': precision}, **kwargs)


def test_native_direct_source_format_set_before_upload(monkeypatch):
    lib, ctor = fake_native(monkeypatch)
    lib.ds_create_q4 = Mock(return_value=123)
    lib.ds_set_source_format = Mock(return_value=0)
    vocab = ctor.return_value
    vocab.source_format = 'q4_k_m'
    events = []
    lib.ds_set_source_format.side_effect = lambda *args: events.append(('source', args)) or 0
    vocab.upload.side_effect = lambda *args: events.append(('upload',))
    engine = server.NativeEngine(options(self_draft=False, plain_q4=True))
    assert events == [('source', (123, 12)), ('upload',)]
    assert engine.weight_format == 'q4_k_m'
    engine.close()


def test_direct_source_rejects_legacy_binary_before_context_creation(monkeypatch):
    lib, ctor = fake_native(monkeypatch)
    lib.ds_create_q4 = Mock(return_value=123)
    ctor.return_value.source_format = 'q4_k_m'
    with pytest.raises(RuntimeError, match='rebuilt'):
        server.NativeEngine(options(self_draft=False, plain_q4=True))
    lib.ds_create_q4.assert_not_called()


def test_direct_source_does_not_enable_legacy_neural_drafting():
    with pytest.raises(ValueError):
        dory_runtime.hybrid_launch(Path('python'), Path('local.gguf'), port=34567,
            context=98304, gpu=True, threads=8, threads_batch=12, loops=4,
            alias=DORY2_Q4_MODEL_ID, secret='fixture', env={}, native=True, self_draft=True)
