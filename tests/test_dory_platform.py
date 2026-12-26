"""Custom Dory remains Windows-only; shared settings need no CUDA or GUI."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from pandora import cached_llama, dory_runtime, model_runtimes
from pandora.cache import CacheMissing, DORY2_MODEL_ID, DORY2_Q4_MODEL_ID, QWEN4_MODEL_ID
from pandora.trial_models import selected_profile


@pytest.mark.parametrize('platform_name', ['darwin', 'linux'])
@pytest.mark.parametrize('engine', ['strata', 'strata_dory'])
def test_custom_dory_rejected_before_runtime_inventory(monkeypatch, platform_name, engine):
    monkeypatch.setattr(dory_runtime, 'sys', SimpleNamespace(platform=platform_name))
    monkeypatch.setattr(dory_runtime, 'native_available',
                        lambda: pytest.fail('Unsupported platform reached native inventory'))
    with pytest.raises(CacheMissing, match='Windows x64 only'):
        dory_runtime.runtime_files(engine, verify=False)


@pytest.mark.parametrize('platform_name', ['darwin', 'linux'])
@pytest.mark.parametrize('model', [DORY2_MODEL_ID, DORY2_Q4_MODEL_ID])
def test_standard_dory_choice_does_not_enable_cuda_on_other_platforms(monkeypatch, platform_name, model):
    monkeypatch.setattr(dory_runtime, 'sys', SimpleNamespace(platform=platform_name))
    monkeypatch.setattr(model_runtimes, 'sys', SimpleNamespace(platform=platform_name))
    original = dict(agent_model='qwen35-9b-q4', agent_context=8192,
                    agent_max_tokens=2048, agent_model_engines={})
    before = deepcopy(original)
    selected = selected_profile(original, model, engine='auto')
    launch = cached_llama.cached_runtime_options(selected)
    assert model_runtimes.runtime_choices(model) == (('auto', 'llama.cpp · Dory 2.0'),)
    assert launch['runtime_engine'] == 'auto'
    assert not {'dory_q4_lanes', 'dory_lookup_draft', 'dory_plain_q4'} & launch.keys()
    assert original == before


def test_mac_retains_native_metal_and_cpu_choices(monkeypatch):
    monkeypatch.setattr(model_runtimes, 'sys', SimpleNamespace(platform='darwin'))
    assert model_runtimes.runtime_choices('qwen35-9b-q4') == (
        ('auto', 'llama.cpp · native Metal / CPU'),)
    assert model_runtimes.runtime_choices(QWEN4_MODEL_ID) == (
        ('llama_cpp_qwen4', 'llama.cpp · native Metal / CPU'),)
