import os
from unittest.mock import Mock, patch

import pytest

from pandora.gpu_devices import (GPUSelectionError, gpu_inventory, resolve_gpu,
                                 worker_gpu_environment, validate_selector)


SMALL = dict(index=0, uuid='GPU-94cf7308-8b59-2e86-2127-8ddeefeb401a',
             name='NVIDIA GeForce GTX 1660', total_mib=6144, free_mib=5000, used_mib=1000,
             compute_capability='7.5')
LARGE = dict(index=1, uuid='GPU-db91bb2b-1bf9-099c-62a2-f9df57471271',
             name='NVIDIA GeForce RTX 3060', total_mib=12288, free_mib=12000, used_mib=100,
             compute_capability='8.6')


def test_roles_choose_distinct_devices_independent_of_driver_index():
    for rows in ([SMALL, LARGE], [dict(LARGE, index=0), dict(SMALL, index=1)]):
        assert resolve_gpu(role='reasoning', devices=rows)['uuid'] == LARGE['uuid']
        assert resolve_gpu(role='image', devices=rows)['uuid'] == LARGE['uuid']
        assert resolve_gpu(role='speech', devices=rows)['uuid'] == SMALL['uuid']
        assert resolve_gpu(SMALL['uuid'], devices=rows)['uuid'] == SMALL['uuid']
    assert resolve_gpu('cpu', devices=[]) is None
    assert resolve_gpu(role='speech', devices=[LARGE]) == LARGE


def test_missing_explicit_device_does_not_silently_move_model():
    with pytest.raises(GPUSelectionError, match='unavailable'):
        resolve_gpu(SMALL['uuid'], devices=[LARGE])
    with pytest.raises(GPUSelectionError, match='No NVIDIA'):
        resolve_gpu(devices=[])
    for value in (0, None, 'cuda:0', 'GPU-malformed', 'auto;run-command'):
        with pytest.raises(ValueError):
            validate_selector(value)


def test_child_mask_is_uuid_based_and_never_mutates_parent_environment():
    original = dict(os.environ)
    parent = dict(CUDA_VISIBLE_DEVICES='0,1', PANDORA_GPU_UUID='old', OTHER='preserved')
    with patch('pandora.gpu_devices.gpu_inventory', return_value=[SMALL, LARGE]):
        speech = worker_gpu_environment('auto', role='speech', env=parent)
        reasoner = worker_gpu_environment('auto', env=parent)
        cpu = worker_gpu_environment('cpu', env=parent)
    assert speech['CUDA_VISIBLE_DEVICES'] == SMALL['uuid']
    assert reasoner['CUDA_VISIBLE_DEVICES'] == LARGE['uuid']
    assert speech['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
    assert speech['PANDORA_GPU_UUID'] == SMALL['uuid']
    assert cpu['CUDA_VISIBLE_DEVICES'] == '' and 'PANDORA_GPU_UUID' not in cpu
    assert parent['CUDA_VISIBLE_DEVICES'] == '0,1'
    assert parent['OTHER'] == reasoner['OTHER'] == 'preserved'
    assert dict(os.environ) == original


def test_inventory_parses_topology_once_and_returns_independent_records():
    result = Mock(stdout=(f"0, {SMALL['uuid']}, {SMALL['name']}, 6144, 5000, 1000, 7.5\n"
                          f"1, {LARGE['uuid']}, {LARGE['name']}, 12288, 12000, 100, 8.6\n"))
    with patch('pandora.gpu_devices._cached', None), patch('pandora.gpu_devices._cached_at', 0), \
            patch('pandora.gpu_devices.nvidia_smi_path', return_value='local-nvidia-smi'), \
            patch('pandora.gpu_devices.subprocess.run', return_value=result) as run:
        first = gpu_inventory(refresh=True)
        first[0]['name'] = 'mutated'
        second = gpu_inventory()
        assert second == [SMALL, LARGE]
        assert run.call_count == 1
        assert run.call_args.kwargs['timeout'] == 5


def test_native_gpu_identity_and_memory_monitor_follow_pinned_uuid():
    from pandora.agent_runtime import NativeAgentClient, _gpu_memory_snapshot
    client = NativeAgentClient(cpu_only=False, gpu_layers=1, gpu_device=LARGE['uuid'])
    before = client._runtime_shape(client.options)
    client.configure(gpu_device=SMALL['uuid'])
    assert client._runtime_shape(client.options) != before
    with patch.dict(os.environ, PANDORA_GPU_UUID=SMALL['uuid']), \
            patch('pandora.agent_runtime.memory_snapshot', return_value={'free': 100}) as read:
        assert _gpu_memory_snapshot()['free'] == 100
        read.assert_called_once_with(SMALL['uuid'], role='reasoning')
    with pytest.raises(ValueError, match='Select a GPU'):
        NativeAgentClient(cpu_only=False, gpu_layers=1, gpu_device='cpu')
