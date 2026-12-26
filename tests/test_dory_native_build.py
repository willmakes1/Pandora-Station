from pathlib import Path

import pytest

from scripts import build_dory_native as build


def test_native_targets_cover_consumer_generations_and_keep_generic_ptx():
    targets, omitted = build.select_architectures({75, 80, 86, 89, 120}, {75, 80, 86, 89, 120})
    assert targets == [75, 80, 86, 89, 120] and not omitted
    flags = build.architecture_flags(targets)
    assert '-gencode=arch=compute_120,code=sm_120' in flags
    assert '-gencode=arch=compute_80,code=compute_80' in flags
    assert len(flags) == 6


def test_toolkit_inventory_excludes_conditional_architectures():
    assert build.parse_targets('sm_75\n sm_86 \nsm_90a\nsm_100f\nsm_120\nnoise', 'sm') == {75, 86, 120}
    assert build.parse_targets('compute_80\ncompute_120\ncompute_120a', 'compute') == {80, 120}


def test_default_native_omissions_are_explicit_but_user_requests_fail():
    supported = {75, 80, 86}
    assert build.select_architectures(supported, supported) == ([75, 80, 86], [89, 120])
    with pytest.raises(ValueError, match='sm_120'):
        build.select_architectures(supported, supported, [86, 120])
    assert build.select_architectures(supported, supported, [86, 75, 86]) == ([75, 86], [])


@pytest.mark.parametrize('requested', [[], [61], [True], ['86']])
def test_invalid_native_targets_are_rejected(requested):
    with pytest.raises(ValueError, match='75 or newer'):
        build.select_architectures({75, 80, 86}, {75, 80, 86}, requested)


def test_missing_forward_ptx_is_rejected_before_build():
    with pytest.raises(ValueError, match='compute_80 PTX'):
        build.select_architectures({75}, {75})


@pytest.mark.parametrize('version', ['release 13.0, V13.0.48', 'release 12.8, V12.8.93'])
def test_mismatched_cuda_library_major_or_minor_is_rejected(version):
    with pytest.raises(ValueError, match='CUDA 12.9'):
        build.compiler_version(version)


def test_unrecognized_compiler_version_is_rejected():
    with pytest.raises(ValueError, match='identify'):
        build.compiler_version('not nvcc')


def test_offline_inventory_records_actual_supported_targets(monkeypatch):
    queries = []
    def output(args, **kwargs):
        assert args[0] == Path('local/nvcc.exe')
        queries.append(args[1])
        return {'--version': 'Cuda compilation tools, release 12.9, V12.9.86\n',
                '--list-gpu-code': 'sm_75\nsm_80\nsm_86\nsm_89\nsm_120\nsm_120a\n',
                '--list-gpu-arch': 'compute_75\ncompute_80\ncompute_86\ncompute_89\ncompute_120\n'}[args[1]]
    monkeypatch.setattr(build.subprocess, 'check_output', output)
    targets, omitted, version = build.toolkit_targets(Path('local/nvcc.exe'), {}, [86, 120])
    assert targets == [86, 120] and omitted == [] and version == 'release 12.9, V12.9.86'
    assert queries == ['--version', '--list-gpu-code', '--list-gpu-arch']
