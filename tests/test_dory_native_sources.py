"""Pinned GGUF intake and raw Q4 uploads, without loading CUDA or model weights."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import struct

import pytest

from tools.dory_strata import native_model


def _string(value):
    encoded = value.encode()
    return struct.pack('<Q', len(encoded)) + encoded


def _fixture(tensors, *, source_format='q4_k_m', offsets=None):
    """Build a tiny pinned artifact with real GGUF directory/block boundaries."""
    directory = []
    payload = bytearray()
    for index, (name, width, kind, blob) in enumerate(tensors):
        payload.extend(bytes((-len(payload)) % 32))
        relative = len(payload) if offsets is None else offsets[index]
        directory.append(_string(name) + struct.pack('<IQQIQ', 2, width, 1, kind, relative))
        payload.extend(blob)
    header = struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), 1)
    header += _string('fixture') + struct.pack('<I', 8) + _string('pinned')
    header += b''.join(directory)
    header += bytes((-len(header)) % 32)
    source = native_model._Source(source_format, len(header) + len(payload), len(header),
        sha256(header).hexdigest(), len(tensors), 1, (0, 2, 8, 12, 14))
    return header + payload, source


def test_original_q8_pin_is_preserved():
    source = native_model._Q8_SOURCE
    assert source == native_model._Source('q8_0', 4386247616, 7917248,
        'ba92ec86b04de33bef8589a540f7c0c6e6bd6e1a7eb6887e4ee0b0b9bb6c7845')
    assert source in native_model._SOURCES


def test_stock_q4_k_m_has_its_own_exact_pin_and_mixed_precisions():
    source = native_model._Q4_SOURCE
    assert source == native_model._Source('q4_k_m', 2693927648, 7917024,
        'fa5263b3944d712ddb6f2528cbaa27e2d3bc9c66deb5b3962f0c3ede5230aaa9',
        metadata_keys=49, tensor_types=(0, 12, 14))
    assert source in native_model._SOURCES


def test_mixed_source_keeps_raw_q4_blocks_and_upload_order(tmp_path, monkeypatch):
    tensors = [
        ('token_embd.weight', 256, 12, bytes(range(144))),
        ('norm.weight', 4, 0, struct.pack('<4f', 1., 2., 3., 4.)),
        ('mixed.weight', 256, 12, bytes(reversed(range(144)))),
        ('output.weight', 256, 14, bytes(range(210))),
    ]
    artifact, source = _fixture(tensors)
    monkeypatch.setattr(native_model, '_SOURCES', (source,))
    header, actual = native_model._checked_header(BytesIO(artifact))
    metadata, parsed = native_model._parse(header, actual)
    assert metadata == {'fixture': 'pinned'}
    assert [row[0] for row in parsed] == [tensors[-1][0]] + [row[0] for row in tensors[:-1]]
    expected = {name: (width, kind, blob) for name, width, kind, blob in tensors}
    for name, width, height, kind, offset, size in parsed:
        assert (width, height, kind, artifact[offset:offset + size]) == (
            expected[name][0], 1, expected[name][1], expected[name][2])
    model = native_model.NativeModel.__new__(native_model.NativeModel)
    model.path = tmp_path / 'source.gguf'
    model.path.write_bytes(artifact)
    model._source, model._tensors = source, parsed
    received = []
    model.upload(lambda *row: received.append(row))
    assert {name: (width, kind, blob) for name, width, height, kind, blob in received} == expected


@pytest.mark.parametrize('change', ['truncated', 'oversized', 'header'])
def test_unknown_size_or_header_is_rejected(monkeypatch, change):
    artifact, source = _fixture([('output.weight', 32, 2, bytes(18))])
    monkeypatch.setattr(native_model, '_SOURCES', (source,))
    if change == 'truncated':
        artifact = artifact[:-1]
    elif change == 'oversized':
        artifact += b'\0'
    else:
        artifact = b'BAD!' + artifact[4:]
    with pytest.raises(ValueError, match='supported|Unsupported'):
        native_model._checked_header(BytesIO(artifact))


def test_header_hash_selects_correct_manifest_when_sizes_match(monkeypatch):
    artifact, source = _fixture([('output.weight', 32, 2, bytes(18))])
    wrong = replace(source, format='q8_0', header_sha256='0' * 64)
    monkeypatch.setattr(native_model, '_SOURCES', (wrong, source))
    assert native_model._checked_header(BytesIO(artifact))[1] == source


def test_upload_rejects_replacement_by_other_approved_source(tmp_path, monkeypatch):
    first, source = _fixture([('output.weight', 32, 2, bytes(18))])
    second, other = _fixture([('change.weight', 32, 2, bytes(18))])
    monkeypatch.setattr(native_model, '_SOURCES', (source, other))
    model = native_model.NativeModel.__new__(native_model.NativeModel)
    model.path = tmp_path / 'source.gguf'
    model._source = source
    model._tensors = native_model._parse(first[:source.header_bytes], source)[1]
    model.path.write_bytes(second)
    with pytest.raises(ValueError, match='source changed'):
        model.upload(lambda *row: pytest.fail('Source changed before any upload'))


@pytest.mark.parametrize('width,kind,blob', [(31, 2, bytes(18)), (32, 12, bytes(18)), (0, 0, b'')])
def test_directory_rejects_unsupported_quantization_or_shape(width, kind, blob):
    artifact, source = _fixture([('output.weight', width, kind, blob)])
    with pytest.raises(ValueError, match='Invalid native Dory tensor'):
        native_model._parse(artifact[:source.header_bytes], source)


@pytest.mark.parametrize('offsets', [[0, 0], [0, 1], [0, 128]])
def test_directory_rejects_overlap_alignment_and_out_of_bounds(offsets):
    artifact, source = _fixture([('one.weight', 32, 2, bytes(18)),
                                 ('two.weight', 32, 2, bytes(18))], offsets=offsets)
    with pytest.raises(ValueError, match='Overlapping|Invalid native Dory tensor'):
        native_model._parse(artifact[:source.header_bytes], source)


def test_directory_rejects_duplicate_tensors_and_wrong_pinned_counts():
    artifact, source = _fixture([('one.weight', 32, 2, bytes(18)),
                                 ('one.weight', 32, 2, bytes(18))])
    with pytest.raises(ValueError, match='Invalid native Dory tensor'):
        native_model._parse(artifact[:source.header_bytes], source)
    with pytest.raises(ValueError, match='Invalid Dory GGUF directory'):
        native_model._parse(artifact[:source.header_bytes], replace(source, metadata_keys=2))


def test_q8_manifest_does_not_accept_q4_tensors():
    artifact, source = _fixture([('output.weight', 32, 2, bytes(18))], source_format='q8_0')
    with pytest.raises(ValueError, match='Invalid native Dory tensor'):
        native_model._parse(artifact[:source.header_bytes], replace(source, tensor_types=(0, 8)))
