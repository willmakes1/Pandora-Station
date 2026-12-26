"""Offline, explicitly pinned Dory 2.0 GGUF reader and Tekken tokenizer."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import struct

from tokenizers import Regex, Tokenizer, models, pre_tokenizers


# The native kernels target exactly this layout. Pin the complete metadata,
# template, vocabulary and tensor directory before interpreting any offsets.
# This is a compatibility check. The model cache owns full artifact checksums.
_FILE_BYTES = 4_386_247_616
_HEADER_BYTES = 7_917_248
_HEADER_SHA256 = "ba92ec86b04de33bef8589a540f7c0c6e6bd6e1a7eb6887e4ee0b0b9bb6c7845"


@dataclass(frozen=True)
class _Source:
    format: str
    file_bytes: int
    header_bytes: int
    header_sha256: str
    tensors: int = 774
    metadata_keys: int = 53
    tensor_types: tuple[int, ...] = (0, 8)


_Q8_SOURCE = _Source("q8_0", _FILE_BYTES, _HEADER_BYTES, _HEADER_SHA256)
# Stock NVIDIA weights quantized by ai-laboratories/Dory2.0-4B-GGUF,
# revision 9986f32e06d8a681d2ae16dd700e5a9b1ed42bf7. The cache pins the
# complete file checksum; this independently pins tokenizer and tensor layout.
_Q4_SOURCE = _Source("q4_k_m", 2_693_927_648, 7_917_024,
    "fa5263b3944d712ddb6f2528cbaa27e2d3bc9c66deb5b3962f0c3ede5230aaa9",
    metadata_keys=49, tensor_types=(0, 12, 14))
_SOURCES = (_Q8_SOURCE, _Q4_SOURCE)

_TEKKEN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _checked_header(stream):
    size = stream.seek(0, 2)
    candidates = [source for source in _SOURCES if source.file_bytes == size]
    if not candidates:
        raise ValueError("Expected a complete supported NVIDIA Dory 2.0 4B GGUF")
    for source in candidates:
        stream.seek(0)
        header = stream.read(source.header_bytes)
        if sha256(header).hexdigest() == source.header_sha256:
            return header, source
    raise ValueError("Unsupported Dory GGUF metadata, tokenizer or tensor layout")


def _parse(header, source=_Q8_SOURCE):
    data = BytesIO(header)

    def u32():
        return struct.unpack("<I", data.read(4))[0]

    def u64():
        return struct.unpack("<Q", data.read(8))[0]

    def string():
        return data.read(u64()).decode("utf-8")

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            item, length = u32(), u64()
            if item == 8:
                return [string() for _ in range(length)]
            if item == 5:
                return struct.unpack(f"<{length}i", data.read(4 * length))
        if kind == 4:
            return u32()
        if kind == 6:
            return struct.unpack("<f", data.read(4))[0]
        if kind == 7:
            return bool(data.read(1)[0])
        raise ValueError("Unsupported GGUF metadata type")

    magic, version, count, keys = struct.unpack("<4sIQQ", data.read(24))
    if (magic, version, count, keys) != (b"GGUF", 3, source.tensors, source.metadata_keys):
        raise ValueError("Invalid Dory GGUF directory")
    metadata = {string(): value(u32()) for _ in range(keys)}
    tensors, names, spans = [], set(), []
    for _ in range(count):
        name, ndim = string(), u32()
        if ndim not in (1, 2):
            raise ValueError(f"Invalid native Dory tensor {name}")
        x, y = u64(), u64() if ndim == 2 else 1
        kind, relative = u32(), u64()
        block, block_bytes = {0: (1, 4), 2: (32, 18), 8: (32, 34),
                              12: (256, 144), 14: (256, 210)}.get(kind, (0, 0))
        if (kind not in source.tensor_types or not block or x < 1 or y < 1 or
                x % block or name in names or relative % 32):
            raise ValueError(f"Invalid native Dory tensor {name}")
        size = x * y // block * block_bytes
        offset = source.header_bytes + relative
        if offset + size > source.file_bytes:
            raise ValueError(f"Invalid native Dory tensor {name}")
        names.add(name)
        spans.append((offset, offset + size))
        tensors.append((name, x, y, kind, offset, size))
    if data.tell() > source.header_bytes:
        raise ValueError("Invalid Dory GGUF directory size")
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Overlapping native Dory tensors")
    # Stage the largest projection while GPU memory is still available.
    tensors.sort(key=lambda tensor: tensor[0] != "output.weight")
    return metadata, tensors


class NativeModel:
    def __init__(self, model_path: Path):
        self.path = Path(model_path)
        with self.path.open("rb") as stream:
            header, self._source = _checked_header(stream)
            md, self._tensors = _parse(header, self._source)
        self.source_format = self._source.format
        self.template_source = md["tokenizer.chat_template"]
        self.special_ids = {"eos": md["tokenizer.ggml.eos_token_id"]}
        words = md["tokenizer.ggml.tokens"]
        kinds = md["tokenizer.ggml.token_type"]
        self.tokens = range(len(words))
        vocab = {word: i for i, word in enumerate(words)}
        merges = [tuple(pair.split(" ")) for pair in md["tokenizer.ggml.merges"]]
        self._bpe = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True))
        self._bpe.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_TEKKEN), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        # Tekken stores its single-byte vocabulary in byte order after the
        # 1,000 reserved tokens. Keep partial UTF-8 sequences as raw bytes.
        byte = {s: i for i, s in enumerate(words[1000:1256])}
        self._pieces = [
            bytes(byte[c] for c in s) if k == 1 else s.encode("utf-8")
            for s, k in zip(words, kinds)
        ]
        self.control_tokens = [s for s, k in zip(words, kinds) if k == 3]
        # User-defined tokens (think/tool tags) match even in plain text.
        self._special = {s: vocab[s] for s, k in zip(words, kinds) if k in (3, 4)}
        self._patterns = [
            re.compile("|".join(re.escape(s) for s in self._special
                                if controls or kinds[vocab[s]] == 4))
            for controls in (False, True)
        ]

    def upload(self, callback):
        """Upload one tensor at a time. The callback must consume data synchronously."""
        with self.path.open("rb") as stream:
            _, source = _checked_header(stream)
            if source != self._source:
                raise ValueError("Dory GGUF source changed before upload")
            for name, x, y, kind, offset, size in self._tensors:
                stream.seek(offset)
                blob = stream.read(size)
                if len(blob) != size:
                    raise ValueError(f"Truncated Dory tensor {name}")
                callback(name, x, y, kind, blob)
                del blob

    def token_bytes(self, token):
        if token not in self.tokens:
            raise ValueError("Invalid Dory token")
        return self._pieces[token]

    def _encode(self, text, special):
        start, ids = 0, []
        for match in self._patterns[bool(special)].finditer(text):
            if match.start() != start:
                ids.extend(self._bpe.encode(text[start:match.start()], add_special_tokens=False).ids)
            ids.append(self._special[match.group()])
            start = match.end()
        if start < len(text):
            ids.extend(self._bpe.encode(text[start:], add_special_tokens=False).ids)
        return ids

    def encode(self, text, parse_special=False, plain=()):
        start, ids = 0, []
        for left, right in plain:
            ids.extend(self._encode(text[start:left], parse_special))
            ids.extend(self._encode(text[left:right], False))
            start = right
        ids.extend(self._encode(text[start:], parse_special))
        return ids

    def decode(self, ids):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors="replace")
