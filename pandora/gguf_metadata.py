"""Read-only GGUF metadata inspection, F32 payload bounds, and file fingerprints.

Metadata-only inspection does not validate model tensor tables or model integrity.
Tensor inspection checks descriptor alignment and bounds for unquantized F32 data;
it never loads weights or claims to validate unsupported quantized tensor layouts.
"""
from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGML_TYPE_F32 = 0
DEFAULT_ALIGNMENT = 32


class GGUFError(ValueError):
    pass


class _Reader:
    def __init__(self, stream):
        self.f = stream
        self.size = stream.seek(0, 2)
        stream.seek(0)

    def unpack(self, fmt):
        n = struct.calcsize("<" + fmt)
        b = self.f.read(n)
        if len(b) != n:
            raise GGUFError("Truncated GGUF header.")
        return struct.unpack("<" + fmt, b)[0]

    def skip(self, count):
        if count < 0 or self.f.tell() + count > self.size:
            raise GGUFError("Invalid GGUF length.")
        self.f.seek(count, 1)

    def string(self, keep=True):
        count = self.unpack("Q")
        if count > self.size - self.f.tell():
            raise GGUFError("Invalid GGUF string length.")
        if not keep:
            self.skip(count)
            return None
        if count > 16 * 1024 * 1024:
            raise GGUFError("Unexpectedly large GGUF metadata string.")
        return self.f.read(count).decode("utf-8", errors="replace")

    def value(self, typ, keep=True, depth=0):
        if depth > 2:
            raise GGUFError("Unsupported nested GGUF metadata array.")
        if typ in FORMATS:
            value = self.unpack(FORMATS[typ])
            return value if keep else None
        if typ == 8:
            return self.string(keep)
        if typ == 9:
            element_type, count = self.unpack("I"), self.unpack("Q")
            if count > 20_000_000:
                raise GGUFError("Invalid GGUF array count.")
            if element_type not in FORMATS and element_type not in (8, 9):
                raise GGUFError(f"Unknown GGUF array element type {element_type}.")
            if keep and count > 256:
                keep = False
            if element_type in FORMATS and not keep:
                self.skip(struct.calcsize("<" + FORMATS[element_type]) * count)
                return None
            values = [] if keep else None
            for _ in range(count):
                v = self.value(element_type, keep, depth + 1)
                if keep:
                    values.append(v)
            return values
        raise GGUFError(f"Unknown GGUF metadata type {typ}.")


def inspect_gguf(path: Path, tensors: bool = False) -> dict:
    """Inspect metadata, optionally checking tensor descriptors and F32 byte ranges.

With ``tensors=False`` this deliberately stops before the tensor table. Neither
mode verifies numerical tensor contents or proves runtime model compatibility.
``tensor_payloads_checked`` is true only when every tensor was bounded as F32.
"""
    path = Path(path)
    with path.open("rb") as stream:
        reader = _Reader(stream)
        if stream.read(4) != b"GGUF":
            raise GGUFError("The selected file is not a little-endian GGUF file.")
        version = reader.unpack("I")
        if version not in (2, 3):
            raise GGUFError(f"Unsupported GGUF version {version}; use GGUF v2 or v3.")
        tensor_count, kv_count = reader.unpack("Q"), reader.unpack("Q")
        if tensor_count > 2_000_000 or kv_count > 200_000:
            raise GGUFError("Implausible GGUF header counts.")
        metadata = {}
        for _ in range(kv_count):
            key = reader.string()
            typ = reader.unpack("I")
            keep = key.startswith(("general.", "controlvector.", "glp.", "split.")) or key.endswith(
                (".block_count", ".embedding_length", ".context_length")
            )
            value = reader.value(typ, keep)
            if keep:
                metadata[key] = value
        tensor_info = []
        data_offset = None
        alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        payloads_checked = False
        if tensors:
            if type(alignment) is not int or alignment <= 0 or alignment % 8:
                raise GGUFError("Invalid GGUF alignment; expected a positive multiple of 8 bytes.")
            tensor_names = set()
            for _ in range(tensor_count):
                name = reader.string()
                if not name or name in tensor_names:
                    raise GGUFError("Empty or duplicate GGUF tensor name.")
                tensor_names.add(name)
                dimensions = reader.unpack("I")
                if not 1 <= dimensions <= 4:
                    raise GGUFError("Invalid GGUF tensor dimensions.")
                shape = [reader.unpack("Q") for _ in range(dimensions)]
                if any(dimension == 0 for dimension in shape):
                    raise GGUFError("GGUF tensor dimensions must be positive.")
                tensor_type, offset = reader.unpack("I"), reader.unpack("Q")
                tensor_info.append({"name": name, "shape": shape, "type": tensor_type, "offset": offset})
            # Tensor offsets are relative to the aligned start of tensor data,
            # not to byte zero or to the unpadded end of the descriptor table.
            table_end = stream.tell()
            data_offset = table_end + (-table_end % alignment)
            if tensor_info and data_offset >= reader.size:
                raise GGUFError("Truncated GGUF tensor data or missing alignment padding.")
            ranges = []
            for tensor in tensor_info:
                if tensor["offset"] % alignment:
                    raise GGUFError(f"Unaligned GGUF tensor offset: {tensor['name']}.")
                start = data_offset + tensor["offset"]
                if start >= reader.size:
                    raise GGUFError(f"GGUF tensor offset lies outside the file: {tensor['name']}.")
                tensor["data_offset"] = start
                tensor["nbytes"] = None
                if tensor["type"] == GGML_TYPE_F32:
                    nbytes = math.prod(tensor["shape"]) * 4
                    if nbytes > reader.size - start:
                        raise GGUFError(f"Truncated GGUF F32 tensor payload: {tensor['name']}.")
                    tensor["nbytes"] = nbytes
                    ranges.append((start, start + nbytes, tensor["name"]))
            previous_end = data_offset
            for start, end, name in sorted(ranges):
                if start < previous_end:
                    raise GGUFError(f"Overlapping GGUF F32 tensor payload: {name}.")
                previous_end = end
            payloads_checked = bool(tensor_info) and len(ranges) == len(tensor_info)
        architecture = metadata.get("general.architecture", "unknown")
        return {
            "path": str(path.resolve()), "size_bytes": reader.size, "version": version,
            "architecture": architecture, "metadata": metadata, "tensor_count": tensor_count,
            "block_count": metadata.get(f"{architecture}.block_count"),
            "embedding_length": metadata.get(f"{architecture}.embedding_length"),
            "tensors": tensor_info,
            "metadata_only": not tensors, "alignment": alignment, "data_offset": data_offset,
            "tensor_payloads_checked": payloads_checked,
        }


def sha256_file(path: Path, cancel=None, log=None) -> str:
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    total, last_bucket = 0, -1
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Fingerprinting cancelled.")
            digest.update(block)
            total += len(block)
            bucket = int(total / max(size, 1) * 10)
            if log and bucket != last_bucket:
                log(f"Fingerprinting {path.name}: {min(100, bucket * 10)}%")
                last_bucket = bucket
    return digest.hexdigest()


def model_identity(path: Path, cancel=None, log=None) -> dict:
    """Fingerprint one model file; metadata inspection is not tensor validation."""
    path = Path(path).resolve()
    before = path.stat()
    info = inspect_gguf(path)
    split_count = info["metadata"].get("split.count", 1)
    if type(split_count) is not int or split_count < 1:
        raise GGUFError("Invalid GGUF split.count metadata.")
    if split_count > 1:
        raise GGUFError(
            "Multi-shard GGUF models are not supported by this app's single-file provenance. "
            "Select a single-file GGUF model or a properly merged copy."
        )
    checksum = sha256_file(path, cancel, log)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise GGUFError("The model changed while its fingerprint was being calculated.")
    return {
        "sha256": checksum, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns,
        "architecture": info["architecture"], "block_count": info["block_count"],
        "embedding_length": info["embedding_length"], "name": info["metadata"].get("general.name", path.name),
    }
