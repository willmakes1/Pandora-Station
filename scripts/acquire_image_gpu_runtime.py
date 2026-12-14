"""Cache an official, pinned GPU image runtime without running its binaries.

Completed caches are verified entirely locally. Changed files are preserved and
rejected. CPU installation and model profiles are never modified by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pandora.config import SHARED_DATA, DATA, atomic_json

RELEASE = "master-1053-5a1ba5d"
COMMIT = "5a1ba5d895bec4e07deab80d6d791721cd59d9c2"
RELEASE_URL = f"https://github.com/leejet/stable-diffusion.cpp/releases/tag/{RELEASE}"
API_URL = f"https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/tags/{RELEASE}"
SOURCE_URL = f"https://github.com/leejet/stable-diffusion.cpp/blob/{COMMIT}"
ARCHIVES = {
    "vulkan": [
        {"name": "sd-master-5a1ba5d-bin-win-vulkan-x64.zip", "size_bytes": 29874869,
         "sha256": "a6d83fd98f716de5f0845b1b00cfbd01211f1e89a7fc2b8285516c48537c5b46"},
    ],
    "cuda": [
        {"name": "sd-master-5a1ba5d-bin-win-cuda12-x64.zip", "size_bytes": 363293031,
         "sha256": "971e2925d98ca3176686108e7e19f1d883a269d9becb6aae28ff03837d1b1a63"},
        {"name": "cudart-sd-bin-win-cu12-x64.zip", "size_bytes": 563452046,
         "sha256": "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d"},
    ],
}


def runtime_folder(backend: str) -> Path:
    if backend not in ARCHIVES:
        raise ValueError("Choose vulkan or cuda.")
    return SHARED_DATA / "runtime" / ("image-vulkan" if backend == "vulkan" else "image-cuda12")


def runtime_manifest_path(backend: str) -> Path:
    return runtime_folder(backend) / "profile.json"


def _sha_stream(stream) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return _sha_stream(stream)


def _record(path: Path, digest: str) -> dict:
    info = path.stat()
    return {"path": str(path.resolve()), "sha256": digest,
            "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def _verify_archive(path: Path, expected: dict) -> None:
    if path.stat().st_size != expected["size_bytes"] or _sha(path) != expected["sha256"]:
        raise RuntimeError(f"Preserving changed runtime archive: {path}")


def _acquire_archive(folder: Path, expected: dict, *, verify_only: bool) -> Path:
    archive = folder / expected["name"]
    if archive.exists():
        _verify_archive(archive, expected)
        print(f"Verified cached {archive.name}; no network.", flush=True)
        return archive
    if verify_only:
        raise RuntimeError(f"Pinned runtime archive is missing: {archive}")
    folder.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == expected["size_bytes"]:
        _verify_archive(partial, expected)
        partial.rename(archive)
        return archive
    if offset > expected["size_bytes"]:
        raise RuntimeError(f"Preserving oversized partial download: {partial}")
    url = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{expected['name']}"
    headers = {"User-Agent": "Pandora-local-runtime-setup", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    print(f"Downloading pinned {expected['name']} ({expected['size_bytes']} bytes).", flush=True)
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if offset and response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise RuntimeError("Runtime archive resume returned an unexpected byte range.")
            mode = "ab"
        else:
            mode, offset = "wb", 0
        with partial.open(mode) as output:
            while chunk := response.read(1024 * 1024):
                offset += len(chunk)
                if offset > expected["size_bytes"]:
                    raise RuntimeError("Runtime download exceeds its pinned size.")
                output.write(chunk)
    _verify_archive(partial, expected)
    partial.rename(archive)
    return archive


def _member_target(folder: Path, member: zipfile.ZipInfo) -> Path:
    name = member.filename.replace("\\", "/")
    relative = PurePosixPath(name)
    if (relative.is_absolute() or ".." in relative.parts or ":" in name
            or stat.S_ISLNK(member.external_attr >> 16)):
        raise RuntimeError(f"Invalid runtime archive member: {member.filename}")
    target = (folder / Path(*relative.parts)).resolve()
    if not target.is_relative_to(folder.resolve()):
        raise RuntimeError("Runtime archive member escapes its installation folder.")
    return target


def _unpack_verified(archive: Path, folder: Path, *, verify_only: bool) -> dict:
    """Bind each executable/DLL to bytes inside the hash-pinned ZIP."""
    records, names = {}, set()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            target = _member_target(folder, member)
            key = str(target.relative_to(folder.resolve())).replace("\\", "/")
            if key.casefold() in names:
                raise RuntimeError("Duplicate runtime archive member.")
            names.add(key.casefold())
            if member.is_dir():
                continue
            with bundle.open(member) as source:
                digest = _sha_stream(source)
            if target.exists():
                if target.stat().st_size != member.file_size or _sha(target) != digest:
                    raise RuntimeError(f"Preserving changed cached runtime file: {target}")
            elif verify_only:
                raise RuntimeError(f"Cached runtime file is missing: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + ".extract.part")
                with bundle.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                if _sha(temporary) != digest:
                    raise RuntimeError(f"Extracted runtime file checksum changed: {target}")
                temporary.rename(target)
            records[key] = _record(target, digest)
    return records


def acquire(backend: str, *, verify_only: bool = False) -> dict:
    folder = runtime_folder(backend).resolve()
    manifest = folder / "profile.json"
    # A registered cache is never repaired or downloaded implicitly.
    existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    if verify_only and existing is None:
        raise RuntimeError(f"Runtime manifest is missing: {manifest}")
    local_only = verify_only or existing is not None
    archives, artifacts = [], {}
    for expected in ARCHIVES[backend]:
        archive = _acquire_archive(folder / "archives", expected, verify_only=local_only)
        archives.append({"name": expected["name"], **_record(archive, expected["sha256"])})
        unpacked = _unpack_verified(archive, folder / "bin", verify_only=local_only)
        if artifacts.keys() & unpacked.keys():
            raise RuntimeError("Pinned runtime archives contain colliding files.")
        artifacts.update(unpacked)
    files = {}
    for role, name in (("server", "sd-server.exe"), ("cli", "sd-cli.exe")):
        matches = [item for path, item in artifacts.items() if PurePosixPath(path).name == name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one pinned {name}.")
        files[role] = matches[0]
    device = "vulkan0" if backend == "vulkan" else "cuda0"
    profile = {
        "schema_version": 1, "id": f"sdcpp-{RELEASE}-{backend}", "release": RELEASE,
        "commit": COMMIT, "backend": backend, "device": device, "files": files,
        "artifacts": artifacts, "archives": archives,
        "hardware_validated": False, "inference_validated": False,
        "capabilities": {"per_module_backends": True, "cpu_parameter_storage": True,
                         "disk_parameter_storage": True, "automatic_segmented_compute": True,
                         "max_vram_gib": True, "max_vram_is_hard_physical_cap": False,
                         "flash_attention_modes": ["off", "on", "auto"],
                         "direct_convolution_modes": ["off", "on", "auto"],
                         "sage_attention_minimum_cuda_compute_capability": 8.0 if backend == "cuda" else None},
        "suggested_diffusion_only_args": ["--backend", f"diffusion={device},te=cpu,vae=cpu",
                                          "--params-backend", "cpu", "--max-vram", f"{device}=4",
                                          "--flash-attn", "auto", "--conv-direct", "auto"],
        "sources": [RELEASE_URL, API_URL, f"{SOURCE_URL}/docs/backend.md",
                    f"{SOURCE_URL}/docs/performance.md", f"{SOURCE_URL}/.github/workflows/build.yml"],
        "limitations": ["Acquisition does not execute any binary or establish driver/model compatibility.",
                        "Managed VRAM budgets exclude driver and other unmanaged allocations.",
                        "GPU inference needs free workspace in addition to staged weights; CPU parameter storage does not eliminate VRAM use."]}
    if existing is not None:
        for key in ("schema_version", "id", "release", "commit", "backend", "device"):
            if existing.get(key) != profile[key]:
                raise RuntimeError("Cached runtime manifest identity changed.")
        if len(existing.get("archives", [])) != len(archives):
            raise RuntimeError("Cached runtime manifest archive list changed.")
        for actual, expected in zip(existing["archives"], archives):
            if any(actual.get(field) != expected[field] for field in ("name", "path", "sha256", "size_bytes")):
                raise RuntimeError("Cached runtime manifest archive identity changed.")
        for key in ("files", "artifacts"):
            if set(existing.get(key, {})) != set(profile[key]):
                raise RuntimeError("Cached runtime manifest file list changed.")
            for name, item in profile[key].items():
                if any(existing[key][name].get(field) != item[field] for field in ("path", "sha256", "size_bytes")):
                    raise RuntimeError("Cached runtime manifest file identity changed.")
        return existing
    atomic_json(manifest, profile)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=tuple(ARCHIVES), default="vulkan")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    profile = acquire(args.backend, verify_only=args.verify_only)
    print(json.dumps({"ready": True, "backend": args.backend,
                      "manifest": str(runtime_manifest_path(args.backend)),
                      "server": profile["files"]["server"]["path"],
                      "inference_validated": profile["inference_validated"]}), flush=True)


if __name__ == "__main__":
    main()
