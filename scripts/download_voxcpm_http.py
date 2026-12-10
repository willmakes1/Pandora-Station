"""Explicit, resumable acquisition of a pinned VoxCPM2 snapshot using stdlib HTTP.

Run this only as an installation command, never from an inference worker. Stop
other downloads of this model first. Cached complete files are verified locally
and reused without any HTTP request. Every range is bounded; no request streams
the entire 4.58GB model in one response. Only verified assets are published and
registered. Existing Hugging Face blobs/snapshots are read-only sources.

Example:
    python scripts/download_voxcpm_http.py --workers 4 --chunk-mib 16

The manifest below was checked against the authoritative HF revision API:
https://huggingface.co/api/models/openbmb/VoxCPM2/revision/32279effe8c19989596f05d353d1447f51d9e915?blobs=true
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pandora.cache import CacheMissing, ModelCache
from pandora.config import read_json

REPO = "openbmb/VoxCPM2"
REVISION = "32279effe8c19989596f05d353d1447f51d9e915"
REPO_DIRECTORY = "models--openbmb--VoxCPM2"


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    digest: str
    algorithm: str  # sha256 for LFS, git-blob-sha1 for small repository files


ASSETS = (
    Asset(".gitattributes", 1519, "a6344aac8c09253b3b630fb776ae94478aa0275b", "git-blob-sha1"),
    Asset("README.md", 7939, "14573f986536306e3d9d65f988a3fc4b863b895c", "git-blob-sha1"),
    Asset("config.json", 4336, "792f1c223ed607f9e508c0a0deb15dd9532483be", "git-blob-sha1"),
    Asset("special_tokens_map.json", 1632, "8619dda6f3eb6d60d0a1bb274820054e46f41699", "git-blob-sha1"),
    Asset("tokenization_voxcpm2.py", 2895, "e7d768677298d058fa6ef8b160e3ca4430997fad", "git-blob-sha1"),
    Asset("tokenizer.json", 3676772, "41a5c2a8dba4058dd1ad73fb898abf5e4f64f0f9", "git-blob-sha1"),
    Asset("tokenizer_config.json", 5059, "fecf4cdae73b57053cac2ad34c67febbe4e4f08b", "git-blob-sha1"),
    Asset("audiovae.pth", 376951122, "94b5d51e107e0507d4acc976cfdadb64edd6fd06d1f751dadbf2fd1594274bf1", "sha256"),
    Asset("model.safetensors", 4580080592, "f7f964cfa9da23653baec6e6f7750719977ad944ed9f95fe52fe3a620506891d", "sha256"),
)


def log(message: str) -> None:
    print(message, flush=True)


def verified(path: Path, asset: Asset) -> bool:
    try:
        if not path.is_file() or path.stat().st_size != asset.size:
            return False
        digest = hashlib.sha256() if asset.algorithm == "sha256" else hashlib.sha1()
        if asset.algorithm == "git-blob-sha1":
            digest.update(f"blob {asset.size}\0".encode("ascii"))
        with path.open("rb") as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
        return digest.hexdigest() == asset.digest
    except OSError:
        return False


def verify_snapshot(path: Path) -> bool:
    return all(verified(path / asset.name, asset) for asset in ASSETS)


def sources(cache: ModelCache):
    """Only inspect this pinned revision and its corresponding content blobs."""
    for hub in (cache.root / "hub", Path(cache.shared_hub)):
        repo = hub / REPO_DIRECTORY
        if not repo.exists() and hub.is_dir():
            repo = next((p for p in hub.iterdir() if p.name.lower() == REPO_DIRECTORY.lower()), repo)
        yield repo


def verify_remote_metadata(timeout: float) -> None:
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    request = Request(url, headers={"User-Agent": "Pandora-Explicit-Model-Acquisition/1.0"})
    with urlopen(request, timeout=timeout) as response:
        metadata = json.load(response)
    if metadata.get("sha") != REVISION:
        raise RuntimeError("Hugging Face metadata did not return the pinned revision.")
    entries = {item["rfilename"]: item for item in metadata.get("siblings", [])}
    for asset in ASSETS:
        entry = entries.get(asset.name, {})
        checksum = entry.get("lfs", {}).get("sha256") if asset.algorithm == "sha256" else entry.get("blobId")
        if entry.get("size") != asset.size or checksum != asset.digest:
            raise RuntimeError(f"Authoritative metadata differs from the pinned manifest for {asset.name}; refusing acquisition.")
    log("Pinned revision and all asset sizes/checksums confirmed by Hugging Face metadata.")


def fetch_range(asset: Asset, start: int, end: int, timeout: float, retries: int) -> bytes:
    """A bounded exact HTTP range, retried independently before any disk append."""
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{quote(asset.name)}?download=true"
    for attempt in range(retries):
        try:
            request = Request(url, headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                "User-Agent": "Pandora-Explicit-Model-Acquisition/1.0",
            })
            with urlopen(request, timeout=timeout) as response:
                if not response.geturl().startswith("https://"):
                    raise RuntimeError("Model download redirected away from HTTPS.")
                expected = end - start + 1
                if response.status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or tuple(map(int, match.groups())) != (start, end, asset.size):
                        raise RuntimeError(f"Unexpected Content-Range for {asset.name}: {response.headers.get('Content-Range')!r}")
                elif not (response.status == 200 and start == 0 and end == asset.size - 1):
                    raise RuntimeError(f"Server ignored bounded Range request for {asset.name} ({response.status}).")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != expected:
                    raise RuntimeError(f"Incorrect range length for {asset.name}.")
                chunks = []
                remaining = expected
                while remaining:
                    block = response.read(min(1024 * 1024, remaining))
                    if not block:
                        raise OSError(f"Truncated HTTP range for {asset.name}: {remaining} bytes missing.")
                    chunks.append(block)
                    remaining -= len(block)
                return b"".join(chunks)
        except (HTTPError, URLError, OSError, TimeoutError, RuntimeError, ValueError) as exc:
            if attempt + 1 == retries:
                raise RuntimeError(f"Range {start}-{end} failed for {asset.name} after {retries} attempts: {exc}") from exc
            log(f"Retry {attempt + 1}/{retries - 1}: {asset.name} bytes {start}-{end}: {type(exc).__name__}")
            time.sleep(min(2 ** attempt, 5))
    raise AssertionError("unreachable")


def quarantine(path: Path) -> None:
    """Preserve a failed owned partial instead of deleting or overwriting it."""
    if path.exists():
        destination = path.with_name(path.name + f".rejected-{time.time_ns()}")
        path.rename(destination)
        log(f"Preserved unverified partial: {destination.name}")


def seed_partial(partial: Path, asset: Asset, repos: list[Path]) -> None:
    if asset.algorithm != "sha256" or partial.exists():
        return
    candidates = [p for repo in repos for p in (repo / "blobs").glob(asset.digest + "*.incomplete")
                  if p.is_file() and 0 < p.stat().st_size < asset.size]
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    if not candidates:
        return
    source = candidates[0]
    before = source.stat()
    log(f"Copying possible resumable prefix ({before.st_size:,} bytes) from {source.name}; final SHA256 is still mandatory.")
    shutil.copyfile(source, partial)
    after = source.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        quarantine(partial)
        raise RuntimeError("The source partial changed during copying. Stop the other model downloader before retrying.")


def download_asset(destination: Path, asset: Asset, repos: list[Path], args) -> None:
    target = destination / asset.name
    if target.exists():
        if verified(target, asset):
            log(f"Verified existing {asset.name}; preserving it.")
            return
        raise RuntimeError(f"Existing destination does not match the pinned checksum; preserved unchanged: {target}")
    partial = target.with_name(target.name + ".http.part")
    state_path = partial.with_name(partial.name + ".json")
    expected_state = {"repo": REPO, "revision": REVISION, "name": asset.name, "size": asset.size, "digest": asset.digest, "algorithm": asset.algorithm}
    if partial.exists() and (not state_path.is_file() or read_json(state_path, {}) != expected_state):
        raise RuntimeError(f"Unrecognized partial preserved without modification: {partial}")
    state_path.write_text(json.dumps(expected_state, indent=2), encoding="utf-8")
    if not args.no_seed:
        seed_partial(partial, asset, repos)
    for integrity_attempt in range(2):
        if partial.exists() and partial.stat().st_size > asset.size:
            quarantine(partial)
        offset = partial.stat().st_size if partial.exists() else 0
        started = time.monotonic()
        initial = offset
        log(f"Downloading {asset.name}: {offset:,}/{asset.size:,} bytes, {args.workers} bounded HTTP workers.")
        chunk_bytes = args.chunk_mib * 1024 * 1024
        # Fetch up to workers ranges concurrently but append strictly in byte order.
        # At most workers * chunk_bytes payload bytes are buffered in memory.
        with ThreadPoolExecutor(max_workers=args.workers) as pool, partial.open("ab", buffering=0) as output:
            pending = deque()
            next_offset = offset
            def submit():
                nonlocal next_offset
                if next_offset < asset.size:
                    start = next_offset
                    end = min(asset.size - 1, start + chunk_bytes - 1)
                    pending.append((start, pool.submit(fetch_range, asset, start, end, args.timeout, args.retries)))
                    next_offset = end + 1
            for _ in range(args.workers):
                submit()
            try:
                while pending:
                    start, future = pending.popleft()
                    payload = future.result()
                    if output.tell() != start:
                        raise RuntimeError("Partial-file position changed unexpectedly; refusing to append.")
                    output.write(payload)
                    os.fsync(output.fileno())
                    offset += len(payload)
                    elapsed = max(0.001, time.monotonic() - started)
                    rate = (offset - initial) / elapsed / 1024 / 1024
                    log(f"{asset.name}: {offset:,}/{asset.size:,} ({offset / asset.size:.1%}) · {rate:.2f} MiB/s")
                    submit()
            except BaseException:
                for _, future in pending:
                    future.cancel()
                raise
        log(f"Verifying {asset.algorithm}: {asset.name}")
        if verified(partial, asset):
            # Never replace a destination that appeared while acquisition ran.
            if target.exists():
                if verified(target, asset):
                    log(f"A valid {asset.name} appeared during download; preserving it and the partial.")
                    return
                raise RuntimeError(f"Destination appeared during download; preserved unchanged: {target}")
            partial.rename(target)
            log(f"Verified and published {asset.name}.")
            return
        quarantine(partial)
        if integrity_attempt == 0:
            log(f"Checksum mismatch for {asset.name}; retrying from byte zero without reusing a prefix.")
    raise RuntimeError(f"Checksum verification failed twice for {asset.name}; no model registered.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "user_data" / "models")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=4)
    parser.add_argument("--chunk-mib", type=int, choices=range(1, 33), default=16)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--retries", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--no-seed", action="store_true", help="Do not copy candidate prefixes from old HF incomplete files.")
    parser.add_argument("--verify-only", action="store_true", help="Inspect local files only; never contact Hugging Face.")
    args = parser.parse_args(argv)
    if not 0 < args.timeout <= 300:
        parser.error("--timeout must be between 0 and 300 seconds")
    cache = ModelCache(args.cache_root)
    destination = cache.root / "http" / REPO_DIRECTORY / "snapshots" / REVISION
    entries = read_json(cache.manifest, {})
    try:
        existing = cache.resolve("voxcpm2")
    except CacheMissing:
        existing = None
    if existing is not None and verify_snapshot(existing):
        cache.register("voxcpm2", existing)
        log(f"Verified complete local VoxCPM2: {existing}. No network request made.")
        return 0
    if entries.get("voxcpm2"):
        raise RuntimeError("A VoxCPM2 cache is already registered but does not match this complete pinned snapshot. It was preserved; this fallback will not replace a registered model.")
    if verify_snapshot(destination):
        cache.register("voxcpm2", destination)
        log(f"Verified complete local VoxCPM2: {destination}. No network request made.")
        return 0
    repos = list(sources(cache))
    destination.mkdir(parents=True, exist_ok=True)
    # Reuse verified existing complete files before deciding whether HTTP is needed.
    for asset in ASSETS:
        target = destination / asset.name
        if target.exists():
            if not verified(target, asset):
                raise RuntimeError(f"Invalid destination file preserved unchanged: {target}")
            continue
        for repo in repos:
            candidates = (repo / "snapshots" / REVISION / asset.name, repo / "blobs" / asset.digest)
            source = next((p for p in candidates if verified(p, asset)), None)
            if source is not None:
                temporary = target.with_name(target.name + ".copying")
                if temporary.exists():
                    raise RuntimeError(f"Interrupted copy preserved: {temporary}; inspect before retrying.")
                shutil.copyfile(source, temporary)
                if not verified(temporary, asset):
                    raise RuntimeError(f"Cached source changed while copying: {source}")
                if target.exists():
                    raise RuntimeError(f"Destination appeared during copy; preserved: {target}")
                temporary.rename(target)
                log(f"Reused verified cached file: {asset.name}")
                break
    if verify_snapshot(destination):
        cache.register("voxcpm2", destination)
        log("All files were already cached; verified and registered without HTTP.")
        return 0
    if args.verify_only:
        missing = [a.name for a in ASSETS if not verified(destination / a.name, a)]
        raise RuntimeError("Incomplete local snapshot (no HTTP attempted): " + ", ".join(missing))
    verify_remote_metadata(args.timeout)
    for asset in ASSETS:
        download_asset(destination, asset, repos, args)
    if not verify_snapshot(destination):
        raise RuntimeError("Final snapshot verification failed; no model registered.")
    cache.register("voxcpm2", destination)
    log(f"READY: verified local VoxCPM2 registered at {destination}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Stopped. Verified files and resumable partials were preserved.")
        raise SystemExit(130)
    except Exception as exc:
        log(f"ERROR: {exc}")
        raise SystemExit(1)
