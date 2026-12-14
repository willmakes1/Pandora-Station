"""Explicit first setup of local FLUX.2 Klein Q4 and the CPU image runtime.

Existing verified files are reused without network access. Inference never calls
this script. The Qwen3 text encoder reuses this PC's existing read-only GGUF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pandora.config import SHARED_DATA, DATA, atomic_json
from scripts import download_voxcpm_http as http

BASE = SHARED_DATA / "models/image/flux2-klein-4b-q4"
RUNTIME = SHARED_DATA / "runtime/image-cpu"
RELEASE = "master-1053-5a1ba5d"
ARCHIVE = "sd-master-5a1ba5d-bin-win-cpu-x64.zip"
ARCHIVE_SHA = "583246569b26ec1cf63dbe006b1824565708efb4d4c7cf302221ac6b69c4f2bf"
ENCODER_SHA = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def record(path, digest=None):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "sha256": digest or sha(path),
            "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def model(repo, revision, asset, folder, args):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / asset.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not http.verified(target, asset):
            raise RuntimeError(f"Preserving unexpected cached file: {target}")
        http.log(f"Reusing verified local {asset.name}; no network.")
        return target
    http.REPO, http.REVISION, http.ASSETS = repo, revision, (asset,)
    shared = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--"))
    http.download_asset(folder, asset, [shared], args)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--no-seed", action="store_true")
    args = parser.parse_args()
    manifest = BASE / "profile.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for item in data["files"].values():
            if sha(item["path"]) != item["sha256"]:
                raise RuntimeError("Cached image profile changed; preserving files for inspection.")
        http.log("Verified complete cached image profile; no network.")
        return
    encoder = ROOT.parent / "MagicLeap_Vision/models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf"
    if not encoder.is_file() or sha(encoder) != ENCODER_SHA:
        raise RuntimeError("The expected cached Qwen3-4B text encoder is missing or changed.")
    diffusion = model("leejet/FLUX.2-klein-4B-GGUF", "3b1f5a9dc3abb32238b053aeb3d823c30afdacbd",
        http.Asset("flux-2-klein-4b-Q4_0.gguf", 2460378560,
                   "d1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4", "sha256"), BASE, args)
    vae = model("Comfy-Org/flux2-klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965",
        http.Asset("split_files/vae/flux2-vae.safetensors", 336211292,
                   "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3", "sha256"), BASE, args)
    RUNTIME.mkdir(parents=True, exist_ok=True)
    archive = RUNTIME / ARCHIVE
    if not archive.is_file():
        partial = archive.with_suffix(".zip.part")
        with urlopen(f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{ARCHIVE}", timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
        if sha(partial) != ARCHIVE_SHA:
            raise RuntimeError("Image runtime archive checksum differs from GitHub release.")
        partial.rename(archive)
    if sha(archive) != ARCHIVE_SHA:
        raise RuntimeError("Cached image runtime archive changed.")
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            destination = (RUNTIME / item.filename).resolve()
            if not destination.is_relative_to(RUNTIME.resolve()):
                raise RuntimeError("Runtime archive contains an invalid member path.")
        bundle.extractall(RUNTIME)
    servers = list(RUNTIME.rglob("sd-server.exe"))
    if len(servers) != 1:
        raise RuntimeError("Expected one local image server in the pinned release.")
    data = {"schema_version": 1, "id": "flux2-klein-4b-q4", "label": "FLUX.2 Klein 4B · Q4",
            "license": "Apache-2.0", "runtime_release": RELEASE, "cpu_only": True,
            "runtime_checker": "none", "neural_refusal_profile": None,
            "files": {"diffusion": record(diffusion), "vae": record(vae),
                      "encoder": record(encoder, ENCODER_SHA), "server": record(servers[0])},
            "sources": ["https://huggingface.co/black-forest-labs/FLUX.2-klein-4B",
                        "https://github.com/leejet/stable-diffusion.cpp/blob/5a1ba5d895bec4e07deab80d6d791721cd59d9c2/docs/flux2.md"]}
    atomic_json(manifest, data)
    http.log(f"Registered local image profile: {manifest}")


if __name__ == "__main__":
    main()
