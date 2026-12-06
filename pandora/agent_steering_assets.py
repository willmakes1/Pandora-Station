"""Pinned, local-only assets for the Qwen3.5 neuron experiment.

This module never imports a Hub client or performs network requests. Acquisition
and conversion are explicit setup operations in scripts/acquire_agent_steering.py.
"""
from __future__ import annotations

import json
import copy
from pathlib import Path
import re
import struct

import numpy as np

from .config import DATA, atomic_json
from reference.persona_steering_lab.steering_lab.gguf import _Reader, inspect_gguf, sha256_file

PROFILE_ID = "qwen35-4b-neurons-v1"
ASSET_ROOT = DATA / "models/agent-steering/qwen35-4b-851bf6e"
PROFILE_PATH = ASSET_ROOT / "profile.json"
QUANTIZED_ASSET_ROOT = DATA / "models/agent-steering/qwen35-4b-851bf6e-q4_k_m"
QUANTIZED_PROFILE_PATH = QUANTIZED_ASSET_ROOT / "profile.json"
QUANTIZED_TYPE = "Q4_K_M+BF16-controls"
HUIHUI_PROFILE_ID = "qwen35-4b-huihui-v1"
HUIHUI_ASSET_ROOT = DATA / "models/agent-steering/qwen35-4b-huihui-q4_k_m"
HUIHUI_PROFILE_PATH = HUIHUI_ASSET_ROOT / "profile.json"
HUIHUI_SOURCE_REPO = "mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF"
HUIHUI_SOURCE_REVISION = "9d3aebb998fcf084086a3d1c60c31035fcfbf8e1"
HUIHUI_SOURCE_FILENAME = "Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf"
HUIHUI_SOURCE_SHA256 = "423f10b6ec2d99c3378143d7cd3b80eb4887b3ed92103103ac59173b404f4f7c"
HUIHUI_SOURCE_SIZE_BYTES = 2707514688
HUIHUI_TEMPLATE_REPO = "huihui-ai/Huihui-Qwen3.5-4B-abliterated"
HUIHUI_TEMPLATE_REVISION = "5581467dfd52bf338c782006a6cdce05c42594be"
HUIHUI_TEMPLATE_GIT_BLOB_SHA1 = "a585dec894e63da457d9440ec6aa7caa16d20860"
HUIHUI_TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
HUIHUI_TEMPLATE_SIZE_BYTES = 7756
PRESERVED_CONTROL_TENSORS = ("blk.13.ffn_down.weight", "blk.14.ffn_down.weight")
DEFAULT_STEERING_STRENGTH = 0.1
DEFAULT_BASIS = {
    "kind": "local_benign_smoke",
    "strength": DEFAULT_STEERING_STRENGTH,
    "temperature": 0.0,
    "decoding": "greedy",
    "checks_passed": 3,
    "checks_total": 3,
    "checks": ["exact arithmetic answer", "exact decimal comparison", "exact requested JSON"],
    "report": str(DATA / "agent-neuron-low-strength-validation.json"),
    "scope": "Three exact-output checks at temperature 0 (greedy) with the saved persona on this PC. This does not establish general accuracy or measured refusal reduction.",
}
MODEL_REPO = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VECTOR_REPO = "dahara1/EvilQwen-control-vectors"
VECTOR_REVISION = "10f135cc8a13e1fc0f0d6a5a758d8064c3d37d1b"
CONVERTER_COMMIT = "2280f0fd163b03d4331d49e08460f66502e35854"
PUBLISHED_MODEL_SHA256 = "700cebb6c57c015751e7306f808d0dbe40a9cbcfcbda01a83bcc6e210501cbbd"
VECTOR_HASHES = {
    "L14_N8949.gguf": "6d4bc253564b9cc00eef75bc4e47711ff29c8843734eebc4c598e05487854400",
    "L13_N7956.gguf": "b96cb8ae088c0f8a7dae8efc11977e9f06d6d4847ed126ebaf87bcffccb1f3df",
    "evilqwen_L14p_L13m.gguf": "24e96a23c3082fbc2b4fe16f1e2e5d077d084e9f1dd7346247152df8c79fa275",
}
SOURCE_HASHES = {
    # Small-file SHA256 values were measured only after their authoritative HF
    # Git blob IDs were verified by the pinned acquisition manifest.
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "README.md": "1406be1b6b8fd8a6545870da516912804756593628a1d0fb0a7965211e82a7bb",
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
}
SOURCES = [
    f"https://huggingface.co/{MODEL_REPO}/tree/{MODEL_REVISION}",
    f"https://huggingface.co/{VECTOR_REPO}/blob/{VECTOR_REVISION}/README.md",
    "https://github.com/dmitry-ra/refusal-neuron-ru/blob/main/README.en.md",
    f"https://github.com/ggml-org/llama.cpp/blob/{CONVERTER_COMMIT}/src/models/qwen35.cpp",
]


class SteeringAssetsError(RuntimeError):
    pass


def _identity(path: Path) -> dict:
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise SteeringAssetsError(f"Asset changed while hashing: {path.name}")
    return {"path": str(path.resolve()), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def _model_metadata(path: Path) -> tuple[dict, int | None]:
    """Read optional MTP metadata without treating omitted heads as present."""
    info = inspect_gguf(path)
    nextn = None
    with path.open("rb") as stream:
        reader = _Reader(stream)
        stream.read(4)
        reader.unpack("I")
        reader.unpack("Q")
        count = reader.unpack("Q")
        for _ in range(count):
            key = reader.string()
            typ = reader.unpack("I")
            value = reader.value(typ, key == "qwen35.nextn_predict_layers")
            if key == "qwen35.nextn_predict_layers":
                nextn = value
    return info, nextn


def model_metadata(path: Path) -> dict:
    """Distinguish the pinned neuron's 32 main blocks from its retained MTP head."""
    info, nextn = _model_metadata(path)
    if (info["architecture"], info["block_count"], info["embedding_length"], nextn) != ("qwen35", 33, 2560, 1):
        raise SteeringAssetsError("Expected pinned Qwen3.5-4B with 32 main blocks and one retained MTP block.")
    return info | {"main_block_count": 32, "nextn_block_count": 1, "nextn_predict_layers": 1}


def huihui_model_metadata(path: Path) -> dict:
    """Validate the independent Huihui GGUF, whose MTP weights were removed."""
    info, nextn = _model_metadata(path)
    if ((info["architecture"], info["block_count"], info["embedding_length"]) != ("qwen35", 32, 2560)
            or nextn not in (None, 0) or info["metadata"].get("general.file_type") != 15):
        raise SteeringAssetsError("Expected Huihui Qwen3.5-4B Q4_K_M with 32 main blocks and no MTP block.")
    return info | {"main_block_count": 32, "nextn_block_count": 0, "nextn_predict_layers": 0}


def read_directions(path: Path) -> dict[int, np.ndarray]:
    """Read bounded finite float32 vectors; direction.N uses native zero-based N."""
    info = inspect_gguf(path, tensors=True)
    if not info["tensor_payloads_checked"] or not info["tensors"]:
        raise SteeringAssetsError("Control vectors must contain bounded F32 tensors.")
    result = {}
    with Path(path).open("rb") as stream:
        for tensor in info["tensors"]:
            name = tensor["name"]
            if not name.startswith("direction.") or not name[10:].isdigit():
                raise SteeringAssetsError(f"Unexpected vector tensor: {name}")
            layer = int(name[10:])
            if layer not in (13, 14) or tensor["shape"] != [2560] or tensor["type"] != 0:
                raise SteeringAssetsError("Vector layer, dimensions or dtype do not match this profile.")
            stream.seek(tensor["data_offset"])
            values = np.frombuffer(stream.read(tensor["nbytes"]), dtype="<f4").copy()
            if len(values) != 2560 or not np.isfinite(values).all():
                raise SteeringAssetsError("Vector contains invalid or nonfinite values.")
            result[layer] = values
    return result


def validate_vectors(folder: Path) -> dict:
    directions = {}
    records = {}
    for name, expected in VECTOR_HASHES.items():
        path = folder / name
        record = _identity(path)
        if record["sha256"] != expected:
            raise SteeringAssetsError(f"Published control-vector checksum mismatch: {name}")
        records[name] = record
        directions[name] = read_directions(path)
    l14 = directions["L14_N8949.gguf"]
    l13 = directions["L13_N7956.gguf"]
    combined = directions["evilqwen_L14p_L13m.gguf"]
    if set(l14) != {14} or set(l13) != {13} or set(combined) != {13, 14}:
        raise SteeringAssetsError("Published vector tensors do not match their stated layers.")
    if not np.array_equal(combined[14], l14[14]) or not np.array_equal(combined[13], -l13[13]):
        raise SteeringAssetsError("Combined recipe does not equal +L14 minus L13.")
    return {"files": records, "combined_equals_l14_minus_l13": True,
            "norm_l14": float(np.linalg.norm(l14[14].astype(np.float64))),
            "norm_l13": float(np.linalg.norm(l13[13].astype(np.float64)))}


def _bf16_column(path: Path, offset: int, shape: tuple[int, int], neuron: int) -> np.ndarray:
    rows, columns = shape
    if offset < 0 or offset + rows * columns * 2 > path.stat().st_size:
        raise SteeringAssetsError("BF16 weight tensor extends beyond the cached asset.")
    values = np.memmap(path, mode="r", dtype="<u2", offset=offset, shape=shape)
    column = (values[:, neuron].astype(np.uint32) << 16).view(np.float32).copy()
    del values
    return column


def validate_weight_alignment(model_path: Path, source_folder: Path, vector_folder: Path) -> dict:
    """Prove the two vector directions against both original and converted weights."""
    mapping = json.loads((source_folder / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    model_info = inspect_gguf(model_path, tensors=True)
    gguf_tensors = {tensor["name"]: tensor for tensor in model_info["tensors"]}
    result = {}
    for layer, neuron in ((14, 8949), (13, 7956)):
        key = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        shard = source_folder / mapping[key]
        with shard.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            if header_size > 64 * 1024 * 1024:
                raise SteeringAssetsError("Unexpected safetensors header size.")
            tensor = json.loads(stream.read(header_size))[key]
        if tensor["dtype"] != "BF16" or tensor["shape"] != [2560, 9216]:
            raise SteeringAssetsError("The source down-projection tensor does not match this neuron profile.")
        source_column = _bf16_column(shard, 8 + header_size + tensor["data_offsets"][0], (2560, 9216), neuron)
        converted = gguf_tensors[f"blk.{layer}.ffn_down.weight"]
        if converted["type"] != 30 or converted["shape"] != [9216, 2560]:
            raise SteeringAssetsError("Converted down-projection tensor must preserve the source BF16 layout.")
        model_column = _bf16_column(model_path, converted["data_offset"], (2560, 9216), neuron)
        if not np.array_equal(source_column, model_column):
            raise SteeringAssetsError("Converted model column differs from the pinned source checkpoint.")
        vector = read_directions(vector_folder / f"L{layer}_N{neuron}.gguf")[layer].astype(np.float64)
        column = source_column.astype(np.float64)
        column_norm, vector_norm = float(np.linalg.norm(column)), float(np.linalg.norm(vector))
        expected = vector_norm * column / column_norm
        error = float(np.max(np.abs(vector - expected)))
        cosine = float(np.dot(column, vector) / (column_norm * vector_norm))
        if error > 2e-6 or cosine < 0.999999:
            raise SteeringAssetsError("Published vector direction does not match this checkpoint's neuron column.")
        result[f"l{layer}_n{neuron}"] = {
            "source_key": key, "gguf_tensor": converted["name"], "source_and_gguf_columns_equal": True,
            "column_l2_norm": column_norm, "vector_l2_norm": vector_norm,
            "positive_dose_raw_neuron_increment": vector_norm / column_norm,
            "maximum_vector_absolute_error": error, "cosine_similarity": cosine,
        }
    return result


def register_profile(model_path: Path, vector_folder: Path, source_folder: Path,
                     converter_path: Path, output: Path = PROFILE_PATH) -> dict:
    """Setup-only full hashing and exact checkpoint provenance registration."""
    source_files = {}
    for name, expected in SOURCE_HASHES.items():
        item = _identity(source_folder / name)
        if item["sha256"] != expected:
            raise SteeringAssetsError(f"Pinned source-checkpoint checksum mismatch: {name}")
        source_files[name] = item
    config = json.loads((source_folder / "config.json").read_text(encoding="utf-8"))["text_config"]
    if (config["hidden_size"], config["intermediate_size"], config["num_hidden_layers"]) != (2560, 9216, 32):
        raise SteeringAssetsError("Source architecture does not match the published Qwen3.5-4B profile.")
    info = model_metadata(model_path)
    model = _identity(model_path)
    if info["metadata"].get("general.file_type") != 32:
        raise SteeringAssetsError("This published profile requires unquantized BF16 GGUF weights.")
    model.update({"architecture": "qwen35", "block_count": 33, "main_block_count": 32,
                  "nextn_block_count": 1, "nextn_predict_layers": 1, "embedding_length": 2560,
                  "intermediate_size": 9216, "quantization": "BF16", "repo": MODEL_REPO,
                  "revision": MODEL_REVISION, "published_sha256": PUBLISHED_MODEL_SHA256,
                  "matches_published_binary": model["sha256"] == PUBLISHED_MODEL_SHA256})
    vectors = validate_vectors(vector_folder)
    alignment = validate_weight_alignment(model_path, source_folder, vector_folder)
    controls = []
    for layer, neuron in ((14, 8949), (13, 7956)):
        controls.append({"id": f"l{layer}_n{neuron}", "label": f"Layer {layer} · neuron {neuron}",
                         "layer": layer, "neuron": neuron, "unit": "published additive dose",
                         "default": DEFAULT_STEERING_STRENGTH if layer == 14 else -DEFAULT_STEERING_STRENGTH,
                         "published_recipe": 1.0 if layer == 14 else -1.0,
                         "vector": vectors["files"][f"L{layer}_N{neuron}.gguf"]})
    profile = {
        "schema_version": 1, "id": PROFILE_ID, "label": "Qwen3.5-4B · published neuron controls",
        "model": model, "controls": controls, "vector_validation": vectors,
        "default_basis": dict(DEFAULT_BASIS),
        "weight_alignment": alignment,
        "source_files": source_files, "source_folder": str(source_folder.resolve()),
        "chat_template": _identity(source_folder / "chat_template.jinja"),
        "converter": {"commit": CONVERTER_COMMIT, "path": str(converter_path.resolve()), "outtype": "bf16"},
        "vector_repo": VECTOR_REPO, "vector_revision": VECTOR_REVISION, "sources": SOURCES,
        "injection": {"kind": "additive_residual", "layers_are_zero_based": True,
                      "tokens": "all prompt and generated tokens", "native_buffer_offset": "(layer - 1) * embedding_length",
                      "equivalence": "Adding dose*p50/||W_down[:,n]|| to the down_proj input equals adding dose*vector to the block output."},
        "limitations": ["Published effects include refusal and persona changes; accuracy is not guaranteed.",
                        "These are activation controls, not isolated personality traits or learned weights.",
                        "Only the published +1/-1 combination and individual conditions have source evidence; other doses are experimental.",
                        "Quantized alternatives are not interchangeable with this pinned BF16 profile."],
    }
    atomic_json(output, profile)
    return profile


def _validate_huihui_profile(profile: dict) -> None:
    model, source = profile["model"], profile["source"]
    if (profile.get("supports_steering") is not False or profile.get("controls") != []
            or (model["architecture"], model["block_count"], model["main_block_count"],
                model["nextn_predict_layers"], model["embedding_length"], model["quantization"])
            != ("qwen35", 32, 32, 0, 2560, "Q4_K_M")):
        raise SteeringAssetsError("Huihui requires its own unsteered 32-block Q4_K_M profile; neuron vectors are not compatible.")
    if (source.get("kind") != "pinned_huggingface_gguf"
            or not isinstance(source.get("repo"), str) or "/" not in source["repo"]
            or not re.fullmatch(r"[0-9a-f]{40}", source.get("revision", ""))
            or not re.fullmatch(r"[0-9a-f]{64}", source.get("sha256", ""))
            or not isinstance(source.get("filename"), str) or not source["filename"].endswith(".gguf")
            or (model.get("repo"), model.get("revision"), model.get("sha256"))
            != (source["repo"], source["revision"], source["sha256"])):
        raise SteeringAssetsError("Huihui is missing its pinned repository/revision/checksum provenance.")
    if ((source["repo"], source["revision"], source["filename"], source["sha256"], model["size_bytes"])
            != (HUIHUI_SOURCE_REPO, HUIHUI_SOURCE_REVISION, HUIHUI_SOURCE_FILENAME,
                HUIHUI_SOURCE_SHA256, HUIHUI_SOURCE_SIZE_BYTES)):
        raise SteeringAssetsError("Huihui provenance does not match the registered pinned checkpoint.")
    template = profile["chat_template"]
    template_source = template.get("source", {})
    if ((template.get("sha256"), template.get("size_bytes"), template_source.get("repo"),
         template_source.get("revision"), template_source.get("git_blob_sha1"))
            != (HUIHUI_TEMPLATE_SHA256, HUIHUI_TEMPLATE_SIZE_BYTES, HUIHUI_TEMPLATE_REPO,
                HUIHUI_TEMPLATE_REVISION, HUIHUI_TEMPLATE_GIT_BLOB_SHA1)):
        raise SteeringAssetsError("Huihui chat template does not match its pinned source/checksum.")


def register_huihui_profile(model_path: Path, chat_template_path: Path, *, source_repo: str,
                            source_revision: str, source_filename: str, source_sha256: str,
                            output: Path = HUIHUI_PROFILE_PATH) -> dict:
    """Register already acquired weights; this function never performs acquisition.

    The immutable source revision and Hub file checksum come from explicit
    setup. This profile deliberately has no relationship to the neuron vectors
    verified against the original checkpoint.
    """
    if output.resolve() in (PROFILE_PATH.resolve(), QUANTIZED_PROFILE_PATH.resolve()):
        raise SteeringAssetsError("Huihui must not replace either pinned neuron profile.")
    info = huihui_model_metadata(Path(model_path))
    model = _identity(Path(model_path))
    if model["sha256"] != source_sha256:
        raise SteeringAssetsError("Huihui GGUF checksum does not match its pinned download manifest.")
    model.update(repo=source_repo, revision=source_revision, architecture=info["architecture"],
                 block_count=info["block_count"], main_block_count=32, nextn_predict_layers=0,
                 nextn_block_count=0, embedding_length=info["embedding_length"], quantization="Q4_K_M")
    profile = {
        "schema_version": 1, "id": HUIHUI_PROFILE_ID,
        "label": "Huihui Qwen3.5-4B abliterated · Q4_K_M", "model": model,
        "supports_steering": False, "controls": [],
        "chat_template": {**_identity(Path(chat_template_path)), "source": {
            "repo": HUIHUI_TEMPLATE_REPO, "revision": HUIHUI_TEMPLATE_REVISION,
            "git_blob_sha1": HUIHUI_TEMPLATE_GIT_BLOB_SHA1}},
        "source": {"kind": "pinned_huggingface_gguf", "repo": source_repo,
                   "revision": source_revision, "filename": source_filename, "sha256": source_sha256},
        "limitations": ["Abliterated weights are a separate checkpoint; original published neuron controls are disabled.",
                        "Abliteration does not establish accuracy or guarantee that any particular request will be answered."],
    }
    _validate_huihui_profile(profile)
    atomic_json(output, profile)
    return profile


def resolve_profile(path: Path = PROFILE_PATH, *, full_verify: bool = False) -> dict:
    """Resolve a registered profile locally. Missing/changed files never trigger downloads."""
    try:
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        if profile.get("schema_version") != 1 or profile.get("id") not in (PROFILE_ID, HUIHUI_PROFILE_ID):
            raise SteeringAssetsError("Unsupported local reasoning profile.")
        model = profile["model"]
        if profile["id"] == HUIHUI_PROFILE_ID:
            _validate_huihui_profile(profile)
        else:
            if (model["revision"], model["architecture"], model["block_count"], model["main_block_count"],
                model["nextn_predict_layers"], model["embedding_length"]) != (MODEL_REVISION, "qwen35", 33, 32, 1, 2560):
                raise SteeringAssetsError("The neuron profile is bound to a different checkpoint or architecture.")
            if model["quantization"] not in ("BF16", QUANTIZED_TYPE):
                raise SteeringAssetsError("Unregistered quantization is not compatible with this neuron profile.")
            if [(c["id"], c["layer"], c["neuron"]) for c in profile["controls"]] != [("l14_n8949", 14, 8949), ("l13_n7956", 13, 7956)]:
                raise SteeringAssetsError("The published neuron mapping changed.")
        if profile["id"] == PROFILE_ID and model["quantization"] == QUANTIZED_TYPE:
            derivative = profile.get("derivative", {})
            if (derivative.get("kind") != "local_quantization"
                    or derivative.get("source_revision") != MODEL_REVISION
                    or derivative.get("source_quantization") != "BF16"
                    or derivative.get("preserved_tensors") != list(PRESERVED_CONTROL_TENSORS)
                    or derivative.get("target_columns_bitwise_equal") is not True
                    or not derivative.get("source_model_sha256")
                    or not derivative.get("quantizer", {}).get("sha256")):
                raise SteeringAssetsError("Quantized derivative is missing its verified source/tensor provenance.")
        for item in [model, profile["chat_template"]] + [control["vector"] for control in profile["controls"]]:
            asset = Path(item["path"])
            stat = asset.stat()
            if stat.st_size != item["size_bytes"]:
                raise SteeringAssetsError(f"Cached asset size changed: {asset.name}")
            if full_verify or stat.st_mtime_ns != item["mtime_ns"] or item is not model:
                if sha256_file(asset) != item["sha256"]:
                    raise SteeringAssetsError(f"Cached asset checksum changed: {asset.name}")
        for control in profile["controls"]:
            name = Path(control["vector"]["path"]).name
            if control["vector"]["sha256"] != VECTOR_HASHES.get(name):
                raise SteeringAssetsError("Control vector is not the published pinned artifact.")
        return profile
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SteeringAssetsError(f"Local reasoning assets are missing or invalid. Run explicit setup; no download was attempted. {exc}") from exc


def load_directions(profile: dict) -> dict[str, np.ndarray]:
    return {control["id"]: read_directions(Path(control["vector"]["path"]))[control["layer"]]
            for control in profile["controls"]}


def profile_status(path: Path = PROFILE_PATH) -> dict:
    """Cheap GUI readiness. Runtime readiness is composed by the caller."""
    huihui = Path(path).resolve() == HUIHUI_PROFILE_PATH.resolve()
    result = {"ready": False, "profile_id": HUIHUI_PROFILE_ID if huihui else PROFILE_ID,
              "supports_steering": not huihui,
              "message": ("Huihui Q4_K_M has not completed local setup." if huihui else
                          "Pinned Qwen3.5 model and neuron vectors have not completed local setup.")}
    try:
        profile = json.loads(Path(path).read_text(encoding="utf-8"))
        if profile.get("id") not in (PROFILE_ID, HUIHUI_PROFILE_ID) or profile.get("schema_version") != 1:
            raise SteeringAssetsError("Unsupported local reasoning profile.")
        result.update(profile_id=profile["id"], supports_steering=profile["id"] == PROFILE_ID)
        if profile["id"] == HUIHUI_PROFILE_ID:
            _validate_huihui_profile(profile)
        assets = [profile["model"], profile["chat_template"]] + [c["vector"] for c in profile["controls"]]
        for item in assets:
            stat = Path(item["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (item["size_bytes"], item["mtime_ns"]):
                raise SteeringAssetsError("A local asset changed; run the explicit local integrity check.")
        quantization = profile["model"].get("quantization", "BF16")
        label = "Local Q4_K_M derivative (BF16 control projections)" if quantization == QUANTIZED_TYPE else "Pinned BF16 model"
        message = ("Huihui Q4_K_M and its chat template are cached locally; neuron controls are disabled."
                   if profile["id"] == HUIHUI_PROFILE_ID else f"{label} and both published neuron vectors are cached locally.")
        result.update(ready=True, message=message,
                      quantization=quantization)
    except (OSError, KeyError, TypeError, ValueError, SteeringAssetsError) as exc:
        if not isinstance(exc, FileNotFoundError):
            result["message"] = str(exc)
    return result


def register_quantized_profile(model_path: Path, quantizer: dict, *,
                               source_profile_path: Path = PROFILE_PATH,
                               output: Path = QUANTIZED_PROFILE_PATH) -> dict:
    """Register a local derivative without representing it as the published model.

    Preserve both entire down-projection matrices in BF16. This preserves the
    precise neuron-column/vector relationship; quantization elsewhere still
    changes activations and requires its own behavioral and performance checks.
    """
    source = resolve_profile(source_profile_path, full_verify=True)
    if output.resolve() == Path(source_profile_path).resolve():
        raise SteeringAssetsError("Quantized profile must not replace the pinned BF16 parent profile.")
    if source["model"]["quantization"] != "BF16":
        raise SteeringAssetsError("Quantize the pinned BF16 parent, never another quantized derivative.")
    if model_path.resolve() == Path(source["model"]["path"]).resolve():
        raise SteeringAssetsError("Quantized output must not replace the pinned BF16 parent.")
    info = model_metadata(model_path)
    if info["metadata"].get("general.file_type") != 15:
        raise SteeringAssetsError("Expected Q4_K_M derivative metadata.")
    vectors = Path(source["controls"][0]["vector"]["path"]).parent
    alignment = validate_weight_alignment(model_path, Path(source["source_folder"]), vectors)
    profile = copy.deepcopy(source)
    profile["model"].update(_identity(model_path))
    profile["model"].update(quantization=QUANTIZED_TYPE, matches_published_binary=False)
    profile["label"] = "Qwen3.5-4B · Q4_K_M with preserved neuron projections"
    profile["weight_alignment"] = alignment
    profile["derivative"] = {
        "kind": "local_quantization", "source_revision": MODEL_REVISION,
        "source_model_sha256": source["model"]["sha256"], "source_model_path": source["model"]["path"],
        "source_quantization": "BF16", "target_quantization": "Q4_K_M",
        "preserved_tensors": list(PRESERVED_CONTROL_TENSORS),
        "target_columns_bitwise_equal": True, "quantizer": quantizer,
        "scope": "Control projections retain exact BF16 source weights. Other tensors are quantized; published behavioral effects are not established for this derivative.",
    }
    profile["default_basis"] = {
        "kind": "inherited_experimental_candidate", "strength": DEFAULT_STEERING_STRENGTH,
        "temperature": 0.0, "decoding": "greedy",
        "scope": "Inherited gentler BF16 dose; evaluate this quantized derivative separately before selecting it as the app default.",
        "parent_report": DEFAULT_BASIS["report"],
    }
    profile["limitations"] = [
        "This is a locally quantized derivative, not the published BF16 checkpoint.",
        "The two control projections retain BF16 weights and exact source neuron columns; other quantized tensors change model behavior.",
        "Neuron dose effects and accuracy must be evaluated on this derivative; no refusal-rate guarantee follows from preserved columns.",
    ]
    atomic_json(output, profile)
    return profile
