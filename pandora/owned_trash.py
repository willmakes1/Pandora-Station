"""Recoverable removals in Pandora's fixed graph and generated-image directory.

Generated actions provide identifiers, never paths or schema. File moves use a
durable pending record: retry completes an interrupted pair move, while a user
restore can finish that move then reverse it. There is deliberately no purge.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

TRASH_SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS TrashEntry(id STRING, kind STRING, item_id STRING, generation STRING, state STRING, payload STRING, operation_id STRING, updated_at STRING, PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS TrashOperation(id STRING, request_hash STRING, request_json STRING, result_json STRING, state STRING, source STRING, activity_id STRING, operation_key STRING, created_at STRING, PRIMARY KEY(id))",
    "CREATE REL TABLE IF NOT EXISTS TRASH_ACTIVITY(FROM TrashOperation TO Activity)",
)
_IMAGE_ID = re.compile(r"[0-9]{8}T[0-9]{6}-[a-f0-9]{10}\Z")
_OPERATION_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_KNOWLEDGE = {
    "type": ("KnowledgeType", "name", ("name", "kind", "description", "created_at")),
    "entity": ("KnowledgeEntity", "id", ("id", "type_name", "name", "description", "search_text", "created_at")),
    "claim": ("KnowledgeClaim", "id", ("id", "subject", "predicate", "object", "object_kind", "source", "provenance", "source_message_id", "evidence", "supersedes", "extraction_generated", "search_text", "created_at")),
}


def _json(value):
    result = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if len(result.encode("utf-8")) > 32_768:
        raise ValueError("Trash record exceeds its bounded metadata size.")
    return result


def validate_remove_knowledge(value):
    from .semantic_memory import _identifier, _TYPE
    if not isinstance(value, dict) or set(value) != {"kind", "id"} or not isinstance(value["kind"], str) or value["kind"] not in _KNOWLEDGE:
        raise ValueError("Knowledge removal requires exactly kind (claim/entity/type) and id.")
    if value["kind"] == "type": _identifier(value["id"], "Type name", _TYPE)
    else: _identifier(value["id"], "Knowledge id")
    return dict(value)


def validate_remove_skill(value):
    from .local_skills import validate_skill_id, _revision
    if not isinstance(value, dict) or set(value) != {"id", "expected_revision"}:
        raise ValueError("Skill removal requires exactly id and expected_revision.")
    validate_skill_id(value["id"]); _revision(value["expected_revision"])
    return dict(value)


def validate_remove_artifact(value):
    if not isinstance(value, dict) or set(value) != {"id"} or not isinstance(value["id"], str) or not _IMAGE_ID.fullmatch(value["id"]):
        raise ValueError("Artifact id must be a generated image identifier, without a path or extension.")
    return dict(value)


def validate_image_display(value):
    if value == {'id': 'latest'}:
        return dict(value)
    return validate_remove_artifact(value)


def is_trashed(conn, kind, identifier):
    from .memory import _rows
    return bool(_rows(conn, "MATCH (t:TrashEntry {id:$id}) WHERE t.state<>'restored' RETURN t.id AS id",
                      {"id": kind + ":" + identifier}))


def assert_not_trashed(conn, kind, identifier):
    if is_trashed(conn, kind, identifier):
        raise ValueError("This item is in recoverable trash; only the user can restore it.")


def _clean(path, *, directory=None):
    """Reject Windows reparse points (including junctions) before resolution/IO."""
    path = Path(os.path.abspath(path))
    for part in reversed((path, *path.parents)):
        try: info = part.lstat()
        except FileNotFoundError: continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024):
            raise ValueError("Owned artifact paths cannot contain symlinks or junctions.")
        if part == path and directory is not None:
            # Validate the same stat observation. Transient files (for example
            # SQLite journals) can disappear between exists() and is_file().
            if directory and not stat.S_ISDIR(info.st_mode): raise ValueError("Expected an owned directory.")
            if not directory and not stat.S_ISREG(info.st_mode): raise ValueError("Expected an owned regular file.")
    return path


def _digest(path):
    path = _clean(path, directory=False)
    size = path.stat().st_size
    if size > 256 * 1024**2: raise ValueError("Owned artifact exceeds its 256 MiB bound.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def _owned_metadata(sidecar):
    sidecar = _clean(sidecar, directory=False)
    if not sidecar.is_file():
        raise ValueError('Generated image is unavailable. Read read_self section=artifacts for current image IDs; do not invent IDs or use draft IDs here.')
    if sidecar.stat().st_size > 1024**2: raise ValueError("Image sidecar exceeds 1 MiB.")
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict): raise ValueError("Invalid generated image metadata.")
    generated = (isinstance(metadata.get("runtime"), str) and metadata["runtime"].startswith("stable-diffusion.cpp ")
                 and all(isinstance(metadata.get(k), str) and _SHA.fullmatch(metadata[k]) for k in ("runtime_sha256", "model_sha256"))
                 and isinstance(metadata.get("created_utc"), str) and bool(metadata["created_utc"]))
    if metadata.get("origin") != "idle_activity" and not generated:
        raise ValueError("Image has no parent-owned generation provenance.")
    return metadata


def design_artifact_metadata(metadata):
    """Bounded generation provenance and namespace-aware discovery, never pixels."""
    if not isinstance(metadata, dict):
        return {}
    project, image_id = metadata.get('design_project'), metadata.get('design_image_id')
    if (not isinstance(project, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', project) is None
            or not isinstance(image_id, str) or re.fullmatch(r'v[0-9]{4,12}-[a-f0-9]{12}', image_id) is None):
        return {}
    value = {'design_project': project, 'design_image_id': image_id,
             'design_scope': 'saved_generation_metadata_not_visual_review',
             'design_history_read': {'action': 'mini_task', 'parameters': {'operation': 'design_list', 'project': project}},
             'design_review': {'action': 'mini_task', 'parameters': {'operation': 'design_review',
                                'project': project, 'image_id': image_id}},
             'design_review_schema': {'action': 'read_self', 'parameters': {'section': 'tools', 'id': 'design_review'}}}
    if metadata.get('design_purpose') in ('modeling', 'presentation'):
        value['design_purpose'] = metadata['design_purpose']
    hashes = metadata.get('reference_sha256')
    if not isinstance(hashes, list):
        references = metadata.get('references')
        hashes = [row.get('sha256') for row in references[:4] if isinstance(row, dict)] if isinstance(references, list) else []
    value['reference_sha256'] = list(dict.fromkeys(item for item in hashes[:4]
        if isinstance(item, str) and _SHA.fullmatch(item)))
    return value


class OwnedTrashMixin:
    def _artifact_roots(self):
        from .config import DATA
        data = _clean(getattr(self, "_owned_data_root", None) or DATA, directory=True)
        return data, _clean(data / "generated_images", directory=True), _clean(data / "trash", directory=True)

    def _trash_entry(self, conn, kind, identifier):
        from .memory import _rows
        rows = _rows(conn, "MATCH (t:TrashEntry {id:$id}) RETURN t.id AS id,t.kind AS kind,t.item_id AS item_id,t.generation AS generation,t.state AS state,t.payload AS payload,t.operation_id AS operation_id,t.updated_at AS updated_at", {"id": kind + ":" + identifier})
        if not rows: return None
        value = rows[0]; value["snapshot"] = json.loads(value.pop("payload"))
        return value

    def _trash_authority(self, conn, source, activity_id, operation_key):
        from .memory import _rows
        if not isinstance(source, str) or source not in {"user", "reflection"}: raise ValueError("Removal source must be user or reflection.")
        if not isinstance(operation_key, str) or not _OPERATION_KEY.fullmatch(operation_key):
            raise ValueError("Invalid trusted operation key.")
        if source == "reflection":
            if not isinstance(activity_id, str) or not _OPERATION_KEY.fullmatch(activity_id):
                raise ValueError("Removal requires a trusted activity id.")
            if not _rows(conn, "MATCH (a:Activity {id:$id}) RETURN a.id AS id", {"id": activity_id}):
                raise ValueError("Unknown trusted removal activity.")
        elif activity_id is not None: raise ValueError("User actions cannot supply reflection activity ids.")

    def _trash_operation(self, conn, request, source, activity_id, operation_key):
        from .memory import _rows
        self._trash_authority(conn, source, activity_id, operation_key)
        encoded = _json(request)
        key = hashlib.sha256((activity_id + ":" + operation_key).encode()).hexdigest() if activity_id else uuid.uuid4().hex
        rows = _rows(conn, "MATCH (o:TrashOperation {id:$id}) RETURN o.request_hash AS request_hash,o.result_json AS result_json,o.state AS state", {"id": key})
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        if rows and rows[0]["request_hash"] != digest:
            raise ValueError("This activity operation already removed a different item.")
        return key, encoded, digest, rows[0] if rows else None

    def _save_trash(self, conn, request, snapshot, operation, *, source, activity_id, operation_key, pending=False):
        from .memory import _rows, _now
        op_id, encoded, digest, _ = operation
        now = _now(); generation = uuid.uuid4().hex
        result = {"kind": request["kind"], "id": request["id"], "trash_id": request["kind"] + ":" + request["id"],
                  "generation": generation, "state": "trashed", "source": source,
                  "activity_id": activity_id or "", "operation_key": operation_key}
        values = {"id": result["trash_id"], "kind": request["kind"], "item_id": request["id"], "generation": generation,
                  "state": "moving" if pending else "trashed", "payload": _json(snapshot), "operation_id": op_id, "now": now}
        _rows(conn, "MERGE (t:TrashEntry {id:$id}) SET t.kind=$kind,t.item_id=$item_id,t.generation=$generation,t.state=$state,t.payload=$payload,t.operation_id=$operation_id,t.updated_at=$now", values)
        _rows(conn, "CREATE (:TrashOperation {id:$id,request_hash:$hash,request_json:$request,result_json:$result,state:$state,source:$source,activity_id:$activity,operation_key:$key,created_at:$now})",
              {"id": op_id, "hash": digest, "request": encoded, "result": _json(result), "state": "pending" if pending else "complete", "source": source, "activity": activity_id or "", "key": operation_key, "now": now})
        if activity_id:
            _rows(conn, "MATCH (o:TrashOperation {id:$id}),(a:Activity {id:$activity}) CREATE (o)-[:TRASH_ACTIVITY]->(a)", {"id": op_id, "activity": activity_id})
        return result

    def _knowledge_snapshot(self, conn, kind, identifier):
        from .memory import _rows
        from .semantic_memory import BUILTIN_TYPES
        table, key, fields = _KNOWLEDGE[kind]
        rows = _rows(conn, f"MATCH (n:{table} {{{key}:$id}}) RETURN " + ",".join(f"n.{k} AS {k}" for k in fields), {"id": identifier})
        if not rows:
            raise ValueError('Unknown active knowledge item. Read read_self section=claims, entities or schema '
                             'for the actual record ID. Activity, draft and agenda IDs are not knowledge claims; '
                             'correct their status through their own tools instead of deleting knowledge.')
        if kind == "type":
            if identifier in {item[0] for item in BUILTIN_TYPES}: raise ValueError("Built-in knowledge types cannot be removed.")
            dependencies = _rows(conn, "MATCH (n:KnowledgeEntity {type_name:$id}) RETURN n.id AS id LIMIT 1", {"id": identifier})
            dependencies += _rows(conn, "MATCH (n:KnowledgeClaim {predicate:$id}) RETURN n.id AS id LIMIT 1", {"id": identifier})
        elif kind == "entity":
            dependencies = _rows(conn, "MATCH (n:KnowledgeClaim) WHERE n.subject=$id OR (n.object_kind='entity' AND n.object=$id) RETURN n.id AS id LIMIT 1", {"id": identifier})
        else:
            dependencies = _rows(conn, "MATCH (n:KnowledgeClaim {supersedes:$id}) RETURN n.id AS id LIMIT 1", {"id": identifier})
        if dependencies: raise ValueError("Remove dependent knowledge records first.")
        return rows[0]

    def remove_knowledge(self, kind, identifier, *, source="reflection", activity_id=None, operation_key="remove"):
        from .memory import _rows
        request = validate_remove_knowledge({"kind": kind, "id": identifier}) | {"action": "remove"}
        with self._operation(write=True) as conn:
            op = self._trash_operation(conn, request, source, activity_id, operation_key)
            if op[3]: return json.loads(op[3]["result_json"])
            assert_not_trashed(conn, kind, identifier)
            snapshot = self._knowledge_snapshot(conn, kind, identifier)
            result = self._save_trash(conn, request, snapshot, op, source=source, activity_id=activity_id, operation_key=operation_key)
            table, key, _ = _KNOWLEDGE[kind]
            _rows(conn, f"MATCH (n:{table} {{{key}:$id}}) DETACH DELETE n", {"id": identifier})
        return result

    def remove_skill(self, identifier, expected_revision, *, source="reflection", activity_id=None, operation_key="remove"):
        from .memory import _rows
        request = validate_remove_skill({"id": identifier, "expected_revision": expected_revision}) | {"kind": "skill", "action": "remove"}
        with self._operation(write=True) as conn:
            op = self._trash_operation(conn, request, source, activity_id, operation_key)
            if op[3]: return json.loads(op[3]["result_json"])
            assert_not_trashed(conn, "skill", identifier)
            rows = _rows(conn, "MATCH (s:LocalSkill {id:$id}) RETURN s.current_revision AS current_revision,s.enabled AS enabled", {"id": identifier})
            if not rows or rows[0]["current_revision"] != expected_revision:
                raise ValueError("Skill removal requires the current revision.")
            result = self._save_trash(conn, request, rows[0], op, source=source, activity_id=activity_id, operation_key=operation_key)
            _rows(conn, "MATCH (s:LocalSkill {id:$id}) SET s.enabled=false", {"id": identifier})
        return result

    def _move_artifact_pair(self, entry, *, restore=False):
        validate_remove_artifact({"id": entry["item_id"]})
        if not isinstance(entry["generation"], str) or not re.fullmatch(r"[a-f0-9]{32}", entry["generation"]):
            raise ValueError("Invalid stored artifact recovery generation.")
        _, generated, trash = self._artifact_roots()
        folder = _clean(trash / entry["generation"], directory=True)
        if not folder.is_relative_to(trash): raise ValueError("Artifact recovery path escaped the owned trash.")
        if not restore: folder.mkdir(parents=True, exist_ok=True)
        for extension in (".png", ".json"):
            original = _clean(generated / (entry["item_id"] + extension), directory=False)
            archived = _clean(folder / (entry["item_id"] + extension), directory=False)
            source, destination = (archived, original) if restore else (original, archived)
            if source.exists() and destination.exists(): raise ValueError("Artifact move would overwrite an existing file.")
            present = source if source.exists() else destination
            if not present.exists() or _digest(present) != entry["snapshot"]["files"][extension]:
                raise ValueError("Artifact changed or is missing; recoverable move stopped.")
            if source.exists(): os.rename(source, destination)

    def _finish_artifact_move(self, conn, entry):
        from .memory import _rows, _now
        restoring = entry["state"] == "restoring"
        self._move_artifact_pair(entry, restore=restoring)
        with self._operation(write=True):
            _rows(conn, "MATCH (t:TrashEntry {id:$id}) SET t.state=$state,t.updated_at=$now",
                  {"id": entry["id"], "state": "restored" if restoring else "trashed", "now": _now()})
            _rows(conn, "MATCH (o:TrashOperation {id:$id}) SET o.state='complete'", {"id": entry["operation_id"]})

    def remove_artifact(self, identifier, *, source="reflection", activity_id=None, operation_key="remove"):
        request = validate_remove_artifact({"id": identifier}) | {"kind": "artifact", "action": "remove"}
        with self._operation() as conn:  # Hold graph's process lock across both durable phases.
            op = self._trash_operation(conn, request, source, activity_id, operation_key)
            if op[3]:
                if op[3]["state"] == "pending": self._finish_artifact_move(conn, self._trash_entry(conn, "artifact", identifier))
                return json.loads(op[3]["result_json"])
            assert_not_trashed(conn, "artifact", identifier)
            _, generated, _ = self._artifact_roots()
            image, sidecar = generated / (identifier + ".png"), generated / (identifier + ".json")
            _owned_metadata(sidecar)
            snapshot = {"files": {".png": _digest(image), ".json": _digest(sidecar)}}
            with self._operation(write=True):
                result = self._save_trash(conn, request, snapshot, op, source=source, activity_id=activity_id, operation_key=operation_key, pending=True)
            self._finish_artifact_move(conn, self._trash_entry(conn, "artifact", identifier))
            return result

    def list_owned_artifacts(self, limit=20):
        from .memory import _limit
        _limit(limit, 50)
        _, generated, _ = self._artifact_roots()
        if not generated.exists(): return []
        result = []
        for sidecar in sorted(generated.glob("*.json"), reverse=True):
            if not _IMAGE_ID.fullmatch(sidecar.stem): continue
            image = sidecar.with_suffix(".png")
            try:
                _clean(image, directory=False)
                if not image.is_file(): continue
                metadata = _owned_metadata(sidecar)
            except (ValueError, OSError, UnicodeError): continue
            result.append({"id": sidecar.stem, "kind": "artifact", "created_utc": str(metadata.get("created_utc", ""))[:80], "prompt": str(metadata.get("prompt", ""))[:200]}
                          | design_artifact_metadata(metadata))
            if len(result) >= limit: break
        return result

    def resolve_owned_image(self, identifier):
        """Resolve an artifact ID within the existing generated image inventory."""
        validate_image_display({'id': identifier})
        if identifier == 'latest':
            images = self.list_owned_artifacts(limit=1)
            if not images:
                raise FileNotFoundError('There is no completed saved image.')
            identifier = images[0]['id']
        _, generated, _ = self._artifact_roots()
        image = _clean(generated / (identifier + '.png'), directory=False)
        if not image.is_file():
            raise FileNotFoundError('That saved image is unavailable.')
        _owned_metadata(image.with_suffix('.json'))
        return image

    def get_trash(self, kind, identifier):
        self._validate_trash_reference(kind, identifier)
        with self._operation() as conn: return self._trash_entry(conn, kind, identifier)

    @staticmethod
    def _validate_trash_reference(kind, identifier):
        if not isinstance(kind, str): raise ValueError("Unknown owned trash kind.")
        if kind in _KNOWLEDGE: validate_remove_knowledge({"kind": kind, "id": identifier})
        elif kind == "skill":
            from .local_skills import validate_skill_id
            validate_skill_id(identifier)
        elif kind == "artifact": validate_remove_artifact({"id": identifier})
        else: raise ValueError("Unknown owned trash kind.")

    def list_trash(self, limit=50, *, include_restored=False):
        from .memory import _rows, _limit
        _limit(limit, 50)
        if type(include_restored) is not bool: raise ValueError("include_restored must be boolean.")
        with self._operation() as conn:
            where = "" if include_restored else " WHERE t.state<>'restored'"
            return _rows(conn, "MATCH (t:TrashEntry)" + where + f" RETURN t.kind AS kind,t.item_id AS id,t.generation AS generation,t.state AS state,t.updated_at AS updated_at ORDER BY t.updated_at DESC LIMIT {limit}")

    def _restore_knowledge(self, conn, kind, snapshot):
        from .memory import _rows
        table, key, fields = _KNOWLEDGE[kind]
        if _rows(conn, f"MATCH (n:{table} {{{key}:$id}}) RETURN n.{key} AS id", {"id": snapshot[key]}):
            raise ValueError("An active knowledge item already uses this id.")
        links = []
        if kind == "entity": links = [("KNOWLEDGE_ENTITY_TYPE", "KnowledgeType", "name", snapshot["type_name"])]
        elif kind == "claim":
            if snapshot["supersedes"] and _rows(conn, "MATCH (c:KnowledgeClaim {supersedes:$id}) RETURN c.id AS id LIMIT 1", {"id": snapshot["supersedes"]}):
                raise ValueError("Another active claim already supersedes this predecessor.")
            if snapshot["source"] == "user_asserted":
                evidence = _rows(conn, "MATCH (m:Message {id:$id}) RETURN m.role AS role,m.content AS content", {"id": snapshot["source_message_id"]})
                if not evidence or evidence[0]["role"] != "user" or snapshot["evidence"] not in evidence[0]["content"]:
                    raise ValueError("Original user evidence is missing; restore stopped.")
            links = [("KNOWLEDGE_SUBJECT", "KnowledgeEntity", "id", snapshot["subject"]),
                     ("KNOWLEDGE_PREDICATE", "KnowledgeType", "name", snapshot["predicate"])]
            for relation, target, value in (("KNOWLEDGE_OBJECT", "KnowledgeEntity", snapshot["object"] if snapshot["object_kind"] == "entity" else ""),
                                            ("KNOWLEDGE_EVIDENCE", "Message", snapshot["source_message_id"]),
                                            ("KNOWLEDGE_SUPERSEDES", "KnowledgeClaim", snapshot["supersedes"])):
                if value: links.append((relation, target, "id", value))
        for _, target, target_key, value in links:
            if not _rows(conn, f"MATCH (n:{target} {{{target_key}:$id}}) RETURN n.{target_key} AS id", {"id": value}):
                raise ValueError("Restore required dependencies first; erased evidence cannot be recreated.")
        _rows(conn, f"CREATE (:{table} {{" + ",".join(f"{field}:${field}" for field in fields) + "})", snapshot)
        for relation, target, target_key, value in links:
            _rows(conn, f"MATCH (n:{table} {{{key}:$id}}),(t:{target} {{{target_key}:$target}}) CREATE (n)-[:{relation}]->(t)", {"id": snapshot[key], "target": value})

    def restore_trash(self, kind, identifier, *, source="user"):
        from .memory import _rows, _now
        if source != "user": raise ValueError("Only an explicit user action can restore trash.")
        self._validate_trash_reference(kind, identifier)
        with self._operation() as conn:
            entry = self._trash_entry(conn, kind, identifier)
            if entry is None: raise ValueError("Unknown trash item.")
            if entry["state"] == "restored": return {"kind": kind, "id": identifier, "state": "restored"}
            if kind == "artifact" and entry["state"] == "moving":
                self._finish_artifact_move(conn, entry)
                entry = self._trash_entry(conn, kind, identifier)
            if kind == "artifact" and entry["state"] == "restoring":
                self._finish_artifact_move(conn, entry)
                return {"kind": kind, "id": identifier, "state": "restored"}
            result = {"kind": kind, "id": identifier, "state": "restored", "generation": entry["generation"]}
            op_id = uuid.uuid4().hex
            request = _json({"action": "restore", "kind": kind, "id": identifier})
            with self._operation(write=True):
                if kind in _KNOWLEDGE: self._restore_knowledge(conn, kind, entry["snapshot"])
                elif kind == "skill":
                    rows = _rows(conn, "MATCH (s:LocalSkill {id:$id}) RETURN s.current_revision AS revision", {"id": identifier})
                    if not rows or rows[0]["revision"] != entry["snapshot"]["current_revision"]: raise ValueError("Skill source history changed; restore stopped.")
                    _rows(conn, "MATCH (s:LocalSkill {id:$id}) SET s.enabled=$enabled", {"id": identifier, "enabled": entry["snapshot"]["enabled"]})
                _rows(conn, "MATCH (t:TrashEntry {id:$id}) SET t.state=$state,t.operation_id=$operation,t.updated_at=$now",
                      {"id": entry["id"], "state": "restoring" if kind == "artifact" else "restored", "operation": op_id, "now": _now()})
                _rows(conn, "CREATE (:TrashOperation {id:$id,request_hash:$hash,request_json:$request,result_json:$result,state:$state,source:'user',activity_id:'',operation_key:'restore',created_at:$now})",
                      {"id": op_id, "hash": hashlib.sha256(request.encode()).hexdigest(), "request": request, "result": _json(result), "state": "pending" if kind == "artifact" else "complete", "now": _now()})
            if kind == "artifact": self._finish_artifact_move(conn, self._trash_entry(conn, kind, identifier))
            return result


def reset_trash_memory(conn):
    """Memory reset forgets graph snapshots; image recovery survives with files."""
    from .memory import _rows
    _rows(conn, "MATCH (t:TrashEntry) WHERE t.kind<>'artifact' DETACH DELETE t")
    _rows(conn, "MATCH (o:TrashOperation) WHERE NOT EXISTS { MATCH (t:TrashEntry {kind:'artifact'}) WHERE t.operation_id=o.id } DETACH DELETE o")
