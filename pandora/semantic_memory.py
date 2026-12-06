"""Bounded semantic knowledge in fixed Kuzu tables; no generated schema or code.

The model proposes data, including semantic entity/relation type names. All
writes are transactional, append-only for claims, and attributed as generated
extractions or inferences. Exact quoted evidence is not independent verification.
"""
from __future__ import annotations

import json
import re

SEMANTIC_SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS KnowledgeType(name STRING, kind STRING, description STRING, created_at STRING, PRIMARY KEY(name))",
    "CREATE NODE TABLE IF NOT EXISTS KnowledgeEntity(id STRING, type_name STRING, name STRING, description STRING, search_text STRING, created_at STRING, PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS KnowledgeClaim(id STRING, subject STRING, predicate STRING, object STRING, object_kind STRING, source STRING, provenance STRING, source_message_id STRING, evidence STRING, supersedes STRING, extraction_generated BOOL, search_text STRING, created_at STRING, PRIMARY KEY(id))",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_ENTITY_TYPE(FROM KnowledgeEntity TO KnowledgeType)",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_SUBJECT(FROM KnowledgeClaim TO KnowledgeEntity)",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_PREDICATE(FROM KnowledgeClaim TO KnowledgeType)",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_OBJECT(FROM KnowledgeClaim TO KnowledgeEntity)",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_EVIDENCE(FROM KnowledgeClaim TO Message)",
    "CREATE REL TABLE IF NOT EXISTS KNOWLEDGE_SUPERSEDES(FROM KnowledgeClaim TO KnowledgeClaim)",
)
BUILTIN_TYPES = (
    ("user", "entity", "A person speaking to Pandora; properties are attributed claims."),
    ("character", "entity", "A fictional or simulated character."),
    ("topic", "entity", "A topic, project, or concept."),
    ("prefers", "relation", "An attributed preference."),
    ("is", "relation", "An attributed description, not independently verified."),
    ("working_on", "relation", "An attributed current activity or project."),
)
MAX_PATCH_CHARS = 10_000
_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z")
_CLAIM_FIELDS = ("id", "subject", "predicate", "object", "object_kind", "source", "source_message_id", "evidence", "supersedes")


def _text(value, name, maximum, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value.strip()):
        raise ValueError(f"{name} must contain {'0' if empty else '1'}–{maximum} characters.")
    if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
        raise ValueError(f"{name} contains an invalid control character.")
    return value


def _identifier(value, name, pattern=_ID):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{name} must be a bounded plain identifier.")
    return value


def _fields(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= set(row) or set(row) - set(required) - set(optional):
        raise ValueError("Unknown or missing knowledge fields.")


def validate_knowledge_patch(patch):
    """Pure shape/size validation; the store additionally checks types/evidence."""
    try:
        encoded = json.dumps(patch, ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Knowledge patch must be finite JSON data.") from exc
    if len(encoded) > MAX_PATCH_CHARS:
        raise ValueError("Knowledge patch is too large.")
    _fields(patch, {"types", "entities", "claims"})
    value = json.loads(encoded)
    for key in value:
        if not isinstance(value[key], list) or len(value[key]) > 6:
            raise ValueError("Each knowledge patch list may contain at most six records.")
    if not any(value.values()):
        raise ValueError("Knowledge patch must contain at least one record.")
    for row in value["types"]:
        _fields(row, {"name", "kind", "description"})
        _identifier(row["name"], "Type name", _TYPE)
        if row["kind"] not in ("entity", "relation"):
            raise ValueError("Type kind must be entity or relation.")
        _text(row["description"], "Type description", 500, empty=True)
    for row in value["entities"]:
        _fields(row, {"id", "type", "name"}, {"description"})
        _identifier(row["id"], "Entity id")
        _identifier(row["type"], "Entity type", _TYPE)
        _text(row["name"], "Entity name", 160)
        row["description"] = _text(row.get("description", ""), "Entity description", 600, empty=True)
    for row in value["claims"]:
        _fields(row, {"id", "subject", "predicate", "object", "source"},
                {"object_kind", "source_message_id", "evidence", "supersedes"})
        for key in ("id", "subject"):
            _identifier(row[key], "Claim " + key)
        _identifier(row["predicate"], "Claim predicate", _TYPE)
        row["object_kind"] = row.get("object_kind", "literal")
        if row["object_kind"] not in ("literal", "entity"):
            raise ValueError("Claim object_kind must be literal or entity.")
        _text(row["object"], "Claim object", 1000)
        if row["object_kind"] == "entity":
            _identifier(row["object"], "Claim object entity")
        if row["source"] not in ("user_asserted", "inferred"):
            raise ValueError("Claim source must be user_asserted or inferred.")
        for key in ("source_message_id", "evidence", "supersedes"):
            row[key] = row.get(key, "")
            _text(row[key], key, 1000 if key == "evidence" else 96, empty=True)
        if row["source"] == "user_asserted":
            _identifier(row["source_message_id"], "Source message id")
            _text(row["evidence"], "Exact user evidence", 1000)
        elif row["source_message_id"] or row["evidence"]:
            raise ValueError("Inferred claims cannot present user-message evidence.")
        if row["supersedes"]:
            _identifier(row["supersedes"], "Superseded claim id")
        if row["supersedes"] == row["id"]:
            raise ValueError("A claim cannot supersede itself.")
    for key, identifier in (("types", "name"), ("entities", "id"), ("claims", "id")):
        if len({row[identifier] for row in value[key]}) != len(value[key]):
            raise ValueError("Duplicate identifiers in knowledge patch.")
    return value


def seed_semantic_types(conn):
    from .memory import _rows, _now
    for name, kind, description in BUILTIN_TYPES:
        _rows(conn, "MERGE (n:KnowledgeType {name:$name}) ON CREATE SET n.kind=$kind,n.description=$description,n.created_at=$now",
              {"name": name, "kind": kind, "description": description, "now": _now()})


def delete_message_knowledge(conn, *, identifier=None, session_id=None):
    """Forgetting raw history also forgets its generated evidence extractions."""
    from .memory import _rows
    condition = " WHERE m.id=$id" if identifier is not None else " WHERE m.session_id=$session" if session_id is not None else ""
    params = {"id": identifier} if identifier is not None else {"session": session_id} if session_id is not None else {}
    _rows(conn, "MATCH (c:KnowledgeClaim)-[:KNOWLEDGE_EVIDENCE]->(m:Message)" + condition + " DETACH DELETE c", params)


class SemanticMemoryMixin:
    def apply_knowledge_patch(self, patch):
        """Append typed data atomically. Identical retries are idempotent."""
        from .memory import _rows, _now
        from .owned_trash import assert_not_trashed
        patch = validate_knowledge_patch(patch)
        added = {key: [] for key in ("types", "entities", "claims")}
        existing = {key: [] for key in added}
        with self._operation(write=True) as conn:
            for row in patch["types"]:
                assert_not_trashed(conn, "type", row["name"])
                old = _rows(conn, "MATCH (n:KnowledgeType {name:$name}) RETURN n.name AS name,n.kind AS kind,n.description AS description", {"name": row["name"]})
                if old:
                    if old[0] != row:
                        raise ValueError("A knowledge type already exists with different metadata.")
                    existing["types"].append(row["name"])
                    continue
                _rows(conn, "CREATE (:KnowledgeType {name:$name,kind:$kind,description:$description,created_at:$now})", row | {"now": _now()})
                added["types"].append(row["name"])
            for row in patch["entities"]:
                assert_not_trashed(conn, "entity", row["id"])
                typ = _rows(conn, "MATCH (t:KnowledgeType {name:$name}) RETURN t.kind AS kind", {"name": row["type"]})
                if not typ or typ[0]["kind"] != "entity":
                    raise ValueError("Entity type must be a registered entity type.")
                old = _rows(conn, "MATCH (n:KnowledgeEntity {id:$id}) RETURN n.id AS id,n.type_name AS type,n.name AS name,n.description AS description", {"id": row["id"]})
                if old:
                    if old[0] != row:
                        raise ValueError("An entity id already has different metadata; append a claim instead.")
                    existing["entities"].append(row["id"])
                    continue
                _rows(conn, "CREATE (:KnowledgeEntity {id:$id,type_name:$type,name:$name,description:$description,search_text:$search,created_at:$now})",
                      row | {"search": (row["name"] + " " + row["description"]).casefold(), "now": _now()})
                _rows(conn, "MATCH (e:KnowledgeEntity {id:$id}),(t:KnowledgeType {name:$type}) CREATE (e)-[:KNOWLEDGE_ENTITY_TYPE]->(t)", {"id": row["id"], "type": row["type"]})
                added["entities"].append(row["id"])
            # Resolve predecessors in topological order, without allowing cycles.
            pending = list(patch["claims"])
            while pending:
                progressing = False
                for row in list(pending):
                    if row["supersedes"] in {p["id"] for p in pending}:
                        continue
                    self._append_knowledge_claim(conn, row, added, existing)
                    pending.remove(row)
                    progressing = True
                if not progressing:
                    raise ValueError("Knowledge supersession contains a cycle.")
        return {"added": added, "existing": existing, "provenance": "generated_unverified", "verified": False}

    def _append_knowledge_claim(self, conn, row, added, existing):
        from .memory import _rows, _now
        from .owned_trash import assert_not_trashed
        assert_not_trashed(conn, "claim", row["id"])
        select = ",".join(f"c.{key} AS {key}" for key in _CLAIM_FIELDS)
        old = _rows(conn, f"MATCH (c:KnowledgeClaim {{id:$id}}) RETURN {select}", {"id": row["id"]})
        if old:
            if old[0] != row:
                raise ValueError("A claim id already exists with different content; append a new claim.")
            existing["claims"].append(row["id"])
            return
        subject = _rows(conn, "MATCH (e:KnowledgeEntity {id:$id}) RETURN e.name AS name", {"id": row["subject"]})
        if not subject:
            raise ValueError("Claim subject must be an existing entity.")
        predicate = _rows(conn, "MATCH (t:KnowledgeType {name:$name}) RETURN t.kind AS kind", {"name": row["predicate"]})
        if not predicate or predicate[0]["kind"] != "relation":
            raise ValueError("Claim predicate must be a registered relation type.")
        object_label = row["object"]
        if row["object_kind"] == "entity":
            obj = _rows(conn, "MATCH (e:KnowledgeEntity {id:$id}) RETURN e.name AS name", {"id": row["object"]})
            if not obj:
                raise ValueError("Claim object must be an existing entity.")
            object_label = obj[0]["name"]
        if row["source"] == "user_asserted":
            message = _rows(conn, "MATCH (m:Message {id:$id}) RETURN m.role AS role,m.content AS content", {"id": row["source_message_id"]})
            if not message or message[0]["role"] != "user" or row["evidence"] not in message[0]["content"]:
                raise ValueError("Claim evidence must be an exact quotation from the cited existing user message.")
        if row["supersedes"]:
            prior = _rows(conn, "MATCH (c:KnowledgeClaim {id:$id}) RETURN c.subject AS subject,c.predicate AS predicate,c.source AS source,c.source_message_id AS source_message_id", {"id": row["supersedes"]})
            if not prior or prior[0]["subject"] != row["subject"] or prior[0]["predicate"] != row["predicate"]:
                raise ValueError("Supersession requires the same subject and predicate.")
            if row["source"] == "inferred" and prior[0]["source"] == "user_asserted":
                raise ValueError("An inference cannot supersede an attributed user assertion.")
            if row["source"] == prior[0]["source"] == "user_asserted":
                sources = _rows(conn, "MATCH (m:Message) WHERE m.id=$old OR m.id=$new RETURN m.id AS id,m.speaker_id AS speaker_id,m.session_id AS session_id", {"old": prior[0]["source_message_id"], "new": row["source_message_id"]})
                by_id = {item["id"]: item for item in sources}
                old, new = by_id.get(prior[0]["source_message_id"]), by_id.get(row["source_message_id"])
                if not old or not new or old["speaker_id"] != new["speaker_id"] or (not old["speaker_id"] and old["session_id"] != new["session_id"]):
                    raise ValueError("A claim cannot supersede another speaker's assertion or an unidentified speaker from another session.")
            if _rows(conn, "MATCH (n:KnowledgeClaim)-[:KNOWLEDGE_SUPERSEDES]->(c:KnowledgeClaim {id:$id}) RETURN n.id AS id", {"id": row["supersedes"]}):
                raise ValueError("Claim has already been superseded; append to its current successor.")
        params = row | {"provenance": "user_asserted_extraction_unverified" if row["source"] == "user_asserted" else "generated_unverified",
                        "search": (subject[0]["name"] + " " + row["predicate"] + " " + object_label).casefold(), "now": _now()}
        _rows(conn, "CREATE (:KnowledgeClaim {id:$id,subject:$subject,predicate:$predicate,object:$object,object_kind:$object_kind,source:$source,provenance:$provenance,source_message_id:$source_message_id,evidence:$evidence,supersedes:$supersedes,extraction_generated:true,search_text:$search,created_at:$now})", params)
        for label, table, key, target in (("KNOWLEDGE_SUBJECT", "KnowledgeEntity", "id", row["subject"]),
                                          ("KNOWLEDGE_PREDICATE", "KnowledgeType", "name", row["predicate"])):
            _rows(conn, f"MATCH (c:KnowledgeClaim {{id:$id}}),(n:{table} {{{key}:$target}}) CREATE (c)-[:{label}]->(n)", {"id": row["id"], "target": target})
        for label, table, target in (("KNOWLEDGE_OBJECT", "KnowledgeEntity", row["object"] if row["object_kind"] == "entity" else ""),
                                      ("KNOWLEDGE_EVIDENCE", "Message", row["source_message_id"]),
                                      ("KNOWLEDGE_SUPERSEDES", "KnowledgeClaim", row["supersedes"])):
            if target:
                _rows(conn, f"MATCH (c:KnowledgeClaim {{id:$id}}),(n:{table} {{id:$target}}) CREATE (c)-[:{label}]->(n)", {"id": row["id"], "target": target})
        added["claims"].append(row["id"])

    def list_knowledge_types(self, limit=200):
        from .memory import _rows, _limit
        limit = _limit(limit, 1000)
        with self._operation() as conn:
            return _rows(conn, f"MATCH (n:KnowledgeType) RETURN n.name AS name,n.kind AS kind,n.description AS description,n.created_at AS created_at ORDER BY n.kind,n.name LIMIT {limit}")

    def list_knowledge_entities(self, limit=200, type_name=None):
        from .memory import _rows, _limit
        limit = _limit(limit, 1000)
        condition, params = "", {}
        if type_name is not None:
            _identifier(type_name, "Entity type", _TYPE)
            condition, params = " WHERE n.type_name=$type", {"type": type_name}
        with self._operation() as conn:
            return _rows(conn, "MATCH (n:KnowledgeEntity)" + condition + f" RETURN n.id AS id,n.type_name AS type,n.name AS name,n.description AS description,n.created_at AS created_at ORDER BY n.created_at DESC,n.id LIMIT {limit}", params)

    def _knowledge_rows(self, *, limit, conditions=(), params=None, score="0"):
        from .memory import _rows
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        fields = ",".join(f"c.{key} AS {key}" for key in _CLAIM_FIELDS)
        newer_scope = []
        if params and "speaker" in params: newer_scope.append("sm.speaker_id=$speaker")
        if params and "scope_session" in params: newer_scope.append("sm.session_id=$scope_session")
        newer_where = (" WHERE EXISTS { MATCH (newer)-[:KNOWLEDGE_EVIDENCE]->(sm:Message) WHERE " + " AND ".join(newer_scope) + " }") if newer_scope else ""
        with self._operation() as conn:
            rows = _rows(conn, "MATCH (c:KnowledgeClaim)-[:KNOWLEDGE_SUBJECT]->(s:KnowledgeEntity)" + where +
                         " OPTIONAL MATCH (c)-[:KNOWLEDGE_OBJECT]->(o:KnowledgeEntity) OPTIONAL MATCH (newer:KnowledgeClaim)-[:KNOWLEDGE_SUPERSEDES]->(c)" + newer_where + " OPTIONAL MATCH (c)-[:KNOWLEDGE_EVIDENCE]->(evidence:Message) RETURN " + fields +
                         f",s.name AS subject_name,s.type_name AS subject_type,o.name AS object_name,c.provenance AS provenance,c.extraction_generated AS extraction_generated,c.created_at AS created_at,newer.id AS superseded_by,evidence.speaker_id AS speaker_id,evidence.speaker_source AS speaker_source,{score} AS score ORDER BY score DESC,c.created_at DESC,c.id LIMIT {limit}", params)
        for row in rows:
            row.update(kind="knowledge_claim", verified=False, status="superseded" if row["superseded_by"] else "current",
                       content=f"{row['subject_name']} — {row['predicate']} — {row['object_name'] or row['object']}")
        return rows

    def list_knowledge_claims(self, limit=200, *, subject=None, include_superseded=True):
        from .memory import _limit
        limit = _limit(limit, 1000)
        if type(include_superseded) is not bool:
            raise ValueError("include_superseded must be a boolean.")
        conditions, params = [], {}
        if subject is not None:
            _identifier(subject, "Claim subject")
            conditions.append("c.subject=$subject")
            params["subject"] = subject
        if not include_superseded:
            conditions.append("NOT EXISTS { MATCH (:KnowledgeClaim)-[:KNOWLEDGE_SUPERSEDES]->(c) }")
        return self._knowledge_rows(limit=limit, conditions=conditions, params=params)

    def search_knowledge(self, query, limit=5, max_chars=2400, *, speaker_id=None, session_id=None):
        from .memory import _limit, _STOP_WORDS
        _text(query, "Knowledge query", 200_000, empty=True)
        limit = _limit(limit, 30)
        _limit(max_chars, 100_000)
        terms = []
        for word in re.findall(r"[^\W_]+", query[:4096].casefold(), flags=re.UNICODE):
            if len(word) > 1 and word not in _STOP_WORDS and word not in terms:
                terms.append(word[:80])
            if len(terms) == 8:
                break
        if not terms:
            return []
        params = {f"term{i}": word for i, word in enumerate(terms)}
        condition = "(" + " OR ".join(f"c.search_text CONTAINS $term{i}" for i in range(len(terms))) + ")"
        score = " + ".join(f"CASE WHEN c.search_text CONTAINS $term{i} THEN 1 ELSE 0 END" for i in range(len(terms)))
        conditions = [condition]
        if speaker_id is not None:
            from .speaker_memory import require_speaker
            with self._operation() as conn: params["speaker"] = require_speaker(conn, speaker_id)
            conditions.append("EXISTS { MATCH (c)-[:KNOWLEDGE_EVIDENCE]->(m:Message) WHERE m.speaker_id=$speaker }")
        if session_id is not None:
            params["scope_session"] = session_id
            conditions.append("EXISTS { MATCH (c)-[:KNOWLEDGE_EVIDENCE]->(m:Message) WHERE m.session_id=$scope_session }")
        supersession_scope = []
        if speaker_id is not None: supersession_scope.append("sm.speaker_id=$speaker")
        if session_id is not None: supersession_scope.append("sm.session_id=$scope_session")
        conditions.append("NOT EXISTS { MATCH (newer:KnowledgeClaim)-[:KNOWLEDGE_SUPERSEDES]->(c)" +
                          (",(newer)-[:KNOWLEDGE_EVIDENCE]->(sm:Message) WHERE " + " AND ".join(supersession_scope) if supersession_scope else "") + " }")
        rows = self._knowledge_rows(limit=limit, conditions=conditions, params=params, score=score)
        result = []
        for row in rows:
            # Never truncate evidence into a different quotation or omit provenance.
            if len(json.dumps(result+[row], ensure_ascii=False)) <= max_chars:
                result.append(row)
        return result
