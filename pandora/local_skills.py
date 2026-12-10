"""Versioned local skills as bounded graph data; this module never executes code.

Workflows contain only fixed primitive actions. JavaScript definitions are opaque
source for the separately isolated runner, whose returned actions must pass the
same primitive validator and the caller's live policy before dispatch.
"""
from __future__ import annotations

import hashlib
import json
import re

SKILL_SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS LocalSkill(id STRING, current_revision INT64, enabled BOOL, updated_at STRING, PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS LocalSkillRevision(id STRING, skill_id STRING, revision INT64, kind STRING, definition_json STRING, source STRING, activity_id STRING, request_hash STRING, operation STRING, created_at STRING, PRIMARY KEY(id))",
    "CREATE REL TABLE IF NOT EXISTS HAS_SKILL_REVISION(FROM LocalSkill TO LocalSkillRevision)",
    "CREATE REL TABLE IF NOT EXISTS PREVIOUS_SKILL_REVISION(FROM LocalSkillRevision TO LocalSkillRevision)",
    "CREATE REL TABLE IF NOT EXISTS SKILL_ACTIVITY(FROM LocalSkillRevision TO Activity)",
)
PRIMITIVE_ACTIONS = frozenset({"email_owner", "wait", "gesture", "change_outfit", "journal", "write_draft", "image_draft", "read_skill", "read_self", "walk", "speak",
                               "remove_knowledge", "remove_skill", "remove_artifact", "adjust_self", "recolor_outfit",
                               "read_knowledge", "update_knowledge", "update_agenda", "ask_user", "generate_image", "export_draft", "mini_task"})
MAX_SKILL_BYTES = 4 * 1024**2
MAX_CODE_CHARS = 262144
_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_ACTIVITY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z")


class SkillConflictError(ValueError):
    """The expected revision or trusted replay no longer matches."""


class SkillDisabledError(ValueError):
    """A user disabled this skill, including its older revisions."""


def _json(value):
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > MAX_SKILL_BYTES:
            raise ValueError("Skill JSON exceeds 4 MiB; split this workflow into reusable skills or use a VM project.")
    except (TypeError, OverflowError, RecursionError, UnicodeError) as exc:
        raise ValueError("Skill must be finite JSON data.") from exc
    return encoded


def _text(value, name, maximum, *, empty=False):
    if not isinstance(value, str) or len(value) > maximum or (not empty and not value.strip()):
        raise ValueError(f"{name} must contain {'0' if empty else '1'}–{maximum} characters.")
    if any(ord(c) < 32 and c not in "\n\r\t" for c in value):
        raise ValueError(f"{name} contains an invalid control character.")
    return value


def validate_skill_id(identifier):
    if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
        raise ValueError("Skill id must be 1–64 lowercase letters, digits, underscores or hyphens, starting with a letter.")
    return identifier


def _revision(value, *, creating=False):
    if type(value) is not int or not (0 if creating else 1) <= value <= 2_147_483_647:
        raise ValueError("Skill revision must be a bounded integer" + (" (zero creates a skill)." if creating else "."))
    return value


def validate_skill_steps(steps):
    """Validate 1–4 primitives using their existing reflection parameter caps."""
    value = json.loads(_json(steps))
    if not isinstance(value, list) or not 1 <= len(value) <= 4:
        raise ValueError("A workflow must contain one to four steps.")
    from .reflection import validate_plan  # Lazy: reflection delegates skill definitions here.
    normalized = []
    for step in value:
        if not isinstance(step, dict) or set(step) != {"action", "parameters"}:
            raise ValueError("Each skill step must contain exactly action and parameters.")
        if not isinstance(step["action"], str) or step["action"] not in PRIMITIVE_ACTIONS:
            raise ValueError("Skill steps allow only fixed primitive actions; recursive or capability-changing actions are forbidden.")
        params = step['parameters']
        if step['action'] == 'export_draft' and isinstance(params, dict) and 'from_step' in params:
            source = params['from_step']
            if (set(params) != {'from_step'} or type(source) is not int or not 0 <= source < len(normalized)
                    or normalized[source]['action'] not in {'write_draft', 'image_draft'}):
                raise ValueError('Workflow export from_step must name an earlier public draft step, with no other parameters.')
            normalized.append(step)
            continue
        plan = validate_plan({"intent": "Validate a stored skill step", "action": step["action"],
                              "parameters": step["parameters"], "appraisal": {}, "summary": "Stored primitive action"})
        normalized.append({"action": plan["action"], "parameters": plan["parameters"]})
    for action in ("update_agenda", "adjust_self"):
        if sum(step["action"] == action for step in normalized) > 1:
            raise ValueError(f"A skill may perform {action} at most once per run.")
    _json(normalized)
    return normalized


def validate_skill_definition(definition):
    """Exact update_skill schema: common metadata plus XOR workflow or JS source."""
    value = json.loads(_json(definition))
    common = {"id", "name", "description", "expected_revision"}
    if not isinstance(value, dict) or set(value) not in (common | {"steps"}, common | {"code"}):
        raise ValueError("A skill requires id, name, description, expected_revision and exactly one of steps or code.")
    validate_skill_id(value["id"])
    _text(value["name"], "Skill name", 120)
    _text(value["description"], "Skill description", 1000, empty=True)
    _revision(value["expected_revision"], creating=True)
    if value['expected_revision'] == 0 and re.fullmatch(r'(?:code-[a-f0-9]{24}|[a-f0-9]{32})', value['id']):
        raise ValueError('Proposal and activity identifiers cannot name a new skill. Use the installed skill id for adoption.')
    if "steps" in value:
        value["steps"] = validate_skill_steps(value["steps"])
    else:
        _text(value["code"], "JavaScript source", MAX_CODE_CHARS)
    _json(value)
    return value


def validate_skill_reference(reference):
    value = json.loads(_json(reference))
    if not isinstance(value, dict) or set(value) != {"id", "revision"}:
        raise ValueError("A skill run must pin exactly id and revision.")
    validate_skill_id(value["id"])
    _revision(value["revision"])
    return value


def validate_skill_update(params):
    """Full definitions or exact patches with optional regression selection."""
    if not isinstance(params, dict):
        raise ValueError('A skill update must be an object.')
    if 'proposal_id' in params:
        from .proposal_adoption import validate_proposal_adoption
        return validate_proposal_adoption(params)
    if 'edits' in params:
        from .skill_patches import validate_patch_request
        return validate_patch_request(params)
    value = validate_skill_definition({key: item for key, item in params.items() if key != 'from_test'})
    if 'from_test' in params:
        identifier = params['from_test']
        if not isinstance(identifier, str) or not re.fullmatch(r'[a-f0-9]{32}', identifier):
            raise ValueError('from_test must identify a completed saved test activity.')
        if value['expected_revision'] == 0:
            raise ValueError('Test-before-save applies to an existing skill with a saved suite.')
        value['from_test'] = identifier
    return value


def validate_skill_run(params):
    """Pinned reference plus optional data, isolated from trusted host context."""
    if not isinstance(params, dict) or set(params) not in ({'id', 'revision'}, {'id', 'revision', 'input'}, {'id', 'revision', 'input_ref'}):
        raise ValueError('run_skill requires id, revision and optional input OR input_ref.')
    result = validate_skill_reference({key: params[key] for key in ('id', 'revision')})
    if 'input_ref' in params:
        from .skill_input_sources import INPUT_REF
        if not isinstance(params['input_ref'], str) or not INPUT_REF.fullmatch(params['input_ref']):
            raise ValueError('input_ref must be a current user JSON source reference.')
        return result | {'input_ref': params['input_ref']}
    if 'input' not in params:
        return result
    value = params['input']
    if not isinstance(value, dict):
        raise ValueError('Skill input must be a JSON object.')
    pending = [(value, 0)]
    count = 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if depth > 8 or count > 512:
            raise ValueError('Skill input exceeds depth 8 or 512 values.')
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError('Skill input keys must be strings.')
            pending.extend((child, depth + 1) for child in item.values())
        elif type(item) is list:
            pending.extend((child, depth + 1) for child in item)
        elif item is not None and type(item) not in (str, bool, int, float):
            raise ValueError('Skill input must contain only finite JSON data.')
    encoded = _json(value)
    if len(encoded.encode('utf-8')) > 3000:
        raise ValueError('Skill input exceeds 3000 UTF-8 bytes.')
    # Validation/hashes may sort keys; actual task data retains its column order.
    return result | {'input': json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))}


def skill_context(definition, params, context):
    params = validate_skill_run(params)
    if 'input_ref' in params:
        raise ValueError('input_ref must be resolved from its foreground user turn before execution.')
    if 'input' not in params:
        return dict(context)
    if definition['kind'] != 'javascript':
        raise ValueError('Workflow skills do not accept input; their steps are fixed.')
    return dict(context) | {'input': params['input']}


_RETURN = ("r.id AS revision_id,r.skill_id AS skill_id,r.revision AS revision,r.kind AS kind,"
           "r.definition_json AS definition_json,r.source AS source,r.activity_id AS activity_id,"
           "r.request_hash AS request_hash,r.operation AS operation,r.created_at AS created_at")


def _decode(row):
    definition = json.loads(row["definition_json"])
    return {**definition, "revision": row["revision"], "revision_id": row["revision_id"], "kind": row["kind"],
            "source": row["source"], "activity_id": row["activity_id"], "operation": row["operation"],
            "created_at": row["created_at"], "provenance": "user_authored" if row["source"] == "user" else "assistant_generated_unverified"}


def migrate_skill_schema(connection):
    """Fixed application migration; no model-selected table or property names."""
    from .memory import _rows
    columns = _rows(connection, "CALL table_info('LocalSkill') RETURN name")
    if "enabled" not in {row["name"] for row in columns}:
        _rows(connection, "ALTER TABLE LocalSkill ADD enabled BOOL DEFAULT true")
        rows = _rows(connection, "MATCH (s:LocalSkill)-[:HAS_SKILL_REVISION]->(r:LocalSkillRevision) WHERE r.revision=s.current_revision RETURN s.id AS id,r.definition_json AS payload")
        for row in rows:
            _rows(connection, "MATCH (s:LocalSkill {id:$id}) SET s.enabled=$enabled",
                  {"id": row["id"], "enabled": json.loads(row["payload"])["enabled"]})


class LocalSkillsMixin:
    def _skill_write(self, request, *, source, activity_id, operation, initial_enabled=True):
        from .memory import _rows, _now
        from .owned_trash import assert_not_trashed
        if source not in ("user", "reflection", "maintenance"):
            raise ValueError("Skill source must be user, reflection or maintenance.")
        if type(initial_enabled) is not bool or not initial_enabled and (source != 'user' or operation != 'update' or request.get('expected_revision') != 0):
            raise ValueError('Disabled initial definitions are only supported for user imports of new skills.')
        if source == "reflection":
            if not isinstance(activity_id, str) or not _ACTIVITY_ID.fullmatch(activity_id):
                raise ValueError("A reflection skill write requires a trusted activity id.")
        elif activity_id is not None:
            raise ValueError("Non-reflection skill writes do not accept reflection activity ids.")
        if operation == "set_enabled" and source != "user":
            raise ValueError("Only the user interface may enable or disable a skill.")
        request_hash = hashlib.sha256(json.dumps({"request": request, "source": source, "operation": operation},
                                                ensure_ascii=False, allow_nan=False, sort_keys=True,
                                                separators=(",", ":")).encode("utf-8")).hexdigest()
        with self._operation(write=True) as conn:
            if activity_id:
                if not _rows(conn, "MATCH (a:Activity {id:$activity}) RETURN a.id AS id", {"activity": activity_id}):
                    raise ValueError("Unknown trusted skill activity.")
                replay = _rows(conn, "MATCH (r:LocalSkillRevision {activity_id:$activity}) RETURN " + _RETURN, {"activity": activity_id})
                if replay:
                    if len(replay) != 1 or replay[0]["request_hash"] != request_hash:
                        raise SkillConflictError("This activity already saved a different skill revision.")
                    return _decode(replay[0])
            assert_not_trashed(conn, "skill", request["id"])
            heads = _rows(conn, "MATCH (s:LocalSkill {id:$id}) RETURN s.current_revision AS revision", {"id": request["id"]})
            current = int(heads[0]["revision"]) if heads else 0
            if current != request["expected_revision"]:
                raise SkillConflictError(f"Skill revision changed: expected {request['expected_revision']}, current {current}.")
            if current >= 2_147_483_647:
                raise SkillConflictError("Skill revision limit reached.")
            previous = []
            if current:
                previous = _rows(conn, "MATCH (r:LocalSkillRevision {id:$id}) RETURN " + _RETURN, {"id": f"{request['id']}:{current}"})
                if not previous:
                    raise RuntimeError("Skill head has no immutable revision.")
            if operation == "set_enabled":
                if not previous:
                    raise SkillConflictError("Cannot enable or disable a missing skill.")
                definition = json.loads(previous[0]["definition_json"])
                definition["enabled"] = request["enabled"]
            else:
                definition = {key: value for key, value in request.items() if key != "expected_revision"}
                definition["enabled"] = json.loads(previous[0]["definition_json"])["enabled"] if previous else initial_enabled
            revision = current + 1
            row = {"revision_id": f"{request['id']}:{revision}", "skill_id": request["id"], "revision": revision,
                   "kind": "workflow" if "steps" in definition else "javascript", "definition_json": _json(definition),
                   "source": source, "activity_id": activity_id or "", "request_hash": request_hash,
                   "operation": operation, "created_at": _now()}
            _rows(conn, "CREATE (:LocalSkillRevision {id:$revision_id,skill_id:$skill_id,revision:$revision,kind:$kind,definition_json:$definition_json,source:$source,activity_id:$activity_id,request_hash:$request_hash,operation:$operation,created_at:$created_at})", row)
            _rows(conn, "MERGE (s:LocalSkill {id:$id}) SET s.current_revision=$revision,s.enabled=$enabled,s.updated_at=$now",
                  {"id": request["id"], "revision": revision, "enabled": definition["enabled"], "now": row["created_at"]})
            _rows(conn, "MATCH (s:LocalSkill {id:$id}),(r:LocalSkillRevision {id:$revision}) CREATE (s)-[:HAS_SKILL_REVISION]->(r)",
                  {"id": request["id"], "revision": row["revision_id"]})
            if previous:
                _rows(conn, "MATCH (r:LocalSkillRevision {id:$id}),(p:LocalSkillRevision {id:$previous}) CREATE (r)-[:PREVIOUS_SKILL_REVISION]->(p)",
                      {"id": row["revision_id"], "previous": previous[0]["revision_id"]})
            if activity_id:
                _rows(conn, "MATCH (r:LocalSkillRevision {id:$id}),(a:Activity {id:$activity}) CREATE (r)-[:SKILL_ACTIVITY]->(a)",
                      {"id": row["revision_id"], "activity": activity_id})
        return _decode(row)

    def update_skill(self, definition, *, source="user", activity_id=None):
        return self._skill_write(validate_skill_definition(definition), source=source, activity_id=activity_id, operation="update")

    def create_skill(self, identifier, name, description, steps=None, *, code=None, source="user", activity_id=None):
        definition = {"id": identifier, "name": name, "description": description, "expected_revision": 0}
        if steps is not None: definition["steps"] = steps
        if code is not None: definition["code"] = code
        return self.update_skill(definition, source=source, activity_id=activity_id)

    def revise_skill(self, identifier, name, description, steps=None, *, code=None, expected_revision, source="user", activity_id=None):
        definition = {"id": identifier, "name": name, "description": description, "expected_revision": expected_revision}
        if steps is not None: definition["steps"] = steps
        if code is not None: definition["code"] = code
        return self.update_skill(definition, source=source, activity_id=activity_id)

    def set_skill_enabled(self, identifier, enabled, *, expected_revision, source="user"):
        validate_skill_id(identifier); _revision(expected_revision)
        if type(enabled) is not bool:
            raise ValueError("Skill enabled state must be a boolean.")
        return self._skill_write({"id": identifier, "enabled": enabled, "expected_revision": expected_revision},
                                 source=source, activity_id=None, operation="set_enabled")

    def get_skill(self, identifier, revision=None):
        from .memory import _rows
        from .owned_trash import is_trashed
        validate_skill_id(identifier)
        if revision is not None: _revision(revision)
        if self._graph is None and not self.path.exists() and not self._closed:
            return None
        with self._operation() as conn:
            if is_trashed(conn, "skill", identifier): return None
            heads = _rows(conn, "MATCH (s:LocalSkill {id:$id}) RETURN s.current_revision AS revision", {"id": identifier})
            if not heads: return None
            current = int(heads[0]["revision"])
            rows = _rows(conn, "MATCH (r:LocalSkillRevision {id:$id}) RETURN " + _RETURN, {"id": f"{identifier}:{revision or current}"})
            if not rows: return None
            head = rows if revision is None or revision == current else _rows(conn, "MATCH (r:LocalSkillRevision {id:$id}) RETURN " + _RETURN, {"id": f"{identifier}:{current}"})
        return {**_decode(rows[0]), "current_revision": current, "current_enabled": json.loads(head[0]["definition_json"])["enabled"]}

    def resolve_skill(self, identifier, revision):
        """Pin existing source, while honoring the user's current enabled state."""
        row = self.get_skill(identifier, _revision(revision))
        if row is None: raise ValueError("Unknown skill revision.")
        if not row["current_enabled"]: raise SkillDisabledError("This skill is currently disabled.")
        return row

    def list_skills(self, *, include_disabled=False, limit=100):
        from .memory import _rows, _limit
        if type(include_disabled) is not bool: raise ValueError("include_disabled must be a boolean.")
        limit = _limit(limit, 200)
        if self._graph is None and not self.path.exists() and not self._closed: return []
        with self._operation() as conn:
            enabled = " AND NOT EXISTS { MATCH (t:TrashEntry) WHERE t.kind='skill' AND t.item_id=s.id AND t.state<>'restored' }"
            if not include_disabled: enabled += " AND s.enabled=true"
            rows = _rows(conn, "MATCH (s:LocalSkill)-[:HAS_SKILL_REVISION]->(r:LocalSkillRevision) WHERE r.revision=s.current_revision" + enabled + " RETURN " + _RETURN + f" ORDER BY r.created_at DESC LIMIT {limit}")
        result = []
        for row in rows:
            value = _decode(row)
            if not include_disabled and not value["enabled"]: continue
            steps = value.pop("steps", [])
            code = value.pop("code", None)
            value.update(step_count=len(steps), actions=[step["action"] for step in steps], code_chars=len(code) if code is not None else 0)
            result.append(value)
            if len(result) >= limit: break
        return result

    def skill_history(self, identifier, limit=50):
        from .memory import _rows, _limit
        validate_skill_id(identifier); limit = _limit(limit, 200)
        if self._graph is None and not self.path.exists() and not self._closed: return []
        with self._operation() as conn:
            rows = _rows(conn, "MATCH (r:LocalSkillRevision {skill_id:$id}) RETURN " + _RETURN + f" ORDER BY r.revision DESC LIMIT {limit}", {"id": identifier})
        return [_decode(row) for row in rows]
