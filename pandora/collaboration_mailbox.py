"""Durable, authenticated planning messages; no model, network or execution APIs.

The host supplies the database path and credentials from operator-owned config.
Node tokens authenticate a sender, not the truth or authority of generated text.
Keep credentials outside prompts, agent-editable files and message payloads.
This module is standalone Python 3.8+ and never imports Pandora runtime state.
"""
import hashlib
import hmac
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


KINDS = frozenset(("intro", "discuss", "propose", "pause"))
MAX_MESSAGE_BYTES = 16384
_NODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_FIELDS = frozenset(("version", "request_id", "sender_id", "recipient_id", "kind", "payload"))


class MailboxError(ValueError):
    pass


class PlanningOnlyError(MailboxError):
    pass


class MailboxPausedError(MailboxError):
    pass


def _node(value):
    if not isinstance(value, str) or not _NODE.fullmatch(value):
        raise MailboxError("Node identity must contain 1–64 letters, digits, dots, underscores or hyphens.")
    return value


def _uuid(value):
    try:
        if not isinstance(value, str) or str(uuid.UUID(value)) != value:
            raise ValueError()
    except (ValueError, AttributeError):
        raise MailboxError("Request identifiers must be canonical UUID strings.")
    return value


def _text(value, maximum):
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(char) < 32 and char not in "\n\r\t" for char in value)):
        raise MailboxError("Message text must be nonempty, bounded text without control characters.")
    return value


def _token(value):
    if not isinstance(value, str) or not 32 <= len(value) <= 512:
        raise MailboxError("Credentials must contain 32–512 characters.")
    try:
        return hashlib.sha256(value.encode("utf-8")).digest()
    except UnicodeError as exc:
        raise MailboxError("Credentials must be valid UTF-8 text.") from exc


def _encoded(value):
    try:
        result = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(result.encode("utf-8")) > MAX_MESSAGE_BYTES:
            raise MailboxError("Message exceeds the mailbox size limit.")
        return result
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise MailboxError("Message must be bounded finite JSON data.") from exc


class CollaborationMailbox:
    """SQLite inbox/outbox bound to one explicit local identity.

    ``send`` is a local host API: its sender cannot be selected by the model.
    ``receive`` requires the remote sender's credential on every call, including
    duplicates. Neither node credentials nor messages can enable execution or
    resume a paused mailbox. Resumption requires a separate operator credential.
    """

    def __init__(self, db_path, local_node_id, node_tokens=None, operator_token=None,
                 max_messages=10000, max_tasks=2000):
        self.local_node_id = _node(local_node_id)
        if not isinstance(node_tokens, dict) or not 1 <= len(node_tokens) <= 16:
            raise MailboxError("Configure 1–16 counterpart node credentials.")
        self._tokens = {}
        for identity, token in node_tokens.items():
            identity = _node(identity)
            if identity == self.local_node_id:
                raise MailboxError("Counterpart identities must differ from the local node.")
            self._tokens[identity] = _token(token)
        if len(set(self._tokens.values())) != len(self._tokens):
            raise MailboxError("Each node requires its own credential.")
        self._operator = _token(operator_token) if operator_token is not None else None
        if self._operator in self._tokens.values():
            raise MailboxError("Operator and node credentials must be different.")
        if (type(max_messages) is not int or not 2 <= max_messages <= 100000
                or type(max_tasks) is not int or not 1 <= max_tasks <= max_messages):
            raise MailboxError("Mailbox capacity must be bounded positive integers.")
        self.max_messages, self.max_tasks = max_messages, max_tasks
        self.path = Path(db_path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT UNIQUE NOT NULL,
                    fingerprint TEXT NOT NULL, envelope TEXT NOT NULL,
                    direction TEXT NOT NULL CHECK(direction IN ('inbound','outbound')),
                    kind TEXT NOT NULL, created REAL NOT NULL, delivered REAL);
                CREATE TABLE IF NOT EXISTS tasks(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT UNIQUE NOT NULL,
                    sender_id TEXT NOT NULL, recipient_id TEXT NOT NULL, title TEXT NOT NULL,
                    text TEXT NOT NULL, acceptance_criteria TEXT NOT NULL, suggested_owner TEXT,
                    status TEXT NOT NULL CHECK(status='proposed'), created REAL NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES messages(request_id));
            """)
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('local_node_id', ?)", (self.local_node_id,))
            if self._meta(db, "local_node_id") != self.local_node_id:
                raise MailboxError("This mailbox belongs to a different local node.")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('mode', 'planning_only')")
            if self._meta(db, "mode") != "planning_only":
                raise PlanningOnlyError("Only planning-only mailboxes are supported.")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('paused', '0')")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('pause_reason', '')")
            db.commit()

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(str(self.path), timeout=5, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=FULL")
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def _meta(db, name):
        row = db.execute("SELECT value FROM metadata WHERE key=?", (name,)).fetchone()
        return row[0] if row else None

    def _envelope(self, envelope):
        if not isinstance(envelope, dict) or set(envelope) != _FIELDS:
            raise MailboxError("Message envelope requires exactly version, request_id, sender_id, recipient_id, kind and payload.")
        if type(envelope["version"]) is not int or envelope["version"] != 1:
            raise MailboxError("Unsupported message version.")
        _uuid(envelope["request_id"])
        for field in ("sender_id", "recipient_id"):
            if _node(envelope[field]) not in set(self._tokens) | {self.local_node_id}:
                raise MailboxError("Unknown node identity.")
        if envelope["sender_id"] == envelope["recipient_id"]:
            raise MailboxError("Sender and recipient must be different nodes.")
        kind = envelope["kind"]
        if not isinstance(kind, str) or kind not in KINDS:
            raise PlanningOnlyError("Only intro, discuss, propose and pause messages are permitted; execution is unavailable.")
        payload = envelope["payload"]
        allowed = {"text", "reply_to"}
        if kind == "propose":
            allowed |= {"title", "acceptance_criteria", "suggested_owner"}
        if not isinstance(payload, dict) or "text" not in payload or set(payload) - allowed:
            raise MailboxError("Unsupported planning message fields.")
        _text(payload["text"], 4000)
        if "reply_to" in payload:
            _uuid(payload["reply_to"])
        if "title" in payload:
            _text(payload["title"], 160)
        if "acceptance_criteria" in payload:
            criteria = payload["acceptance_criteria"]
            if not isinstance(criteria, list) or not 1 <= len(criteria) <= 12:
                raise MailboxError("Acceptance criteria require 1–12 bounded strings.")
            for criterion in criteria:
                _text(criterion, 500)
        if "suggested_owner" in payload and _node(payload["suggested_owner"]) not in set(self._tokens) | {self.local_node_id}:
            raise MailboxError("Suggested owner must name a known node; suggestions do not assign ownership.")
        return json.loads(_encoded(envelope))

    @staticmethod
    def _message(row, duplicate=False):
        return dict(json.loads(row["envelope"]), seq=row["seq"], direction=row["direction"],
                    delivered=row["delivered"] is not None, created=row["created"], duplicate=duplicate,
                    provenance="machine_generated_untrusted", mode="planning_only")

    def _store(self, envelope, direction):
        envelope = self._envelope(envelope)
        encoded = _encoded(envelope)
        fingerprint = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM messages WHERE request_id=?", (envelope["request_id"],)).fetchone()
            if row:
                if row["fingerprint"] != fingerprint or row["direction"] != direction:
                    raise MailboxError("Request UUID was already used for different content.")
                return self._message(row, duplicate=True)
            if self._meta(db, "mode") != "planning_only":
                raise PlanningOnlyError("Execution is not implemented by this mailbox.")
            if self._meta(db, "paused") == "1" and envelope["kind"] != "pause":
                raise MailboxPausedError("Collaboration is paused; only the operator can resume it.")
            # Reserve one durable control message so a full normal queue can
            # still propagate its final pause to the counterpart.
            capacity = self.max_messages if envelope["kind"] == "pause" else self.max_messages - 1
            if db.execute("SELECT COUNT(*) FROM messages").fetchone()[0] >= capacity:
                raise MailboxError("Mailbox message capacity reached.")
            kind, payload, now = envelope["kind"], envelope["payload"], time.time()
            if kind == "propose" and db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] >= self.max_tasks:
                raise MailboxError("Mailbox proposal capacity reached.")
            db.execute("INSERT INTO messages(request_id,fingerprint,envelope,direction,kind,created) VALUES(?,?,?,?,?,?)",
                       (envelope["request_id"], fingerprint, encoded, direction, kind, now))
            if kind == "propose":
                db.execute("INSERT INTO tasks(task_id,sender_id,recipient_id,title,text,acceptance_criteria,suggested_owner,status,created) VALUES(?,?,?,?,?,?,?,'proposed',?)",
                           (envelope["request_id"], envelope["sender_id"], envelope["recipient_id"], payload.get("title", ""),
                            payload["text"], json.dumps(payload.get("acceptance_criteria", [])), payload.get("suggested_owner"), now))
            if kind == "pause":
                db.execute("UPDATE metadata SET value='1' WHERE key='paused'")
                db.execute("UPDATE metadata SET value=? WHERE key='pause_reason'", (payload["text"],))
            row = db.execute("SELECT * FROM messages WHERE request_id=?", (envelope["request_id"],)).fetchone()
            db.commit()
            return self._message(row)

    def send(self, kind, payload, recipient_id, request_id=None):
        return self._store(dict(version=1, request_id=str(uuid.uuid4()) if request_id is None else request_id, sender_id=self.local_node_id,
                                recipient_id=recipient_id, kind=kind, payload=payload), "outbound")

    @staticmethod
    def transport_envelope(message):
        """Copy only wire fields from a local receipt; authentication stays separate."""
        if not isinstance(message, dict) or not _FIELDS <= set(message):
            raise MailboxError("A complete stored message is required for transport.")
        return json.loads(_encoded({key: message[key] for key in _FIELDS}))

    def pause(self, request_id, reason, recipient_id=None):
        """Pause locally and queue a control message; stopping needs no operator grant."""
        if recipient_id is None:
            if len(self._tokens) != 1:
                raise MailboxError("Select the counterpart for the pause control message.")
            recipient_id = next(iter(self._tokens))
        return self.send("pause", {"text": reason}, recipient_id, request_id)

    def receive(self, envelope, *, token):
        envelope = self._envelope(envelope)
        expected = self._tokens.get(envelope["sender_id"])
        try:
            supplied = _token(token)
        except MailboxError:
            raise PermissionError("Node authentication failed.")
        if (expected is None or envelope["recipient_id"] != self.local_node_id
                or not hmac.compare_digest(supplied, expected)):
            raise PermissionError("Node authentication failed.")
        return self._store(envelope, "inbound")

    @staticmethod
    def _limit(limit):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise MailboxError("Read limit must be 1–100 records.")
        return limit

    def list_messages(self, limit=50, after_seq=0):
        self._limit(limit)
        if type(after_seq) is not int or after_seq < 0:
            raise MailboxError("Message cursor must be a nonnegative integer.")
        with self._connection() as db:
            return [self._message(row) for row in db.execute("SELECT * FROM messages WHERE seq>? ORDER BY seq LIMIT ?", (after_seq, limit))]

    def read_message(self, request_id):
        _uuid(request_id)
        with self._connection() as db:
            row = db.execute("SELECT * FROM messages WHERE request_id=?", (request_id,)).fetchone()
            return self._message(row) if row else None

    def export_unacknowledged(self, limit=50):
        self._limit(limit)
        with self._connection() as db:
            paused = self._meta(db, "paused") == "1"
            rows = db.execute("SELECT envelope FROM messages WHERE direction='outbound' AND delivered IS NULL AND (?=0 OR kind='pause') ORDER BY seq LIMIT ?", (int(paused), limit))
            return [json.loads(row[0]) for row in rows]

    def acknowledge_delivery(self, request_id):
        _uuid(request_id)
        with self._connection() as db:
            cursor = db.execute("UPDATE messages SET delivered=COALESCE(delivered,?) WHERE request_id=? AND direction='outbound'", (time.time(), request_id))
            return cursor.rowcount == 1

    @staticmethod
    def _task(row):
        result = dict(row)
        result["acceptance_criteria"] = json.loads(result["acceptance_criteria"])
        result.update(provenance="machine_generated_untrusted", ownership="suggested_only", execution_allowed=False)
        return result

    def list_tasks(self, limit=50):
        self._limit(limit)
        with self._connection() as db:
            return [self._task(row) for row in db.execute("SELECT * FROM tasks ORDER BY seq DESC LIMIT ?", (limit,))]

    def read_task(self, task_id):
        _uuid(task_id)
        with self._connection() as db:
            row = db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            return self._task(row) if row else None

    def status(self):
        with self._connection() as db:
            return dict(local_node_id=self.local_node_id, mode="planning_only", execution_allowed=False,
                        paused=self._meta(db, "paused") == "1", pause_reason=self._meta(db, "pause_reason"),
                        messages=db.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
                        proposals=db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
                        unacknowledged=db.execute("SELECT COUNT(*) FROM messages WHERE direction='outbound' AND delivered IS NULL").fetchone()[0])

    def operator_resume(self, *, token):
        try:
            supplied = _token(token)
        except MailboxError:
            raise PermissionError("Operator authentication failed.")
        if self._operator is None or not hmac.compare_digest(self._operator, supplied):
            raise PermissionError("Operator authentication failed.")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE metadata SET value='0' WHERE key='paused'")
            db.execute("UPDATE metadata SET value='' WHERE key='pause_reason'")
            db.commit()
        return self.status()

    def claim_task(self, *args, **kwargs):
        raise PlanningOnlyError("Task claiming is forbidden in planning-only collaboration.")

    def start_task(self, *args, **kwargs):
        raise PlanningOnlyError("Task execution is unavailable; operator-owned capability changes are required.")

    execute_task = start_task
