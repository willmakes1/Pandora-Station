"""Speaker-scoped questions and their actual replies, independent of the active agenda."""
from datetime import datetime
import json
import re
import uuid


QUESTION_SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS PendingQuestion(id STRING, session_id STRING, speaker_id STRING, "
    "agenda_id STRING, status STRING, payload STRING, updated_at STRING, PRIMARY KEY(id))",
)
_FIELDS = "q.payload AS payload"
_NUMBER = re.compile(r"(?:^|\s)(\d{1,2})[.)]\s+")


def autonomous_decision_receipt(text, options=()):
    """Redirect a stale question call without inventing an answer or creating a wait."""
    from .persona import AUTONOMOUS_DECISION_GUIDE
    return {"status": "decision_needed", "waiting_for_user": False, "question_created": False,
            "proposed_question": text, "options": list(options),
            "instruction": AUTONOMOUS_DECISION_GUIDE,
            "provenance": "host_decision_policy", "executed": False}


def _normal(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def idle_draft_preview(action, result, context):
    """Keep a saved draft that quotes a pending decision from asking it again in chat."""
    text = result.get("text", result.get("prompt", ""))
    waiting = context.get("question_state", {}).get("waiting", ())
    if not waiting or not text:
        return text
    body = " " + _normal(text) + " "
    for row in waiting:
        question = _normal(row.get("question", "").partition("?")[0])
        if not question or f" {question} " not in body:
            continue
        if len(question.split()) < 4 and not any(_normal(line) == question for line in text.splitlines()):
            continue
        return "Journal entry saved." if action == "journal" else "Draft saved in Memory → Drafts."
    return text


def agenda_options(text):
    """Recover only an actual numbered list (never invent choices from an open question)."""
    markers = list(_NUMBER.finditer(text))
    if not 2 <= len(markers) <= 12 or [int(m[1]) for m in markers] != list(range(1, len(markers) + 1)):
        return []
    values = []
    for index, match in enumerate(markers):
        value = text[match.end():markers[index + 1].start() if index + 1 < len(markers) else len(text)]
        value = re.split(r"[.!?;](?:\s|$)|\r?\n", value, maxsplit=1)[0].strip(" ,;.")
        if not value or len(value) > 120:
            return []
        values.append(value)
    return values


def _render(prompt, options):
    if not options or all(option.casefold() in prompt.casefold() for option in options):
        return prompt
    return prompt + "\n" + "\n".join(f"{index}. {item}" for index, item in enumerate(options, 1))


def _scope(session_id, speaker_id):
    if speaker_id is None:
        return "q.session_id=$session", {"session": session_id}
    if speaker_id:
        return "q.speaker_id=$speaker", {"speaker": speaker_id}
    return "q.session_id=$session AND q.speaker_id=''", {"session": session_id}


def _records(conn, session_id, speaker_id, status):
    from .memory import _rows
    scope, params = _scope(session_id, speaker_id)
    rows = _rows(conn, f"MATCH (q:PendingQuestion) WHERE ({scope}) AND q.status=$status "
                 f"RETURN {_FIELDS} ORDER BY q.updated_at DESC", dict(params, status=status))
    return [json.loads(row["payload"]) for row in rows]


def _save(conn, record):
    from .memory import _rows
    _rows(conn, "MERGE (q:PendingQuestion {id:$id}) SET q.session_id=$session_id,q.speaker_id=$speaker_id,"
          "q.agenda_id=$agenda_id,q.status=$status,q.payload=$payload,q.updated_at=$updated_at",
          {key: record[key] for key in ("id", "session_id", "speaker_id", "agenda_id", "status", "updated_at")}
          | {"payload": json.dumps(record, ensure_ascii=False)})


def _question(session_id, speaker_id, agenda, prompt, options, activity_id, timestamp):
    return dict(id=uuid.uuid4().hex, session_id=session_id, speaker_id=speaker_id or "",
                agenda_id=agenda.get("id", "") if agenda.get("text") else "",
                agenda_text=agenda.get("text", ""), prompt=prompt, options=options, text=_render(prompt, options),
                activity_id=activity_id, message_id="", status="waiting", needs_presentation=False,
                created_at=timestamp, updated_at=timestamp, answer_text="", answer_message_id="")


def _current(conn):
    from .memory import _rows
    rows = _rows(conn, "MATCH (a:AgendaRevision) RETURN a.id AS id,a.text AS text,a.seq AS seq,a.created_at AS created_at "
                 "ORDER BY a.seq DESC LIMIT 1")
    return rows[0] if rows else {}


def _restore_legacy(store, conn, session_id, agenda):
    """Old transcripts lacked an explicit link. Require an actual receipt AND its displayed message."""
    from .memory import _rows
    if not session_id or not agenda.get("text"):
        return
    key = (session_id, agenda["id"])
    if key in store._checked_question_history:
        return
    if _rows(conn, "MATCH (q:PendingQuestion {session_id:$session,agenda_id:$agenda}) RETURN q.id LIMIT 1",
             {"session": session_id, "agenda": agenda["id"]}):
        return
    candidates = _rows(conn, "MATCH (a:Activity {status:'completed'}) WHERE a.payload CONTAINS $action "
                       "AND a.payload CONTAINS $provenance RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 64",
                       {"action": '"action": "ask_user"', "provenance": '"assistant_generated_question"'})
    for row in candidates:
        activity = json.loads(row["payload"])
        plan, result = activity.get("plan") or {}, activity.get("result") or {}
        if (plan.get("action") != "ask_user" or plan.get("intent") != agenda["text"]
                or not isinstance(result, dict) or result.get("question_id") or not result.get("text")
                or result.get("provenance") != "assistant_generated_question"):
            continue
        if datetime.fromisoformat(activity["updated_at"]) < datetime.fromisoformat(agenda["created_at"]):
            continue
        matches = _rows(conn, "MATCH (m:Message {session_id:$session,role:'assistant',content:$prompt}) "
                        "RETURN m.id AS id,m.created_at AS created_at,m.seq AS seq ORDER BY seq DESC",
                        {"session": session_id, "prompt": result["text"]})
        stamp = datetime.fromisoformat(activity["updated_at"])
        displayed = next((m for m in matches if 0 <= (datetime.fromisoformat(m["created_at"]) - stamp).total_seconds() <= 60), None)
        if not displayed:
            continue
        speaker = (activity.get("context", {}).get("current_speaker") or {}).get("id", "")
        rec = _question(session_id, speaker, agenda, result["text"], agenda_options(agenda["text"]),
                        activity["id"], displayed["created_at"])
        rec.update(message_id=displayed["id"], recovered_from_transcript=True)
        _save(conn, rec)
        # If the user already made an unambiguous choice after the legacy
        # question, recover its real source as well, without creating chat turns.
        replies = _rows(conn, "MATCH (m:Message {session_id:$session,role:'user'}) WHERE m.seq>$seq "
                       "RETURN m.id AS id,m.speaker_id AS speaker_id,m.content AS content,m.created_at AS created_at "
                       "ORDER BY m.seq", {"session": session_id, "seq": displayed["seq"]})
        for reply in replies:
            if (reply["speaker_id"] or "") == speaker and _selection(reply["content"], rec):
                _resolve(conn, rec, reply)
                break
        return
    # A positive migration is already tracked by its committed row. Do not
    # cache it in Python: an outer transaction can still roll back that row.
    store._checked_question_history.add(key)


def _selection(text, question):
    options = question["options"]
    value = _normal(text)
    choice = re.fullmatch(r"(?:option|choice|number) (\d{1,2})", value)
    if choice and 1 <= int(choice[1]) <= len(options):
        return True
    candidate = re.sub(r"^(?:i choose |i pick |i prefer |go with |let s go with |use )", "", value)
    if candidate and any(candidate == _normal(option) for option in options):
        return True
    # Require the choice to be the object of a preference/ordering phrase.
    # Mentioning an option while asking a different question isn't an answer.
    for option in options:
        label = re.escape(_normal(option))
        if label and re.search(
                rf"(?:^(?:please )?(?:put|move|place|list|rank) {label} (?:first|last|before|after|second|third)\b"
                rf"|^(?:start|go) with {label}(?:$| (?:and|then)\b)|^{label} (?:first|last)\b)", value):
            return True
    topic = re.match(r"^(?:for|regarding|on) (?:the |our |your )?(.{1,80}?)\s*[,;:]\s*"
                     r"(?:please\s+)?(?:add|include|omit|remove|prioritize|move|put|list|keep|use|choose|rank)\b",
                     text.strip(), re.IGNORECASE)
    if topic:
        subject = _normal(topic[1])
        context = " " + _normal(question["agenda_text"] + " " + question["prompt"]) + " "
        return len(subject) >= 3 and subject not in {"this", "that", "one", "question", "topic", "options"} and " " + subject + " " in context
    return False


def _resolve(conn, question, message):
    question.update(status="answered", answer_message_id=message["id"], answer_text=message["content"],
                    updated_at=message["created_at"])
    _save(conn, question)
    return question


def associate_reply(store, conn, session, speaker, message, question_id=None):
    from .memory import _rows
    _restore_legacy(store, conn, session, _current(conn))
    if question_id is not None:
        rows = _rows(conn, f"MATCH (q:PendingQuestion {{id:$id}}) RETURN {_FIELDS}", {"id": question_id})
        if not rows:
            raise ValueError("Unknown pending question.")
        q = json.loads(rows[0]["payload"])
        if q["speaker_id"] != (speaker or "") or (not speaker and q["session_id"] != session):
            raise ValueError("This question belongs to a different speaker or conversation.")
        if q["answer_message_id"] == message["id"]:
            return q
        if q["status"] != "waiting" or datetime.fromisoformat(message["created_at"]) < datetime.fromisoformat(q["created_at"]):
            raise ValueError("This question is no longer awaiting this reply.")
        return _resolve(conn, q, message)
    candidates = [q for q in _records(conn, session, speaker or "", "waiting")
                  if _selection(message["content"], q)]
    if len(candidates) == 1:
        return _resolve(conn, candidates[0], message)


def consume_resumed(conn, new_text):
    from .memory import _rows
    for row in _rows(conn, f"MATCH (q:PendingQuestion {{status:'answered'}}) RETURN {_FIELDS}"):
        q = json.loads(row["payload"])
        if q["agenda_id"] and _normal(q["agenda_text"]) == _normal(new_text):
            q["status"] = "resumed"
            _save(conn, q)


def forget_question_messages(conn, *, session_id=None, message_id=None):
    from .memory import _rows
    if message_id is None and session_id is None:
        _rows(conn, "MATCH (q:PendingQuestion) DETACH DELETE q")
        return
    if message_id is not None:
        ids = {message_id}
    else:
        _rows(conn, "MATCH (q:PendingQuestion {session_id:$id}) DETACH DELETE q", {"id": session_id})
        ids = {r["id"] for r in _rows(conn, "MATCH (m:Message {session_id:$id,role:'user'}) RETURN m.id AS id",
                                      {"id": session_id})}
    for row in _rows(conn, f"MATCH (q:PendingQuestion) RETURN {_FIELDS}"):
        q = json.loads(row["payload"])
        if q["message_id"] in ids or q["answer_message_id"] in ids:
            _rows(conn, "MATCH (q:PendingQuestion {id:$id}) DETACH DELETE q", {"id": q["id"]})


class PendingQuestionsMixin:
    def archive_pending_questions(self, session_id=None, *, speaker_id=None,
                                  reason="Owner enabled autonomous decisions; no answer is required."):
        """Supersede waiting questions without erasing them or fabricating user answers."""
        from .memory import _now, _rows, _text
        _text(reason, "archive reason", 1000)
        with self._operation(write=True) as conn:
            if session_id is None:
                scope, params = ("q.speaker_id=$speaker", {"speaker": speaker_id}) if speaker_id is not None else ("true", {})
            else:
                scope, params = _scope(session_id, speaker_id)
            rows = _rows(conn, f"MATCH (q:PendingQuestion) WHERE ({scope}) AND q.status='waiting' RETURN {_FIELDS}", params)
            records = []
            for row in rows:
                record = json.loads(row["payload"])
                timestamp = _now()
                record.setdefault("status_history", []).append({"status": record["status"],
                    "updated_at": record["updated_at"]})
                record.update(status="superseded", updated_at=timestamp, archived_at=timestamp,
                              archive_reason=reason, resolution_source="owner_decision_policy",
                              needs_presentation=False)
                _save(conn, record)
                records.append(record)
            return records

    def superseded_questions(self, session_id, *, speaker_id=None):
        with self._operation() as conn:
            return _records(conn, session_id, speaker_id, "superseded")

    def agenda_is_waiting(self, agenda_id):
        from .memory import _rows
        if not agenda_id:
            return False
        with self._operation() as conn:
            return bool(_rows(conn, "MATCH (q:PendingQuestion {agenda_id:$id,status:'waiting'}) RETURN q.id LIMIT 1",
                              {"id": agenda_id}))

    def pending_questions(self, session_id, *, speaker_id=None):
        if not session_id:
            return []
        with self._operation(write=True) as conn:
            _restore_legacy(self, conn, session_id, _current(conn))
            return _records(conn, session_id, speaker_id, "waiting")

    def answered_questions(self, session_id, *, speaker_id=None):
        with self._operation() as conn:
            return _records(conn, session_id, speaker_id, "answered")

    def ask_question(self, session_id, text, *, options=(), agenda=None, activity_id="", speaker_id="", remember=False):
        from .memory import _now, _rows, _text
        from .speaker_memory import require_speaker
        _text(text, "question", 400)
        if not isinstance(options, (tuple, list)) or len(options) > 12:
            raise ValueError("Provide at most twelve question options.")
        choices = list(dict.fromkeys(_text(option, "option", 120).strip() for option in options))
        with self._operation(write=True) as conn:
            if not _rows(conn, "MATCH (s:Session {id:$id}) RETURN s.id", {"id": session_id}):
                raise ValueError("Unknown question conversation.")
            speaker = require_speaker(conn, speaker_id)
            current = _current(conn)
            _restore_legacy(self, conn, session_id, current)
            source = current if agenda is None else agenda
            choices = choices or agenda_options(text) or agenda_options(source.get("text", ""))
            new = _question(session_id, speaker, source, text.strip(), choices, activity_id, _now())
            for q in _records(conn, session_id, speaker, "waiting"):
                if ((q["agenda_id"] and q["agenda_id"] == new["agenda_id"]) or _normal(q["prompt"]) == _normal(text)
                        or (new["agenda_text"] and _normal(q["agenda_text"]) == _normal(new["agenda_text"]))):
                    return dict(text=q["text"], options=q["options"], question_id=q["id"], already_asked=True,
                                message_id=q["message_id"], provenance="assistant_generated_question")
            if remember:
                new["message_id"] = self._insert_message(conn, session_id, "assistant", new["text"], None, "manual")
            _save(conn, new)
            return dict(text=new["text"], options=choices, question_id=new["id"], already_asked=False,
                        message_id=new["message_id"], provenance="assistant_generated_question")

    def answer_pending_question(self, question_id, message_id):
        from .memory import _rows
        with self._operation(write=True) as conn:
            rows = _rows(conn, "MATCH (m:Message {id:$id,role:'user'}) RETURN m.id AS id,m.session_id AS session,"
                        "m.speaker_id AS speaker_id,m.content AS content,m.created_at AS created_at", {"id": message_id})
            if not rows:
                raise ValueError("An answer requires a saved user message.")
            m = rows[0]
            return associate_reply(self, conn, m["session"], m["speaker_id"], m, question_id)
