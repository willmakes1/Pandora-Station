"""Explicit local speaker attribution and a backend-neutral diarization adapter.

Cluster labels identify a voice only inside one recording. They never establish
a person's identity or link recordings automatically. All corrections/mappings
are explicit user actions; original text, role and evidence provenance survive.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid

SPEAKER_SCHEMA = (
    "CREATE NODE TABLE IF NOT EXISTS Speaker(id STRING,label STRING,provisional BOOL,created_at STRING,updated_at STRING,PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS SpeakerRecording(id STRING,session_id STRING,recording_id STRING,digest STRING,created_at STRING,PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS SpeakerCluster(id STRING,recording_key STRING,label STRING,speaker_id STRING,confirmed BOOL,PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS SpeakerAttribution(id STRING,message_id STRING,previous_speaker_id STRING,speaker_id STRING,source STRING,created_at STRING,PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS SessionSpeakerSeed(id STRING,speaker_id STRING,recording_key STRING,cluster_label STRING,source STRING,created_at STRING,PRIMARY KEY(id))",
    "CREATE NODE TABLE IF NOT EXISTS SpeakerEmbedding(id STRING,speaker_id STRING,provider STRING,fingerprint STRING,dimensions INT64,vector_json STRING,source STRING,updated_at STRING,PRIMARY KEY(id))",
    "CREATE REL TABLE IF NOT EXISTS HAS_SPEAKER_EMBEDDING(FROM Speaker TO SpeakerEmbedding)",
    "CREATE REL TABLE IF NOT EXISTS SPOKE(FROM Speaker TO Message)",
    "CREATE REL TABLE IF NOT EXISTS HAS_RECORDING(FROM Session TO SpeakerRecording)",
    "CREATE REL TABLE IF NOT EXISTS HAS_CLUSTER(FROM SpeakerRecording TO SpeakerCluster)",
    "CREATE REL TABLE IF NOT EXISTS CLUSTER_IDENTITY(FROM SpeakerCluster TO Speaker)",
    "CREATE REL TABLE IF NOT EXISTS RECORDING_SEGMENT(FROM SpeakerRecording TO Message)",
)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}\Z")
_MESSAGE_FIELDS = {"speaker_id": ("STRING", "''"), "speaker_source": ("STRING", "''"),
                   "recording_key": ("STRING", "''"), "segment_label": ("STRING", "''"),
                   "segment_start": ("DOUBLE", "-1"), "segment_end": ("DOUBLE", "-1"),
                   "speaker_confidence": ("DOUBLE", "-1")}


def speaker_id(value, *, unknown=True):
    if unknown and value in (None, ""): return ""
    if not isinstance(value, str) or not _ID.fullmatch(value): raise ValueError("Invalid speaker identifier.")
    return value


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 120 or any(ord(c) < 32 for c in value):
        raise ValueError("Speaker label must be 1–120 visible characters.")
    return value.strip()


def _user(source):
    if source != "user": raise ValueError("Speaker identity changes require an explicit user action.")


def _embedding_key(provider, fingerprint):
    if not isinstance(provider, str) or not _ID.fullmatch(provider): raise ValueError("Invalid voice-embedding provider.")
    if not isinstance(fingerprint, str) or not fingerprint.strip() or len(fingerprint) > 200 or any(ord(c) < 32 for c in fingerprint):
        raise ValueError("Provide a bounded exact voice-model fingerprint.")
    return provider, fingerprint


def _embedding_vector(vector):
    if not isinstance(vector, list) or not 1 <= len(vector) <= 2048: raise ValueError("Voice vectors must have 1–2048 dimensions.")
    values = []
    for value in vector:
        if type(value) not in (int, float): raise ValueError("Voice vectors contain only finite numbers.")
        try: number = float(value)
        except (OverflowError, ValueError) as exc: raise ValueError("Voice vectors contain only finite numbers.") from exc
        if not math.isfinite(number): raise ValueError("Voice vectors contain only finite numbers.")
        values.append(number)
    maximum = max(abs(value) for value in values)
    if not maximum: raise ValueError("A voice vector must have nonzero norm.")
    scaled = [value / maximum for value in values]
    norm = math.sqrt(sum(value * value for value in scaled))
    return [value / norm for value in scaled]


def migrate_speaker_schema(conn):
    from .memory import _rows
    columns = {row["name"] for row in _rows(conn, "CALL table_info('Message') RETURN name")}
    for name, (kind, default) in _MESSAGE_FIELDS.items():
        if name not in columns: _rows(conn, f"ALTER TABLE Message ADD {name} {kind} DEFAULT {default}")
    columns = {row["name"] for row in _rows(conn, "CALL table_info('Memory') RETURN name")}
    if "speaker_id" not in columns: _rows(conn, "ALTER TABLE Memory ADD speaker_id STRING DEFAULT ''")
    if "global_scope" not in columns:
        _rows(conn, "ALTER TABLE Memory ADD global_scope BOOL DEFAULT false")
        _rows(conn, "MATCH (n:Memory) WHERE n.speaker_id='' AND n.assertion_kind='user_curated' AND n.source<>'Explicit user request' AND NOT EXISTS { MATCH (n)-[:SOURCED_FROM]->(:Message) } SET n.global_scope=true")


def require_speaker(conn, identifier):
    from .memory import _rows
    identifier = speaker_id(identifier)
    if identifier and not _rows(conn, "MATCH (s:Speaker {id:$id}) RETURN s.id AS id", {"id": identifier}):
        raise ValueError("Unknown speaker; select or explicitly create an identity first.")
    return identifier


def set_initial_speaker(conn, message, identifier, source):
    from .memory import _rows
    identifier = require_speaker(conn, identifier)
    if source not in ("manual", "diarization", "manual_mapping", "primary_user_assumption", "unknown"):
        raise ValueError("Unknown speaker-attribution source.")
    if identifier and source == "unknown": raise ValueError("Unidentified attribution cannot select an identity.")
    if identifier and source == "diarization":
        row = _rows(conn, "MATCH (s:Speaker {id:$id}) RETURN s.provisional AS provisional", {"id": identifier})[0]
        if not row["provisional"]: raise ValueError("Diarization alone cannot identify a named person; map the cluster explicitly.")
    source = source if identifier else ""
    _rows(conn, "MATCH (m:Message {id:$id}) SET m.speaker_id=$speaker,m.speaker_source=$source",
          {"id": message, "speaker": identifier, "source": source})
    if identifier:
        _rows(conn, "MATCH (s:Speaker {id:$speaker}),(m:Message {id:$id}) CREATE (s)-[:SPOKE]->(m)", {"speaker": identifier, "id": message})


def validate_speaker_segments(segments):
    if not isinstance(segments, list) or not 1 <= len(segments) <= 100:
        raise ValueError("A recording must contain 1–100 speaker segments.")
    normalized = []; previous = -1.
    for segment in segments:
        if not isinstance(segment, dict) or not {"start", "end", "text", "speaker_label"} <= set(segment) or set(segment) - {"start", "end", "text", "speaker_label", "confidence"}:
            raise ValueError("Speaker segments require start, end, text, speaker_label and optional confidence.")
        for key in ("start", "end"):
            number = segment[key]
            if type(number) not in (int, float) or not 0 <= number <= 21600 or not math.isfinite(number):
                raise ValueError("Speaker timestamps must be finite seconds within a six-hour recording.")
        if segment["end"] <= segment["start"] or segment["start"] < previous:
            raise ValueError("Segments must have positive duration and ordered start times; overlap is permitted.")
        previous = float(segment["start"])
        text = segment["text"]
        if not isinstance(text, str) or not text.strip() or len(text) > 4000 or "\x00" in text:
            raise ValueError("Segment text must be 1–4000 characters without NUL.")
        label = segment["speaker_label"]
        if not isinstance(label, str) or not _LABEL.fullmatch(label): raise ValueError("Invalid recording-local speaker label.")
        confidence = segment.get("confidence")
        if confidence is not None and (type(confidence) not in (int, float) or not 0 <= confidence <= 1 or not math.isfinite(confidence)):
            raise ValueError("Speaker confidence must be absent or a finite number from zero to one.")
        normalized.append({"start": float(segment["start"]), "end": float(segment["end"]), "text": text,
                           "speaker_label": label, "confidence": float(confidence) if confidence is not None else None})
    if len(json.dumps(normalized, ensure_ascii=False).encode("utf-8")) > 64_000:
        raise ValueError("Recording transcript exceeds its 64 KiB metadata bound.")
    return normalized


_SPEAKER_RETURN = "s.id AS id,s.label AS label,s.provisional AS provisional,s.created_at AS created_at,s.updated_at AS updated_at"


class SpeakerMemoryMixin:
    def register_speaker_embedding(self, identifier, provider, model_fingerprint, vector, *, source="user"):
        """Store host-supplied enrollment only; this method runs no voice model."""
        from .memory import _rows, _now
        if source not in ("user", "primary_user_assumption"): raise ValueError("Enrollment requires user authority or the explicit primary-user assumption.")
        _embedding_key(provider, model_fingerprint); normalized = _embedding_vector(vector)
        with self._operation(write=True) as conn:
            identifier = require_speaker(conn, speaker_id(identifier, unknown=False))
            peers = _rows(conn, "MATCH (e:SpeakerEmbedding {provider:$provider,fingerprint:$fingerprint}) RETURN e.speaker_id AS speaker_id,e.dimensions AS dimensions LIMIT 201", {"provider": provider, "fingerprint": model_fingerprint})
            if any(row["dimensions"] != len(normalized) for row in peers): raise ValueError("This exact voice model is already enrolled with different dimensions.")
            if len(peers) >= 200 and not any(row["speaker_id"] == identifier for row in peers): raise ValueError("Voice enrollment limit reached for this model.")
            key = hashlib.sha256(json.dumps([identifier, provider, model_fingerprint]).encode()).hexdigest()
            row = {"id": key, "speaker_id": identifier, "provider": provider, "fingerprint": model_fingerprint,
                   "dimensions": len(normalized), "source": source, "updated_at": _now()}
            _rows(conn, "MERGE (e:SpeakerEmbedding {id:$id}) SET e.speaker_id=$speaker_id,e.provider=$provider,e.fingerprint=$fingerprint,e.dimensions=$dimensions,e.vector_json=$vector,e.source=$source,e.updated_at=$updated_at", row | {"vector": json.dumps(normalized, separators=(",", ":"))})
            _rows(conn, "MATCH (s:Speaker {id:$speaker}),(e:SpeakerEmbedding {id:$id}) MERGE (s)-[:HAS_SPEAKER_EMBEDDING]->(e)", {"speaker": identifier, "id": key})
        return row

    def compare_speaker_embedding(self, provider, model_fingerprint, vector, *, threshold, margin):
        """Caller must supply calibrated cosine threshold and runner-up margin."""
        from .memory import _rows
        _embedding_key(provider, model_fingerprint); normalized = _embedding_vector(vector)
        for value, maximum, name in ((threshold, 1., "threshold"), (margin, 2., "margin")):
            if type(value) not in (int, float) or not 0 <= value <= maximum or not math.isfinite(value): raise ValueError(f"Voice {name} must be a finite number from zero to {maximum}.")
        with self._operation() as conn:
            rows = _rows(conn, "MATCH (s:Speaker)-[:HAS_SPEAKER_EMBEDDING]->(e:SpeakerEmbedding {provider:$provider,fingerprint:$fingerprint}) RETURN e.speaker_id AS speaker_id,s.label AS label,e.dimensions AS dimensions,e.vector_json AS vector_json,e.source AS enrollment_source LIMIT 201", {"provider": provider, "fingerprint": model_fingerprint})
        if len(rows) > 200: raise ValueError("Voice enrollment comparison exceeds its bounded catalog.")
        candidates = []
        for row in rows:
            if row["dimensions"] != len(normalized): raise ValueError("Voice vector dimensions do not match this model's enrollment.")
            enrolled = _embedding_vector(json.loads(row.pop("vector_json")))
            score = max(-1., min(1., sum(a * b for a, b in zip(normalized, enrolled))))
            candidates.append({"speaker_id": row["speaker_id"], "label": row["label"], "score": score, "enrollment_source": row["enrollment_source"]})
        candidates.sort(key=lambda row: (-row["score"], row["speaker_id"]))
        gap = candidates[0]["score"] - candidates[1]["score"] if len(candidates) > 1 else None
        accepted = bool(candidates and candidates[0]["score"] >= threshold and (gap is None or (gap > 1e-9 and gap >= margin)))
        return {"accepted_id": candidates[0]["speaker_id"] if accepted else None, "candidates": candidates[:5],
                "threshold": float(threshold), "margin": float(margin), "observed_margin": gap,
                "reason": "matched" if accepted else "no_enrollment" if not candidates else "below_threshold" if candidates[0]["score"] < threshold else "ambiguous",
                "identity_verified": False}
    def _create_speaker(self, conn, label, provisional):
        from .memory import _rows, _now
        record = {"id": "spk_" + uuid.uuid4().hex, "label": _label(label), "provisional": provisional, "created_at": _now(), "updated_at": _now()}
        _rows(conn, "CREATE (:Speaker {id:$id,label:$label,provisional:$provisional,created_at:$created_at,updated_at:$updated_at})", record)
        return record

    def create_speaker(self, label, provisional=False, *, source="user"):
        _user(source)
        if type(provisional) is not bool: raise ValueError("Provisional state must be boolean.")
        with self._operation(write=True) as conn: return self._create_speaker(conn, label, provisional)

    def get_speaker(self, identifier):
        from .memory import _rows
        identifier = speaker_id(identifier, unknown=False)
        with self._operation() as conn:
            rows = _rows(conn, "MATCH (s:Speaker {id:$id}) RETURN " + _SPEAKER_RETURN, {"id": identifier})
        return rows[0] if rows else None

    def list_speakers(self, limit=100, *, include_provisional=True):
        from .memory import _rows, _limit
        _limit(limit, 200)
        if type(include_provisional) is not bool: raise ValueError("include_provisional must be boolean.")
        where = "" if include_provisional else " WHERE s.provisional=false"
        with self._operation() as conn:
            return _rows(conn, "MATCH (s:Speaker)" + where + " OPTIONAL MATCH (s)-[:SPOKE]->(m:Message) RETURN " + _SPEAKER_RETURN + f",count(m) AS message_count ORDER BY updated_at DESC LIMIT {limit}")

    def update_speaker(self, identifier, label, *, source="user"):
        from .memory import _rows, _now
        _user(source); label = _label(label)
        with self._operation(write=True) as conn:
            identifier = require_speaker(conn, speaker_id(identifier, unknown=False))
            _rows(conn, "MATCH (s:Speaker {id:$id}) SET s.label=$label,s.provisional=false,s.updated_at=$now", {"id": identifier, "label": label, "now": _now()})
            return _rows(conn, "MATCH (s:Speaker {id:$id}) RETURN " + _SPEAKER_RETURN, {"id": identifier})[0]

    def _attribute_message(self, conn, message, identifier, source):
        from .memory import _rows, _now
        identifier = require_speaker(conn, identifier)
        rows = _rows(conn, "MATCH (m:Message {id:$id}) RETURN m.speaker_id AS speaker_id,m.role AS role", {"id": message})
        if not rows: raise ValueError("Unknown message.")
        previous = rows[0]["speaker_id"] or ""
        _rows(conn, "MATCH (:Speaker)-[r:SPOKE]->(m:Message {id:$id}) DELETE r", {"id": message})
        set_initial_speaker(conn, message, identifier, source)
        _rows(conn, "MATCH (n:Memory)-[:SOURCED_FROM]->(m:Message {id:$id}) SET n.speaker_id=$speaker", {"id": message, "speaker": identifier})
        _rows(conn, "CREATE (:SpeakerAttribution {id:$id,message_id:$message,previous_speaker_id:$previous,speaker_id:$speaker,source:$source,created_at:$now})",
              {"id": uuid.uuid4().hex, "message": message, "previous": previous, "speaker": identifier, "source": source, "now": _now()})
        return {"message_id": message, "previous_speaker_id": previous, "speaker_id": identifier, "speaker_source": source if identifier else ""}

    def attribute_message(self, message_id, speaker_id=None, *, source="user"):
        _user(source)
        with self._operation(write=True) as conn: return self._attribute_message(conn, message_id, speaker_id, "manual")

    def speaker_history(self, identifier, limit=20, max_chars=6000, *, session_id=None):
        from .memory import _rows, _limit, _bounded_records
        identifier = speaker_id(identifier); _limit(limit, 100); _limit(max_chars, 100_000)
        params = {"speaker": identifier}
        where = "m.speaker_id=$speaker"
        if session_id is not None: where += " AND m.session_id=$session"; params["session"] = session_id
        with self._operation() as conn:
            require_speaker(conn, identifier)
            rows = _rows(conn, "MATCH (m:Message) WHERE " + where + " OPTIONAL MATCH (s:Speaker {id:m.speaker_id}) RETURN m.id AS id,m.session_id AS session_id,m.role AS role,m.content AS content,m.created_at AS created_at,m.seq AS seq,m.speaker_id AS speaker_id,m.speaker_source AS speaker_source,s.label AS speaker_label,m.segment_start AS start,m.segment_end AS end_seconds,m.speaker_confidence AS confidence" + f" ORDER BY m.created_at DESC,m.seq DESC LIMIT {limit}", params)
        for row in rows:
            row["end"] = row.pop("end_seconds")
            row["provenance"] = "user_message" if row["role"] == "user" else "assistant_generated_unverified"
            for name in ("start", "end", "confidence"):
                if row[name] is None or row[name] < 0: row[name] = None
        return list(reversed(_bounded_records(rows, max_chars)))

    @staticmethod
    def _recording_key(session_id, recording_id):
        if not isinstance(session_id, str) or not _ID.fullmatch(session_id): raise ValueError("Invalid recording session identifier.")
        if not isinstance(recording_id, str) or not _ID.fullmatch(recording_id): raise ValueError("Invalid recording identifier.")
        return hashlib.sha256(json.dumps([session_id, recording_id]).encode()).hexdigest()

    def recording_segments(self, session_id, recording_id):
        from .memory import _rows
        key = self._recording_key(session_id, recording_id)
        with self._operation() as conn:
            rows = _rows(conn, "MATCH (r:SpeakerRecording {id:$id})-[:RECORDING_SEGMENT]->(m:Message) OPTIONAL MATCH (s:Speaker {id:m.speaker_id}) RETURN m.id AS message_id,m.content AS text,m.segment_start AS start,m.segment_end AS end_seconds,m.segment_label AS speaker_label,m.speaker_id AS speaker_id,m.speaker_source AS speaker_source,m.speaker_confidence AS confidence,s.label AS identity_label,s.provisional AS provisional ORDER BY m.segment_start,m.seq", {"id": key})
        for row in rows:
            row["end"] = row.pop("end_seconds")
            if row["confidence"] < 0: row["confidence"] = None
        return rows

    def ingest_speaker_segments(self, session_id, recording_id, segments):
        from .memory import _rows, _now
        segments = validate_speaker_segments(segments); key = self._recording_key(session_id, recording_id)
        digest = hashlib.sha256(json.dumps(segments, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        with self._operation(write=True) as conn:
            previous = _rows(conn, "MATCH (r:SpeakerRecording {id:$id}) RETURN r.digest AS digest", {"id": key})
            if previous:
                if previous[0]["digest"] != digest: raise ValueError("A recording id already has a different transcript; use a new recording id.")
            else:
                if not _rows(conn, "MATCH (s:Session {id:$id}) RETURN s.id AS id", {"id": session_id}): raise ValueError("Unknown recording session.")
                _rows(conn, "CREATE (:SpeakerRecording {id:$id,session_id:$session,recording_id:$recording,digest:$digest,created_at:$now})", {"id": key, "session": session_id, "recording": recording_id, "digest": digest, "now": _now()})
                _rows(conn, "MATCH (s:Session {id:$session}),(r:SpeakerRecording {id:$id}) CREATE (s)-[:HAS_RECORDING]->(r)", {"session": session_id, "id": key})
                clusters = {}
                for segment in segments:
                    label = segment["speaker_label"]
                    if label not in clusters:
                        speaker = self._create_speaker(conn, "Unidentified · " + label + " · " + key[:8], True)
                        cluster = hashlib.sha256((key + ":" + label).encode()).hexdigest()
                        _rows(conn, "CREATE (:SpeakerCluster {id:$id,recording_key:$recording,label:$label,speaker_id:$speaker,confirmed:false})", {"id": cluster, "recording": key, "label": label, "speaker": speaker["id"]})
                        _rows(conn, "MATCH (r:SpeakerRecording {id:$recording}),(c:SpeakerCluster {id:$id}),(s:Speaker {id:$speaker}) CREATE (r)-[:HAS_CLUSTER]->(c) CREATE (c)-[:CLUSTER_IDENTITY]->(s)", {"recording": key, "id": cluster, "speaker": speaker["id"]})
                        clusters[label] = speaker["id"]
                    message = uuid.uuid4().hex; now = _now()
                    seq = _rows(conn, "MATCH (s:Session {id:$id}) SET s.next_seq=s.next_seq+1,s.updated_at=$now RETURN s.next_seq AS seq", {"id": session_id, "now": now})[0]["seq"]
                    _rows(conn, "CREATE (:Message {id:$id,session_id:$session,role:'user',content:$text,search_text:$search,created_at:$now,seq:$seq,recording_key:$recording,segment_label:$label,segment_start:$start,segment_end:$end_seconds,speaker_confidence:$confidence})",
                          {"id": message, "session": session_id, "text": segment["text"], "search": segment["text"].casefold(), "now": now, "seq": seq, "recording": key, "label": label, "start": segment["start"], "end_seconds": segment["end"], "confidence": segment["confidence"] if segment["confidence"] is not None else -1.})
                    _rows(conn, "MATCH (s:Session {id:$session}),(r:SpeakerRecording {id:$recording}),(m:Message {id:$message}) CREATE (s)-[:HAS_MESSAGE]->(m) CREATE (r)-[:RECORDING_SEGMENT]->(m)", {"session": session_id, "recording": key, "message": message})
                    set_initial_speaker(conn, message, clusters[label], "diarization")
        return self.recording_segments(session_id, recording_id)

    def _map_cluster(self, conn, key, label, identifier, attribution_source):
        from .memory import _rows
        identifier = require_speaker(conn, speaker_id(identifier, unknown=False))
        cluster = _rows(conn, "MATCH (c:SpeakerCluster {recording_key:$key,label:$label}) RETURN c.id AS id", {"key": key, "label": label})
        if not cluster: raise ValueError("Unknown recording speaker cluster.")
        _rows(conn, "MATCH (c:SpeakerCluster {id:$id})-[r:CLUSTER_IDENTITY]->() DELETE r", {"id": cluster[0]["id"]})
        _rows(conn, "MATCH (c:SpeakerCluster {id:$id}),(s:Speaker {id:$speaker}) SET c.speaker_id=$speaker,c.confirmed=$confirmed CREATE (c)-[:CLUSTER_IDENTITY]->(s)", {"id": cluster[0]["id"], "speaker": identifier, "confirmed": attribution_source == "manual_mapping"})
        messages = _rows(conn, "MATCH (m:Message {recording_key:$key,segment_label:$label}) RETURN m.id AS id", {"key": key, "label": label})
        if len(messages) > 100: raise ValueError("Recording attribution exceeds its bounded segment count.")
        for message in messages: self._attribute_message(conn, message["id"], identifier, attribution_source)

    def map_speaker_cluster(self, session_id, recording_id, label, identifier, *, source="user"):
        _user(source)
        if not isinstance(label, str) or not _LABEL.fullmatch(label): raise ValueError("Invalid recording-local speaker label.")
        key = self._recording_key(session_id, recording_id)
        with self._operation(write=True) as conn: self._map_cluster(conn, key, label, identifier, "manual_mapping")
        return self.recording_segments(session_id, recording_id)

    def assume_primary_cluster(self, session_id, recording_id, label, primary_id, *, source="user"):
        """Apply the user's first-speaker assumption once; never identity proof."""
        from .memory import _rows, _now
        _user(source)
        if not isinstance(label, str) or not _LABEL.fullmatch(label): raise ValueError("Invalid recording-local speaker label.")
        key = self._recording_key(session_id, recording_id)
        with self._operation(write=True) as conn:
            require_speaker(conn, speaker_id(primary_id, unknown=False))
            seeded = _rows(conn, "MATCH (n:SessionSpeakerSeed {id:$id}) RETURN n.speaker_id AS speaker_id", {"id": session_id})
            if seeded: return {"applied": False, "speaker_id": seeded[0]["speaker_id"], "reason": "already_seeded"}
            first = _rows(conn, "MATCH (r:SpeakerRecording {session_id:$session})-[:RECORDING_SEGMENT]->(m:Message) WHERE m.segment_label <> 'UNKNOWN' RETURN r.id AS recording_key,m.segment_label AS label ORDER BY r.created_at,m.seq LIMIT 1", {"session": session_id})
            if not first or first[0] != {"recording_key": key, "label": label}:
                return {"applied": False, "speaker_id": "", "reason": "not_first_cluster"}
            self._map_cluster(conn, key, label, primary_id, "primary_user_assumption")
            _rows(conn, "CREATE (:SessionSpeakerSeed {id:$id,speaker_id:$speaker,recording_key:$key,cluster_label:$label,source:'primary_user_assumption',created_at:$now})",
                  {"id": session_id, "speaker": primary_id, "key": key, "label": label, "now": _now()})
        return {"applied": True, "speaker_id": primary_id, "source": "primary_user_assumption"}
