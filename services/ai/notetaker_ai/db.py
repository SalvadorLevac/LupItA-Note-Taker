"""SQLite storage. Every row has a UUID, team_id and updated_at so it can sync to the team server later."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np

LOCAL_TEAM = "local"

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS people (
  id TEXT PRIMARY KEY, team_id TEXT NOT NULL, display_name TEXT NOT NULL,
  updated_at REAL NOT NULL, deleted_at REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS people_name ON people(team_id, display_name COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS voice_profiles (
  id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  embedding BLOB NOT NULL, model_version TEXT NOT NULL, sample_count INTEGER NOT NULL DEFAULT 1,
  updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS meetings (
  id TEXT PRIMARY KEY, team_id TEXT NOT NULL, title TEXT NOT NULL,
  type TEXT NOT NULL CHECK (type IN ('online','in_person')),
  started_at REAL NOT NULL, duration_ms INTEGER NOT NULL DEFAULT 0,
  mic_device TEXT, status TEXT NOT NULL DEFAULT 'recording', error TEXT,
  visibility TEXT NOT NULL DEFAULT 'private', updated_at REAL NOT NULL, deleted_at REAL
);

CREATE TABLE IF NOT EXISTS audio_tracks (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, path TEXT NOT NULL, duration_ms INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS speakers (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  label TEXT NOT NULL, person_id TEXT REFERENCES people(id) ON DELETE SET NULL,
  recognized INTEGER NOT NULL DEFAULT 0, confidence REAL, remember INTEGER NOT NULL DEFAULT 1,
  embedding BLOB, color_index INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  speaker_id TEXT REFERENCES speakers(id) ON DELETE SET NULL, live_label TEXT,
  start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, text TEXT NOT NULL, is_live INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS segments_meeting ON segments(meeting_id, start_ms);

CREATE TABLE IF NOT EXISTS action_items (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  text TEXT NOT NULL, suggested_owner_id TEXT REFERENCES speakers(id) ON DELETE SET NULL,
  owner_id TEXT REFERENCES speakers(id) ON DELETE SET NULL, due TEXT,
  status TEXT NOT NULL DEFAULT 'open', source_ms INTEGER, updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  text TEXT NOT NULL, source_ms INTEGER
);
CREATE TABLE IF NOT EXISTS topics (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  name TEXT NOT NULL, start_ms INTEGER, end_ms INTEGER
);
CREATE TABLE IF NOT EXISTS summaries (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  text TEXT NOT NULL, engine TEXT, model TEXT, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bookmarks (
  id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
  at_ms INTEGER NOT NULL, note TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(meeting_id UNINDEXED, text);
"""

# (table, column, definition) added after v0.1.0; applied once to existing databases
MIGRATIONS = [
    ("meetings", "template", "TEXT"),
    ("meetings", "source", "TEXT NOT NULL DEFAULT 'recorded'"),   # recorded | imported
    ("summaries", "sections_json", "TEXT"),
    ("meetings", "language", "TEXT"),
    ("topics", "points_json", "TEXT"),
    ("topics", "summary", "TEXT"),
    ("decisions", "status", "TEXT NOT NULL DEFAULT 'decided'"),
]


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> float:
    return time.time()


def emb_to_blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def blob_to_emb(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32).copy()


class DB:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._local = threading.local()
        with self.tx() as c:
            c.executescript(SCHEMA)
            for table, column, definition in MIGRATIONS:
                cols = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
                if column not in cols:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        return c

    def tx(self):
        return self.conn()

    def q(self, sql: str, args: Iterable[Any] = ()) -> list[dict]:
        return [dict(r) for r in self.conn().execute(sql, tuple(args)).fetchall()]

    def one(self, sql: str, args: Iterable[Any] = ()) -> dict | None:
        r = self.conn().execute(sql, tuple(args)).fetchone()
        return dict(r) if r else None

    def run(self, sql: str, args: Iterable[Any] = ()) -> None:
        with self.conn() as c:
            c.execute(sql, tuple(args))

    # --- meetings -------------------------------------------------------------
    def create_meeting(self, title: str, mtype: str, mic_device: str | None, template: str | None = None,
                       source: str = "recorded", status: str = "recording") -> dict:
        mid = new_id()
        self.run(
            "INSERT INTO meetings(id,team_id,title,type,started_at,mic_device,status,updated_at,template,source)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (mid, LOCAL_TEAM, title, mtype, now(), mic_device, status, now(), template, source),
        )
        return self.meeting(mid)

    def meeting(self, mid: str) -> dict | None:
        return self.one("SELECT * FROM meetings WHERE id=? AND deleted_at IS NULL", (mid,))

    def update_meeting(self, mid: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.run(f"UPDATE meetings SET {cols}, updated_at=? WHERE id=?", (*fields.values(), now(), mid))

    def delete_meeting(self, mid: str) -> None:
        with self.conn() as c:
            c.execute("DELETE FROM segments_fts WHERE meeting_id=?", (mid,))
            c.execute("DELETE FROM meetings WHERE id=?", (mid,))

    def list_meetings(self, query: str = "", filt: str = "all", people: list[str] | None = None,
                      match: str = "any") -> list[dict]:
        sql = """
        SELECT m.*,
          (SELECT COUNT(*) FROM action_items a WHERE a.meeting_id=m.id AND a.status='open') AS open_actions,
          (SELECT COUNT(*) FROM speakers s WHERE s.meeting_id=m.id AND s.person_id IS NULL) AS unlabeled,
          (SELECT GROUP_CONCAT(COALESCE(p.display_name, s.label), ', ') FROM speakers s
             LEFT JOIN people p ON p.id=s.person_id WHERE s.meeting_id=m.id) AS people,
          (SELECT GROUP_CONCAT(t.name, ' · ') FROM topics t WHERE t.meeting_id=m.id) AS topic_names
        FROM meetings m WHERE m.deleted_at IS NULL"""
        args: list[Any] = []
        if query:
            sql += """ AND (m.title LIKE ? OR m.id IN (SELECT meeting_id FROM segments_fts WHERE segments_fts MATCH ?)
                       OR m.id IN (SELECT s.meeting_id FROM speakers s JOIN people p ON p.id=s.person_id WHERE p.display_name LIKE ?))"""
            safe = " ".join(f'"{w}"' for w in query.replace('"', " ").split())
            args += [f"%{query}%", safe or '""', f"%{query}%"]
        people = [p for p in (people or []) if p]
        if people:
            ph = ",".join("?" * len(people))
            if match == "all":  # meetings where every selected person spoke
                sql += f""" AND (SELECT COUNT(DISTINCT s.person_id) FROM speakers s
                               WHERE s.meeting_id=m.id AND s.person_id IN ({ph})) = ?"""
                args += [*people, len(set(people))]
            else:  # meetings where any selected person spoke
                sql += f" AND m.id IN (SELECT s.meeting_id FROM speakers s WHERE s.person_id IN ({ph}))"
                args += people
        if filt == "in_person":
            sql += " AND m.type='in_person'"
        elif filt == "online":
            sql += " AND m.type='online'"
        sql += " ORDER BY m.started_at DESC"
        rows = self.q(sql, args)
        if filt == "open_actions":
            rows = [r for r in rows if r["open_actions"]]
        elif filt == "unlabeled":
            rows = [r for r in rows if r["unlabeled"]]
        return rows

    def add_track(self, mid: str, kind: str, path: str, duration_ms: int) -> None:
        self.run("INSERT INTO audio_tracks(id,meeting_id,kind,path,duration_ms) VALUES (?,?,?,?,?)",
                 (new_id(), mid, kind, path, duration_ms))

    def tracks(self, mid: str) -> list[dict]:
        return self.q("SELECT * FROM audio_tracks WHERE meeting_id=?", (mid,))

    def add_bookmark(self, mid: str, at_ms: int, note: str) -> dict:
        bid = new_id()
        self.run("INSERT INTO bookmarks(id,meeting_id,at_ms,note) VALUES (?,?,?,?)", (bid, mid, at_ms, note))
        return {"id": bid, "meeting_id": mid, "at_ms": at_ms, "note": note}

    # --- live segments ------------------------------------------------------
    def add_live_segment(self, mid: str, start_ms: int, end_ms: int, text: str, label: str) -> dict:
        sid = new_id()
        self.run("INSERT INTO segments(id,meeting_id,live_label,start_ms,end_ms,text,is_live) VALUES (?,?,?,?,?,?,1)",
                 (sid, mid, label, start_ms, end_ms, text))
        return {"id": sid, "start_ms": start_ms, "end_ms": end_ms, "text": text, "live_label": label}

    # --- results of the post-meeting pipeline ------------------------------
    def replace_results(self, mid: str, speakers: list[dict], segments: list[dict], report: dict | None,
                        engine: str | None = None, model: str | None = None) -> None:
        """Atomically replace speakers, refined segments and the report for a meeting.

        speakers: [{key, label, person_id, recognized, confidence, embedding, color_index}]
        segments: [{speaker_key, start_ms, end_ms, text}]
        report:   {summary, action_items:[{text, owner_key, due, source_ms}], decisions:[...], topics:[...]}
        """
        with self.conn() as c:
            # keep user edits to speaker names when re-processing: map label -> person
            c.execute("DELETE FROM segments WHERE meeting_id=?", (mid,))
            c.execute("DELETE FROM segments_fts WHERE meeting_id=?", (mid,))
            for t in ("action_items", "decisions", "topics", "summaries", "speakers"):
                c.execute(f"DELETE FROM {t} WHERE meeting_id=?", (mid,))
            key_to_id: dict[str, str] = {}
            for s in speakers:
                sid = new_id()
                key_to_id[s["key"]] = sid
                c.execute(
                    "INSERT INTO speakers(id,meeting_id,label,person_id,recognized,confidence,remember,embedding,color_index,updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (sid, mid, s["label"], s.get("person_id"), int(bool(s.get("recognized"))), s.get("confidence"),
                     1, emb_to_blob(s.get("embedding")), s.get("color_index", 0), now()),
                )
            for seg in segments:
                c.execute(
                    "INSERT INTO segments(id,meeting_id,speaker_id,start_ms,end_ms,text,is_live) VALUES (?,?,?,?,?,?,0)",
                    (new_id(), mid, key_to_id.get(seg["speaker_key"]), seg["start_ms"], seg["end_ms"], seg["text"]),
                )
                c.execute("INSERT INTO segments_fts(meeting_id,text) VALUES (?,?)", (mid, seg["text"]))
            if report:
                c.execute("INSERT INTO summaries(id,meeting_id,text,engine,model,created_at,sections_json)"
                          " VALUES (?,?,?,?,?,?,?)",
                          (new_id(), mid, report.get("summary", ""), engine, model, now(),
                           json.dumps(report.get("sections") or [])))
                for a in report.get("action_items", []):
                    owner = key_to_id.get(a.get("owner_key"))
                    c.execute(
                        "INSERT INTO action_items(id,meeting_id,text,suggested_owner_id,owner_id,due,status,source_ms,updated_at)"
                        " VALUES (?,?,?,?,?,?,?,?,?)",
                        (new_id(), mid, a["text"], owner, owner, a.get("due"), "open", a.get("source_ms"), now()),
                    )
                for d in report.get("decisions", []):
                    c.execute("INSERT INTO decisions(id,meeting_id,text,source_ms,status) VALUES (?,?,?,?,?)",
                              (new_id(), mid, d["text"], d.get("source_ms"), d.get("status") or "decided"))
                for t in report.get("topics", []):
                    c.execute("INSERT INTO topics(id,meeting_id,name,start_ms,end_ms,points_json,summary)"
                              " VALUES (?,?,?,?,?,?,?)",
                              (new_id(), mid, t["name"], t.get("start_ms"), t.get("end_ms"),
                               json.dumps(t.get("points") or []), t.get("summary") or None))

    def meeting_detail(self, mid: str) -> dict | None:
        m = self.meeting(mid)
        if not m:
            return None
        speakers = self.q(
            """SELECT s.id, s.label, s.person_id, s.recognized, s.confidence, s.remember, s.color_index,
                      p.display_name AS name, (s.embedding IS NOT NULL) AS has_voice
               FROM speakers s LEFT JOIN people p ON p.id=s.person_id WHERE s.meeting_id=? ORDER BY s.color_index""",
            (mid,),
        )
        refined = self.q("SELECT id,speaker_id,live_label,start_ms,end_ms,text,is_live FROM segments"
                         " WHERE meeting_id=? AND is_live=0 ORDER BY start_ms", (mid,))
        segments = refined or self.q("SELECT id,speaker_id,live_label,start_ms,end_ms,text,is_live FROM segments"
                                     " WHERE meeting_id=? ORDER BY start_ms", (mid,))
        for sp in speakers:
            sp["samples_ms"] = voice_samples(refined, sp["id"])
        summary = self.one("SELECT text, engine, model, sections_json FROM summaries WHERE meeting_id=?"
                           " ORDER BY created_at DESC", (mid,))
        if summary:
            summary["sections"] = json.loads(summary.pop("sections_json") or "[]")
        return {
            "meeting": m,
            "speakers": speakers,
            "segments": segments,
            "summary": summary,
            "action_items": self.q("SELECT * FROM action_items WHERE meeting_id=? ORDER BY COALESCE(source_ms,0)", (mid,)),
            "decisions": self.q("SELECT * FROM decisions WHERE meeting_id=? ORDER BY COALESCE(source_ms,0)", (mid,)),
            "topics": [{**{k: v for k, v in t.items() if k != "points_json"},
                        "points": json.loads(t.get("points_json") or "[]")}
                       for t in self.q("SELECT * FROM topics WHERE meeting_id=? ORDER BY COALESCE(start_ms,0)", (mid,))],
            "bookmarks": self.q("SELECT * FROM bookmarks WHERE meeting_id=? ORDER BY at_ms", (mid,)),
            "tracks": [{"kind": t["kind"], "duration_ms": t["duration_ms"]} for t in self.tracks(mid)],
        }

    # --- people, speakers & voice profiles ---------------------------------
    def person_by_name(self, name: str, create: bool = True) -> dict | None:
        p = self.one("SELECT * FROM people WHERE team_id=? AND display_name=? COLLATE NOCASE AND deleted_at IS NULL",
                     (LOCAL_TEAM, name))
        if p or not create:
            return p
        pid = new_id()
        self.run("INSERT INTO people(id,team_id,display_name,updated_at) VALUES (?,?,?,?)", (pid, LOCAL_TEAM, name, now()))
        return self.one("SELECT * FROM people WHERE id=?", (pid,))

    def speaker(self, sid: str) -> dict | None:
        return self.one("SELECT * FROM speakers WHERE id=?", (sid,))

    def update_speaker(self, sid: str, **fields) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        self.run(f"UPDATE speakers SET {cols}, updated_at=? WHERE id=?", (*fields.values(), now(), sid))

    def profiles(self) -> list[dict]:
        rows = self.q("""SELECT v.*, p.display_name FROM voice_profiles v JOIN people p ON p.id=v.person_id
                         WHERE p.deleted_at IS NULL""")
        for r in rows:
            r["embedding"] = blob_to_emb(r["embedding"])
        return rows

    def upsert_profile(self, person_id: str, embedding: np.ndarray, model_version: str) -> None:
        """Add one sample to a person's voice profile (running mean of L2-normalized embeddings)."""
        e = np.asarray(embedding, dtype=np.float32)
        e = e / (np.linalg.norm(e) + 1e-9)
        cur = self.one("SELECT * FROM voice_profiles WHERE person_id=? AND model_version=?", (person_id, model_version))
        if cur:
            old = blob_to_emb(cur["embedding"])
            n = cur["sample_count"]
            if old is not None and old.shape == e.shape:
                mean = (old * n + e) / (n + 1)
                e = mean / (np.linalg.norm(mean) + 1e-9)
            self.run("UPDATE voice_profiles SET embedding=?, sample_count=?, updated_at=? WHERE id=?",
                     (emb_to_blob(e), n + 1, now(), cur["id"]))
        else:
            self.run("INSERT INTO voice_profiles(id,team_id,person_id,embedding,model_version,sample_count,updated_at)"
                     " VALUES (?,?,?,?,?,1,?)", (new_id(), LOCAL_TEAM, person_id, emb_to_blob(e), model_version, now()))

    def delete_profile(self, person_id: str) -> None:
        self.run("DELETE FROM voice_profiles WHERE person_id=?", (person_id,))

    def voice_people(self) -> list[dict]:
        return self.q("""SELECT p.id, p.display_name, COALESCE(SUM(v.sample_count),0) AS samples,
                                (SELECT COUNT(DISTINCT s.meeting_id) FROM speakers s WHERE s.person_id=p.id) AS meetings
                         FROM people p LEFT JOIN voice_profiles v ON v.person_id=p.id
                         WHERE p.deleted_at IS NULL GROUP BY p.id ORDER BY p.display_name""")

    # --- action items -----------------------------------------------------
    def update_action(self, aid: str, **fields) -> dict | None:
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            self.run(f"UPDATE action_items SET {cols}, updated_at=? WHERE id=?", (*fields.values(), now(), aid))
        return self.one("SELECT * FROM action_items WHERE id=?", (aid,))


def voice_samples(segments: list[dict], speaker_id: str, n: int = 3, min_gap_ms: int = 20_000) -> list[int]:
    """Start times (ms) of up to n moments where this speaker talks, for 5-second listening samples.
    Prefers the longest stretches (clearer voice) and spreads them across the meeting."""
    own = [s for s in segments if s["speaker_id"] == speaker_id]
    own.sort(key=lambda s: s["end_ms"] - s["start_ms"], reverse=True)
    picked: list[int] = []
    for gap in (min_gap_ms, 5_000, 0):  # relax spacing if the speaker talks only briefly
        for s in own:
            if len(picked) >= n:
                break
            if s["start_ms"] not in picked and all(abs(s["start_ms"] - p) >= gap for p in picked):
                picked.append(s["start_ms"])
        if len(picked) >= n:
            break
    return sorted(picked)


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
