import time

import pytest
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import Settings
from notetaker_ai.service import Service

from fakes import FakeBackend, FakeEngines

TOKEN = "test-token"
H = {"X-NoteTaker-Token": TOKEN}


@pytest.fixture()
def svc(tmp_path):
    s = Service(root=tmp_path, settings=Settings(tmp_path / "settings.json"), engines=FakeEngines(),
                backend=FakeBackend(silent_loopback=True))
    yield s
    s.shutdown()


def wait_ready(client, mid, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        d = client.get(f"/meetings/{mid}", headers=H).json()
        if d["meeting"]["status"] in ("ready", "error"):
            return d
        time.sleep(0.1)
    raise AssertionError("meeting never finished processing")


def record(client, seconds=3.2, mode="online", title="Sync"):
    r = client.post("/recording", headers=H, json={"title": title, "mode": mode, "device_id": "USB Webcam Microphone"})
    assert r.status_code == 200, r.text
    time.sleep(seconds / 2)
    assert client.post("/recording/bookmarks", headers=H, json={"note": "important"}).status_code == 200
    time.sleep(seconds / 2)
    st = client.get("/recording", headers=H).json()
    assert st["recording"] and st["elapsed_ms"] > 1000
    m = client.post("/recording/stop", headers=H).json()
    return m["id"]


def test_auth_required(svc):
    c = TestClient(create_app(svc, token=TOKEN))
    assert c.get("/health").status_code == 200
    assert c.get("/meetings").status_code == 401
    assert c.get("/meetings", params={"token": TOKEN}).status_code == 200


def test_devices_and_settings(svc):
    c = TestClient(create_app(svc, token=TOKEN))
    d = c.get("/devices", headers=H).json()
    assert d["system_audio_supported"] and {x["kind"] for x in d["devices"]} == {"Built-in", "USB"}
    s = c.put("/settings", headers=H, json={"audio": {"in_person_mic": "USB Webcam Microphone"},
                                           "engines": {"report": "local"}}).json()
    assert s["audio"]["in_person_mic"] == "USB Webcam Microphone" and s["engines"]["report"] == "local"
    assert s["audio"]["capture_system_audio"] is True  # untouched defaults survive a partial update
    assert c.post("/devices/test", headers=H, json={"device_id": None}).status_code == 200
    time.sleep(0.2)
    assert c.get("/recording", headers=H).json()["test_level"] > 0
    c.delete("/devices/test", headers=H)


def test_full_meeting_flow_and_voice_memory(svc, tmp_path):
    c = TestClient(create_app(svc, token=TOKEN))
    mid = record(c)
    d = wait_ready(c, mid)
    assert d["meeting"]["status"] == "ready", d["meeting"]["error"]
    assert d["meeting"]["type"] == "online"
    kinds = {t["kind"] for t in d["tracks"]}
    assert {"mic", "system", "playback"} <= kinds
    # silent loopback was padded so both tracks share one timeline
    mic = next(t for t in d["tracks"] if t["kind"] == "mic")["duration_ms"]
    sysd = next(t for t in d["tracks"] if t["kind"] == "system")["duration_ms"]
    assert abs(mic - sysd) < 400
    assert [s["label"] for s in d["speakers"]] == ["Speaker 1", "Speaker 2"]
    assert all(seg["is_live"] == 0 for seg in d["segments"]) and len(d["segments"]) >= 2
    assert d["summary"]["text"].startswith("The team agreed")
    a = d["action_items"][0]
    s2 = d["speakers"][1]["id"]
    assert a["owner_id"] == s2 and a["suggested_owner_id"] == s2 and a["source_ms"] == 1000
    assert d["decisions"][0]["text"] == "Ship on Friday" and d["topics"][0]["name"] == "Release"
    assert d["bookmarks"][0]["note"] == "important"
    assert c.get(f"/meetings/{mid}/audio", headers=H).status_code == 200

    # name both speakers and remember their voices
    s1 = d["speakers"][0]["id"]
    r = c.patch(f"/speakers/{s1}", headers=H, json={"name": "Maria Chen", "remember": True}).json()
    assert r["voice_saved"] is True
    c.patch(f"/speakers/{s2}", headers=H, json={"name": "David Okafor"})
    assert {v["display_name"] for v in c.get("/voices", headers=H).json()} == {"Maria Chen", "David Okafor"}

    # assign + complete an action item
    r = c.patch(f"/action-items/{a['id']}", headers=H, json={"owner_id": s1, "done": True}).json()
    assert r["owner_id"] == s1 and r["status"] == "done"

    # next meeting (in person): both voices are recognized automatically
    mid2 = record(c, mode="in_person", title="Standup")
    d2 = wait_ready(c, mid2)
    assert d2["meeting"]["type"] == "in_person"
    assert {t["kind"] for t in d2["tracks"]} == {"room", "playback"}
    assert [(s["name"], bool(s["recognized"])) for s in d2["speakers"]] == [("Maria Chen", True), ("David Okafor", True)]

    # library search & filters
    assert [m["title"] for m in c.get("/meetings", headers=H, params={"filter": "in_person"}).json()] == ["Standup"]
    assert {m["title"] for m in c.get("/meetings", headers=H, params={"q": "Maria"}).json()} == {"Sync", "Standup"}
    assert [m["title"] for m in c.get("/meetings", headers=H, params={"q": "Friday"}).json()]

    # exports
    for fmt, magic in (("pdf", b"%PDF"), ("docx", b"PK"), ("md", b"# Sync")):
        r = c.get(f"/meetings/{mid}/export", headers=H, params={"format": fmt})
        assert r.status_code == 200 and r.content.startswith(magic), fmt
    md = c.get(f"/meetings/{mid}/export", headers=H, params={"format": "md"}).text
    assert "[x] Send the notes — **Maria Chen**" in md and "Ship on Friday" in md

    # delete
    assert c.delete(f"/meetings/{mid}", headers=H).status_code == 200
    assert c.get(f"/meetings/{mid}", headers=H).status_code == 404


def test_live_segments_reach_websocket(svc):
    c = TestClient(create_app(svc, token=TOKEN))
    with c.websocket_connect(f"/ws?token={TOKEN}") as ws:
        c.post("/recording", headers=H, json={"title": "Live", "mode": "in_person"})
        got = None
        end = time.time() + 10
        while time.time() < end:
            ev = ws.receive_json()
            if ev["type"] == "live_segment":
                got = ev
                break
        c.post("/recording/stop", headers=H)
    assert got and got["text"] == "live words" and got["live_label"] == "Live"


def test_report_failure_keeps_transcript(tmp_path):
    from notetaker_ai.engines.base import EngineError

    eng = FakeEngines()

    def broken():
        raise EngineError("no key")

    eng.report = broken
    s = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=eng, backend=FakeBackend())
    c = TestClient(create_app(s, token=TOKEN))
    d = wait_ready(c, record(c, seconds=2.6))
    assert d["meeting"]["status"] == "ready" and "no key" in d["meeting"]["error"]
    assert d["segments"] and d["summary"] is None
    s.shutdown()


def test_double_start_rejected(svc):
    c = TestClient(create_app(svc, token=TOKEN))
    assert c.post("/recording", headers=H, json={}).status_code == 200
    assert c.post("/recording", headers=H, json={}).status_code == 409
    c.post("/recording/stop", headers=H)
