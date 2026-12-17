"""Features requested after the first Windows test: voice samples, pause/resume AI, language,
speaker filter, EOS Level 10 template."""
import sys
import time
import types

import numpy as np
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import Settings
from notetaker_ai.engines import stt as stt_mod
from notetaker_ai.engines.registry import Engines
from notetaker_ai.engines.report import generate_report, language_rule, schema_hint
from notetaker_ai.engines.stt import parse_deepgram, whisper_model_for
from notetaker_ai.service import Service
from notetaker_ai.templates import get_template

from fakes import FakeBackend, FakeEngines, FakeReport
from test_service import H, TOKEN, wait_ready


def make(tmp_path):
    s = Service(root=tmp_path, settings=Settings(tmp_path / "settings.json"), engines=FakeEngines(),
                backend=FakeBackend())
    return s, TestClient(create_app(s, token=TOKEN))


def record(c, title, mode="online", seconds=2.6):
    assert c.post("/recording", headers=H, json={"title": title, "mode": mode}).status_code == 200
    time.sleep(seconds)
    return c.post("/recording/stop", headers=H).json()["id"]


# --- 1. voice samples ---------------------------------------------------------------
def test_unknown_speakers_get_listening_samples(tmp_path):
    svc, c = make(tmp_path)
    d = wait_ready(c, record(c, "Samples"))
    for sp in d["speakers"]:
        assert 1 <= len(sp["samples_ms"]) <= 3
        own = {s["start_ms"] for s in d["segments"] if s["speaker_id"] == sp["id"]}
        assert set(sp["samples_ms"]) <= own  # every sample starts where this speaker talks
    svc.shutdown()


# --- 2. pause / resume AI --------------------------------------------------------------
def test_pause_and_resume_ai(tmp_path):
    svc, c = make(tmp_path)
    assert c.post("/ai/pause", headers=H, json={"paused": True}).json() == {"ai_paused": True}
    assert c.get("/recording", headers=H).json()["ai_paused"] is True
    mid = record(c, "Paused meeting")  # recording still works while the AI is paused
    time.sleep(1.0)
    d = c.get(f"/meetings/{mid}", headers=H).json()
    assert d["meeting"]["status"] == "queued" and d["progress"] == "Paused"
    assert c.post("/ai/pause", headers=H, json={"paused": False}).json() == {"ai_paused": False}
    d = wait_ready(c, mid)
    assert d["meeting"]["status"] == "ready" and d["summary"]
    svc.shutdown()


def test_pause_stops_mid_processing(tmp_path):
    import threading

    svc, c = make(tmp_path)
    gate = threading.Event()
    slow_stt = svc.engines.stt

    class SlowSTT:
        def transcribe(self, audio, live=False):
            if not live:
                gate.wait(5)
            return slow_stt(live).transcribe(audio, live=live)

    svc.engines.stt = lambda live=False: SlowSTT()
    mid = record(c, "Mid")
    time.sleep(0.5)
    c.post("/ai/pause", headers=H, json={"paused": True})
    gate.set()  # transcription finishes; the next step must wait
    time.sleep(0.8)
    d = c.get(f"/meetings/{mid}", headers=H).json()
    assert d["meeting"]["status"] == "processing" and d["progress"] == "Paused"
    c.post("/ai/pause", headers=H, json={"paused": False})
    assert wait_ready(c, mid)["meeting"]["status"] == "ready"
    svc.shutdown()


# --- 3. language -----------------------------------------------------------------------
def test_language_picks_multilingual_models_and_reaches_whisper(tmp_path, monkeypatch):
    assert whisper_model_for("small.en", "es") == "small"
    assert whisper_model_for("small.en", "en") == "small.en"
    assert whisper_model_for("large-v3", "auto") == "large-v3"
    calls = []

    class FakeWhisper:
        def __init__(self, name, device, compute_type):
            self.name = name

        def transcribe(self, audio, **kw):
            calls.append((self.name, kw["language"]))
            return iter([]), types.SimpleNamespace(language="fr")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(stt_mod.LocalWhisperSTT, "_cache", {})
    s = Settings(tmp_path / "s.json")
    s.update({"transcription": {"language": "auto"}, "local": {"device": "cpu"}})
    out = Engines(s).stt().transcribe(np.zeros(16000, np.float32))
    assert calls[-1] == ("small", None) and out.language == "fr"
    s.update({"transcription": {"language": "es"}})
    Engines(s).stt(live=True).transcribe(np.zeros(16000, np.float32))
    assert calls[-1] == ("base", "es")


def test_report_is_written_in_the_meeting_language():
    assert language_rule("en") == "" and "Spanish" in language_rule("es") and "French" in language_rule("fr")
    eng = FakeReport()
    generate_report(eng, [{"speaker_key": "a", "start_ms": 0, "end_ms": 1, "text": "Hola"}], {"a": "Ana"}, language="es")
    assert "in Spanish" in eng.last_user


def test_deepgram_language_detection_parsed():
    data = {"results": {"channels": [{"detected_language": "es", "alternatives": [{"transcript": "hola", "words": []}]}]}}
    assert parse_deepgram(data).language == "es"


def test_detected_language_saved_on_meeting(tmp_path):
    svc, c = make(tmp_path)
    d = wait_ready(c, record(c, "Lang"))
    assert d["meeting"]["language"] == "en"
    s = c.put("/settings", headers=H, json={"transcription": {"language": "fr"}}).json()
    assert s["transcription"]["language"] == "fr"
    svc.shutdown()


# --- 4. filter by speakers -----------------------------------------------------------------
def test_filter_meetings_by_people(tmp_path):
    svc, c = make(tmp_path)
    m1 = wait_ready(c, record(c, "One"))
    m2 = wait_ready(c, record(c, "Two", mode="in_person"))
    # name: meeting One -> Maria + David, meeting Two -> Maria only
    c.patch(f"/speakers/{m1['speakers'][0]['id']}", headers=H, json={"name": "Maria"})
    c.patch(f"/speakers/{m1['speakers'][1]['id']}", headers=H, json={"name": "David"})
    c.patch(f"/speakers/{m2['speakers'][0]['id']}", headers=H, json={"name": "Maria"})
    people = {p["display_name"]: p["id"] for p in c.get("/voices", headers=H).json()}
    titles = lambda **p: sorted(m["title"] for m in c.get("/meetings", headers=H, params=p).json())
    assert titles(people=people["Maria"]) == ["One", "Two"]
    assert titles(people=people["David"]) == ["One"]
    both = f"{people['Maria']},{people['David']}"
    assert titles(people=both, match="any") == ["One", "Two"]
    assert titles(people=both, match="all") == ["One"]
    assert titles(people=both, match="all", filter="in_person") == []
    svc.shutdown()


# --- 5. EOS Level 10 -----------------------------------------------------------------------
def test_eos_level_10_template():
    t = get_template("eos_level_10")
    titles = [s["title"] for s in t["sections"]]
    assert t["name"] == "EOS Level 10 Meeting"
    assert titles[:3] == ["Segue (good news)", "Scorecard", "Rock review"] and "Meeting rating" in titles
    assert any(x.startswith("IDS") for x in titles)
    assert '"Rock review" (list)' in schema_hint(t)
