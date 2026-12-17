import numpy as np

from notetaker_ai.audio.util import SR, mix, resample
from notetaker_ai.engines.base import Turn, Word
from notetaker_ai.engines.report import chunk_lines, extract_json, normalize, parse_ts
from notetaker_ai.engines.speakers import TrackEnergyDiarizer
from notetaker_ai.engines.stt import parse_deepgram
from notetaker_ai.pipeline import assign_speakers, build_segments, match_profiles


def test_assign_and_segment():
    words = [Word(0.0, 0.3, "Hello"), Word(0.4, 0.6, "there."), Word(1.0, 1.2, "Hi"), Word(1.3, 1.5, "Maria.")]
    turns = [Turn(0.0, 0.8, "A"), Turn(0.9, 2.0, "B")]
    spk = assign_speakers(words, turns)
    assert spk == ["A", "A", "B", "B"]
    segs = build_segments(words, spk)
    assert [s["text"] for s in segs] == ["Hello there.", "Hi Maria."]
    assert segs[1]["start_ms"] == 1000 and segs[1]["speaker_key"] == "B"


def test_word_outside_turns_uses_nearest():
    words = [Word(5.0, 5.2, "late")]
    assert assign_speakers(words, [Turn(4.0, 4.8, "X")]) == ["X"]


def test_long_monologue_is_split():
    words = [Word(i * 0.5, i * 0.5 + 0.4, "word.") for i in range(100)]
    segs = build_segments(words, ["A"] * 100)
    assert len(segs) > 1 and all(s["end_ms"] - s["start_ms"] <= 31_000 for s in segs)


def test_match_profiles_is_one_to_one():
    a = np.array([1, 0, 0], np.float32)
    b = np.array([0.9, 0.1, 0], np.float32)
    profiles = [{"person_id": "p1", "embedding": a, "model_version": "m"}]
    got = match_profiles({"S1": a, "S2": b}, profiles, "m", 0.5)
    assert got.keys() == {"S1"} and got["S1"][0] == "p1"
    assert match_profiles({"S1": a}, profiles, "other-model", 0.5) == {}


def test_report_normalize_maps_owner_names():
    raw = {"summary": "S", "action_items": [{"text": "Do it", "owner": "Maria", "timestamp": "01:05"},
                                            {"text": "", "owner": None}],
           "decisions": [{"text": "Yes", "timestamp": "1:02:03"}], "topics": [{"name": "T", "start": "00:00", "end": "02:00"}]}
    r = normalize(raw, {"k1": "Maria Chen", "k2": "Speaker 2"})
    assert r["action_items"] == [{"text": "Do it", "owner_key": "k1", "due": None, "source_ms": 65_000}]
    assert r["decisions"][0]["source_ms"] == 3_723_000
    assert parse_ts(None) is None


def test_extract_json_from_fenced_text():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": 2} thanks') == {"a": 2}


def test_chunking():
    chunks = chunk_lines(["x" * 100] * 10, limit=250)
    assert len(chunks) == 5  # 100-char lines are bigger than a quarter chunk: no overlap
    lines = [f"[00:{i:02d}] A: line {i}" for i in range(40)]
    chunks = chunk_lines(lines, limit=300)
    assert chunks[1].splitlines()[0] in chunks[0]  # the next chunk repeats context from the previous one
    assert all(line in "\n".join(chunks) for line in lines)


def test_deepgram_parse():
    data = {"results": {"channels": [{"alternatives": [{"transcript": "hi there", "words": [
        {"word": "hi", "punctuated_word": "Hi", "start": 0.1, "end": 0.3, "speaker": 0},
        {"word": "there", "start": 0.4, "end": 0.6, "speaker": 1}]}]}]}}
    t = parse_deepgram(data)
    assert [w.text for w in t.words] == ["Hi", "there"] and t.words[1].speaker == "dg1"


def test_track_energy_fallback():
    mic = np.concatenate([np.full(SR, 0.5, np.float32), np.zeros(SR, np.float32)])
    sysa = np.concatenate([np.zeros(SR, np.float32), np.full(SR, 0.5, np.float32)])
    turns = TrackEnergyDiarizer({"mic": mic, "system": sysa}).diarize(mix([mic, sysa])).turns
    assert [t.speaker for t in turns] == ["you", "remote"]


def test_resample_length():
    assert len(resample(np.zeros(48_000, np.float32), 48_000)) == SR


def test_missing_cuda_libraries_fall_back_to_cpu(monkeypatch):
    """An NVIDIA GPU without cuBLAS/cuDNN installed must not break transcription (seen on a real Windows PC)."""
    import sys
    import types

    from notetaker_ai.engines import stt

    loaded = []

    class Seg:
        def __init__(self):
            self.text, self.start, self.end, self.words = " hello", 0.0, 0.5, None

    class FakeWhisper:
        def __init__(self, name, device, compute_type):
            loaded.append(device)
            self.device = device

        def transcribe(self, audio, **kw):
            def gen():
                if self.device == "cuda":  # faster-whisper fails lazily, while iterating
                    raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
                yield Seg()
            return gen(), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setitem(sys.modules, "ctranslate2", types.SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setattr(stt, "_cuda_broken", False)
    monkeypatch.setattr(stt.LocalWhisperSTT, "_cache", {})
    out = stt.LocalWhisperSTT("base.en", "auto").transcribe(np.zeros(16000, np.float32), live=True)
    assert out.text == "hello" and loaded == ["cuda", "cpu"]
    stt.LocalWhisperSTT("small.en", "auto").transcribe(np.zeros(16000, np.float32))
    assert loaded[-1] == "cpu"  # later models go straight to the CPU


def test_diarizer_failure_never_fails_the_meeting(tmp_path):
    """A gated/unauthorized pyannote download (401) must fall back, not fail processing (seen on Windows)."""
    import time as _t

    from fastapi.testclient import TestClient
    from fakes import FakeBackend, FakeEngines
    from notetaker_ai.api import create_app
    from notetaker_ai.config import Settings
    from notetaker_ai.engines.speakers import PyannoteDiarizer
    from notetaker_ai.engines.base import EngineError
    from notetaker_ai.service import Service

    class Gated:
        def diarize(self, audio, num_speakers=None):
            raise OSError("401 Client Error. Cannot access gated repo for url https://huggingface.co/...")

    eng = FakeEngines()
    eng.diarizer = lambda: Gated()
    s = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=eng, backend=FakeBackend())
    c = TestClient(create_app(s, token=""))
    c.post("/recording", json={"mode": "online"})
    _t.sleep(2.5)
    mid = c.post("/recording/stop").json()["id"]
    for _ in range(100):
        d = c.get(f"/meetings/{mid}").json()
        if d["meeting"]["status"] in ("ready", "error"):
            break
        _t.sleep(0.1)
    assert d["meeting"]["status"] == "ready" and "401" in d["meeting"]["error"]
    assert d["segments"] and d["summary"]
    s.shutdown()
    try:
        PyannoteDiarizer("pyannote/x", None).diarize(np.zeros(10, np.float32))
    except EngineError as e:
        assert "Hugging Face token" in str(e)
    else:
        raise AssertionError("expected a clear message when no token is set")


def test_voice_samples_prefer_long_spread_out_moments():
    from notetaker_ai.db import voice_samples

    segs = [{"speaker_id": "A", "start_ms": t, "end_ms": t + d} for t, d in
            [(0, 9000), (5000, 8000), (60_000, 7000), (120_000, 6000), (200_000, 1000)]]
    segs.append({"speaker_id": "B", "start_ms": 10_000, "end_ms": 30_000})
    assert voice_samples(segs, "A") == [0, 60_000, 120_000]  # 5000 is too close to 0
    assert voice_samples(segs, "B") == [10_000]               # only one stretch available
    assert voice_samples(segs, "C") == []
