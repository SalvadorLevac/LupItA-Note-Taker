"""Only one big model in memory at a time (4 GB GPU): each step unloads its model before the next starts."""
import time

import httpx
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import Settings
from notetaker_ai.engines import stt as stt_mod
from notetaker_ai.engines.report import OllamaReport
from notetaker_ai.service import Service

from fakes import FakeBackend, FakeDiarizer, FakeEmbedder, FakeEngines, FakeReport, FakeSTT
from test_service import H, TOKEN, wait_ready


class Logged(FakeEngines):
    def __init__(self, fail_diarizer=False):
        super().__init__()
        self.log = []
        log, fail = self.log, fail_diarizer

        class S(FakeSTT):
            def transcribe(self, audio, *, live=False):
                if not live:
                    log.append("transcribe")
                return super().transcribe(audio, live=live)

            def release(self):
                log.append("release speech")

        class D(FakeDiarizer):
            def diarize(self, audio, *, num_speakers=None):
                log.append("separate speakers")
                if fail:
                    raise RuntimeError("CUDA out of memory")
                return super().diarize(audio)

            def release(self):
                log.append("release speakers")

        class E(FakeEmbedder):
            def embed(self, audio):
                log.append("voice print")
                return super().embed(audio)

            def release(self):
                log.append("release voice prints")

        class R(FakeReport):
            def complete_json(self, system, user):
                log.append("write report")
                return super().complete_json(system, user)

            def release(self):
                log.append("release report")

        self._S, self._D, self._E, self._R = S, D, E, R
        self._embedder = E()
        self.report_engine = R()

    def stt(self, live=False):
        return self._S()

    def diarizer(self):
        return self._D()


def run(tmp_path, engines):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=engines, backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    c.post("/recording", headers=H, json={"title": "Order"})
    time.sleep(2.6)
    d = wait_ready(c, c.post("/recording/stop", headers=H).json()["id"])
    svc.shutdown()
    return d


def first(log, item):
    return log.index(item)


def test_each_model_is_unloaded_before_the_next_step(tmp_path):
    eng = Logged()
    d = run(tmp_path, eng)
    assert d["meeting"]["status"] == "ready"
    log = eng.log
    assert first(log, "transcribe") < first(log, "release speech") < first(log, "separate speakers")
    assert first(log, "separate speakers") < first(log, "release speakers") < first(log, "voice print")
    assert log.index("release voice prints") > max(i for i, x in enumerate(log) if x == "voice print")
    assert first(log, "release voice prints") < first(log, "write report")
    assert log[-1] == "release report"


def test_models_are_unloaded_even_when_a_step_fails(tmp_path):
    eng = Logged(fail_diarizer=True)
    d = run(tmp_path, eng)
    assert d["meeting"]["status"] == "ready" and "CUDA out of memory" in d["meeting"]["error"]
    assert "release speakers" in eng.log and eng.log[-1] == "release report"


def test_real_release_methods(monkeypatch):
    stt_mod.LocalWhisperSTT._cache.clear()
    stt_mod.LocalWhisperSTT._cache.update({("small.en", "cuda"): object(), ("base.en", "cuda"): object()})
    stt_mod.LocalWhisperSTT("small.en", "auto").release()
    assert list(stt_mod.LocalWhisperSTT._cache) == [("base.en", "cuda")]  # the live model stays
    stt_mod.LocalWhisperSTT._cache.clear()

    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, timeout, json: sent.append((url, json)))
    OllamaReport("http://localhost:11434", "qwen3:14b").release()
    assert sent == [("http://localhost:11434/api/generate", {"model": "qwen3:14b", "keep_alive": 0})]

    def down(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", down)
    OllamaReport("http://x", "m").release()  # never raises
