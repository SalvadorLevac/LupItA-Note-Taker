"""Qwen3 via Ollama (16 GB RAM setup) and the Maximum (large-v3) transcription level."""
import sys
import types

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import DEFAULT_SETTINGS, Settings
from notetaker_ai.engines import stt as stt_mod
from notetaker_ai.engines.base import EngineError
from notetaker_ai.engines.registry import Engines
from notetaker_ai.engines.report import OllamaReport, ollama_models
from notetaker_ai.service import Service

from fakes import FakeBackend, FakeEngines
from test_service import H, TOKEN


def resp(status, payload=None, text=None, url="http://localhost:11434/api/chat"):
    if payload is not None:
        return httpx.Response(status, json=payload, request=httpx.Request("POST", url))
    return httpx.Response(status, text=text or "", request=httpx.Request("POST", url))


def test_qwen3_is_the_default_local_model():
    assert DEFAULT_SETTINGS["local"]["ollama_model"] == "qwen3:8b"


def test_qwen3_thinking_is_switched_off(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, timeout, json: sent.append(json) or
                        resp(200, {"message": {"content": '{"summary": "x"}'}}))
    assert OllamaReport("http://localhost:11434", "qwen3:8b").complete_json("s", "u") == '{"summary": "x"}'
    assert sent[-1]["think"] is False and sent[-1]["format"] == "json"
    OllamaReport("http://localhost:11434", "llama3.1:8b").complete_json("s", "u")
    assert "think" not in sent[-1]  # only for models that support switching it off


def test_old_ollama_without_think_option_is_retried(monkeypatch):
    sent = []

    def post(url, timeout, json):
        sent.append(json)
        if "think" in json:
            return resp(400, text='{"error":"invalid option: think"}')
        return resp(200, {"message": {"content": "{}"}})

    monkeypatch.setattr(httpx, "post", post)
    assert OllamaReport("http://x", "qwen3:14b").complete_json("s", "u") == "{}"
    assert len(sent) == 2 and "think" not in sent[1]


def test_ollama_error_is_clear(monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, timeout, json: resp(404, text='{"error":"model not found"}'))
    with pytest.raises(EngineError) as e:
        OllamaReport("http://x", "qwen3:8b").complete_json("s", "u")
    assert "ollama pull qwen3:8b" in str(e.value)


def test_ollama_model_list(monkeypatch, tmp_path):
    monkeypatch.setattr(httpx, "get", lambda url, timeout: resp(200, {"models": [
        {"name": "qwen3:8b", "size": 5_200_000_000}, {"name": "llama3.1:8b", "size": 4_900_000_000}]}, url=url))
    assert ollama_models("http://x") == [{"name": "llama3.1:8b", "size_gb": 4.9}, {"name": "qwen3:8b", "size_gb": 5.2}]
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    r = c.get("/ollama/models", headers=H).json()
    assert [m["name"] for m in r["models"]] == ["llama3.1:8b", "qwen3:8b"] and r["current"] == "qwen3:8b"

    def down(url, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", down)
    r = c.get("/ollama/models", headers=H)
    assert r.status_code == 503 and "not running" in r.json()["detail"]
    svc.shutdown()


def test_maximum_accuracy_uses_large_v3_in_4gb_mode(tmp_path, monkeypatch):
    loaded = []

    class FakeWhisper:
        def __init__(self, name, device, compute_type):
            loaded.append((name, device, compute_type))

        def transcribe(self, audio, **kw):
            return iter([]), types.SimpleNamespace(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(stt_mod.LocalWhisperSTT, "_cache", {})
    s = Settings(tmp_path / "s.json")
    s.update({"transcription": {"accuracy": "maximum"}, "local": {"device": "cuda"}})
    Engines(s).stt().transcribe(np.zeros(16000, np.float32))
    assert loaded[-1] == ("large-v3", "cuda", "int8_float16")
    s.update({"transcription": {"accuracy": "accurate"}})
    Engines(s).stt().transcribe(np.zeros(16000, np.float32))
    assert loaded[-1] == ("large-v3-turbo", "cuda", "float16")
    s.update({"transcription": {"accuracy": "maximum"}, "local": {"device": "cpu"}})
    Engines(s).stt().transcribe(np.zeros(16000, np.float32))
    assert loaded[-1] == ("large-v3", "cpu", "int8")
