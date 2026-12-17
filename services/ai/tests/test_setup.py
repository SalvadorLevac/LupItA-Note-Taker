"""First-run setup: PC check, model downloads with progress, Hugging Face token check, Ollama pull."""
import contextlib
import json
import sys
import time
import types

import httpx
from fastapi.testclient import TestClient

from notetaker_ai import setup as setup_mod
from notetaker_ai.api import create_app
from notetaker_ai.config import DEFAULT_SETTINGS, Settings
from notetaker_ai.service import Service

from fakes import FakeBackend, FakeEngines
from test_service import H, TOKEN


def client(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    return svc, TestClient(create_app(svc, token=TOKEN))


def test_recommendations_follow_the_pc():
    assert setup_mod.recommended_ollama_model(15.7) == "qwen3:8b"   # "16 GB" PCs report a bit less
    assert setup_mod.recommended_ollama_model(31.8) == "qwen3:14b"
    assert setup_mod.recommended_ollama_model(8) == "qwen3:4b"
    info = setup_mod.system_info()
    assert set(info) == {"ram_gb", "gpu", "gpu_usable", "recommended_ollama_model", "recommended_accuracy"}
    assert info["ram_gb"] > 0 and DEFAULT_SETTINGS["setup"]["completed"] is False


def test_model_downloads_report_progress(tmp_path, monkeypatch):
    calls = []

    def fake_download(name):
        calls.append(name)
        time.sleep(0.2)

    monkeypatch.setitem(sys.modules, "faster_whisper.utils",
                        types.SimpleNamespace(download_model=fake_download, _MODELS={"small.en": "Systran/x"}))
    monkeypatch.setattr(setup_mod, "_hf_repo_dir", lambda repo: tmp_path / repo.replace("/", "--"))
    svc, c = client(tmp_path)
    st = c.post("/setup/models", headers=H, json={"whisper_models": ["base.en", "small.en", "base.en"]}).json()
    assert [i["id"] for i in st["items"]] == ["whisper:base.en", "whisper:small.en", "speakers"]
    assert st["items"][2]["state"] == "skipped"  # no Hugging Face token yet
    for _ in range(50):
        st = c.get("/setup/models", headers=H).json()
        if st["done"]:
            break
        time.sleep(0.1)
    assert st["done"] and calls == ["base.en", "small.en"]
    assert [i["state"] for i in st["items"]] == ["done", "done", "skipped"]
    svc.shutdown()


def test_download_error_is_reported_and_others_continue(tmp_path, monkeypatch):
    def fake_download(name):
        if name == "base.en":
            raise OSError("No space left on device")

    monkeypatch.setitem(sys.modules, "faster_whisper.utils",
                        types.SimpleNamespace(download_model=fake_download, _MODELS={}))
    monkeypatch.setattr(setup_mod, "_hf_repo_dir", lambda repo: tmp_path / "x")
    d = setup_mod.Downloads()
    d.start(["base.en", "small.en"], None)
    d._thread.join(5)
    st = d.status()
    assert st["items"][0]["state"] == "error" and "No space" in st["items"][0]["error"]
    assert st["items"][1]["state"] == "done" and not st["done"]


def test_hf_token_check_saves_only_a_working_token(tmp_path, monkeypatch):
    class Api:
        def auth_check(self, repo, token):
            if token == "bad":
                raise RuntimeError("401 Client Error: Invalid credentials")
            if token == "gated" and "community" in repo:
                raise RuntimeError("403 Forbidden: gated repo")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    svc, c = client(tmp_path)
    r = c.post("/setup/hf-token", headers=H, json={"token": "gated"}).json()
    assert not r["ok"] and "accept the terms" in r["repos"]["pyannote/speaker-diarization-community-1"]["error"]
    assert not svc.settings.secret("huggingface_token")
    r = c.post("/setup/hf-token", headers=H, json={"token": "bad"}).json()
    assert "not valid" in r["repos"]["pyannote/wespeaker-voxceleb-resnet34-LM"]["error"]
    r = c.post("/setup/hf-token", headers=H, json={"token": "good"}).json()
    assert r["ok"] and svc.settings.secret("huggingface_token") == "good"
    assert c.post("/setup/hf-token", headers=H, json={"token": " "}).status_code == 400
    svc.shutdown()


def test_ollama_status_and_pull_progress(tmp_path, monkeypatch):
    def get(url, timeout):
        payload = {"version": "0.13.0"} if url.endswith("/api/version") else {"models": [{"name": "qwen3:8b"}]}
        return httpx.Response(200, json=payload, request=httpx.Request("GET", url))

    lines = [{"status": "pulling manifest"}, {"status": "pulling abc", "total": 1000, "completed": 400},
             {"status": "pulling abc", "total": 1000, "completed": 1000}, {"status": "success"}]

    @contextlib.contextmanager
    def stream(method, url, json, timeout):
        class R:
            def raise_for_status(self):
                pass

            def iter_lines(self):
                for line in lines:
                    time.sleep(0.05)
                    yield __import__("json").dumps(line)
        yield R()

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "stream", stream)
    svc, c = client(tmp_path)
    assert c.get("/ollama/status", headers=H).json() == {"running": True, "version": "0.13.0", "installed": True,
                                                         "models": ["qwen3:8b"]}
    c.post("/ollama/pull", headers=H, json={"model": "qwen3:14b"})
    seen = []
    for _ in range(40):
        st = c.get("/ollama/pull", headers=H).json()
        seen.append(st["completed"])
        if st["status"] == "success":
            break
        time.sleep(0.05)
    assert st["status"] == "success" and st["model"] == "qwen3:14b" and 1000 in seen

    def down(url, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", down)
    assert c.get("/ollama/status", headers=H).json()["running"] is False
    svc.shutdown()


def test_pull_error_is_reported(monkeypatch):
    @contextlib.contextmanager
    def stream(method, url, json, timeout):
        class R:
            def raise_for_status(self):
                pass

            def iter_lines(self):
                yield '{"error": "pull model manifest: file does not exist"}'
        yield R()

    monkeypatch.setattr(httpx, "stream", stream)
    p = setup_mod.OllamaPull()
    p.start("http://x", "qwen9:1b")
    p._thread.join(5)
    assert p.state["status"] == "error" and "does not exist" in p.state["error"]
