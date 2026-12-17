"""App paths and user settings (stored as JSON; API keys go to the OS keychain)."""
from __future__ import annotations

import json
import os
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

APP_NAME = "NoteTaker"


def data_dir() -> Path:
    override = os.environ.get("NOTETAKER_DATA_DIR")
    if override:
        base = Path(override)
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / APP_NAME
    else:
        base = Path.home() / ".notetaker"
    base.mkdir(parents=True, exist_ok=True)
    (base / "meetings").mkdir(exist_ok=True)
    return base


DEFAULT_SETTINGS: dict[str, Any] = {
    "audio": {
        "online_mic": None,          # device id; None = system default
        "in_person_mic": None,
        "capture_system_audio": True,
        "noise_suppression": True,
        "auto_switch_new_mic": True,
        "default_meeting_type": "online",  # online | in_person
    },
    "engines": {
        "stt": "local",              # local | cloud
        "diarization": "local",      # local | cloud
        "report": "cloud",           # local | cloud
    },
    "local": {
        "live_model": "base.en",     # faster-whisper model for live pass
        "refine_model": "small.en",  # faster-whisper model for post-meeting pass (medium.en / large-v3 on GPU)
        "device": "auto",            # auto | cpu | cuda
        "diarization_model": "pyannote/speaker-diarization-community-1",
        "embedding_model": "pyannote/wespeaker-voxceleb-resnet34-LM",
        "ollama_url": "http://localhost:11434",
        "ollama_model": "qwen3:8b",        # recommended for 16 GB RAM; qwen3:14b for 32 GB+
    },
    "cloud": {
        "stt_provider": "deepgram",
        "deepgram_model": "nova-3",
        "report_provider": "anthropic",   # anthropic | openai | groq | openrouter | custom
        "anthropic_model": "claude-haiku-5-5",
        "openai_model": "",
        "groq_model": "",
        "openrouter_model": "",
        "custom_model": "",
        "custom_url": "",                 # e.g. http://localhost:1234/v1 for LM Studio
    },
    "report": {
        "default_template": "standard_meeting",
    },
    "transcription": {
        "language": "en",                 # en | es | fr | auto (detect per meeting)
        "accuracy": "balanced",           # fast | balanced | accurate (large-v3-turbo) | maximum (large-v3), GPU advised
        "vocabulary": [],                 # names and terms to spell correctly, e.g. ["SKU", "ISO 9001", "EOS"]
    },
    "setup": {
        "completed": False,               # the desktop app shows its setup screen until this is true
    },
    "voices": {
        "match_threshold": 0.6,      # cosine similarity needed to auto-recognize a voice
    },
}

SECRET_NAMES = ("deepgram_api_key", "anthropic_api_key", "openai_api_key", "groq_api_key", "openrouter_api_key",
                "custom_api_key", "huggingface_token")


def _merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Settings:
    """Thread-safe settings store. Secrets are kept in the OS keychain when available."""

    def __init__(self, path: Path | None = None):
        self.path = path or (data_dir() / "settings.json")
        self._lock = threading.Lock()
        self._data = DEFAULT_SETTINGS
        if self.path.exists():
            try:
                self._data = _merge(DEFAULT_SETTINGS, json.loads(self.path.read_text("utf-8")))
            except (OSError, ValueError):
                self._data = deepcopy(DEFAULT_SETTINGS)

    def all(self) -> dict:
        with self._lock:
            data = deepcopy(self._data)
        data["secrets_set"] = {name: bool(self.secret(name)) for name in SECRET_NAMES}
        return data

    def get(self, section: str, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(section, {}).get(key, default)

    def update(self, patch: dict) -> dict:
        secrets = patch.pop("secrets", None) or {}
        with self._lock:
            self._data = _merge(self._data, {k: v for k, v in patch.items() if k in DEFAULT_SETTINGS})
            self.path.write_text(json.dumps(self._data, indent=2), "utf-8")
        for name, value in secrets.items():
            if name in SECRET_NAMES:
                self.set_secret(name, value)
        return self.all()

    # --- secrets -----------------------------------------------------------
    @staticmethod
    def _use_keychain() -> bool:
        # tests set NOTETAKER_SECRETS=file so they never touch the real Windows Credential Manager
        return os.environ.get("NOTETAKER_SECRETS", "keychain") != "file"

    def secret(self, name: str) -> str | None:
        env = os.environ.get(name.upper())
        if env:
            return env
        if not self._use_keychain():
            return self._file_secrets().get(name)
        try:
            import keyring

            return keyring.get_password(APP_NAME, name)
        except Exception:  # keyring backend missing (e.g. headless Linux)
            return self._file_secrets().get(name)

    def set_secret(self, name: str, value: str | None) -> None:
        if not self._use_keychain():
            self._write_file_secret(name, value)
            return
        try:
            import keyring

            if value:
                keyring.set_password(APP_NAME, name, value)
            else:
                try:
                    keyring.delete_password(APP_NAME, name)
                except Exception:
                    pass
            return
        except Exception:
            self._write_file_secret(name, value)

    def _write_file_secret(self, name: str, value: str | None) -> None:
        secrets = self._file_secrets()
        if value:
            secrets[name] = value
        else:
            secrets.pop(name, None)
        self.path.with_name("secrets.json").write_text(json.dumps(secrets), "utf-8")

    def _file_secrets(self) -> dict:
        p = self.path.with_name("secrets.json")
        if p.exists():
            try:
                return json.loads(p.read_text("utf-8"))
            except ValueError:
                return {}
        return {}
