"""First-run setup helpers: what this PC can do, model downloads with progress, and Ollama models.

Used by the desktop app's setup screen. Every long task runs in a background thread and reports
progress through a status dict that the screen polls.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

# approximate download sizes, used only to draw progress bars
WHISPER_SIZES_MB = {"base.en": 145, "small.en": 485, "large-v3-turbo": 1620, "large-v3": 3090, "base": 145, "small": 485}
PYANNOTE_REPOS = ("pyannote/speaker-diarization-community-1", "pyannote/wespeaker-voxceleb-resnet34-LM")


# --------------------------------------------------------------------------- this PC
def ram_gb() -> float:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / 1024 ** 3, 1)
        return 0.0
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
    except (ValueError, OSError, AttributeError):
        return 0.0


def nvidia_gpu() -> dict | None:
    """Name and memory of the first NVIDIA GPU, from nvidia-smi (installed with the NVIDIA driver)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    name, _, mem = out.splitlines()[0].partition(",")
    try:
        vram = round(float(mem.strip()) / 1024, 1)
    except ValueError:
        vram = None
    return {"name": name.strip(), "vram_gb": vram}


def gpu_usable() -> bool:
    """True when the installed AI libraries can actually use the GPU (not just that one exists)."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except Exception:
        pass
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def recommended_ollama_model(ram: float) -> str:
    if ram >= 30:
        return "qwen3:14b"
    if ram >= 14:
        return "qwen3:8b"
    return "qwen3:4b"


def system_info() -> dict:
    ram = ram_gb()
    gpu = nvidia_gpu()
    usable = gpu_usable() if gpu else False
    return {
        "ram_gb": ram,
        "gpu": gpu,
        "gpu_usable": usable,
        "recommended_ollama_model": recommended_ollama_model(ram),
        "recommended_accuracy": "accurate" if usable else "balanced",
    }


# --------------------------------------------------------------------------- downloads with progress
def _folder_bytes(path: Path) -> int:
    total = 0
    if path.exists():
        for p in path.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def _hf_repo_dir(repo_id: str) -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))


def whisper_repo(model: str) -> str:
    from faster_whisper.utils import _MODELS

    return _MODELS.get(model, model)


class Downloads:
    """Downloads the speech models (and the speaker models when a token is set) in the background."""

    def __init__(self):
        self.items: list[dict] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def status(self) -> dict:
        with self._lock:
            items = [dict(i) for i in self.items]
        for i in items:
            if i["state"] == "downloading" and i.get("repo"):
                try:
                    i["bytes"] = max(0, _folder_bytes(_hf_repo_dir(i["repo"])) - i.get("start_bytes", 0))
                except Exception:
                    pass
        running = bool(self._thread and self._thread.is_alive())
        return {"running": running, "items": items,
                "done": bool(items) and all(i["state"] in ("done", "skipped") for i in items) and not running}

    def start(self, whisper_models: list[str], hf_token: str | None) -> dict:
        if self._thread and self._thread.is_alive():
            return self.status()
        items = []
        for m in dict.fromkeys(whisper_models):  # keep order, drop duplicates
            items.append({"id": f"whisper:{m}", "label": f"Speech model ({m})", "kind": "whisper", "model": m,
                          "state": "pending", "bytes": 0, "total": WHISPER_SIZES_MB.get(m, 500) * 1024 ** 2})
        items.append({"id": "speakers", "label": "Speaker recognition models", "kind": "pyannote",
                      "state": "pending" if hf_token else "skipped", "bytes": 0, "total": 120 * 1024 ** 2,
                      "note": None if hf_token else "Add a Hugging Face token to enable speaker recognition."})
        with self._lock:
            self.items = items
        self._thread = threading.Thread(target=self._run, args=(hf_token,), daemon=True)
        self._thread.start()
        return self.status()

    def _set(self, item: dict, **fields) -> None:
        with self._lock:
            item.update(fields)

    def _run(self, hf_token: str | None) -> None:
        for item in self.items:
            if item["state"] == "skipped":
                continue
            try:
                if item["kind"] == "whisper":
                    from faster_whisper.utils import download_model

                    repo = whisper_repo(item["model"])
                    self._set(item, state="downloading", repo=repo, start_bytes=_folder_bytes(_hf_repo_dir(repo)))
                    download_model(item["model"])
                else:
                    self._set(item, state="downloading", repo=PYANNOTE_REPOS[0],
                              start_bytes=_folder_bytes(_hf_repo_dir(PYANNOTE_REPOS[0])))
                    from huggingface_hub import snapshot_download

                    for repo in PYANNOTE_REPOS:
                        snapshot_download(repo, token=hf_token)
                self._set(item, state="done", bytes=item["total"])
            except Exception as e:  # network, disk, auth: show it, keep going with the next item
                log.warning("download of %s failed: %s", item["label"], e)
                self._set(item, state="error", error=str(e)[:300])


def check_hf_token(token: str) -> dict:
    """Does this token give access to the speaker models? (Their terms must be accepted on huggingface.co.)"""
    from huggingface_hub import HfApi

    results = {}
    for repo in PYANNOTE_REPOS:
        try:
            HfApi().auth_check(repo, token=token)
            results[repo] = {"ok": True}
        except Exception as e:
            msg = str(e)
            if "401" in msg or "Invalid" in msg:
                hint = "The token is not valid. Create a new Read token."
            elif "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
                hint = f"Open https://huggingface.co/{repo} and accept the terms, then check again."
            else:
                hint = msg[:200]
            results[repo] = {"ok": False, "error": hint}
    return {"ok": all(r["ok"] for r in results.values()), "repos": results}


# --------------------------------------------------------------------------- Ollama
def ollama_installed() -> bool:
    """Ollama's Windows installer puts it in %LOCALAPPDATA%\\Programs\\Ollama; PATH may not be updated for running apps."""
    if shutil.which("ollama"):
        return True
    local = os.environ.get("LOCALAPPDATA")
    return bool(local) and (Path(local) / "Programs" / "Ollama" / "ollama.exe").exists()


def ollama_status(url: str) -> dict:
    try:
        v = httpx.get(f"{url.rstrip('/')}/api/version", timeout=3).json().get("version")
    except (httpx.HTTPError, ValueError):
        return {"running": False, "version": None, "installed": ollama_installed(), "models": []}
    try:
        tags = httpx.get(f"{url.rstrip('/')}/api/tags", timeout=5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        tags = []
    return {"running": True, "version": v, "installed": True, "models": sorted(m.get("name") for m in tags)}


class OllamaPull:
    """Downloads an Ollama model through Ollama's own API, keeping the latest progress line."""

    def __init__(self):
        self.state: dict = {"model": None, "status": "idle", "completed": 0, "total": 0, "error": None}
        self._thread: threading.Thread | None = None

    def start(self, url: str, model: str) -> dict:
        if self._thread and self._thread.is_alive():
            return self.state
        self.state = {"model": model, "status": "starting", "completed": 0, "total": 0, "error": None}
        self._thread = threading.Thread(target=self._run, args=(url, model), daemon=True)
        self._thread.start()
        return self.state

    def _run(self, url: str, model: str) -> None:
        try:
            with httpx.stream("POST", f"{url.rstrip('/')}/api/pull", json={"model": model, "stream": True},
                              timeout=httpx.Timeout(30, read=600)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        raise RuntimeError(msg["error"])
                    self.state.update(status=msg.get("status", ""), completed=msg.get("completed") or 0,
                                      total=msg.get("total") or self.state["total"])
            self.state.update(status="success")
        except Exception as e:
            log.warning("ollama pull %s failed: %s", model, e)
            self.state.update(status="error", error=str(e)[:300])
