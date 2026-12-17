"""Speech-to-text engines: local faster-whisper and cloud Deepgram."""
from __future__ import annotations

import io
import logging
import os
import sys
import threading
import wave
from pathlib import Path

import httpx
import numpy as np

from ..audio.util import SR, float_to_pcm16
from .base import EngineError, Transcript, Word

log = logging.getLogger(__name__)


_cuda_broken = False  # set when an NVIDIA GPU exists but its CUDA libraries cannot be loaded


def register_nvidia_dlls() -> None:
    """On Windows, make the CUDA 12 libraries from the optional 'gpu' extra (nvidia-cublas-cu12,
    nvidia-cudnn-cu12) loadable, so GPU transcription works without a system-wide CUDA install."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        # PyTorch's CUDA wheels ship cuBLAS/cuDNN in torch/lib: usable by faster-whisper too
        dirs = [base / "torch" / "lib"] if (base / "torch" / "lib").is_dir() else []
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            dirs += list(nvidia.glob("*/bin"))
        for bin_dir in dirs:
            try:
                os.add_dll_directory(str(bin_dir))
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def is_cuda_library_error(e: BaseException) -> bool:
    msg = str(e).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cudart", "cuda driver", "cuda failed", "libcuda", "cuda error"))


def _device_and_compute(device: str) -> tuple[str, str]:
    if device == "cpu":
        return "cpu", "int8"
    if device == "cuda":
        return "cuda", "float16"
    if _cuda_broken:
        return "cpu", "int8"
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def vad_parameters() -> dict:
    """Silero VAD settings tuned by Meetily: lenient enough to keep quiet speech and natural pauses,
    strict enough that silence never reaches Whisper (which tends to 'hallucinate' text on silence)."""
    params = {"threshold": 0.5, "neg_threshold": 0.35, "min_speech_duration_ms": 250,
              "min_silence_duration_ms": 500, "speech_pad_ms": 300}
    try:
        from faster_whisper.vad import VadOptions

        VadOptions(**params)
    except TypeError:  # older faster-whisper without neg_threshold
        params.pop("neg_threshold")
    except ImportError:
        pass
    return params


LANGUAGES = {"en": "English", "es": "Spanish", "fr": "French", "auto": "Detect automatically"}
ACCURACY_MODELS = {"fast": "base.en", "balanced": "small.en", "accurate": "large-v3-turbo", "maximum": "large-v3"}

# Full large-v3 in float16 needs ~4.5 GB of GPU memory; int8 weights with float16 maths fit a 4 GB card.
GPU_COMPUTE_OVERRIDES = {"large-v3": "int8_float16", "large-v2": "int8_float16"}


def vocabulary_prompt(vocabulary: list[str] | None) -> str | None:
    """Whisper spells names and jargon better when they appear in the initial prompt."""
    terms = [v.strip() for v in (vocabulary or []) if v and v.strip()]
    return ("Glossary: " + ", ".join(terms[:80]) + ".") if terms else None


def whisper_model_for(model: str, language: str) -> str:
    """'.en' models only understand English; other languages need the multilingual version."""
    if language != "en" and model.endswith(".en"):
        return model[: -len(".en")]
    return model


class LocalWhisperSTT:
    """faster-whisper (CTranslate2). Models download once from Hugging Face on first use."""

    name = "local-whisper"
    _cache: dict[tuple[str, str], object] = {}
    _cache_lock = threading.Lock()

    def __init__(self, model: str = "small.en", device: str = "auto", language: str = "en",
                 vocabulary: list[str] | None = None):
        self.initial_prompt = vocabulary_prompt(vocabulary)
        self.language = language if language in LANGUAGES else "en"
        self.model_name = whisper_model_for(model, self.language)
        self.device = device
        self.checkpoint = None  # optional callable; blocks while the AI is paused

    def _model(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise EngineError("Local transcription needs faster-whisper. Install the 'local-ai' extras "
                              "or switch Transcription to Cloud in Settings.") from e
        dev, compute = _device_and_compute(self.device)
        if dev == "cuda":
            compute = GPU_COMPUTE_OVERRIDES.get(self.model_name, compute)
        key = (self.model_name, dev)
        with self._cache_lock:
            if key not in self._cache:
                log.info("loading whisper model %s on %s (%s)", self.model_name, dev, compute)
                self._cache[key] = WhisperModel(self.model_name, device=dev, compute_type=compute)
            return self._cache[key]

    def release(self) -> None:
        """Unload this model so the next step (speaker separation) has the GPU memory to itself."""
        with self._cache_lock:
            for key in [k for k in self._cache if k[0] == self.model_name]:
                self._cache.pop(key, None)
        import gc

        gc.collect()

    def transcribe(self, audio: np.ndarray, *, live: bool = False) -> Transcript:
        try:
            return self._transcribe(audio, live)
        except RuntimeError as e:
            # An NVIDIA GPU was found but CUDA 12 libraries (cuBLAS/cuDNN) are missing: use the CPU from now on.
            global _cuda_broken
            if self.device != "auto" or _cuda_broken or not is_cuda_library_error(e):
                raise
            log.warning("GPU transcription unavailable (%s); switching to CPU. Install the 'gpu' extra to use the GPU.", e)
            with self._cache_lock:
                _cuda_broken = True
                for key in [k for k in self._cache if k[1] == "cuda"]:
                    self._cache.pop(key, None)
            return self._transcribe(audio, live)

    def _transcribe(self, audio: np.ndarray, live: bool) -> Transcript:
        model = self._model()
        segments, info = model.transcribe(
            audio.astype(np.float32), language=None if self.language == "auto" else self.language,
            word_timestamps=True,
            vad_filter=True, vad_parameters=vad_parameters(), beam_size=1 if live else 5,
            condition_on_previous_text=not live, initial_prompt=self.initial_prompt,
        )
        words: list[Word] = []
        texts: list[str] = []
        for seg in segments:  # segments is lazy: CUDA errors surface here, inside the try above
            if self.checkpoint:
                self.checkpoint()  # pause point between segments
            texts.append(seg.text.strip())
            if seg.words:
                words += [Word(w.start, w.end, w.word.strip()) for w in seg.words if w.word.strip()]
            elif seg.text.strip():
                words.append(Word(seg.start, seg.end, seg.text.strip()))
        detected = getattr(info, "language", None) or (self.language if self.language != "auto" else "en")
        return Transcript(words=words, text=" ".join(texts), language=detected)


def wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(float_to_pcm16(audio))
    return buf.getvalue()


class DeepgramSTT:
    """Deepgram pre-recorded API. With diarize=True the words carry speaker labels."""

    name = "cloud-deepgram"
    url = "https://api.deepgram.com/v1/listen"

    def __init__(self, api_key: str | None, model: str = "nova-3", diarize: bool = False, language: str = "en",
                 vocabulary: list[str] | None = None):
        self.vocabulary = [v.strip() for v in (vocabulary or []) if v and v.strip()][:50]
        if not api_key:
            raise EngineError("Cloud transcription needs a Deepgram API key (Settings → AI engines).")
        self.api_key = api_key
        self.model = model
        self.diarize = diarize
        self.language = language if language in LANGUAGES else "en"

    def transcribe(self, audio: np.ndarray, *, live: bool = False) -> Transcript:
        params = {"model": self.model, "smart_format": "true", "punctuate": "true",
                  "diarize": "true" if (self.diarize and not live) else "false"}
        if self.language == "auto":
            params["detect_language"] = "true"
        else:
            params["language"] = self.language
        if self.vocabulary:  # nova-3 uses "keyterm"; older models use "keywords"
            params["keyterm" if self.model.startswith("nova-3") else "keywords"] = self.vocabulary
        try:
            r = httpx.post(self.url, params=params, content=wav_bytes(audio), timeout=600,
                           headers={"Authorization": f"Token {self.api_key}", "Content-Type": "audio/wav"})
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise EngineError(f"Deepgram error {e.response.status_code}: {e.response.text[:200]}") from e
        except httpx.HTTPError as e:
            raise EngineError(f"Could not reach Deepgram: {e}") from e
        return parse_deepgram(r.json())


def parse_deepgram(data: dict) -> Transcript:
    channel = data["results"]["channels"][0]
    alt = channel["alternatives"][0]
    words = [
        Word(float(w["start"]), float(w["end"]), w.get("punctuated_word") or w["word"],
             None if w.get("speaker") is None else f"dg{w['speaker']}")
        for w in alt.get("words", [])
    ]
    lang = (channel.get("detected_language") or alt.get("languages", ["en"])[0] or "en").split("-")[0]
    return Transcript(words=words, text=alt.get("transcript", ""), language=lang)
