"""Speech-to-text engines: local faster-whisper and cloud Deepgram."""
from __future__ import annotations

import io
import logging
import threading
import wave

import httpx
import numpy as np

from ..audio.util import SR, float_to_pcm16
from .base import EngineError, Transcript, Word

log = logging.getLogger(__name__)


def _device_and_compute(device: str) -> tuple[str, str]:
    if device == "cpu":
        return "cpu", "int8"
    if device == "cuda":
        return "cuda", "float16"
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


class LocalWhisperSTT:
    """faster-whisper (CTranslate2). Models download once from Hugging Face on first use."""

    name = "local-whisper"
    _cache: dict[tuple[str, str], object] = {}
    _cache_lock = threading.Lock()

    def __init__(self, model: str = "small.en", device: str = "auto"):
        self.model_name = model
        self.device = device

    def _model(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise EngineError("Local transcription needs faster-whisper. Install the 'local-ai' extras "
                              "or switch Transcription to Cloud in Settings.") from e
        dev, compute = _device_and_compute(self.device)
        key = (self.model_name, dev)
        with self._cache_lock:
            if key not in self._cache:
                log.info("loading whisper model %s on %s (%s)", self.model_name, dev, compute)
                self._cache[key] = WhisperModel(self.model_name, device=dev, compute_type=compute)
            return self._cache[key]

    def transcribe(self, audio: np.ndarray, *, live: bool = False) -> Transcript:
        model = self._model()
        segments, _info = model.transcribe(
            audio.astype(np.float32), language="en", word_timestamps=True,
            vad_filter=True, vad_parameters=vad_parameters(), beam_size=1 if live else 5,
            condition_on_previous_text=not live,
        )
        words: list[Word] = []
        texts: list[str] = []
        for seg in segments:
            texts.append(seg.text.strip())
            if seg.words:
                words += [Word(w.start, w.end, w.word.strip()) for w in seg.words if w.word.strip()]
            elif seg.text.strip():
                words.append(Word(seg.start, seg.end, seg.text.strip()))
        return Transcript(words=words, text=" ".join(texts))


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

    def __init__(self, api_key: str | None, model: str = "nova-3", diarize: bool = False):
        if not api_key:
            raise EngineError("Cloud transcription needs a Deepgram API key (Settings → AI engines).")
        self.api_key = api_key
        self.model = model
        self.diarize = diarize

    def transcribe(self, audio: np.ndarray, *, live: bool = False) -> Transcript:
        params = {"model": self.model, "language": "en", "smart_format": "true", "punctuate": "true",
                  "diarize": "true" if (self.diarize and not live) else "false"}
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
    alt = data["results"]["channels"][0]["alternatives"][0]
    words = [
        Word(float(w["start"]), float(w["end"]), w.get("punctuated_word") or w["word"],
             None if w.get("speaker") is None else f"dg{w['speaker']}")
        for w in alt.get("words", [])
    ]
    return Transcript(words=words, text=alt.get("transcript", ""))
