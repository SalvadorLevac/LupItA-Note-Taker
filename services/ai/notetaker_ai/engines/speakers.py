"""Speaker separation (diarization) and voice embeddings for recognizing people across meetings."""
from __future__ import annotations

import logging
import threading

import numpy as np

from ..audio.util import SR
from .base import Diarization, EngineError, Turn
from .stt import DeepgramSTT

log = logging.getLogger(__name__)


def _torch_device(device: str):
    import torch

    if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def free_torch_memory() -> None:
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class PyannoteDiarizer:
    """pyannote.audio pipeline (open-source Community-1 by default). Needs a free Hugging Face token
    and accepting the model's terms on huggingface.co once."""

    name = "local-pyannote"
    _cache: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, model: str, hf_token: str | None, device: str = "auto"):
        self.model = model
        self.hf_token = hf_token
        self.device = device

    def _pipeline(self):
        if not self.hf_token:
            raise EngineError("Speaker recognition is not set up yet: add a free Hugging Face token in Settings "
                              f"and accept the terms for {self.model} on huggingface.co. Until then speakers are "
                              "separated by microphone vs. system audio only.")
        try:
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise EngineError("Local speaker recognition needs pyannote.audio (install the 'local-ai' extras) "
                              "or switch Speaker recognition to Cloud in Settings.") from e
        with self._lock:
            if self.model not in self._cache:
                try:
                    try:
                        p = Pipeline.from_pretrained(self.model, token=self.hf_token)
                    except TypeError:  # pyannote 3.x uses use_auth_token
                        p = Pipeline.from_pretrained(self.model, use_auth_token=self.hf_token)
                except Exception as e:
                    msg = str(e)
                    if "401" in msg or "403" in msg or "gated" in msg.lower() or "restricted" in msg.lower():
                        raise EngineError(f"Hugging Face refused access to {self.model}. Open "
                                          f"https://huggingface.co/{self.model}, accept the terms while signed in, "
                                          "and check the token in Settings.") from e
                    raise EngineError(f"Could not load the speaker model {self.model}: {msg[:200]}") from e
                if p is None:
                    raise EngineError("Could not load the diarization model. Add a Hugging Face token in Settings "
                                      f"and accept the terms for {self.model} on huggingface.co.")
                p.to(_torch_device(self.device))
                self._cache[self.model] = p
            return self._cache[self.model]

    def release(self) -> None:
        """Unload the pipeline so the report AI can use the GPU memory."""
        with self._lock:
            self._cache.pop(self.model, None)
        free_torch_memory()

    def diarize(self, audio: np.ndarray, *, num_speakers: int | None = None) -> Diarization:
        pipeline = self._pipeline()  # checks the token first, before loading PyTorch
        import torch

        kwargs = {"num_speakers": num_speakers} if num_speakers else {}
        out = pipeline({"waveform": torch.from_numpy(audio[None, :].astype(np.float32)), "sample_rate": SR}, **kwargs)
        annotation = getattr(out, "speaker_diarization", out)  # 4.x returns an object, 3.x an Annotation
        turns = [Turn(float(seg.start), float(seg.end), str(label))
                 for seg, _, label in annotation.itertracks(yield_label=True)]
        return Diarization(turns=sorted(turns, key=lambda t: t.start))


class VoiceEmbedder:
    """Turns a speaker's audio into a fixed-size voice embedding (same model for every meeting)."""

    _cache: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, model: str, hf_token: str | None, device: str = "auto"):
        self.model = model
        self.hf_token = hf_token
        self.device = device

    @property
    def version(self) -> str:
        return self.model

    def _inference(self):
        from pyannote.audio import Inference, Model

        with self._lock:
            if self.model not in self._cache:
                try:
                    m = Model.from_pretrained(self.model, token=self.hf_token)
                except TypeError:
                    m = Model.from_pretrained(self.model, use_auth_token=self.hf_token)
                inf = Inference(m, window="whole")
                inf.to(_torch_device(self.device))
                self._cache[self.model] = inf
            return self._cache[self.model]

    def release(self) -> None:
        with self._lock:
            self._cache.pop(self.model, None)
        free_torch_memory()

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        if len(audio) < SR:  # under 1 s of speech is not reliable
            return None
        try:
            import torch

            inf = self._inference()
        except ImportError:
            return None
        emb = inf({"waveform": torch.from_numpy(audio[None, :].astype(np.float32)), "sample_rate": SR})
        v = np.asarray(emb, dtype=np.float32).reshape(-1)
        return v / (np.linalg.norm(v) + 1e-9)


class DeepgramDiarizer:
    """Cloud speaker separation via Deepgram's diarize option (speaker labels on words)."""

    name = "cloud-deepgram"

    def __init__(self, api_key: str | None, model: str = "nova-3", language: str = "en"):
        self.stt = DeepgramSTT(api_key, model, diarize=True, language=language)

    def diarize(self, audio: np.ndarray, *, num_speakers: int | None = None) -> Diarization:
        words = self.stt.transcribe(audio).words
        return Diarization(turns=words_to_turns([(w.start, w.end, w.speaker or "dg0") for w in words]))


def words_to_turns(items: list[tuple[float, float, str]], gap: float = 1.0) -> list[Turn]:
    turns: list[Turn] = []
    for start, end, spk in items:
        if turns and turns[-1].speaker == spk and start - turns[-1].end <= gap:
            turns[-1].end = end
        else:
            turns.append(Turn(start, end, spk))
    return turns


class TrackEnergyDiarizer:
    """Fallback when no diarization engine is available.

    Online meetings: whoever is louder per 0.5 s window, the mic track ("You") or the
    system-audio track ("Remote"). In-person meetings: a single speaker.
    """

    name = "track-energy"

    def __init__(self, tracks: dict[str, np.ndarray]):
        self.tracks = tracks

    def diarize(self, audio: np.ndarray, *, num_speakers: int | None = None) -> Diarization:
        mic, system = self.tracks.get("mic"), self.tracks.get("system")
        if mic is None or system is None:
            return Diarization(turns=[Turn(0.0, len(audio) / SR, "room")] if len(audio) else [])
        win = SR // 2
        n = min(len(mic), len(system))
        items = []
        for i in range(0, n, win):
            e_mic = float(np.mean(mic[i:i + win] ** 2))
            e_sys = float(np.mean(system[i:i + win] ** 2))
            if max(e_mic, e_sys) < 1e-6:
                continue
            items.append((i / SR, min(n, i + win) / SR, "you" if e_mic >= e_sys else "remote"))
        return Diarization(turns=words_to_turns(items, gap=0.6))
