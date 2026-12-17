"""Builds the engines chosen in Settings (local or cloud, per step)."""
from __future__ import annotations

from ..config import Settings
from .report import AnthropicReport, OllamaReport, OpenAICompatibleReport
from .speakers import DeepgramDiarizer, PyannoteDiarizer, VoiceEmbedder
from .stt import ACCURACY_MODELS, DeepgramSTT, LocalWhisperSTT


class Engines:
    """Factory; tests replace it with fakes."""

    def __init__(self, settings: Settings):
        self.s = settings

    def _local(self, key: str):
        return self.s.get("local", key)

    def language(self) -> str:
        return self.s.get("transcription", "language") or "en"

    def vocabulary(self) -> list[str]:
        v = self.s.get("transcription", "vocabulary") or []
        return [str(x).strip() for x in v if str(x).strip()]

    def refine_model(self) -> str:
        return ACCURACY_MODELS.get(self.s.get("transcription", "accuracy") or "", self._local("refine_model"))

    def stt(self, live: bool = False):
        if self.s.get("engines", "stt") == "cloud" and not live:
            return DeepgramSTT(self.s.secret("deepgram_api_key"), self.s.get("cloud", "deepgram_model"),
                               language=self.language(), vocabulary=self.vocabulary())
        # the live pass always runs locally: it is a rough preview and needs low latency without per-minute cost
        model = self._local("live_model") if live else self.refine_model()
        return LocalWhisperSTT(model, self._local("device"), self.language(), self.vocabulary())

    def live_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False

    def diarizer(self):
        if self.s.get("engines", "diarization") == "cloud":
            return DeepgramDiarizer(self.s.secret("deepgram_api_key"), self.s.get("cloud", "deepgram_model"),
                                    self.language())
        return PyannoteDiarizer(self._local("diarization_model"), self.s.secret("huggingface_token"), self._local("device"))

    def embedder(self) -> VoiceEmbedder | None:
        try:
            import pyannote.audio  # noqa: F401
        except ImportError:
            return None
        return VoiceEmbedder(self._local("embedding_model"), self.s.secret("huggingface_token"), self._local("device"))

    def report(self):
        if self.s.get("engines", "report") == "cloud":
            provider = self.s.get("cloud", "report_provider") or "anthropic"
            if provider == "anthropic":
                return AnthropicReport(self.s.secret("anthropic_api_key"), self.s.get("cloud", "anthropic_model"))
            return OpenAICompatibleReport(provider, self.s.secret(f"{provider}_api_key"),
                                          self.s.get("cloud", f"{provider}_model"), self.s.get("cloud", "custom_url"))
        return OllamaReport(self._local("ollama_url"), self._local("ollama_model"))

    def match_threshold(self) -> float:
        return float(self.s.get("voices", "match_threshold", 0.6))
