"""Engine interfaces. Settings decide which implementation (local or cloud) is used for each step."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Word:
    start: float          # seconds
    end: float
    text: str
    speaker: str | None = None  # some cloud engines return speaker labels with words


@dataclass
class Transcript:
    words: list[Word]
    text: str = ""
    language: str = "en"


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


@dataclass
class Diarization:
    turns: list[Turn]
    # one voice embedding per speaker label, used to recognize people across meetings
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    embedding_model: str | None = None


class STTEngine(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, *, live: bool = False) -> Transcript: ...


class DiarizationEngine(Protocol):
    name: str

    def diarize(self, audio: np.ndarray, *, num_speakers: int | None = None) -> Diarization: ...

    def embed(self, audio: np.ndarray) -> np.ndarray | None: ...


class ReportEngine(Protocol):
    name: str
    model: str

    def complete_json(self, system: str, user: str) -> str: ...


class EngineError(RuntimeError):
    """Raised with a user-facing message, e.g. a missing API key or model."""
