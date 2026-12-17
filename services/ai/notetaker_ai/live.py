"""Live (rough) transcription while recording.

Each track is transcribed on its own, which gives free live labels in online meetings:
the mic track is "You" and the system-audio track is "Others". Audio is cut at natural
pauses (simple energy VAD) or every 8 s at most. The refined pass after Stop replaces
these lines with accurate text and real speaker names.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Callable

import numpy as np

from .audio.util import SR

log = logging.getLogger(__name__)

LABELS = {"mic": "You", "system": "Others", "room": "Live"}
MIN_SECONDS, MAX_SECONDS, PAUSE_SECONDS = 2.0, 8.0, 0.6
SILENCE_RMS = 0.006


class _Buf:
    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.start_sample: int | None = None
        self.n = 0

    def add(self, x: np.ndarray, start: int) -> None:
        if self.start_sample is None:
            self.start_sample = start
        self.parts.append(x)
        self.n += len(x)

    def take(self) -> tuple[np.ndarray, int]:
        audio = np.concatenate(self.parts) if self.parts else np.zeros(0, np.float32)
        start = self.start_sample or 0
        self.parts, self.start_sample, self.n = [], None, 0
        return audio, start


class LiveTranscriber:
    def __init__(self, stt, emit: Callable[[dict], None], is_paused: Callable[[], bool] = lambda: False):
        self.stt = stt
        self.emit = emit
        self.is_paused = is_paused
        self.bufs: dict[str, _Buf] = {}
        self.lock = threading.Lock()
        self.jobs: queue.Queue = queue.Queue(maxsize=20)
        self._stop = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    # recorder listener (audio thread): keep it cheap
    def on_audio(self, kind: str, x: np.ndarray, start: int) -> None:
        with self.lock:
            buf = self.bufs.setdefault(kind, _Buf())
            buf.add(x, start)
            secs = buf.n / SR
            if secs < MIN_SECONDS:
                return
            tail = np.concatenate(buf.parts)[-int(PAUSE_SECONDS * SR):]
            paused = float(np.sqrt(np.mean(tail ** 2))) < SILENCE_RMS
            if not (paused or secs >= MAX_SECONDS):
                return
            audio, s0 = buf.take()
        if float(np.sqrt(np.mean(audio ** 2))) < SILENCE_RMS:
            return  # nothing but silence
        try:
            self.jobs.put_nowait((kind, audio, s0))
        except queue.Full:
            log.warning("live transcription is falling behind; dropping a window")

    def flush(self) -> None:
        with self.lock:
            items = [(k, *b.take()) for k, b in self.bufs.items() if b.n > SR // 2]
        for kind, audio, s0 in items:
            self.jobs.put((kind, audio, s0))

    def stop(self, wait: float = 15.0) -> None:
        self.flush()
        self.jobs.put(None)
        self.worker.join(timeout=wait)
        self._stop.set()

    def _run(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            kind, audio, s0 = job
            if self.is_paused():
                continue  # AI paused: skip the preview; the full transcript is still made after Stop
            try:
                text = self.stt.transcribe(audio, live=True).text.strip()
            except Exception as e:
                log.warning("live transcription failed: %s", e)
                continue
            if text:
                start_ms = int(s0 / SR * 1000)
                self.emit({"label": LABELS.get(kind, kind), "track": kind, "start_ms": start_ms,
                           "end_ms": start_ms + int(len(audio) / SR * 1000), "text": text})
