"""Meeting recorder.

Online meeting:    track "mic" (chosen microphone) + track "system" (WASAPI loopback).
In-person meeting: track "room" (chosen microphone, e.g. a USB speakerphone or webcam mic).

Each track is appended to a raw 16 kHz PCM file and flushed every ~0.5 s, so a crash loses
almost nothing. WASAPI loopback sends no data while nothing is playing, so a clock thread
pads every track with silence to keep all tracks aligned to the same timeline.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .devices import Backend, InputStream
from .util import SR, float_to_pcm16, rms_level

log = logging.getLogger(__name__)

Listener = Callable[[str, np.ndarray, int], None]  # (track_kind, samples, start_sample)


class HighPass:
    """First-order high-pass (~80 Hz) to remove rumble/DC; a light 'noise suppression' for v1."""

    def __init__(self, cutoff: float = 80.0):
        rc = 1.0 / (2 * np.pi * cutoff)
        dt = 1.0 / SR
        self.a = rc / (rc + dt)
        self.prev_x = 0.0
        self.prev_y = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = np.empty_like(x)
        px, py, a = self.prev_x, self.prev_y, self.a
        for i in range(len(x)):  # small chunks (50 ms), fine in Python
            py = a * (py + x[i] - px)
            px = x[i]
            y[i] = py
        self.prev_x, self.prev_y = px, py
        return y


class Track:
    def __init__(self, kind: str, path: Path, denoise: bool):
        self.kind = kind
        self.path = path
        self.file = open(path, "ab")
        self.samples = 0
        self.level = 0.0
        self.lock = threading.Lock()
        self.hp = HighPass() if denoise else None
        self.pending = 0

    def write(self, x: np.ndarray, listeners: list[Listener]) -> None:
        if self.hp is not None:
            x = self.hp(x)
        with self.lock:
            start = self.samples
            self.file.write(float_to_pcm16(x))
            self.samples += len(x)
            self.pending += len(x)
            if self.pending >= SR // 2:
                self.file.flush()
                self.pending = 0
        self.level = rms_level(x)
        for fn in listeners:
            try:
                fn(self.kind, x, start)
            except Exception:
                log.exception("listener failed")

    def close(self) -> None:
        with self.lock:
            self.file.flush()
            self.file.close()


class Recorder:
    def __init__(self, backend: Backend, folder: Path, mode: str, mic_id: str | None,
                 capture_system: bool = True, denoise: bool = True):
        if mode not in ("online", "in_person"):
            raise ValueError("mode must be 'online' or 'in_person'")
        self.backend = backend
        self.folder = folder
        self.mode = mode
        self.mic_id = mic_id
        self.capture_system = capture_system and mode == "online"
        self.denoise = denoise
        self.tracks: dict[str, Track] = {}
        self.streams: list[InputStream] = []
        self.listeners: list[Listener] = []
        self.paused = False
        self.warnings: list[str] = []
        self.mic_stream: InputStream | None = None
        self.mic_kind = "mic" if mode == "online" else "room"
        self._last_mic_data = 0.0
        self._mic_lock = threading.Lock()
        self._last_fallback = 0.0
        self._active_seconds = 0.0
        self._last_tick: float | None = None
        self._stop = threading.Event()
        self._clock: threading.Thread | None = None

    # --- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        mic_kind = self.mic_kind
        self.tracks[mic_kind] = Track(mic_kind, self.folder / f"{mic_kind}.pcm", self.denoise)
        self.mic_stream = self.backend.open_input(self.mic_id, self._feed(mic_kind))
        self._last_mic_data = time.monotonic()
        if self.capture_system:
            self.tracks["system"] = Track("system", self.folder / "system.pcm", False)
            try:
                self.streams.append(self.backend.open_loopback(self._feed("system")))
            except Exception as e:
                self.warnings.append(f"System audio not captured: {e}")
                log.warning("loopback failed: %s", e)
        self._last_tick = time.monotonic()
        self._clock = threading.Thread(target=self._clock_loop, daemon=True)
        self._clock.start()

    def pause(self) -> None:
        self._tick()
        self.paused = True

    def resume(self) -> None:
        self._last_tick = time.monotonic()
        self._last_mic_data = time.monotonic()
        self.paused = False

    def stop(self) -> dict[str, Path]:
        self._tick()
        self._stop.set()
        for s in self.streams + ([self.mic_stream] if self.mic_stream else []):
            try:
                s.stop()
            except Exception:
                log.exception("stream stop failed")
        if self._clock:
            self._clock.join(timeout=2)
        self._pad_all()
        for t in self.tracks.values():
            t.close()
        return {k: t.path for k, t in self.tracks.items()}

    # --- state ------------------------------------------------------------------
    @property
    def elapsed_ms(self) -> int:
        extra = 0.0
        if not self.paused and self._last_tick is not None and not self._stop.is_set():
            extra = time.monotonic() - self._last_tick
        return int((self._active_seconds + extra) * 1000)

    def levels(self) -> dict[str, float]:
        return {k: (0.0 if self.paused else round(t.level, 3)) for k, t in self.tracks.items()}

    # --- microphone changes (idea from Meetily's device monitor) -----------------
    def switch_mic(self, device_id: str | None, reason: str | None = None) -> None:
        """Change microphone without stopping the recording. The new stream is opened first, so a
        failure leaves the old mic running; the clock thread pads the short gap with silence."""
        with self._mic_lock:
            new = self.backend.open_input(device_id, self._feed(self.mic_kind))
            old, self.mic_stream = self.mic_stream, new
            self.mic_id = device_id
            self._last_mic_data = time.monotonic()
        if old:
            try:
                old.stop()
            except Exception:
                log.warning("old microphone did not stop cleanly", exc_info=True)
        if reason:
            self.warnings.append(reason)

    def _check_mic(self) -> None:
        """If the mic sends nothing for 3 s (unplugged USB/Bluetooth), fall back to the default mic."""
        now = time.monotonic()
        if self.paused or now - self._last_mic_data < 3.0 or now - self._last_fallback < 10.0:
            return
        self._last_fallback = now
        lost = self.mic_id or "the default microphone"
        try:
            available = {d.id for d in self.backend.list_inputs()}
        except Exception:
            available = set()
        if self.mic_id and self.mic_id in available:
            target, msg = self.mic_id, f"Microphone '{lost}' stopped sending audio; reconnected to it."
        else:
            target, msg = None, f"Microphone '{lost}' was disconnected; switched to the Windows default microphone."
        try:
            self.switch_mic(target, msg)
        except Exception as e:
            log.warning("mic fallback failed: %s", e)
            if not self.warnings or not self.warnings[-1].startswith("No microphone"):
                self.warnings.append(f"No microphone is sending audio ({e}). Check the connection.")

    # --- internals ------------------------------------------------------------
    def _feed(self, kind: str):
        def cb(x: np.ndarray) -> None:
            if kind == self.mic_kind:
                self._last_mic_data = time.monotonic()
            if self.paused or self._stop.is_set():
                return
            self.tracks[kind].write(x, self.listeners)
        return cb

    def _tick(self) -> None:
        if not self.paused and self._last_tick is not None:
            t = time.monotonic()
            self._active_seconds += t - self._last_tick
            self._last_tick = t

    def _pad_all(self) -> None:
        target = int(self._active_seconds * SR)
        for t in self.tracks.values():
            gap = target - t.samples
            # pad tracks that fell behind (silent loopback); allow ~150 ms of normal buffering jitter
            if gap > SR * 0.15:
                t.write(np.zeros(gap, dtype=np.float32), self.listeners)
                t.level = 0.0

    def _clock_loop(self) -> None:
        while not self._stop.wait(0.25):
            if self.paused:
                continue
            self._tick()
            self._pad_all()
            self._check_mic()


class MicTester:
    """Opens one microphone to drive the level meter on the Settings screen."""

    def __init__(self, backend: Backend, device_id: str | None):
        self.device_id = device_id
        self.level = 0.0
        self._stream = backend.open_input(device_id, self._cb)

    def _cb(self, x: np.ndarray) -> None:
        self.level = rms_level(x)

    def stop(self) -> None:
        self._stream.stop()
