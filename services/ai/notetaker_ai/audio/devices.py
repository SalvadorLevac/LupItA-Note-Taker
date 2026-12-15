"""Audio input backends.

* Windows: PyAudioWPatch (PortAudio + WASAPI), which can open microphones AND a loopback
  stream of the default speakers, so we hear the other people in Teams/Zoom/Meet.
* Other OSes (development only): sounddevice, microphone only.

Devices are identified by name, because PortAudio indexes change when a USB webcam or
headset is plugged in or removed.
"""
from __future__ import annotations

import logging
import platform
import threading
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from .util import SR, resample, to_mono_float

log = logging.getLogger(__name__)

Callback = Callable[[np.ndarray], None]  # receives float32 mono @ 16 kHz


@dataclass
class Device:
    id: str
    name: str
    kind: str          # Built-in | USB | Bluetooth | External
    is_default: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def classify(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("bluetooth", "hands-free", "handsfree", "airpods", "bt ")):
        return "Bluetooth"
    if any(k in n for k in ("usb", "webcam", "camera", "cam ", "c920", "speakerphone", "speak ", "jabra", "yeti")):
        return "USB"
    if any(k in n for k in ("array", "internal", "built-in", "builtin", "realtek", "intel", "integrated")):
        return "Built-in"
    return "External"


class InputStream:
    def stop(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class Backend:
    supports_loopback = False

    def list_inputs(self) -> list[Device]:
        return []

    def open_input(self, device_id: str | None, cb: Callback) -> InputStream:
        raise RuntimeError("No audio backend available. On Windows install PyAudioWPatch.")

    def open_loopback(self, cb: Callback) -> InputStream:
        raise RuntimeError("System-audio capture is only available on Windows.")


# --------------------------------------------------------------------------- Windows
class _PaStream(InputStream):
    def __init__(self, pa, stream):
        self._pa, self._stream = pa, stream

    def stop(self) -> None:
        try:
            self._stream.stop_stream()
            self._stream.close()
        finally:
            self._pa.terminate()


class WasapiBackend(Backend):
    supports_loopback = True

    def __init__(self):
        import pyaudiowpatch  # noqa: F401  (fail fast if missing)

    def _pa(self):
        import pyaudiowpatch as pyaudio

        return pyaudio, pyaudio.PyAudio()  # new instance each time so newly plugged devices appear

    def list_inputs(self) -> list[Device]:
        pyaudio, pa = self._pa()
        try:
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_idx = wasapi.get("defaultInputDevice", -1)
            out: list[Device] = []
            for i in range(pa.get_device_count()):
                d = pa.get_device_info_by_index(i)
                if d.get("hostApi") != wasapi["index"] or d.get("maxInputChannels", 0) < 1 or d.get("isLoopbackDevice"):
                    continue
                out.append(Device(id=d["name"], name=d["name"], kind=classify(d["name"]), is_default=(i == default_idx)))
            return out
        finally:
            pa.terminate()

    def _open(self, pa, pyaudio, info: dict, cb: Callback) -> InputStream:
        channels = max(1, int(info.get("maxInputChannels", 1)))
        rate = int(info.get("defaultSampleRate", 48000))

        def on_audio(in_data, frame_count, time_info, status):
            try:
                cb(resample(to_mono_float(in_data, channels), rate, SR))
            except Exception:  # never let an exception kill the audio thread
                log.exception("audio callback failed")
            return (None, pyaudio.paContinue)

        stream = pa.open(format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
                         input_device_index=info["index"], frames_per_buffer=int(rate * 0.05),
                         stream_callback=on_audio)
        stream.start_stream()
        return _PaStream(pa, stream)

    def open_input(self, device_id: str | None, cb: Callback) -> InputStream:
        pyaudio, pa = self._pa()
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        info = None
        for i in range(pa.get_device_count()):
            d = pa.get_device_info_by_index(i)
            if (d.get("hostApi") == wasapi["index"] and d.get("maxInputChannels", 0) > 0
                    and not d.get("isLoopbackDevice") and (device_id is None or d["name"] == device_id)):
                info = d
                if device_id is not None or i == wasapi.get("defaultInputDevice"):
                    break
        if info is None:
            log.warning("mic %r not found, using the default input", device_id)
            info = pa.get_device_info_by_index(wasapi["defaultInputDevice"])
        return self._open(pa, pyaudio, info, cb)

    def open_loopback(self, cb: Callback) -> InputStream:
        pyaudio, pa = self._pa()
        wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        speakers = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not speakers.get("isLoopbackDevice"):
            for lb in pa.get_loopback_device_info_generator():
                if speakers["name"] in lb["name"]:
                    speakers = lb
                    break
            else:
                pa.terminate()
                raise RuntimeError("No loopback device found for the default speakers.")
        return self._open(pa, pyaudio, speakers, cb)


# --------------------------------------------------------------------------- dev fallback
class _SdStream(InputStream):
    def __init__(self, stream):
        self._s = stream

    def stop(self) -> None:
        self._s.stop()
        self._s.close()


class SoundDeviceBackend(Backend):
    def __init__(self):
        import sounddevice  # noqa: F401

    def list_inputs(self) -> list[Device]:
        import sounddevice as sd

        default = sd.default.device[0] if sd.default.device else None
        return [Device(id=d["name"], name=d["name"], kind=classify(d["name"]), is_default=(i == default))
                for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]

    def open_input(self, device_id: str | None, cb: Callback) -> InputStream:
        import sounddevice as sd

        dev = None
        if device_id:
            for i, d in enumerate(sd.query_devices()):
                if d["name"] == device_id and d["max_input_channels"] > 0:
                    dev = i
                    break
        info = sd.query_devices(dev, "input")
        rate = int(info["default_samplerate"])

        def on_audio(indata, frames, t, status):
            cb(resample(indata[:, 0].astype(np.float32).copy(), rate, SR))

        s = sd.InputStream(device=dev, channels=1, samplerate=rate, dtype="float32", callback=on_audio,
                           blocksize=int(rate * 0.05))
        s.start()
        return _SdStream(s)


_backend: Backend | None = None
_lock = threading.Lock()


def get_backend() -> Backend:
    global _backend
    with _lock:
        if _backend is None:
            candidates = [WasapiBackend, SoundDeviceBackend] if platform.system() == "Windows" else [SoundDeviceBackend]
            for cls in candidates:
                try:
                    _backend = cls()
                    break
                except Exception as e:  # library missing
                    log.info("audio backend %s unavailable: %s", cls.__name__, e)
            if _backend is None:
                _backend = Backend()
        return _backend


def set_backend(b: Backend) -> None:
    """Used by tests to inject a fake backend."""
    global _backend
    _backend = b
