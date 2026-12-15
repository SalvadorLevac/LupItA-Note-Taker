"""Small audio helpers (numpy only): conversion, resampling, WAV I/O, mixing, levels."""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16_000  # all processing happens at 16 kHz mono


def to_mono_float(raw: bytes, channels: int, sampwidth: int = 2) -> np.ndarray:
    if sampwidth == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        x = np.frombuffer(raw, dtype=np.float32).astype(np.float32)
    else:
        raise ValueError(f"unsupported sample width {sampwidth}")
    if channels > 1:
        x = x[: len(x) - len(x) % channels].reshape(-1, channels).mean(axis=1)
    return x


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.interp(t_out, t_in, x).astype(np.float32)


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def pcm16_to_float(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0


def rms_level(x: np.ndarray) -> float:
    """0..1 level suitable for a meter (roughly -60 dBFS..0 dBFS)."""
    if len(x) == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(x)) + 1e-12))
    db = 20 * np.log10(rms + 1e-9)
    return float(np.clip((db + 60) / 60, 0, 1))


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(float_to_pcm16(x))


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        raw = w.readframes(w.getnframes())
        x = to_mono_float(raw, w.getnchannels(), w.getsampwidth())
        return resample(x, w.getframerate(), SR)


def pcm_file_to_wav(pcm: Path, wav_path: Path) -> int:
    """Convert a raw 16 kHz int16 mono .pcm file (written while recording) to WAV. Returns duration in ms."""
    data = pcm.read_bytes()
    data = data[: len(data) - len(data) % 2]
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(data)
    return int(len(data) / 2 / SR * 1000)


def mix(tracks: list[np.ndarray]) -> np.ndarray:
    tracks = [t for t in tracks if t is not None and len(t)]
    if not tracks:
        return np.zeros(0, dtype=np.float32)
    n = max(len(t) for t in tracks)
    out = np.zeros(n, dtype=np.float32)
    for t in tracks:
        out[: len(t)] += t
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.99:
        out /= peak / 0.99
    return out


def encode_opus(wav_path: Path, out_path: Path) -> bool:
    """Compress the playback copy with ffmpeg if it is installed (about 24 kbps)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav_path), "-c:a", "libopus", "-b:a", "24k",
                        str(out_path)], capture_output=True)
    return r.returncode == 0 and out_path.exists()
