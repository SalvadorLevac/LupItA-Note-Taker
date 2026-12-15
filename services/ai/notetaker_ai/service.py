"""Application service: owns the database, the active recording, live transcription and the processing queue."""
from __future__ import annotations

import logging
import queue
import shutil
import threading
from pathlib import Path
from typing import Callable

from .audio.devices import Backend, get_backend
from .audio.recorder import MicTester, Recorder
from .audio.util import encode_opus, mix, pcm_file_to_wav, read_wav, write_wav
from .config import Settings, data_dir
from .db import DB
from .engines.registry import Engines
from .live import LiveTranscriber
from .pipeline import process_meeting, remember_voice

log = logging.getLogger(__name__)

Event = dict
Publisher = Callable[[Event], None]


class Session:
    def __init__(self, meeting: dict, recorder: Recorder, live: LiveTranscriber | None):
        self.meeting = meeting
        self.recorder = recorder
        self.live = live


class Service:
    def __init__(self, root: Path | None = None, settings: Settings | None = None, engines=None,
                 backend: Backend | None = None):
        self.root = root or data_dir()
        self.settings = settings or Settings(self.root / "settings.json")
        self.db = DB(self.root / "notetaker.db")
        self.engines = engines or Engines(self.settings)
        self._backend = backend
        self.session: Session | None = None
        self.tester: MicTester | None = None
        self.progress: dict[str, str] = {}
        self._subs: list[Publisher] = []
        self._lock = threading.RLock()
        self._jobs: queue.Queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self._recover()

    @property
    def backend(self) -> Backend:
        return self._backend or get_backend()

    # --- events (live transcript, status) -------------------------------------
    def subscribe(self, fn: Publisher) -> Callable[[], None]:
        self._subs.append(fn)
        return lambda: self._subs.remove(fn) if fn in self._subs else None

    def publish(self, event: Event) -> None:
        for fn in list(self._subs):
            try:
                fn(event)
            except Exception:
                log.exception("subscriber failed")

    # --- devices ----------------------------------------------------------------
    def devices(self) -> dict:
        b = self.backend
        return {"devices": [d.to_dict() for d in b.list_inputs()], "system_audio_supported": b.supports_loopback}

    def start_test(self, device_id: str | None) -> None:
        self.stop_test()
        self.tester = MicTester(self.backend, device_id)

    def stop_test(self) -> None:
        if self.tester:
            self.tester.stop()
            self.tester = None

    # --- recording ------------------------------------------------------------
    def start_recording(self, title: str, mode: str, device_id: str | None, capture_system: bool | None) -> dict:
        with self._lock:
            if self.session:
                raise RuntimeError("A recording is already in progress.")
            self.stop_test()
            if device_id is None:
                device_id = self.settings.get("audio", "online_mic" if mode == "online" else "in_person_mic")
            if capture_system is None:
                capture_system = bool(self.settings.get("audio", "capture_system_audio", True))
            meeting = self.db.create_meeting(title or "Untitled meeting", mode, device_id)
            folder = self.meeting_dir(meeting["id"])
            rec = Recorder(self.backend, folder, mode, device_id, capture_system,
                           denoise=bool(self.settings.get("audio", "noise_suppression", True)))
            live = None
            if self.engines.live_available():
                mid = meeting["id"]

                def emit(seg: dict) -> None:
                    row = self.db.add_live_segment(mid, seg["start_ms"], seg["end_ms"], seg["text"], seg["label"])
                    self.publish({"type": "live_segment", "meeting_id": mid, **row, "track": seg["track"]})

                try:
                    live = LiveTranscriber(self.engines.stt(live=True), emit)
                    rec.listeners.append(live.on_audio)
                except Exception as e:
                    log.warning("live transcription disabled: %s", e)
            try:
                rec.start()
            except Exception:
                self.db.delete_meeting(meeting["id"])
                if live:
                    live.stop(wait=0)
                raise
            self.session = Session(meeting, rec, live)
            return self.status()

    def status(self) -> dict:
        s = self.session
        if not s:
            return {"recording": False, "test_level": round(self.tester.level, 3) if self.tester else None}
        return {"recording": True, "meeting_id": s.meeting["id"], "title": s.meeting["title"], "mode": s.recorder.mode,
                "paused": s.recorder.paused, "elapsed_ms": s.recorder.elapsed_ms, "levels": s.recorder.levels(),
                "live_transcription": s.live is not None, "warnings": s.recorder.warnings,
                "device_id": s.recorder.mic_id}

    def pause(self, paused: bool) -> dict:
        if not self.session:
            raise RuntimeError("Not recording.")
        (self.session.recorder.pause if paused else self.session.recorder.resume)()
        return self.status()

    def bookmark(self, note: str) -> dict:
        if not self.session:
            raise RuntimeError("Not recording.")
        return self.db.add_bookmark(self.session.meeting["id"], self.session.recorder.elapsed_ms, note or "Bookmark")

    def stop_recording(self) -> dict:
        with self._lock:
            s = self.session
            if not s:
                raise RuntimeError("Not recording.")
            self.session = None
        mid = s.meeting["id"]
        paths = s.recorder.stop()
        if s.live:
            s.live.stop()
        self._finalize_audio(mid, paths)
        self.db.update_meeting(mid, status="queued", duration_ms=s.recorder.elapsed_ms)
        self.enqueue(mid)
        return self.db.meeting(mid)

    def _finalize_audio(self, mid: str, paths: dict[str, Path]) -> None:
        folder = self.meeting_dir(mid)
        arrays = []
        for kind, pcm in paths.items():
            wav = folder / f"{kind}.wav"
            dur = pcm_file_to_wav(pcm, wav)
            pcm.unlink(missing_ok=True)
            self.db.add_track(mid, kind, str(wav), dur)
            arrays.append(read_wav(wav))
        playback = folder / "playback.wav"
        write_wav(playback, mix(arrays))
        opus = folder / "playback.opus"
        if encode_opus(playback, opus):
            playback.unlink(missing_ok=True)
            playback = opus
        self.db.add_track(mid, "playback", str(playback), 0)

    def meeting_dir(self, mid: str) -> Path:
        p = self.root / "meetings" / mid
        p.mkdir(parents=True, exist_ok=True)
        return p

    def playback_path(self, mid: str) -> Path | None:
        for t in self.db.tracks(mid):
            if t["kind"] == "playback" and Path(t["path"]).exists():
                return Path(t["path"])
        return None

    # --- processing queue -------------------------------------------------------
    def enqueue(self, mid: str) -> None:
        self.progress[mid] = "Queued"
        self._jobs.put(mid)

    def _worker(self) -> None:
        while True:
            mid = self._jobs.get()

            def progress(stage: str, mid=mid) -> None:
                self.progress[mid] = stage
                self.publish({"type": "progress", "meeting_id": mid, "stage": stage})

            try:
                process_meeting(self.db, self.engines, mid, progress)
            except Exception as e:
                log.warning("meeting %s failed: %s", mid, e)
            finally:
                self.progress.pop(mid, None)
                m = self.db.meeting(mid)
                self.publish({"type": "meeting_updated", "meeting_id": mid, "status": m["status"] if m else "deleted"})

    def _recover(self) -> None:
        """After a crash: finish half-written recordings and re-queue unfinished processing."""
        for m in self.db.q("SELECT id, status FROM meetings WHERE status IN ('recording','queued','processing')"):
            folder = self.root / "meetings" / m["id"]
            if m["status"] == "recording":
                pcms = {p.stem: p for p in folder.glob("*.pcm")} if folder.exists() else {}
                if not pcms:
                    self.db.update_meeting(m["id"], status="error", error="Recording was interrupted with no audio.")
                    continue
                self._finalize_audio(m["id"], pcms)
            self.enqueue(m["id"])

    # --- edits --------------------------------------------------------------------
    def rename_speaker(self, speaker_id: str, name: str | None, remember: bool | None) -> dict:
        s = self.db.speaker(speaker_id)
        if not s:
            raise KeyError("speaker not found")
        fields = {}
        if name is not None:
            name = name.strip()
            fields["person_id"] = self.db.person_by_name(name)["id"] if name else None
            fields["recognized"] = 0
        if remember is not None:
            fields["remember"] = int(remember)
        if fields:
            self.db.update_speaker(speaker_id, **fields)
        embedder = self.engines.embedder()
        remembered = remember_voice(self.db, speaker_id, embedder.version if embedder else None)
        row = {k: v for k, v in self.db.speaker(speaker_id).items() if k != "embedding"}
        return {"speaker": row, "voice_saved": remembered}

    def delete_meeting(self, mid: str) -> None:
        if self.session and self.session.meeting["id"] == mid:
            raise RuntimeError("Stop the recording first.")
        self.db.delete_meeting(mid)
        shutil.rmtree(self.root / "meetings" / mid, ignore_errors=True)

    def shutdown(self) -> None:
        self.stop_test()
        if self.session:
            try:
                self.stop_recording()
            except Exception:
                log.exception("stop on shutdown failed")
