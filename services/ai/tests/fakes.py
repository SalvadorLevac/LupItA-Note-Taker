"""Fake audio backend and AI engines so the whole service can be tested without hardware or models."""
from __future__ import annotations

import json
import threading

import numpy as np

from notetaker_ai.audio.devices import Backend, Device, InputStream
from notetaker_ai.audio.util import SR
from notetaker_ai.engines.base import Diarization, Transcript, Turn, Word


class _ThreadStream(InputStream):
    def __init__(self, cb, freq: float, silent: bool = False, dies_after: float | None = None):
        self._stop = threading.Event()
        self.cb, self.freq, self.silent = cb, freq, silent
        self.dies_at = None if dies_after is None else __import__("time").monotonic() + dies_after
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        n = 0
        block = SR // 20
        while not self._stop.wait(0.05):
            if self.silent:  # like WASAPI loopback when nothing plays: no callbacks at all
                continue
            if self.dies_at is not None and __import__("time").monotonic() > self.dies_at:
                continue  # like an unplugged USB mic: the stream stays open but no audio arrives
            t = (np.arange(block) + n) / SR
            self.cb((0.3 * np.sin(2 * np.pi * self.freq * t)).astype(np.float32))
            n += block

    def stop(self):
        self._stop.set()
        self.t.join(1)


class FakeBackend(Backend):
    supports_loopback = True

    def __init__(self, silent_loopback: bool = False, unplug: str | None = None, unplug_after: float = 1.0):
        self.silent_loopback = silent_loopback
        self.opened: list[str | None] = []
        self.unplug, self.unplug_after = unplug, unplug_after

    def list_inputs(self):
        devs = [Device("Microphone Array (Realtek)", "Microphone Array (Realtek)", "Built-in", True),
                Device("USB Webcam Microphone", "USB Webcam Microphone", "USB")]
        if self.unplug and len(self.opened) and self.opened[-1] == self.unplug:
            devs = [d for d in devs if d.id != self.unplug]
        return devs

    def open_input(self, device_id, cb):
        self.opened.append(device_id)
        dies = self.unplug_after if (self.unplug and device_id == self.unplug) else None
        return _ThreadStream(cb, 220, dies_after=dies)

    def open_loopback(self, cb):
        return _ThreadStream(cb, 440, silent=self.silent_loopback)


class FakeSTT:
    name = "fake-stt"

    def transcribe(self, audio, *, live=False):
        secs = len(audio) / SR
        if live:
            return Transcript(words=[], text="live words")
        script = [(0.0, "Okay"), (0.3, "let's"), (0.5, "start."), (1.0, "I'll"), (1.2, "send"), (1.4, "the"),
                  (1.6, "notes."), (2.0, "We"), (2.2, "decided"), (2.4, "Friday.")]
        words = [Word(t, t + 0.18, w) for t, w in script if t < max(secs, 2.5)]
        return Transcript(words=words, text=" ".join(w.text for w in words))


class FakeDiarizer:
    name = "fake-diarizer"

    def diarize(self, audio, *, num_speakers=None):
        return Diarization(turns=[Turn(0.0, 0.9, "A"), Turn(0.95, 1.9, "B"), Turn(1.95, 3.0, "A")])


class FakeEmbedder:
    version = "fake-emb-v1"

    def embed(self, audio):
        if len(audio) == 0:
            return None
        # deterministic per speaker: the fake diarizer gives A 0-0.9 s and B ~1 s; use length as a signature
        v = np.zeros(8, np.float32)
        v[min(7, int(len(audio) / SR * 2))] = 1.0
        v[0] += 0.1
        return v / np.linalg.norm(v)


class FakeReport:
    name = "fake-llm"
    model = "fake-1"

    def __init__(self):
        self.calls = 0

    def complete_json(self, system, user):
        self.calls += 1
        if user.startswith("TOPIC DETAIL"):  # focused follow-up for one topic
            self.detail_calls = getattr(self, "detail_calls", 0) + 1
            return json.dumps({"summary": "Maria will **send the notes** after the meeting.",
                               "points": [{"text": "Maria offered to send the notes.", "timestamp": "00:01"},
                                          {"text": "Notes go to the **whole team**.", "timestamp": "00:01"}]})
        # The owner is whoever spoke at 00:01 ("I'll send the notes"): pick the second speaker name in the list
        first_line_names = [line.split("] ", 1)[1].split(":")[0] for line in user.splitlines() if line.startswith("[")]
        owner = first_line_names[1] if len(first_line_names) > 1 else None
        self.last_user = user
        sections = []
        if '"Blockers"' in user:  # daily standup template asked for extra sections
            sections = [{"title": "Yesterday", "content": ["Maria shipped the export"]},
                        {"title": "Today", "content": "Testing"}]
        return "<think>Let me plan the JSON first.</think>" + json.dumps({
            "sections": sections,
            "summary": "The team agreed to ship on Friday.",
            "action_items": [{"text": "Send the notes", "owner": owner, "due": None, "timestamp": "00:01"}],
            "decisions": [{"text": "Ship on Friday", "timestamp": "00:02", "status": "decided"},
                          {"text": "**Pricing** waits for the customer survey", "timestamp": "00:02", "status": "pending"}],
            "topics": [{"name": "Release", "start": "00:00", "end": "00:03",
                        "summary": "The team decided to **ship on Friday**.",
                        "points": [{"text": "The team agreed to **ship on Friday**.", "timestamp": "00:02"},
                                   "Notes go out after the meeting."]},
                       {"name": "Next steps", "start": "00:02", "end": "00:03",
                        "points": [{"text": "Maria will **send the notes** today.", "timestamp": "00:01"}]}],
        })


class FakeEngines:
    def __init__(self, embedder=True):
        self.report_engine = FakeReport()
        self._embedder = FakeEmbedder() if embedder else None

    def stt(self, live=False):
        return FakeSTT()

    def live_available(self):
        return True

    def diarizer(self):
        return FakeDiarizer()

    def embedder(self):
        return self._embedder

    def report(self):
        return self.report_engine

    def match_threshold(self):
        return 0.9
