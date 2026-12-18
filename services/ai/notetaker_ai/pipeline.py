"""Post-meeting pipeline: refine transcript -> speakers -> voice recognition -> report -> save."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from .audio.util import SR, mix, normalize_loudness, read_wav
from .db import DB
from .engines.base import EngineError, Turn, Word
from .engines.report import generate_report
from .engines.speakers import TrackEnergyDiarizer
from .templates import get_template

log = logging.getLogger(__name__)

Progress = Callable[[str], None]

FALLBACK_LABELS = {"you": "You (mic)", "remote": "Remote participants", "room": "Speaker 1"}


def assign_speakers(words: list[Word], turns: list[Turn]) -> list[str]:
    """Give each word the speaker whose turn overlaps it most (or the nearest turn within 1 s)."""
    out: list[str] = []
    j = 0
    for w in words:
        if w.speaker:
            out.append(w.speaker)
            continue
        while j < len(turns) and turns[j].end < w.start - 5:
            j += 1
        best, best_ov, nearest, nearest_d = None, 0.0, None, 1.0
        for t in turns[j: j + 40]:
            if t.start > w.end + 5:
                break
            ov = min(w.end, t.end) - max(w.start, t.start)
            if ov > best_ov:
                best, best_ov = t.speaker, ov
            d = max(t.start - w.end, w.start - t.end, 0)
            if d < nearest_d:
                nearest, nearest_d = t.speaker, d
        out.append(best or nearest or (out[-1] if out else "unknown"))
    return out


SENTENCE_END = (".", "?", "!")


def merge_fragments(segs: list[dict], max_words: int = 3, max_gap_ms: int = 1000) -> list[dict]:
    """Speaker-boundary jitter splits sentences into tiny pieces ("Speaker 4: we"). Re-join them:
    a short piece that does not end a sentence joins the next segment (the sentence continues there);
    a short piece that ends a sentence joins the previous segment if that one was left unfinished."""
    out = [dict(s) for s in segs]
    changed = True
    while changed:
        changed = False
        for i, s in enumerate(out):
            words = s["text"].split()
            if not words or len(words) > max_words:
                continue
            ends = s["text"].rstrip().endswith(SENTENCE_END)
            nxt = out[i + 1] if i + 1 < len(out) else None
            prv = out[i - 1] if i > 0 else None
            if not ends and nxt and nxt["start_ms"] - s["end_ms"] <= max_gap_ms:
                nxt["text"] = s["text"].rstrip() + " " + nxt["text"].lstrip()
                nxt["start_ms"] = s["start_ms"]
            elif ends and prv and s["start_ms"] - prv["end_ms"] <= max_gap_ms \
                    and not prv["text"].rstrip().endswith(SENTENCE_END):
                prv["text"] = prv["text"].rstrip() + " " + s["text"].lstrip()
                prv["end_ms"] = s["end_ms"]
            else:
                continue
            del out[i]
            changed = True
            break
    # neighbours by the same speaker with almost no gap read as one turn
    merged: list[dict] = []
    for s in out:
        if merged and merged[-1]["speaker_key"] == s["speaker_key"] and s["start_ms"] - merged[-1]["end_ms"] <= 300 \
                and s["end_ms"] - merged[-1]["start_ms"] <= 30_000:
            merged[-1]["text"] += " " + s["text"]
            merged[-1]["end_ms"] = s["end_ms"]
        else:
            merged.append(s)
    return merged


def build_segments(words: list[Word], speakers: list[str], max_len: float = 30.0, gap: float = 1.2) -> list[dict]:
    segs: list[dict] = []
    for w, spk in zip(words, speakers):
        cur = segs[-1] if segs else None
        new = (cur is None or cur["speaker_key"] != spk or w.start - cur["_end"] > gap
               or (w.end - cur["_start"] > max_len)
               or (w.end - cur["_start"] > 15 and cur["text"].endswith((".", "?", "!"))))
        if new:
            segs.append({"speaker_key": spk, "_start": w.start, "_end": w.end, "text": w.text})
        else:
            joiner = "" if w.text[:1] in ",.!?;:'" else " "
            cur["text"] += joiner + w.text
            cur["_end"] = w.end
    return merge_fragments([{"speaker_key": s["speaker_key"], "start_ms": int(s["_start"] * 1000),
                             "end_ms": int(s["_end"] * 1000), "text": s["text"].strip()} for s in segs])


def speaker_audio(audio: np.ndarray, turns: list[Turn], key: str, max_seconds: float = 45.0) -> np.ndarray:
    parts, total = [], 0
    for t in sorted((t for t in turns if t.speaker == key), key=lambda t: t.start - t.end):  # longest turns first
        a, b = int(t.start * SR), int(t.end * SR)
        if b - a < SR // 2:
            continue
        parts.append(audio[a:b])
        total += b - a
        if total >= max_seconds * SR:
            break
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def match_profiles(embeddings: dict[str, np.ndarray], profiles: list[dict], model_version: str,
                   threshold: float) -> dict[str, tuple[str, float]]:
    """Greedy best-first matching so two speakers in one meeting never get the same person."""
    cands = []
    for key, e in embeddings.items():
        e = e / (np.linalg.norm(e) + 1e-9)
        for p in profiles:
            if p["model_version"] != model_version or p["embedding"] is None or p["embedding"].shape != e.shape:
                continue
            cands.append((float(np.dot(e, p["embedding"])), key, p["person_id"]))
    result: dict[str, tuple[str, float]] = {}
    used: set[str] = set()
    for score, key, pid in sorted(cands, reverse=True):
        if score < threshold or key in result or pid in used:
            continue
        result[key] = (pid, score)
        used.add(pid)
    return result


def release(model) -> None:
    """Free a model's memory (GPU or RAM) once its step is done, so only one big model is loaded at a time."""
    fn = getattr(model, "release", None)
    if fn:
        try:
            fn()
        except Exception as e:
            log.warning("could not release %s: %s", type(model).__name__, e)


def load_tracks(db: DB, meeting_id: str) -> dict[str, np.ndarray]:
    """Microphone-type tracks are loudness-normalized; system audio is already mastered by the meeting app."""
    out = {}
    for t in db.tracks(meeting_id):
        if t["kind"] == "playback":
            continue
        x = read_wav(Path(t["path"]))
        out[t["kind"]] = normalize_loudness(x) if t["kind"] in ("mic", "room", "imported") else x
    return out


def process_meeting(db: DB, engines, meeting_id: str, progress: Progress = lambda s: None,
                    templates_dir: Path | None = None, checkpoint: Callable[[], None] | None = None) -> None:
    """checkpoint() is called at safe points and blocks while the user has paused the AI."""
    raw_progress = progress

    def progress(stage: str) -> None:  # noqa: F811 - wraps the caller's callback with a pause point
        if checkpoint:
            checkpoint()
        raw_progress(stage)

    meeting = db.meeting(meeting_id)
    if not meeting:
        raise ValueError("meeting not found")
    db.update_meeting(meeting_id, status="processing", error=None)
    warnings: list[str] = []
    if meeting.get("source") == "pasted":
        return _process_pasted(db, engines, meeting, progress, templates_dir, checkpoint)
    try:
        progress("Loading audio")
        tracks = load_tracks(db, meeting_id)
        audio = mix(list(tracks.values()))
        duration_ms = int(len(audio) / SR * 1000)

        progress("Transcribing")
        stt = engines.stt()
        if hasattr(stt, "checkpoint"):
            stt.checkpoint = checkpoint
        try:
            transcript = stt.transcribe(audio)
        finally:
            release(stt)  # step 1 done: free the GPU for speaker separation
        language = transcript.language or getattr(engines, "language", lambda: "en")()
        words = transcript.words

        progress("Separating speakers")
        turns: list[Turn]
        diarizer = None
        try:
            num = None
            diarizer = engines.diarizer()
            turns = diarizer.diarize(audio, num_speakers=num).turns
        except Exception as e:  # missing token, gated model, download failure: never lose the meeting
            warnings.append(str(e) if isinstance(e, EngineError) else f"Speaker recognition failed: {e}")
            log.warning("diarization unavailable, using track energy: %s", e)
            turns = TrackEnergyDiarizer(tracks).diarize(audio).turns
        finally:
            if diarizer is not None:
                release(diarizer)
        if not turns and words:
            turns = [Turn(0.0, len(audio) / SR, "room")]

        spk_of_word = assign_speakers(words, turns)
        segments = build_segments(words, spk_of_word)

        # speakers in order of first appearance
        order: list[str] = []
        for s in segments:
            if s["speaker_key"] not in order:
                order.append(s["speaker_key"])

        progress("Recognizing voices")
        embeddings: dict[str, np.ndarray] = {}
        embedder = engines.embedder()
        if embedder is not None:
            for key in order:
                try:
                    v = embedder.embed(speaker_audio(audio, turns, key))
                except Exception as e:  # model download/auth problems should not fail the meeting
                    warnings.append(f"Voice recognition skipped: {e}")
                    break
                if v is not None:
                    embeddings[key] = v
        if embedder is not None:
            release(embedder)  # speaker steps done: the report AI can use the GPU
        matches = match_profiles(embeddings, db.profiles(), embedder.version if embedder else "",
                                 engines.match_threshold()) if embeddings else {}

        speakers, names = [], {}
        for i, key in enumerate(order):
            label = FALLBACK_LABELS.get(key) if key in FALLBACK_LABELS else f"Speaker {i + 1}"
            pid, score = matches.get(key, (None, None))
            person = db.one("SELECT display_name FROM people WHERE id=?", (pid,)) if pid else None
            names[key] = person["display_name"] if person else label
            speakers.append({"key": key, "label": label, "person_id": pid, "recognized": bool(pid),
                             "confidence": score, "embedding": embeddings.get(key), "color_index": i})

        progress("Writing the report")
        report, engine_name, model = write_report(engines, meeting, segments, names, language, warnings,
                                                  templates_dir, checkpoint)

        db.replace_results(meeting_id, speakers, segments, report, engine_name, model)
        db.update_meeting(meeting_id, status="ready", duration_ms=duration_ms or meeting["duration_ms"], language=language,
                          error="\n".join(warnings) or None)
        progress("Done")
    except EngineError as e:
        db.update_meeting(meeting_id, status="error", error=str(e))
        raise
    except Exception as e:
        log.exception("processing failed")
        db.update_meeting(meeting_id, status="error", error=f"Processing failed: {e}")
        raise


def write_report(engines, meeting: dict, segments: list[dict], names: dict[str, str], language: str,
                 warnings: list[str], templates_dir: Path | None, checkpoint) -> tuple[dict | None, str | None, str | None]:
    """The report step, shared by recorded, imported and pasted meetings. Problems become warnings, never failures."""
    report, engine_name, model, rep = None, None, None, None
    try:
        rep = engines.report()
        engine_name, model = rep.name, getattr(rep, "model", None)
        template = get_template(meeting.get("template"), templates_dir)
        if template is None:
            warnings.append(f"Template '{meeting.get('template')}' not found; used the standard meeting template.")
            template = get_template(None, templates_dir)
        report = generate_report(rep, segments, names, template, language=language, checkpoint=checkpoint,
                                 vocabulary=getattr(engines, "vocabulary", lambda: [])())
    except EngineError as e:
        warnings.append(f"Report not generated: {e}")
    except Exception as e:  # bad JSON etc.
        log.exception("report failed")
        warnings.append(f"Report not generated: {e}")
    finally:
        if rep is not None:
            release(rep)
    return report, engine_name, model


PASTED_FILE = "pasted_transcript.json"


def _process_pasted(db: DB, engines, meeting: dict, progress, templates_dir, checkpoint) -> None:
    """A meeting made from pasted text: no audio steps, speakers come from the names in the text."""
    from .transcript_text import detect_language

    mid = meeting["id"]
    try:
        progress("Reading the transcript")
        track = next((t for t in db.tracks(mid) if t["kind"] == "transcript"), None)
        if not track or not Path(track["path"]).exists():
            raise ValueError("The pasted transcript file is missing.")
        data = json.loads(Path(track["path"]).read_text("utf-8"))
        segments, order = data["segments"], data["speakers"]
        warnings: list[str] = []
        if data.get("estimated_times"):
            warnings.append("The pasted text had no times, so times are estimated from its length.")
        language = getattr(engines, "language", lambda: "en")()
        if language == "auto":
            language = detect_language(" ".join(s["text"] for s in segments[:200]))

        speakers, names = [], {}
        for i, name in enumerate(order):
            key = f"spk{i}"
            person = db.person_by_name(name) if name else None
            names[key] = name
            speakers.append({"key": key, "label": name, "person_id": person["id"] if person else None,
                             "recognized": False, "confidence": None, "embedding": None, "color_index": i})

        progress("Writing the report")
        report, engine_name, model = write_report(engines, meeting, segments, names, language, warnings,
                                                  templates_dir, checkpoint)
        db.replace_results(mid, speakers, segments, report, engine_name, model)
        duration = max((s["end_ms"] for s in segments), default=0) - min((s["start_ms"] for s in segments), default=0)
        db.update_meeting(mid, status="ready", duration_ms=duration, language=language,
                          error="\n".join(warnings) or None)
        progress("Done")
    except Exception as e:
        log.exception("processing pasted transcript failed")
        db.update_meeting(mid, status="error", error=f"Processing failed: {e}")
        raise


def remember_voice(db: DB, speaker_id: str, embedder_version: str | None) -> bool:
    """Add this speaker's voice to their person's profile (after the user named them)."""
    from .db import blob_to_emb

    s = db.speaker(speaker_id)
    if not s or not s["person_id"] or not s["remember"] or s["embedding"] is None or not embedder_version:
        return False
    db.upsert_profile(s["person_id"], blob_to_emb(s["embedding"]), embedder_version)
    return True
