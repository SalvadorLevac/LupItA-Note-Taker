"""Report generation: Summary, Action items (with suggested owners), Decisions and Topics.

The LLM receives a labelled, timestamped transcript and must answer with JSON. Long meetings
are split into chunks, each chunk is summarized, then the partial reports are merged.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx

from .base import EngineError

log = logging.getLogger(__name__)

CHUNK_CHARS = 40_000  # roughly 10k tokens of transcript per request

SYSTEM = """You are an expert meeting note taker. You read a meeting transcript where every line is
"[mm:ss] Speaker name: words" and produce concise, accurate notes. Only use facts stated in the
transcript. Never invent owners, dates or decisions. Answer with JSON only, no prose."""

SCHEMA_HINT = """Return exactly this JSON shape:
{
  "summary": "2 short paragraphs: what was discussed and what was agreed",
  "action_items": [
    {"text": "imperative task, under 12 words", "owner": "exact speaker name from the transcript who committed to it or was asked to do it, or null",
     "due": "due date or timeframe as said in the meeting, or null", "timestamp": "mm:ss where it was said"}
  ],
  "decisions": [{"text": "the decision, one sentence", "timestamp": "mm:ss"}],
  "topics": [{"name": "short topic name", "start": "mm:ss", "end": "mm:ss"}]
}
Rules: topics are in order and together cover the meeting. Speaker names must be copied exactly.
Use empty lists when there is nothing to report."""

MERGE_HINT = """Below are partial notes (JSON) for consecutive parts of ONE meeting. Merge them into one
report with the same JSON shape: rewrite one summary for the whole meeting, remove duplicate
action items and decisions, and merge adjacent topics that are the same subject."""


def fmt_ts(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60:02d}:{s % 60:02d}"


def parse_ts(value: Any) -> int | None:
    """'mm:ss' or 'h:mm:ss' -> milliseconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value * 1000)
    parts = re.findall(r"\d+", str(value))
    if not parts:
        return None
    secs = 0
    for p in parts[-3:]:
        secs = secs * 60 + int(p)
    return secs * 1000


def transcript_lines(segments: list[dict], names: dict[str, str]) -> list[str]:
    return [f"[{fmt_ts(s['start_ms'] / 1000)}] {names.get(s['speaker_key'], 'Unknown')}: {s['text']}" for s in segments]


def chunk_lines(lines: list[str], limit: int = CHUNK_CHARS) -> list[str]:
    chunks, cur, size = [], [], 0
    for line in lines:
        if cur and size + len(line) > limit:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise EngineError("The report model did not return JSON.")
        return json.loads(m.group(0))


def normalize(raw: dict, names: dict[str, str]) -> dict:
    """Map the model's JSON to our report structure; owners become speaker keys."""
    by_name = {v.strip().lower(): k for k, v in names.items()}

    def owner_key(name: Any) -> str | None:
        if not name or not isinstance(name, str):
            return None
        n = name.strip().lower()
        if n in by_name:
            return by_name[n]
        for full, key in by_name.items():  # "Maria" -> "Maria Chen"
            if n and (full.startswith(n + " ") or n in full.split()):
                return key
        return None

    actions = [
        {"text": str(a.get("text", "")).strip(), "owner_key": owner_key(a.get("owner")),
         "due": (str(a["due"]).strip() if a.get("due") not in (None, "", "null") else None),
         "source_ms": parse_ts(a.get("timestamp"))}
        for a in raw.get("action_items") or [] if isinstance(a, dict) and str(a.get("text", "")).strip()
    ]
    decisions = [{"text": str(d.get("text", "")).strip(), "source_ms": parse_ts(d.get("timestamp"))}
                 for d in raw.get("decisions") or [] if isinstance(d, dict) and str(d.get("text", "")).strip()]
    topics = [{"name": str(t.get("name", "")).strip(), "start_ms": parse_ts(t.get("start")), "end_ms": parse_ts(t.get("end"))}
              for t in raw.get("topics") or [] if isinstance(t, dict) and str(t.get("name", "")).strip()]
    summary = raw.get("summary") or ""
    if isinstance(summary, list):
        summary = "\n\n".join(map(str, summary))
    return {"summary": str(summary).strip(), "action_items": actions, "decisions": decisions, "topics": topics}


def generate_report(engine, segments: list[dict], names: dict[str, str]) -> dict:
    lines = transcript_lines(segments, names)
    if not lines:
        return {"summary": "No speech was detected in this recording.", "action_items": [], "decisions": [], "topics": []}
    speakers = ", ".join(sorted(set(names.values())))
    chunks = chunk_lines(lines)
    partials = []
    for i, chunk in enumerate(chunks):
        part = f" (part {i + 1} of {len(chunks)})" if len(chunks) > 1 else ""
        user = f"Speakers: {speakers}\n\n{SCHEMA_HINT}\n\nTranscript{part}:\n{chunk}"
        partials.append(extract_json(engine.complete_json(SYSTEM, user)))
    if len(partials) == 1:
        merged = partials[0]
    else:
        user = f"Speakers: {speakers}\n\n{MERGE_HINT}\n\n{SCHEMA_HINT}\n\nPartial notes:\n{json.dumps(partials)}"
        merged = extract_json(engine.complete_json(SYSTEM, user))
    return normalize(merged, names)


# ----------------------------------------------------------------------------- engines
class AnthropicReport:
    name = "cloud-anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str | None, model: str):
        if not api_key:
            raise EngineError("The cloud report needs an Anthropic API key (Settings → AI engines).")
        self.api_key = api_key
        self.model = model

    def complete_json(self, system: str, user: str) -> str:
        try:
            r = httpx.post(self.url, timeout=300, headers={
                "x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": self.model, "max_tokens": 4096, "system": system,
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise EngineError(f"Anthropic API error {e.response.status_code}: {e.response.text[:200]}") from e
        except httpx.HTTPError as e:
            raise EngineError(f"Could not reach the Anthropic API: {e}") from e
        return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


class OllamaReport:
    name = "local-ollama"

    def __init__(self, url: str, model: str):
        self.url = url.rstrip("/")
        self.model = model

    def complete_json(self, system: str, user: str) -> str:
        try:
            r = httpx.post(f"{self.url}/api/chat", timeout=900, json={
                "model": self.model, "stream": False, "format": "json", "options": {"temperature": 0.2, "num_ctx": 16384},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise EngineError(f"Could not use Ollama at {self.url} with model '{self.model}'. Install Ollama, run "
                              f"'ollama pull {self.model}', or switch Report to Cloud in Settings. ({e})") from e
        return r.json()["message"]["content"]
