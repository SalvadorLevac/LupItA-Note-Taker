"""Turn pasted meeting text (Teams, Otter, Zoom, WebVTT/SRT, "Name: text" …) into timed, speaker-labelled segments.

Supported shapes, detected automatically:

* Teams / Otter / Fellow copy:      "Richard Munro  1:33:39" then the words on the next lines
* WebVTT and SRT captions:          "00:01:02.000 --> 00:01:05.000" with "<v Name>" or "Name: text"
* One line per turn with a time:    "[01:02] Name: text", "01:02 Name: text", "Name (01:02): text", "Name 01:02: text"
* One line per turn without times:  "Name: text"
* Anything else:                    one speaker, one segment per paragraph

Times may be H:MM:SS, MM:SS (with optional fractions) or clock times such as "10:03 AM", which are made relative
to the first one. Text without any times gets estimated times from its length (about 150 words a minute).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

WORDS_PER_SECOND = 2.5
MAX_NAME_WORDS = 6

_DUR = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?"
_CLOCK = r"\d{1,2}:\d{2}(?::\d{2})?\s?[AaPp]\.?[Mm]\.?"
_TIME = rf"(?:{_CLOCK}|{_DUR})"

# "Richard Munro  1:33:39" / "Richard Munro 10:03 AM" / "Richard Munro | 1:33"
HEADER = re.compile(rf"^\s*(?P<name>[^\s\d\[\]<>:|][^\[\]<>|]*?)\s*(?:\||[-–—]|\s)\s*(?P<time>{_TIME})\s*$")
# "[01:02] Name: text" / "01:02 Name: text" / "(01:02) Name - text"
TIME_FIRST = re.compile(rf"^\s*[\[(]?(?P<time>{_TIME})[\])]?\s*[-–—]?\s*(?P<name>[^:\n]{{1,60}}?)\s*:\s*(?P<text>.*)$")
# "Name (01:02): text" / "Name [01:02]: text" / "Name 01:02: text" / "Name (01:02) text"
NAME_FIRST = re.compile(rf"^\s*(?P<name>[^\d\[\]():\n][^:\[\]()\n]{{0,60}}?)\s*[\[(]?(?P<time>{_TIME})[\])]?\s*[:\-–—]?\s+(?P<text>\S.*)$")
# "Name: text"
NAME_COLON = re.compile(r"^\s*(?P<name>[^\d\s:\[\]()<>][^:\n]{0,60}?)\s*:\s+(?P<text>\S.*)$")
CUE = re.compile(rf"^\s*(?P<start>{_DUR})\s*-->\s*(?P<end>{_DUR})")
VOICE = re.compile(r"<v(?:\.[^ >]*)?\s+([^>]+)>")
TAG = re.compile(r"</?[^>]+>")


@dataclass
class Turn:
    name: str
    text: str
    start: float | None = None  # seconds
    end: float | None = None
    clock: bool = False         # start was a time of day (10:03 AM), not time into the meeting


@dataclass
class Parsed:
    format: str
    turns: list[Turn] = field(default_factory=list)
    estimated_times: bool = False
    overhead: int = 0  # characters the format used for names, times and cue lines (explained, but not speech)


def parse_time(t: str) -> float:
    """Seconds from "1:33:39", "33:39", "01:02.5", "00:01:02,000" or a clock time such as "10:03 AM"."""
    t = t.strip()
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?\s?([AaPp])\.?[Mm]\.?$", t)
    if m:
        h, mi, s, ap = int(m[1]) % 12, int(m[2]), int(m[3] or 0), m[4].lower()
        return (h + (12 if ap == "p" else 0)) * 3600 + mi * 60 + s
    t = t.replace(",", ".")
    parts = t.split(":")
    secs = float(parts[-1])
    mins = int(parts[-2]) if len(parts) >= 2 else 0
    hours = int(parts[-3]) if len(parts) >= 3 else 0
    return hours * 3600 + mins * 60 + secs


def _is_clock(t: str) -> bool:
    return bool(re.search(r"[AaPp]\.?[Mm]\.?\s*$", t.strip()))


PARTICLES = {"de", "del", "della", "da", "di", "do", "dos", "du", "la", "le", "van", "von", "der", "den", "ter", "y",
             "e", "bin", "al", "el", "st", "of"}


def _good_name(name: str) -> bool:
    """Looks like a person's name: short, capitalized words ("Mark Levac", "Levac, Mark", "María de la Cruz (Guest)")."""
    name = re.sub(r"\s*\([^)]*\)\s*$", "", name.strip())  # "(Guest)", "(External)"
    if not name or len(name) > 60 or len(name.split()) > MAX_NAME_WORDS:
        return False
    if re.search(r"[.?!;\"“”]$|https?://|[.?!;]\s", name):
        return False
    if re.fullmatch(r"(?i)(speaker|participant|unknown|guest)\s*\d*", name):
        return True
    words = re.findall(r"[^\W\d_][\w'’.-]*", name)
    if not words or "," in name and name.count(",") > 1:
        return False
    return all(w[0].isupper() or w.lower() in PARTICLES for w in words) and words[0][0].isupper()


def _clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip(" \t-–—|*")).strip()


def _join(lines: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(x.strip() for x in lines if x.strip())).strip()


# --------------------------------------------------------------------------- parsers
def _parse_cues(lines: list[str]) -> Parsed:
    turns: list[Turn] = []
    overhead = 0
    i = 0
    while i < len(lines):
        m = CUE.match(lines[i])
        if not m:
            overhead += len(lines[i].strip())  # cue numbers (SRT), NOTE lines
            i += 1
            continue
        overhead += len(lines[i].strip())
        start, end = parse_time(m["start"]), parse_time(m["end"])
        body: list[str] = []
        i += 1
        while i < len(lines) and lines[i].strip() and not CUE.match(lines[i]):
            body.append(lines[i])
            i += 1
        raw = _join(body)
        v = VOICE.search(raw)
        name = v[1] if v else ""
        text = TAG.sub("", raw).strip()
        if not name:
            nc = NAME_COLON.match(text)
            if nc and _good_name(nc["name"]):
                name, text = nc["name"], nc["text"]
        overhead += len(raw) - len(text)
        if not text:
            continue
        name = _clean_name(name) or (turns[-1].name if turns else "Speaker 1")
        if turns and turns[-1].name == name and start - (turns[-1].end or start) < 1.5:
            turns[-1].text += " " + text  # captions split sentences into small cues
            turns[-1].end = end
        else:
            turns.append(Turn(name, text, start, end))
    return Parsed("captions", turns, overhead=overhead)


def _parse_headers(lines: list[str]) -> Parsed:
    turns: list[Turn] = []
    body: list[str] = []
    prev_blank = True
    overhead = 0
    for line in lines:
        m = HEADER.match(line)
        if m and prev_blank and _good_name(m["name"]):
            overhead += len(line.strip()) + 1
            if turns:
                turns[-1].text = _join(body)
            turns.append(Turn(_clean_name(m["name"]), "", parse_time(m["time"]), clock=_is_clock(m["time"])))
            body = []
        elif turns:
            body.append(line)
        prev_blank = not line.strip()
    if turns:
        turns[-1].text = _join(body)
    return Parsed("speaker blocks", [t for t in turns if t.text], overhead=overhead)


def _parse_lines(lines: list[str]) -> Parsed:
    """One turn per line, with a time before or after the name; lines without a name continue the last turn."""
    turns: list[Turn] = []
    overhead = 0
    for line in lines:
        if not line.strip():
            continue
        m = TIME_FIRST.match(line)
        if not (m and _good_name(m["name"])):
            m = NAME_FIRST.match(line)
            if m and not _good_name(m["name"]):
                m = None
        if m:
            turns.append(Turn(_clean_name(m["name"]), m["text"].strip(), parse_time(m["time"]), clock=_is_clock(m["time"])))
            overhead += len(line.strip()) - len(m["text"].strip()) + 1
        elif turns:
            turns[-1].text = _join([turns[-1].text, line])
    return Parsed("timed lines", [t for t in turns if t.text], overhead=overhead)


def _parse_name_colon(lines: list[str]) -> Parsed:
    turns: list[Turn] = []
    overhead = 0
    for line in lines:
        if not line.strip():
            continue
        m = NAME_COLON.match(line)
        if m and _good_name(m["name"]):
            overhead += len(line.strip()) - len(m["text"].strip()) + 1
            name = _clean_name(m["name"])
            if turns and turns[-1].name == name:
                turns[-1].text = _join([turns[-1].text, m["text"]])
            else:
                turns.append(Turn(name, m["text"].strip()))
        elif turns:
            turns[-1].text = _join([turns[-1].text, line])
        else:
            turns.append(Turn("Speaker 1", line.strip()))
    if not overhead:  # no line had a name: this is not a "Name: text" transcript
        return Parsed("name: text", [])
    return Parsed("name: text", turns, overhead=overhead)


def _parse_paragraphs(text: str) -> Parsed:
    paras = [_join(p.splitlines()) for p in re.split(r"\n\s*\n", text)]
    return Parsed("plain text", [Turn("Speaker 1", p) for p in paras if p])


def _coverage(p: Parsed) -> int:
    """Characters the parse explains: the speech plus the names and times it recognized."""
    return sum(len(t.text) + 1 for t in p.turns) + p.overhead


def parse_transcript(text: str) -> Parsed:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "").strip()
    if not text:
        raise ValueError("The transcript is empty.")
    lines = text.split("\n")
    if lines and lines[0].strip().upper().startswith("WEBVTT"):
        lines = lines[1:]

    candidates: list[Parsed] = []
    if any(CUE.match(x) for x in lines):
        candidates.append(_parse_cues(lines))
    else:
        headers = _parse_headers(lines)
        timed = _parse_lines(lines)
        colon = _parse_name_colon(lines)
        # a format must explain at least two turns (or the whole text) to win
        for p in (headers, timed, colon):
            if len(p.turns) >= 2 or (len(p.turns) == 1 and _coverage(p) >= 0.8 * len(_join(lines))):
                candidates.append(p)
    # timed formats win over "Name: text" when they cover most of the words
    total = len(_join(lines)) or 1
    best = next((p for p in candidates if p.turns and p.format != "name: text" and _coverage(p) >= 0.6 * total), None)
    if best is None:
        best = next((p for p in candidates if p.format == "name: text" and p.turns), None)
    if best is None:
        best = _parse_paragraphs(text)
    _finish_times(best)
    return best


def _finish_times(p: Parsed) -> None:
    turns = p.turns
    if not turns:
        raise ValueError("No meeting text was found.")
    # clock times (10:03 AM) become minutes from the first turn; a day change past midnight is handled
    if any(t.clock for t in turns):
        base, day = None, 0.0
        last = None
        for t in turns:
            if t.start is None:
                continue
            if last is not None and t.start + day < last - 6 * 3600:
                day += 24 * 3600
            t.start += day
            last = t.start
            base = t.start if base is None else base
        for t in turns:
            if t.start is not None:
                t.start -= base or 0
    if all(t.start is None for t in turns):
        p.estimated_times = True
        clock = 0.0
        for t in turns:
            t.start = clock
            clock += max(1.0, len(t.text.split()) / WORDS_PER_SECOND)
    # fill gaps: a turn without a time starts when the one before should have ended
    for i, t in enumerate(turns):
        if t.start is None:
            prev = turns[i - 1]
            t.start = (prev.start or 0) + max(1.0, len(prev.text.split()) / WORDS_PER_SECOND)
    for i, t in enumerate(turns):
        spoken = max(1.0, len(t.text.split()) / WORDS_PER_SECOND)
        nxt = turns[i + 1].start if i + 1 < len(turns) else None
        if t.end is None or t.end <= t.start:
            t.end = nxt if nxt is not None and nxt > t.start else t.start + spoken
            # a long silence before the next turn: do not stretch this turn across it
            t.end = min(t.end, t.start + max(spoken * 2, 5.0)) if nxt is not None else t.end


def to_segments(p: Parsed) -> tuple[list[dict], list[str]]:
    """Segments in the pipeline's format and the speaker names in order of first appearance."""
    order: list[str] = []
    for t in p.turns:
        if t.name.casefold() not in (n.casefold() for n in order):
            order.append(t.name)
    key = {n.casefold(): f"spk{i}" for i, n in enumerate(order)}
    segs = [{"speaker_key": key[t.name.casefold()], "start_ms": int(round(t.start * 1000)),
             "end_ms": int(round(t.end * 1000)), "text": t.text} for t in p.turns]
    return segs, order


def detect_language(text: str) -> str:
    """Rough guess between English, Spanish and French from common words (used when the setting is "auto")."""
    words = re.findall(r"[a-záéíóúñüàâçèêëîïôûœ']+", text.lower())
    sets = {
        "en": {"the", "and", "is", "to", "of", "that", "you", "it", "we", "for", "yeah", "this"},
        "es": {"el", "la", "que", "de", "y", "los", "es", "en", "por", "para", "una", "pero", "sí"},
        "fr": {"le", "la", "les", "et", "est", "de", "que", "une", "pour", "pas", "nous", "vous", "oui"},
    }
    scores = {k: sum(w in v for w in words) for k, v in sets.items()}
    return max(scores, key=scores.get) if any(scores.values()) else "en"
