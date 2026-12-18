"""Pasting a meeting's text instead of recording it."""
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import Settings
from notetaker_ai.service import Service
from notetaker_ai.transcript_text import detect_language, parse_transcript, to_segments

from fakes import FakeBackend, FakeEngines
from test_service import H, TOKEN, wait_ready

TEAMS = """Richard Munro  1:33:39
Yeah, you may be a little bit more tan than the rest of us when we when you come back. Yeah.

Mark Levac  1:33:40
Yeah, thank you.
Yeah, yeah, maybe well, and I got to be careful because... Anyway, yeah, Merry Christmas to you both and thanks again for taking the time this morning. I'm excited about what lies ahead for us.

Richard Munro  1:33:56
Good. All the best.

Karen Salvucci  1:33:57
Yeah, thanks very much. Have a good Christmas.

Mark Levac  1:33:58
All right, take care. All right, take care. Bye-bye.

Richard Munro  1:34:00
All the best.
Cheers.
"""


def test_teams_copy_keeps_names_times_and_multiline_turns():
    p = parse_transcript(TEAMS)
    assert p.format == "speaker blocks" and not p.estimated_times
    segs, names = to_segments(p)
    assert names == ["Richard Munro", "Mark Levac", "Karen Salvucci"]
    assert len(segs) == 6
    assert segs[0]["start_ms"] == (1 * 3600 + 33 * 60 + 39) * 1000
    assert segs[1]["text"].startswith("Yeah, thank you. Yeah, yeah, maybe well")  # two lines, one turn
    assert segs[1]["end_ms"] == segs[2]["start_ms"]
    assert segs[-1]["text"] == "All the best. Cheers."
    assert all(s["end_ms"] > s["start_ms"] for s in segs)


def test_a_line_ending_in_a_time_is_not_a_speaker():
    text = "Mark Levac  0:05\nLet's start.\n\nwe can meet again at 10:30\n\nKaren Salvucci  0:09\nSounds good."
    segs, names = to_segments(parse_transcript(text))
    assert names == ["Mark Levac", "Karen Salvucci"]
    assert "we can meet again at 10:30" in segs[0]["text"]


def test_clock_times_become_minutes_into_the_meeting():
    text = "Mark Levac 10:03 AM\nMorning.\n\nKaren Salvucci 10:05 AM\nHi Mark.\n\nMark Levac 1:02 PM\nWrapping up."
    segs, _ = to_segments(parse_transcript(text))
    assert [s["start_ms"] for s in segs] == [0, 120_000, (3 * 3600 - 60) * 1000]


def test_webvtt_with_voice_tags_merges_short_cues():
    text = """WEBVTT

00:00:01.000 --> 00:00:03.000
<v Mark Levac>Good morning everyone,</v>

00:00:03.200 --> 00:00:05.000
<v Mark Levac>let's look at the numbers.</v>

00:00:06.000 --> 00:00:08.500
<v Karen Salvucci>Sales are up 12%.</v>
"""
    p = parse_transcript(text)
    segs, names = to_segments(p)
    assert p.format == "captions" and names == ["Mark Levac", "Karen Salvucci"]
    assert segs[0] == {"speaker_key": "spk0", "start_ms": 1000, "end_ms": 5000,
                       "text": "Good morning everyone, let's look at the numbers."}
    assert segs[1]["end_ms"] == 8500


def test_srt_with_names_in_the_text():
    text = "1\n00:00:01,000 --> 00:00:02,000\nMark: Hello.\n\n2\n00:00:04,000 --> 00:00:05,500\nKaren: Hi there."
    segs, names = to_segments(parse_transcript(text))
    assert names == ["Mark", "Karen"] and segs[1]["start_ms"] == 4000


def test_one_line_per_turn_with_times():
    for text in ("[00:01] Mark Levac: Hello.\n[00:04] Karen Salvucci: Hi.\nStill Karen here.",
                 "00:01 Mark Levac: Hello.\n00:04 Karen Salvucci: Hi.\nStill Karen here.",
                 "Mark Levac (00:01): Hello.\nKaren Salvucci (00:04): Hi.\nStill Karen here."):
        segs, names = to_segments(parse_transcript(text))
        assert names == ["Mark Levac", "Karen Salvucci"], text
        assert [s["start_ms"] for s in segs] == [1000, 4000]
        assert segs[1]["text"] == "Hi. Still Karen here."


def test_name_colon_without_times_gets_estimated_times():
    p = parse_transcript("Mark: We need the report by Friday.\nKaren: I'll take it.\nMark: Great, thanks.")
    segs, names = to_segments(p)
    assert p.estimated_times and names == ["Mark", "Karen"]
    assert segs[0]["start_ms"] == 0 and segs[1]["start_ms"] > 0 and segs[2]["start_ms"] > segs[1]["start_ms"]


def test_plain_text_becomes_one_speaker_paragraphs():
    p = parse_transcript("We talked about the budget.\n\nThen we moved to hiring.")
    segs, names = to_segments(p)
    assert names == ["Speaker 1"] and len(segs) == 2 and p.estimated_times


def test_empty_text_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        parse_transcript("   \n ")


def test_language_guess():
    assert detect_language("Yeah, thank you and the team is ready") == "en"
    assert detect_language("Sí, pero la reunión es para el equipo de ventas") == "es"
    assert detect_language("Oui, nous avons une réunion pour le projet et les ventes") == "fr"


def test_pasted_meeting_gets_a_full_report_with_named_people(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    preview = c.post("/meetings/preview-text", headers=H, json={"text": TEAMS}).json()
    assert preview["speakers"] == ["Richard Munro", "Mark Levac", "Karen Salvucci"] and preview["turns"] == 6

    r = c.post("/meetings/import-text", headers=H, json={"text": TEAMS, "title": "Year-end call"})
    assert r.status_code == 200, r.text
    d = wait_ready(c, r.json()["id"])
    m = d["meeting"]
    assert m["status"] == "ready" and m["source"] == "pasted" and m["title"] == "Year-end call"
    assert m["duration_ms"] == d["segments"][-1]["end_ms"] - d["segments"][0]["start_ms"]
    assert d["has_audio"] is False
    names = {s.get("name") or s.get("display_name") for s in d["speakers"]}
    assert {"Richard Munro", "Mark Levac", "Karen Salvucci"} <= names
    assert d["segments"][0]["start_ms"] == 5_619_000
    assert d["summary"]["text"] and d["action_items"] and d["topics"]
    # the people now exist, so the Library's people filter finds this meeting
    ids = [s["person_id"] for s in d["speakers"] if s["person_id"]]
    assert len(ids) == 3
    found = c.get("/meetings", headers=H, params={"people": ",".join(ids), "match": "all"}).json()
    rows = found["meetings"] if isinstance(found, dict) else found
    assert [x["id"] for x in rows] == [m["id"]]

    # Re-run with another template works from the saved text (no audio needed)
    c.post(f"/meetings/{m['id']}/reprocess", headers=H, json={"template": "client_call"})
    d2 = wait_ready(c, m["id"])
    assert d2["meeting"]["status"] == "ready" and len(d2["segments"]) == 6


def test_bad_paste_is_a_clear_error(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    r = c.post("/meetings/import-text", headers=H, json={"text": "   "})
    assert r.status_code == 400 and "empty" in r.json()["detail"]
