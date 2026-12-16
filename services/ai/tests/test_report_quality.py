"""Report quality improvements after comparing with Fellow on a real meeting (Dec 15)."""
import time

from docx import Document
from fastapi.testclient import TestClient

from notetaker_ai.api import create_app
from notetaker_ai.config import Settings
from notetaker_ai.engines.registry import Engines
from notetaker_ai.engines.report import generate_report, normalize, schema_hint
from notetaker_ai.engines.stt import DeepgramSTT, vocabulary_prompt
from notetaker_ai.export import export, pdf_rich
from notetaker_ai.pipeline import merge_fragments
from notetaker_ai.service import Service
from notetaker_ai.templates import get_template

from fakes import FakeBackend, FakeEngines, FakeReport
from test_service import H, TOKEN, wait_ready


def seg(spk, start, end, text):
    return {"speaker_key": spk, "start_ms": start, "end_ms": end, "text": text}


def test_fragments_from_the_real_meeting_are_rejoined():
    # exactly how the Dec 15 transcript was split by speaker-boundary jitter
    segs = [seg("S1", 77_000, 78_000, "Expecting to come in here and just start looking at random"),
            seg("S1", 78_000, 79_000, "If"),
            seg("S4", 79_000, 79_400, "we"),
            seg("S2", 79_400, 86_000, "could put like a check sheet together for someone that books there."),
            seg("S4", 44_000, 55_000, "like we tag everything so when they get the report they're by the"),
            seg("S4", 56_000, 57_000, "Identification time.")]
    out = merge_fragments(sorted(segs, key=lambda s: s["start_ms"]))
    texts = [s["text"] for s in out]
    assert "If we could put like a check sheet together for someone that books there." in texts
    assert any(t.endswith("by the Identification time.") for t in texts)
    assert not any(t in ("If", "we", "Identification time.") for t in texts)


def test_short_complete_replies_keep_their_speaker():
    segs = [seg("S1", 0, 3000, "Can you send it today?"), seg("S2", 3200, 3600, "Yes."),
            seg("S1", 4000, 6000, "Great, thanks.")]
    assert [s["speaker_key"] for s in merge_fragments(segs)] == ["S1", "S2", "S1"]


def test_prompt_asks_for_rich_specific_notes():
    hint = schema_hint()
    for must in ('"points"', '"status": "decided or pending"', "double asterisks", "not action items", "Note contradictions"):
        assert must in hint, must


def test_vocabulary_reaches_report_and_transcription():
    eng = FakeReport()
    generate_report(eng, [seg("a", 0, 1000, "we need more skews")], {"a": "Ana"}, vocabulary=["SKU", "ISO 9001"])
    assert "SKU, ISO 9001" in eng.last_user
    assert vocabulary_prompt(["SKU", " ", "EOS"]) == "Glossary: SKU, EOS."
    assert vocabulary_prompt([]) is None
    dg = DeepgramSTT("k", "nova-3", vocabulary=["SKU", "EOS"])
    assert dg.vocabulary == ["SKU", "EOS"]


def test_accuracy_setting_picks_model(tmp_path):
    s = Settings(tmp_path / "s.json")
    e = Engines(s)
    assert e.stt().model_name == "small.en"
    s.update({"transcription": {"accuracy": "accurate", "vocabulary": ["Loyalist College"]}})
    stt = e.stt()
    assert stt.model_name == "large-v3-turbo" and stt.initial_prompt == "Glossary: Loyalist College."
    assert e.stt(live=True).model_name == "base.en"  # the live preview stays light
    s.update({"transcription": {"accuracy": "fast"}})
    assert e.stt().model_name == "base.en"


def test_normalize_topics_points_and_decision_status():
    raw = {"summary": "x", "decisions": [{"text": "A", "status": "Pending"}, {"text": "B"}],
           "topics": [{"name": "T", "start": "00:10", "end": "01:00",
                       "points": [{"text": "P1", "timestamp": "00:15"}, "P2", {"text": ""}]}]}
    r = normalize(raw, {})
    assert [d["status"] for d in r["decisions"]] == ["pending", "decided"]
    assert r["topics"][0]["points"] == [{"text": "P1", "source_ms": 15_000}, {"text": "P2", "source_ms": None}]


def test_rich_report_stored_shown_and_exported(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    c.post("/recording", headers=H, json={"title": "Rich"})
    time.sleep(2.6)
    mid = c.post("/recording/stop", headers=H).json()["id"]
    d = wait_ready(c, mid)
    assert d["topics"][0]["points"][0] == {"text": "The team agreed to **ship on Friday**.", "source_ms": 2000}
    assert [x["status"] for x in d["decisions"]] == ["decided", "pending"]
    md = c.get(f"/meetings/{mid}/export", headers=H, params={"format": "md"}).text
    assert "### Release (00:00–00:03)" in md and "- [00:02] The team agreed to **ship on Friday**." in md
    assert "*Pending:* **Pricing** waits" in md
    out = export(d, "docx", tmp_path / "x")
    doc = Document(str(out))
    bold = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert "ship on Friday" in bold and "Pricing" in bold
    assert any(p.style.name == "Heading 2" and p.text.startswith("Release") for p in doc.paragraphs)
    assert export(d, "pdf", tmp_path / "x").read_bytes().startswith(b"%PDF")
    svc.shutdown()


def test_pdf_rich_escapes_html():
    assert pdf_rich("a < b and **bold** & <script>") == "a &lt; b and <b>bold</b> &amp; &lt;script&gt;"


def test_every_topic_gets_a_summary_even_from_a_weak_model():
    """Small local models often return bare topic names: a focused follow-up fills them in."""
    import json as _json

    class Weak(FakeReport):
        def complete_json(self, system, user):
            if user.startswith("TOPIC DETAIL"):
                return super().complete_json(system, user)
            self.calls += 1
            return _json.dumps({"summary": "s", "topics": [
                {"name": "Catalog", "start": "00:00", "end": "00:02"},          # nothing at all
                {"name": "Pricing", "start": "00:02", "end": "00:03", "summary": "Kept as is.",
                 "points": ["a", "b"]},                                         # already complete
                {"name": "No times"}]})                                         # cannot be located

    segs = [seg("a", 0, 1500, "We need the catalog back by January."), seg("b", 1600, 2500, "I'll send the notes.")]
    eng = Weak()
    r = generate_report(eng, segs, {"a": "Ana", "b": "Maria"})
    t = {x["name"]: x for x in r["topics"]}
    assert t["Catalog"]["summary"].startswith("Maria will") and len(t["Catalog"]["points"]) == 2
    assert t["Pricing"]["summary"] == "Kept as is." and [p["text"] for p in t["Pricing"]["points"]] == ["a", "b"]
    assert t["No times"]["summary"] == ""
    assert eng.detail_calls == 1  # only the topic that needed it


def test_topic_summary_stored_shown_and_exported(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    c.post("/recording", headers=H, json={"title": "Topic summaries"})
    time.sleep(2.6)
    d = wait_ready(c, c.post("/recording/stop", headers=H).json()["id"])
    assert d["topics"][0]["summary"] == "The team decided to **ship on Friday**."
    assert d["topics"][1]["summary"].startswith("Maria will")  # filled by the follow-up
    md = c.get(f"/meetings/{d['meeting']['id']}/export", headers=H, params={"format": "md"}).text
    assert "### Release (00:00–00:03)\n\nThe team decided to **ship on Friday**." in md
    doc = Document(str(export(d, "docx", tmp_path / "x")))
    texts = [p.text for p in doc.paragraphs]
    assert "The team decided to ship on Friday." in texts
    svc.shutdown()


def test_qwen_bold_labels_are_cleaned():
    """Seen with qwen3:14b on Dec 16: it wrote the word '**Bold**' instead of highlighting facts."""
    from notetaker_ai.engines.report import clean_text, split_paragraphs

    assert clean_text("**Bold** topics included the MSA opportunity.") == "Topics included the MSA opportunity."
    assert clean_text("Plans. **Bold** key points include May.") == "Plans. Key points include May."
    assert clean_text("We agreed on **ship Friday** and **Key points:** none") == "We agreed on **ship Friday** and none"
    assert clean_text("half **open") == "half open"                 # unbalanced asterisks removed
    assert clean_text("keep **real facts** bold") == "keep **real facts** bold"
    long = " ".join(f"Sentence number {i} has several words in it." for i in range(14))
    assert split_paragraphs(long).count("\n\n") == 1
    assert split_paragraphs("Short. Text.") == "Short. Text."


def test_instructions_never_say_bold():
    hint = schema_hint(get_template("daily_standup"))
    assert "**bold**" not in hint.lower() and "double asterisks" in hint and "Never write labels" in hint


def test_saved_reports_are_cleaned_when_shown(tmp_path):
    svc = Service(root=tmp_path, settings=Settings(tmp_path / "s.json"), engines=FakeEngines(), backend=FakeBackend())
    c = TestClient(create_app(svc, token=TOKEN))
    c.post("/recording", headers=H, json={"title": "Old report"})
    time.sleep(2.6)
    mid = c.post("/recording/stop", headers=H).json()["id"]
    wait_ready(c, mid)
    # simulate a report saved before the clean-up existed
    svc.db.run("UPDATE summaries SET text=? WHERE meeting_id=?", ("**Bold** topics included pricing.", mid))
    d = c.get(f"/meetings/{mid}", headers=H).json()
    assert d["summary"]["text"] == "Topics included pricing."
    md = c.get(f"/meetings/{mid}/export", headers=H, params={"format": "md"}).text
    assert "**Bold**" not in md and "Topics included pricing." in md
    svc.shutdown()
