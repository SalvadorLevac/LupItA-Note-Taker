"""Export a meeting report to Markdown, Word (.docx) or PDF."""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from .engines.report import fmt_ts


def _ts(ms) -> str:
    return fmt_ts((ms or 0) / 1000)


def view_model(detail: dict) -> dict:
    m = detail["meeting"]
    names = {s["id"]: (s["name"] or s["label"]) for s in detail["speakers"]}
    started = dt.datetime.fromtimestamp(m["started_at"])
    return {
        "title": m["title"],
        "meta": f"{started:%a, %b %d, %Y · %I:%M %p} · {'In-person' if m['type'] == 'in_person' else 'Online'} meeting"
                f" · {round((m['duration_ms'] or 0) / 60000)} min · {len(detail['speakers'])} speakers",
        "summary": (detail["summary"] or {}).get("text") or "",
        "sections": (detail["summary"] or {}).get("sections") or [],
        "actions": [{"text": a["text"], "owner": names.get(a["owner_id"]) or "Unassigned", "due": a["due"] or "",
                     "done": a["status"] == "done", "time": _ts(a["source_ms"])} for a in detail["action_items"]],
        "decisions": [{"text": d["text"], "time": _ts(d["source_ms"])} for d in detail["decisions"]],
        "topics": [{"name": t["name"], "range": f"{_ts(t['start_ms'])}–{_ts(t['end_ms'])}"} for t in detail["topics"]],
        "speakers": [names[s["id"]] for s in detail["speakers"]],
        "transcript": [{"time": _ts(s["start_ms"]), "who": names.get(s["speaker_id"]) or s.get("live_label") or "",
                        "text": s["text"]} for s in detail["segments"]],
    }


def safe_filename(title: str) -> str:
    name = re.sub(r"[^\w\s.-]", "", title, flags=re.UNICODE).strip() or "Meeting"
    return re.sub(r"\s+", " ", name)[:80]


def to_markdown(detail: dict) -> str:
    v = view_model(detail)
    out = [f"# {v['title']}", "", f"_{v['meta']}_", "", "## Summary", "", v["summary"] or "_No summary._", ""]
    for sec in v["sections"]:
        out += [f"## {sec['title']}", "", sec["content"], ""]
    out += ["## Action items", ""]
    out += [f"- [{'x' if a['done'] else ' '}] {a['text']} — **{a['owner']}**" + (f", due {a['due']}" if a["due"] else "")
            + f" ({a['time']})" for a in v["actions"]] or ["_None._"]
    out += ["", "## Decisions", ""]
    out += [f"{i}. {d['text']} ({d['time']})" for i, d in enumerate(v["decisions"], 1)] or ["_None._"]
    out += ["", "## Topics", ""]
    out += [f"- {t['name']} ({t['range']})" for t in v["topics"]] or ["_None._"]
    out += ["", "## Transcript", ""]
    out += [f"**[{s['time']}] {s['who']}:** {s['text']}  " for s in v["transcript"]]
    return "\n".join(out) + "\n"


def to_docx(detail: dict, path: Path) -> None:
    from docx import Document
    from docx.shared import Pt, RGBColor

    v = view_model(detail)
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading(v["title"], level=0)
    meta = doc.add_paragraph(v["meta"])
    meta.runs[0].font.color.rgb = RGBColor(0x5B, 0x60, 0x67)
    doc.add_heading("Summary", level=1)
    for para in (v["summary"] or "No summary.").split("\n\n"):
        doc.add_paragraph(para.strip())
    for sec in v["sections"]:
        doc.add_heading(sec["title"], level=1)
        for line in sec["content"].splitlines():
            if line.startswith("- "):
                doc.add_paragraph(line[2:], style="List Bullet")
            elif line.strip():
                doc.add_paragraph(line)
    doc.add_heading("Action items", level=1)
    if v["actions"]:
        t = doc.add_table(rows=1, cols=5)
        t.style = "Light Grid Accent 1"
        for cell, h in zip(t.rows[0].cells, ["Done", "Action", "Owner", "Due", "Time"]):
            cell.text = h
        for a in v["actions"]:
            row = t.add_row().cells
            for cell, val in zip(row, ["✓" if a["done"] else "", a["text"], a["owner"], a["due"], a["time"]]):
                cell.text = val
    else:
        doc.add_paragraph("None.")
    doc.add_heading("Decisions", level=1)
    for d in v["decisions"] or [{"text": "None.", "time": ""}]:
        doc.add_paragraph(f"{d['text']} {('(' + d['time'] + ')') if d['time'] else ''}".strip(), style="List Number")
    doc.add_heading("Topics", level=1)
    for t in v["topics"] or [{"name": "None.", "range": ""}]:
        doc.add_paragraph(f"{t['name']} {('(' + t['range'] + ')') if t['range'] else ''}".strip(), style="List Bullet")
    doc.add_heading("Transcript", level=1)
    for s in v["transcript"]:
        p = doc.add_paragraph()
        r = p.add_run(f"[{s['time']}] {s['who']}: ")
        r.bold = True
        p.add_run(s["text"])
    doc.save(str(path))


def to_pdf(detail: dict, path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape as e

    v = view_model(detail)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=11, leading=15)
    small = ParagraphStyle("small", parent=body, fontSize=9.5, leading=12, textColor=colors.HexColor("#5B6067"))
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=20, textColor=colors.HexColor("#1A1D21"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=14, textColor=colors.HexColor("#0F766E"), spaceBefore=12)
    story = [Paragraph(e(v["title"]), h1), Paragraph(e(v["meta"]), small), Spacer(1, 10), Paragraph("Summary", h2)]
    story += [Paragraph(e(p.strip()), body) for p in (v["summary"] or "No summary.").split("\n\n")]
    for sec in v["sections"]:
        story.append(Paragraph(e(sec["title"]), h2))
        bullets = [ln[2:] for ln in sec["content"].splitlines() if ln.startswith("- ")]
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(e(b), body)) for b in bullets], bulletType="bullet"))
        else:
            story.append(Paragraph(e(sec["content"]), body))
    story.append(Paragraph("Action items", h2))
    if v["actions"]:
        data = [["", "Action", "Owner", "Due", "Time"]] + [
            ["X" if a["done"] else "", Paragraph(e(a["text"]), body), Paragraph(e(a["owner"]), body), a["due"], a["time"]]
            for a in v["actions"]]
        t = Table(data, colWidths=[0.3 * inch, 3.4 * inch, 1.5 * inch, 0.9 * inch, 0.6 * inch], repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6F4F1")),
                               ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDDFDA")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), 10)]))
        story.append(t)
    else:
        story.append(Paragraph("None.", body))
    story.append(Paragraph("Decisions", h2))
    story.append(ListFlowable([ListItem(Paragraph(e(f"{d['text']} ({d['time']})"), body)) for d in v["decisions"]]
                              or [ListItem(Paragraph("None.", body))], bulletType="1"))
    story.append(Paragraph("Topics", h2))
    story.append(ListFlowable([ListItem(Paragraph(e(f"{t['name']} ({t['range']})"), body)) for t in v["topics"]]
                              or [ListItem(Paragraph("None.", body))], bulletType="bullet"))
    story.append(Paragraph("Transcript", h2))
    for s in v["transcript"]:
        story.append(Paragraph(f"<b>[{e(s['time'])}] {e(s['who'])}:</b> {e(s['text'])}", body))
    SimpleDocTemplate(str(path), pagesize=LETTER, title=v["title"], leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.8 * inch).build(story)


def export(detail: dict, fmt: str, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    base = safe_filename(detail["meeting"]["title"])
    if fmt == "md":
        p = folder / f"{base}.md"
        p.write_text(to_markdown(detail), "utf-8")
    elif fmt == "docx":
        p = folder / f"{base}.docx"
        to_docx(detail, p)
    elif fmt == "pdf":
        p = folder / f"{base}.pdf"
        to_pdf(detail, p)
    else:
        raise ValueError("format must be pdf, docx or md")
    return p
