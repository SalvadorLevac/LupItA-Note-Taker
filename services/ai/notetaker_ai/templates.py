"""Summary templates: extra report sections for a type of meeting (standup, project sync, ...).

Built-in templates ship in notetaker_ai/templates/. Users can add their own JSON files to
%LOCALAPPDATA%\\NoteTaker\\templates\\ (a file with the same name overrides a built-in one).
Format, adapted from Meetily (MIT, Zackriya Solutions):

    {"name": "...", "description": "...",
     "sections": [{"title": "...", "instruction": "...", "format": "list|paragraph|string"}]}

Summary, Action items, Decisions and Topics are always produced; sections are added on top.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import data_dir

log = logging.getLogger(__name__)

BUILTIN_DIR = Path(__file__).parent / "templates"
DEFAULT_TEMPLATE = "standard_meeting"
FORMATS = ("list", "paragraph", "string")


def _validate(raw: dict, tid: str) -> dict:
    if not isinstance(raw, dict) or not str(raw.get("name", "")).strip():
        raise ValueError(f"template {tid}: 'name' is required")
    sections = []
    for s in raw.get("sections") or []:
        title = str(s.get("title", "")).strip()
        if not title:
            raise ValueError(f"template {tid}: every section needs a 'title'")
        fmt = s.get("format", "paragraph")
        sections.append({"title": title, "instruction": str(s.get("instruction", "")).strip(),
                         "format": fmt if fmt in FORMATS else "paragraph"})
    return {"id": tid, "name": str(raw["name"]).strip(), "description": str(raw.get("description", "")).strip(),
            "sections": sections}


def custom_dir() -> Path:
    p = data_dir() / "templates"
    p.mkdir(exist_ok=True)
    return p


def list_templates(extra_dir: Path | None = None) -> list[dict]:
    found: dict[str, dict] = {}
    for folder, custom in ((BUILTIN_DIR, False), (extra_dir or custom_dir(), True)):
        for f in sorted(folder.glob("*.json")):
            try:
                t = _validate(json.loads(f.read_text("utf-8")), f.stem)
            except (ValueError, OSError) as e:
                log.warning("skipping template %s: %s", f, e)
                continue
            t["custom"] = custom
            found[f.stem] = t
    ordered = [found.pop(DEFAULT_TEMPLATE)] if DEFAULT_TEMPLATE in found else []
    return ordered + sorted(found.values(), key=lambda t: t["name"].lower())


def get_template(tid: str | None, extra_dir: Path | None = None) -> dict | None:
    tid = tid or DEFAULT_TEMPLATE
    for t in list_templates(extra_dir):
        if t["id"] == tid:
            return t
    return None
