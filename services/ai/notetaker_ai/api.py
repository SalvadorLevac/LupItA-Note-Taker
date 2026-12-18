"""HTTP + WebSocket API used by the desktop UI. Listens on 127.0.0.1 only and requires a per-launch token."""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import __version__
from .export import export as export_file
from .service import Service


def clean_saved_report(d: dict) -> None:
    """Reports saved before the markup clean-up existed are repaired when shown or exported."""
    from .engines.report import clean_report

    if d.get("summary"):
        fixed = clean_report({"summary": d["summary"]["text"], "sections": d["summary"].get("sections") or []})
        d["summary"]["text"], d["summary"]["sections"] = fixed["summary"], fixed["sections"]
    clean_report({"action_items": d.get("action_items", []), "decisions": d.get("decisions", []),
                  "topics": d.get("topics", [])})

log = logging.getLogger(__name__)

MAX_IMPORT_BYTES = 2 * 1024 ** 3


class StartBody(BaseModel):
    title: str = "Untitled meeting"
    mode: Literal["online", "in_person"] = "online"
    device_id: str | None = None
    capture_system: bool | None = None
    template: str | None = None


class ReprocessBody(BaseModel):
    template: str | None = None


class ModelsBody(BaseModel):
    whisper_models: list[str] | None = None


class TokenBody(BaseModel):
    token: str


class TextImportBody(BaseModel):
    text: str
    title: str | None = None
    template: str | None = None


class PullBody(BaseModel):
    model: str


class PauseBody(BaseModel):
    paused: bool


class BookmarkBody(BaseModel):
    note: str = "Bookmark"


class TestBody(BaseModel):
    device_id: str | None = None


class MeetingPatch(BaseModel):
    title: str | None = None


class SpeakerPatch(BaseModel):
    name: str | None = None
    remember: bool | None = None


class ActionPatch(BaseModel):
    text: str | None = None
    owner_id: str | None = None
    due: str | None = None
    done: bool | None = None


def create_app(service: Service | None = None, token: str | None = None) -> FastAPI:
    svc = service or Service()
    token = token if token is not None else os.environ.get("NOTETAKER_TOKEN", "")
    @asynccontextmanager
    async def lifespan(_app):
        yield
        svc.shutdown()

    app = FastAPI(title="NoteTaker AI service", version=__version__, lifespan=lifespan)
    app.state.service = svc
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def authorized(headers, query) -> bool:
        if not token:
            return True
        given = headers.get("x-notetaker-token") or query.get("token") or ""
        return hmac.compare_digest(given, token)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        if request.method != "OPTIONS" and request.url.path != "/health" \
                and not authorized(request.headers, request.query_params):
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)

    def fail(e: Exception, code: int = 400):
        raise HTTPException(status_code=code, detail=str(e))

    @app.get("/health")
    def health():
        return {"ok": True, "version": __version__}

    # --- settings & devices -------------------------------------------------
    @app.get("/settings")
    def get_settings():
        return svc.settings.all()

    @app.put("/settings")
    def put_settings(patch: dict):
        return svc.settings.update(patch)

    @app.get("/devices")
    def devices():
        try:
            return svc.devices()
        except Exception as e:
            fail(e, 500)

    @app.post("/devices/test")
    def test_start(body: TestBody):
        try:
            svc.start_test(body.device_id)
        except Exception as e:
            fail(e)
        return {"ok": True}

    @app.delete("/devices/test")
    def test_stop():
        svc.stop_test()
        return {"ok": True}

    # --- recording ------------------------------------------------------------
    @app.get("/recording")
    def rec_status():
        return svc.status()

    @app.post("/ai/pause")
    def ai_pause(body: PauseBody):
        return svc.pause_ai(body.paused)

    @app.post("/recording")
    def rec_start(body: StartBody):
        try:
            return svc.start_recording(body.title, body.mode, body.device_id, body.capture_system, body.template)
        except Exception as e:
            fail(e, 409 if "already" in str(e) else 400)

    @app.post("/recording/pause")
    def rec_pause(body: PauseBody):
        try:
            return svc.pause(body.paused)
        except RuntimeError as e:
            fail(e, 409)

    @app.post("/recording/microphone")
    def rec_mic(body: TestBody):
        try:
            return svc.switch_mic(body.device_id)
        except RuntimeError as e:
            fail(e, 409)
        except Exception as e:
            fail(e)

    @app.post("/recording/bookmarks")
    def rec_bookmark(body: BookmarkBody):
        try:
            return svc.bookmark(body.note)
        except RuntimeError as e:
            fail(e, 409)

    @app.post("/recording/stop")
    def rec_stop():
        try:
            return svc.stop_recording()
        except RuntimeError as e:
            fail(e, 409)

    # --- meetings ---------------------------------------------------------------
    @app.get("/meetings")
    def meetings(q: str = "", filter: str = "all", people: str = "", match: Literal["any", "all"] = "any"):
        rows = svc.db.list_meetings(q, filter, people.split(",") if people else None, match)
        for r in rows:
            r["progress"] = svc.progress.get(r["id"])
        return rows

    def detail_or_404(mid: str) -> dict:
        d = svc.db.meeting_detail(mid)
        if not d:
            raise HTTPException(404, "meeting not found")
        clean_saved_report(d)
        d["progress"] = svc.progress.get(mid)
        d["has_audio"] = svc.playback_path(mid) is not None
        return d

    @app.get("/meetings/{mid}")
    def meeting(mid: str):
        return detail_or_404(mid)

    @app.patch("/meetings/{mid}")
    def patch_meeting(mid: str, body: MeetingPatch):
        detail_or_404(mid)
        if body.title is not None:
            svc.db.update_meeting(mid, title=body.title.strip() or "Untitled meeting")
        return detail_or_404(mid)

    @app.delete("/meetings/{mid}")
    def delete_meeting(mid: str):
        try:
            svc.delete_meeting(mid)
        except RuntimeError as e:
            fail(e, 409)
        return {"ok": True}

    @app.post("/meetings/{mid}/reprocess")
    def reprocess(mid: str, body: ReprocessBody | None = None):
        detail_or_404(mid)
        try:
            svc.reprocess(mid, body.template if body else None)
        except ValueError as e:
            fail(e)
        return {"ok": True}

    # --- first-run setup -----------------------------------------------------------
    from . import setup as setup_mod

    downloads = setup_mod.Downloads()
    pull = setup_mod.OllamaPull()

    @app.get("/setup/system")
    def setup_system():
        return setup_mod.system_info()

    @app.post("/meetings/import-text")
    def import_text(body: TextImportBody):
        try:
            return svc.import_text(body.text, body.title, body.template)
        except ValueError as e:
            fail(e)

    @app.post("/meetings/preview-text")
    def preview_text(body: TextImportBody):
        """What the pasted text will become, before a meeting is created."""
        from .transcript_text import parse_transcript, to_segments
        try:
            p = parse_transcript(body.text)
        except ValueError as e:
            fail(e)
        segs, speakers = to_segments(p)
        return {"format": p.format, "speakers": speakers, "turns": len(segs), "estimated_times": p.estimated_times,
                "first": segs[:3], "start_ms": segs[0]["start_ms"], "end_ms": segs[-1]["end_ms"]}

    @app.post("/setup/models")
    def setup_models(body: ModelsBody):
        refine = getattr(svc.engines, "refine_model", lambda: svc.settings.get("local", "refine_model"))()
        models = body.whisper_models or [svc.settings.get("local", "live_model"), refine]
        return downloads.start(models, svc.settings.secret("huggingface_token"))

    @app.get("/setup/models")
    def setup_models_status():
        return downloads.status()

    @app.post("/setup/hf-token")
    def setup_hf_token(body: TokenBody):
        token = body.token.strip()
        if not token:
            fail(ValueError("Paste a token first."))
        result = setup_mod.check_hf_token(token)
        if result["ok"]:
            svc.settings.set_secret("huggingface_token", token)
        return result

    @app.get("/ollama/status")
    def ollama_status():
        return setup_mod.ollama_status(svc.settings.get("local", "ollama_url"))

    @app.post("/ollama/pull")
    def ollama_pull(body: PullBody):
        return pull.start(svc.settings.get("local", "ollama_url"), body.model)

    @app.get("/ollama/pull")
    def ollama_pull_status():
        return pull.state

    @app.get("/ollama/models")
    def list_ollama_models():
        from .engines.base import EngineError
        from .engines.report import ollama_models

        try:
            return {"models": ollama_models(svc.settings.get("local", "ollama_url")),
                    "current": svc.settings.get("local", "ollama_model")}
        except EngineError as e:
            fail(e, 503)

    @app.get("/templates")
    def templates():
        return {"templates": svc.templates(), "custom_folder": str(svc.templates_dir)}

    @app.post("/meetings/import")
    async def import_audio(request: Request, filename: str, title: str | None = None, template: str | None = None,
                           mode: Literal["online", "in_person"] = "in_person"):
        """Body = the raw file bytes (streamed to disk, so large files are fine)."""
        fd, tmp = tempfile.mkstemp(prefix="notetaker-import-", suffix=Path(filename).suffix)
        size = 0
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_IMPORT_BYTES:
                    f.close()
                    Path(tmp).unlink(missing_ok=True)
                    fail(ValueError("The file is larger than 2 GB."), 413)
                f.write(chunk)
        try:
            return await asyncio.to_thread(svc.import_audio, Path(tmp), filename, title, template, mode)
        except ValueError as e:
            fail(e)

    @app.get("/meetings/{mid}/audio")
    def audio(mid: str):
        p = svc.playback_path(mid)
        if not p:
            raise HTTPException(404, "no audio")
        return FileResponse(p, media_type="audio/ogg" if p.suffix == ".opus" else "audio/wav")

    @app.get("/meetings/{mid}/export")
    def export(mid: str, format: Literal["pdf", "docx", "md"] = Query("pdf")):
        d = detail_or_404(mid)
        out = export_file(d, format, Path(tempfile.mkdtemp(prefix="notetaker-export-")))
        media = {"pdf": "application/pdf", "md": "text/markdown",
                 "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}[format]
        return FileResponse(out, media_type=media, filename=out.name)

    # --- speakers, voices, action items ------------------------------------------
    @app.patch("/speakers/{sid}")
    def patch_speaker(sid: str, body: SpeakerPatch):
        try:
            return svc.rename_speaker(sid, body.name, body.remember)
        except KeyError as e:
            fail(e, 404)

    @app.get("/voices")
    def voices():
        return svc.db.voice_people()

    @app.delete("/voices/{person_id}")
    def delete_voice(person_id: str):
        svc.db.delete_profile(person_id)
        return {"ok": True}

    @app.patch("/action-items/{aid}")
    def patch_action(aid: str, body: ActionPatch):
        fields = {}
        if body.text is not None:
            fields["text"] = body.text
        if body.due is not None:
            fields["due"] = body.due or None
        if body.done is not None:
            fields["status"] = "done" if body.done else "open"
        if "owner_id" in body.model_fields_set:
            fields["owner_id"] = body.owner_id or None
        row = svc.db.update_action(aid, **fields)
        if not row:
            raise HTTPException(404, "action item not found")
        return row

    # --- live events --------------------------------------------------------------
    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        if not authorized(socket.headers, socket.query_params):
            await socket.close(code=4401)
            return
        await socket.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=500)

        def push(event: dict) -> None:
            loop.call_soon_threadsafe(lambda: q.full() or q.put_nowait(event))

        unsubscribe = svc.subscribe(push)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    event = {"type": "status", **svc.status()}
                await socket.send_json(event)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            unsubscribe()

    return app
