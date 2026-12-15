# NoteTaker — AI note taker for online and in-person meetings (MVP)

NoteTaker is a Windows desktop app. It records a meeting, shows a rough live transcript, and then builds a refined transcript with speaker names and timestamps. It also writes a report with **Summary, Action items (with suggested owners), Decisions and Topics**. You can listen back with a mini player, rename voices (which are recognized in later meetings), and export to PDF, Word or Markdown.

This is the single-user MVP (milestones 1–5 of the design doc). Team sharing and integrations come next; the data model is already prepared for them.

```
apps/desktop/        Tauri 2 shell (Rust) + React/TypeScript UI
services/ai/         Python AI service: audio capture, AI engines, pipeline, exports, local API
scripts/             Windows build script
```

## How it works

1. **Recording.** The app records **Online** meetings (your mic plus system audio from Teams/Zoom/Meet via WASAPI loopback) and **In-person** meetings (one room mic such as a USB speakerphone or webcam mic). Each track is saved to disk every 0.5 s, so a crash loses almost nothing. Unfinished recordings are recovered on the next start.
2. **Live transcript.** A rough transcript is made while you talk, with local faster-whisper (`base.en`). Online meetings label lines "You" (mic) and "Others" (system audio).
3. **After you press Stop**, the full recording is processed in five steps:
   1. The audio is transcribed again with word timestamps, using the local Whisper model `small.en` or cloud Deepgram.
   2. Speakers are separated with local pyannote or cloud Deepgram.
   3. Each voice is compared with saved voice profiles, and names are filled in automatically.
   4. An LLM writes the report: a local model through Ollama, or Claude in the cloud.
   5. Everything is saved in SQLite with full-text search.
4. **Edit the results.** You can name speakers (tick "Remember voice" to save their voice profile), change action-item owners, mark items done, and export.

You choose each AI engine in **Settings → AI engines**, and each one can be set to Local or Cloud.

## Run it on Windows (development)

Prerequisites: Python 3.11, Node 20+, Rust (stable, MSVC), and the Microsoft C++ Build Tools. Two optional extras:

- [Ollama](https://ollama.com) for local reports. After installing it, run `ollama pull llama3.1:8b`.
- ffmpeg on your PATH, so recordings are compressed to Opus (otherwise WAV is kept).

```powershell
# 1) AI service
cd services\ai
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -e ".[windows,local-ai,test]"
$env:NOTETAKER_TOKEN="dev"; .\.venv\Scripts\python -m notetaker_ai --port 8765

# 2) Desktop app (second terminal)
cd apps\desktop
npm install
$env:NOTETAKER_DEV_URL="http://127.0.0.1:8765"; $env:NOTETAKER_DEV_TOKEN="dev"; npx tauri dev
```

### First-time setup in the app

- **Local speaker recognition** needs a free Hugging Face token.
  1. Accept the terms for `pyannote/speaker-diarization-community-1` on huggingface.co.
  2. Paste your token in Settings → API keys.
- **Cloud transcription:** add a Deepgram API key. **Cloud report:** add an Anthropic API key.
- Keys are stored in Windows Credential Manager.
- Models download once on first use (about 0.5–3 GB, depending on the Whisper size).
- On a PC with an NVIDIA GPU, set `"refine_model": "large-v3"` in `%LOCALAPPDATA%\NoteTaker\settings.json` for the best accuracy.

## Build the installer

```powershell
.\scripts\build-windows.ps1            # full local-AI build (large: includes PyTorch)
.\scripts\build-windows.ps1 -CloudOnly # small build, uses cloud engines
```

The installer (`.exe` / `.msi`) ends up in `apps\desktop\src-tauri\target\release\bundle\`. Sign it (Azure Artifact Signing or an OV certificate) before giving it to others, so Windows SmartScreen does not warn.

## Try the UI without a mic or AI models

```bash
cd services/ai && python tests/demo_server.py        # fake audio + fake AI on :8765
cd apps/desktop && npm run dev                        # open http://localhost:1420
```

## Tests

```bash
cd services/ai && pip install -e ".[test]" && pytest
```

The 16 tests cover:

- the full meeting flow: record, refine, speakers, report and voice memory across two meetings;
- aligning a silent loopback track;
- search and filters, exports, the WebSocket live transcript and API auth;
- report failure handling, report JSON parsing and owner mapping.

## Where data lives

`%LOCALAPPDATA%\NoteTaker\` holds the following:

- `notetaker.db`: meetings, transcripts, people and voice profiles.
- `meetings\<id>\`: audio tracks and the playback copy.
- `settings.json` and `service.log`.

The service listens on `127.0.0.1` only and requires a random token that the app generates at each launch.

## Known limits of this MVP

- The live preview always runs locally, and the microphone can't be changed during a recording (stop first).
- "Noise suppression" is a high-pass filter for rumble and hum; a neural denoiser (e.g. RNNoise) is a planned upgrade.
- Speaker labels in the live preview are "You/Others/Live"; real names appear after Stop.
- Exports open in your default browser, which downloads the file.
- English only.
