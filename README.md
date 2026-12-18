# NoteTaker — AI note taker for online and in-person meetings (MVP)

NoteTaker is a Windows desktop app. It records a meeting, shows a rough live transcript, and then builds a refined transcript with speaker names and timestamps. It also writes a report with **Summary, Action items (with suggested owners), Decisions and Topics**. You can listen back with a mini player, rename voices (which are recognized in later meetings), and export to PDF, Word or Markdown.

This is the single-user MVP. Team sharing and integrations come next; the data model is already prepared for them.

**Quick start:** download the installer from **Releases** and follow [Install on Windows](#install-on-windows).

### System requirements

- Windows 10 or 11, 64-bit.
- 8 GB RAM minimum; 16 GB recommended for local reports with Ollama.
- About 6 GB of free disk space for the AI engine and models, plus about 5–9 GB for a local report model.
- Optional: an NVIDIA graphics card with a recent driver (CUDA 12.6 or newer) makes transcription and speaker recognition several times faster.

### Repository layout

```
apps/desktop/        Tauri 2 shell (Rust): installs and starts the AI engine; React/TypeScript UI
services/ai/         Python AI service: audio capture, AI engines, pipeline, exports, local API, setup endpoints
scripts/             prepare-bundle.ps1 (uv, service package, dependency locks) and build-windows.ps1
.github/workflows/   Windows build and test: tests, engine install smoke test, installer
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

You choose each AI engine in **Settings → AI engines**, and each one can be set to Local or Cloud. For the cloud report, the provider can be Claude, OpenAI, Groq, OpenRouter or any OpenAI-compatible endpoint (LM Studio, vLLM and others).

### More features

- **Summary templates.** Pick a template when you start a meeting, import a file, or re-run the AI. Each one adds sections to the report:
  - *Daily standup*: Yesterday, Today, Blockers.
  - *Project sync*: milestones, risks and more.
  - *Sprint retrospective*: what to start, stop and continue.
  - *Client call*: goals, deliverables, terms and concerns.
  - *EOS Level 10 Meeting*: the full L10 agenda.

  To add your own, put JSON files in `%LOCALAPPDATA%\NoteTaker\templates\` (see `services/ai/notetaker_ai/templates/` for the format).
- **Import audio.** In the Library, **Import audio…** turns an existing recording (mp3, m4a, wav, mp4, …) into a meeting with transcript, speakers and report. Formats other than WAV need ffmpeg.
- **Paste a transcript.** In the Library, **Paste transcript…** turns meeting text into a meeting with the same report (summary, action items with suggested owners, decisions, topics) without any audio. You can also open a .txt, .vtt or .srt file. A preview shows the speakers, turns and times it found before anything is created. Supported formats:
  - Teams, Otter and Fellow copies: a "Name  1:33:39" line, then the words;
  - WebVTT and SRT captions;
  - "[01:02] Name: text" and "Name (01:02): text" lines;
  - plain "Name: text" lines (times are estimated from the length);
  - plain text (one speaker).

  The original times are kept, and clicking a time jumps to that line of the transcript. The names become people, so the speaker filter finds these meetings, and **Re-run AI** works with any template. The pasted text is saved untouched in the meeting's folder.
- **Change microphone mid-meeting.** Pick another mic during a recording and it keeps going. If a USB or Bluetooth mic is unplugged, NoteTaker switches to the Windows default mic within about 3 s and tells you.
- **Cleaner audio.** Quiet microphones are brought to a steady speech level before transcription. A soft limiter handles loud peaks instead of turning the whole recording down. Whisper's voice detection uses tuned settings so silence is not turned into made-up text.
- **Listen to unknown voices.** Each unnamed speaker gets three "Listen (5 s)" buttons, taken from their clearest moments, so you can hear who it is before typing a name.
- **Pause / Resume AI.** The button under "AI engines" in the side menu pauses transcription and report writing to free up your computer, and resumes where it stopped. Recording keeps capturing audio while the AI is paused.
- **Meeting language.** Under Settings → AI engines: English (default), Spanish, French or Detect automatically. The report is written in the meeting's language. Languages other than English use the multilingual Whisper model.
- **Filter by speakers.** In the Library, pick one or more people. "Any of them" shows meetings with at least one of them; "All of them" shows meetings where they all spoke.
- **EOS Level 10 Meeting template.** Covers Segue, Scorecard, Rock review, Headlines, To-do review, IDS, Cascading messages and Meeting rating. New to-dos appear as action items, and IDS solutions as decisions.
- **Richer reports.** Reports were tuned after comparing with Fellow on a real meeting:
  - each topic has timestamped detail points with names, numbers and status;
  - key facts are in bold;
  - decisions are marked decided or pending;
  - action items are limited to real commitments;
  - unclear words are flagged "(?)".
- **Custom vocabulary and accuracy.** Under Settings → AI engines:
  - list your names and jargon (SKU, ISO 9001, EOS…) so the transcript and the report spell them right;
  - choose Fast, Balanced, Accurate (`large-v3-turbo`) or Maximum (`large-v3`); the last two are best on an NVIDIA GPU.

  Sentences split across speakers ("Speaker 4: we") are re-joined automatically.
- **Sturdier reports.** Reasoning blocks from local "thinking" models are removed, text inside the transcript is never followed as an instruction, a failed request is retried once, and long meetings are split with a little overlap for context.

## Install on Windows

1. Download `NoteTaker_x.y.z_x64-setup.exe` from the repository's **Releases** page (or, for a test build, from the **Artifacts** of a "Windows build and test" run under **Actions**).
2. Run it. The installer is small (about 20 MB) and installs for your user only, without admin rights.
3. On first launch, NoteTaker installs its AI engine into `%LOCALAPPDATA%\NoteTaker\runtime`:
   - about 4 GB with an NVIDIA graphics card (driver for CUDA 12.6 or newer);
   - about 1 GB on the processor.
   This happens once. After an app update, only a quick refresh runs.
4. A short setup follows. Every step can be skipped and redone later with **Settings → Run setup again**:
   - **This PC:** memory and graphics card are checked, and a transcription accuracy level is recommended.
   - **Speaker recognition (optional):** a free Hugging Face token. Accept the terms of `pyannote/speaker-diarization-community-1`, create a Read token and paste it in. The token is checked before it is saved.
   - **Speech models:** these download with a progress bar, and you can continue while they download.
   - **Report AI:** choose one:
     - Ollama on your PC. NoteTaker installs it with winget, starts it and downloads `qwen3:4b`, `qwen3:8b` or `qwen3:14b` to match your memory.
     - An API key for a cloud model.

Keys and tokens are stored in Windows Credential Manager. The installer is not code-signed yet, so Windows SmartScreen may show "Windows protected your PC". In that case choose **More info → Run anyway**.

## Run it on Windows (development)

Prerequisites: Python 3.11, Node 20+, Rust (stable, MSVC), and the Microsoft C++ Build Tools. Two optional extras:

- [Ollama](https://ollama.com) for local reports. After installing it, run `ollama pull qwen3:8b`.
- ffmpeg on your PATH, so recordings are compressed to Opus (otherwise WAV is kept).

```powershell
# 1) AI service
cd services\ai
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -e ".[windows,local-ai,test]"
$env:NOTETAKER_TOKEN="dev"; .\.venv\Scripts\python -m notetaker_ai --port 8765

# 2) Desktop app (second terminal)
cd apps\desktop
npm.cmd install
$env:NOTETAKER_DEV_URL="http://127.0.0.1:8765"; $env:NOTETAKER_DEV_TOKEN="dev"; npx tauri dev
# or only the UI in a browser: $env:VITE_API_TOKEN="dev"; npm.cmd run dev  → http://localhost:1420
```

Use `npm.cmd` rather than `npm` if PowerShell's execution policy blocks `npm.ps1`. The setup screens appear on first start in development too. Press **Skip setup** if you have already set things up.

## Build the installer

GitHub Actions builds it on every push (`.github/workflows/windows.yml`). Before building, it:

- installs the AI engine on a clean Windows machine exactly as the app does;
- starts the service;
- runs the tests.

To publish a release, push a tag such as `v0.2.0`. To build it yourself, install [uv](https://docs.astral.sh/uv/) and run:

```powershell
.\scripts\build-windows.ps1
```

The installer ends up in `apps\desktop\src-tauri\target\release\bundle\nsis\`. Sign it (Azure Artifact Signing or an OV certificate) before giving it to others, so Windows SmartScreen does not warn.

## Try the UI without a mic or AI models

```bash
cd services/ai && python tests/demo_server.py        # fake audio + fake AI on :8765
cd apps/desktop && npm run dev                        # open http://localhost:1420
```

## Tests

```bash
cd services/ai && pip install -e ".[test]" && pytest
```

The 82 tests run on Linux and on Windows (in GitHub Actions). They never touch your real Windows Credential Manager. They cover:

- the full meeting flow: record, refine, speakers, report and voice memory across two meetings;
- aligning a silent loopback track;
- search and filters, exports, the WebSocket live transcript and API auth;
- report failure handling, report JSON parsing and owner mapping;
- templates (including custom ones), report providers, reasoning removal and retries;
- switching and unplugging microphones, importing WAV and MP3 files, loudness, and upgrading an older database;
- voice samples, pausing and resuming AI (including mid-processing), meeting languages, the speaker filter and the EOS template;
- falling back to the CPU when GPU libraries are missing, and processing without a Hugging Face token;
- pasted transcripts: Teams/Otter, WebVTT, SRT, timed lines, "Name: text", plain text, clock times and the full paste-to-report flow;
- first-run setup: hardware recommendations, model downloads and their errors, the Hugging Face token check, and Ollama status and model download.

## Where data lives

`%LOCALAPPDATA%\NoteTaker\` holds the following:

- `notetaker.db`: meetings, transcripts, people and voice profiles.
- `meetings\<id>\`: audio tracks and the playback copy.
- `settings.json` and `service.log`.
- `runtime\`: Python and the AI libraries (`runtime.json` records the installed version). Delete this folder to force a clean reinstall of the engine.

The service listens on `127.0.0.1` only and requires a random token that the app generates at each launch.

## Credits

Several of these features are adapted from [Meetily](https://github.com/Zackriya-Solutions/meetily) (MIT License, © 2024 Zackriya Solutions):

- the summary template format and sections;
- the provider list;
- the reasoning-removal and prompt rules;
- the voice-detection settings;
- the microphone loudness and limiting approach;
- the device-disconnect fallback and audio import.

They were re-implemented in Python for this project. Meetily's license notice is in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

## Known limits of this MVP

- The live preview always runs locally.
- "Noise suppression" is a high-pass filter for rumble and hum; a neural denoiser (e.g. RNNoise) is a planned upgrade.
- Speaker labels in the live preview are "You/Others/Live"; real names appear after Stop.
- Exports open in your default browser, which downloads the file.
- Meeting languages: English, Spanish and French (or automatic detection). The app's own screens are in English.
- The installer is not code-signed yet.
- The repository has no license file yet, so by default all rights are reserved by the owner.
