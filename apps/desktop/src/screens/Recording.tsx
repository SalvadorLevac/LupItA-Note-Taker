import { useEffect, useRef, useState } from "react";
import { api, fmt, type Device, type MeetingType, type RecordingStatus, type Settings } from "../api";
import type { Route } from "../App";
import { useLive } from "../live";
import TemplatePicker from "../components/TemplatePicker";

interface Line { id: string; start_ms: number; text: string; label: string }

const mergeLines = (a: Line[], b: Line[]) => {
  const byId = new Map(a.map((l) => [l.id, l]));
  b.forEach((l) => byId.set(l.id, l));
  return [...byId.values()].sort((x, y) => x.start_ms - y.start_ms);
};

const LABEL_COLORS: Record<string, string> = { You: "#0F766E", Others: "#B45309", Live: "#6D28D9" };

export default function Recording({ go, status, settings }: { go: (r: Route) => void; status: RecordingStatus; settings: Settings }) {
  const [mode, setMode] = useState<MeetingType>(settings.audio.default_meeting_type);
  const [title, setTitle] = useState("");
  const [devices, setDevices] = useState<Device[]>([]);
  const [loopback, setLoopback] = useState(false);
  const [mic, setMic] = useState<string>("");
  const [captureSystem, setCaptureSystem] = useState(settings.audio.capture_system_audio);
  const [template, setTemplate] = useState(settings.report?.default_template ?? "standard_meeting");
  const [lines, setLines] = useState<Line[]>([]);
  const [notes, setNotes] = useState<{ at_ms: number; note: string }[]>([]);
  const [draft, setDraft] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const known = useRef<Set<string> | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const defaultMicFor = (m: MeetingType) => (m === "online" ? settings.audio.online_mic : settings.audio.in_person_mic) ?? "";

  // device list; poll so a webcam or USB mic plugged in now shows up (and is picked if the setting is on)
  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const d = await api.devices();
        if (!alive) return;
        setDevices(d.devices);
        setLoopback(d.system_audio_supported);
        const ids = new Set(d.devices.map((x) => x.id));
        if (known.current && settings.audio.auto_switch_new_mic && !status.recording) {
          const fresh = d.devices.find((x) => !known.current!.has(x.id));
          if (fresh) {
            setMic(fresh.id);
            setMsg(`New microphone detected: ${fresh.name}. Switched to it.`);
          }
        }
        known.current = ids;
      } catch (e) {
        setMsg((e as Error).message);
      }
    };
    load();
    const t = setInterval(load, 3000);
    return () => { alive = false; clearInterval(t); };
  }, [settings.audio.auto_switch_new_mic, status.recording]);

  useEffect(() => { setMic(defaultMicFor(mode)); }, [mode]); // eslint-disable-line react-hooks/exhaustive-deps

  // when (re)opening during a recording, load what was already transcribed
  useEffect(() => {
    if (status.recording && status.meeting_id && lines.length === 0) {
      api.meeting(status.meeting_id).then((d) => {
        setLines((ls) => mergeLines(ls, d.segments.map((s) => ({ id: s.id, start_ms: s.start_ms, text: s.text, label: s.live_label ?? "" }))));
        setNotes(d.bookmarks);
      }).catch(() => {});
    }
  }, [status.recording, status.meeting_id]); // eslint-disable-line react-hooks/exhaustive-deps

  useLive((e) => {
    if (e.type === "live_segment" && e.meeting_id === status.meeting_id) {
      setLines((ls) => mergeLines(ls, [{ id: e.id, start_ms: e.start_ms, text: e.text, label: e.live_label }]));
    }
  }, [status.meeting_id]);

  useEffect(() => { bottom.current?.scrollIntoView({ block: "nearest" }); }, [lines.length]);

  const start = async () => {
    setBusy(true);
    setMsg(null);
    try {
      setLines([]);
      setNotes([]);
      const name = title.trim() || `${mode === "online" ? "Online" : "In-person"} meeting ${new Date().toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}`;
      await api.start({ title: name, mode, device_id: mic || null, capture_system: mode === "online" && captureSystem, template });
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const stop = async () => {
    setBusy(true);
    try {
      const m = await api.stop();
      go({ name: "report", id: m.id });
    } catch (e) {
      setMsg((e as Error).message);
      setBusy(false);
    }
  };

  const addNote = async (text: string) => {
    try {
      const b = await api.bookmark(text);
      setNotes((n) => [...n, b]);
      setDraft("");
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const rec = status.recording;
  const recMode = rec ? status.mode! : mode;

  return (
    <>
      <div className="row between">
        <div className="col">
          <label className="small muted" htmlFor="title">Meeting title</label>
          <input id="title" type="text" value={rec ? status.title : title} disabled={rec} onChange={(e) => setTitle(e.target.value)}
            placeholder="e.g. Q1 roadmap sync" style={{ minWidth: 340, fontSize: 20, fontWeight: 700, minHeight: 44 }} />
          <div className="row" style={{ marginTop: 6, alignItems: "flex-end" }}>
            <div className="seg" role="group" aria-label="Meeting type">
              {(["online", "in_person"] as const).map((m) => (
                <button key={m} aria-pressed={recMode === m} className={recMode === m ? "on" : ""} disabled={rec} onClick={() => setMode(m)}>
                  {m === "online" ? "Online meeting" : "In-person meeting"}
                </button>
              ))}
            </div>
            {!rec && <TemplatePicker value={template} onChange={setTemplate} />}
          </div>
        </div>
        <div className="row">
          {rec ? (
            <>
              <button className="btn" disabled={busy} onClick={() => api.pause(!status.paused)}>{status.paused ? "Resume" : "Pause"}</button>
              <button className="btn danger" disabled={busy} onClick={stop}>■ Stop &amp; build report</button>
            </>
          ) : (
            <button className="btn danger" disabled={busy} onClick={start} style={{ minHeight: 44 }}>● Start recording</button>
          )}
        </div>
      </div>

      {msg && <div className="banner warn">{msg}</div>}
      {status.warnings?.map((w) => <div key={w} className="banner warn">{w}</div>)}

      <section className="status-band" aria-label="Recording status">
        <div className="col">
          <span className="small" style={{ color: "#b9bcc0" }}>
            {!rec ? "Ready" : status.paused ? "Paused" : recMode === "online" ? "Recording · online meeting" : "Recording · in-person meeting · room mic"}
          </span>
          <span className="timer">{fmt(status.elapsed_ms ?? 0)}</span>
        </div>
        <div className="meter" aria-hidden="true">
          {Object.entries(status.levels ?? { mic: 0 }).map(([k, v]) => (
            <div key={k} className="col" style={{ gap: 3 }}>
              <span className="small" style={{ color: "#b9bcc0" }}>{k === "system" ? "System audio" : k === "room" ? "Room mic" : "Microphone"}</span>
              <div className="meter-bar"><div style={{ width: `${Math.round(v * 100)}%` }} /></div>
            </div>
          ))}
          {!rec && <span className="small" style={{ color: "#b9bcc0" }}>Levels appear once recording starts.</span>}
        </div>
        <div className="col" style={{ flex: "0 1 340px" }}>
          <label htmlFor="mic" className="small" style={{ color: "#b9bcc0" }}>Microphone</label>
          <select id="mic" value={rec ? status.device_id ?? "" : mic} disabled={busy}
            onChange={async (e) => {
              const id = e.target.value;
              setMic(id);
              if (rec) {
                try {
                  await api.switchMic(id || null);
                  setMsg(`Switched to ${devices.find((d) => d.id === id)?.name ?? "the default microphone"}; recording continues.`);
                } catch (err) {
                  setMsg((err as Error).message);
                }
              }
            }}>
            <option value="">System default</option>
            {devices.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.kind})</option>)}
          </select>
          {recMode === "online" ? (
            loopback ? (
              <label className="row small" style={{ gap: 8 }}>
                <input type="checkbox" checked={captureSystem} disabled={rec} onChange={(e) => setCaptureSystem(e.target.checked)} />
                Also capture system audio (Teams, Zoom, Meet…)
              </label>
            ) : <span className="small" style={{ color: "#b9bcc0" }}>System-audio capture needs Windows.</span>
          ) : (
            <span className="small" style={{ color: "#b9bcc0", lineHeight: 1.5 }}>Room mode: place the mic in the middle of the group for the best speaker separation.</span>
          )}
        </div>
      </section>

      <div className="grid2">
        <section className="card wide col" aria-label="Live transcript" style={{ gap: 4 }}>
          <div className="row between">
            <h2>Live transcript</h2>
            <span className="small muted">{rec && !status.live_transcription ? "Live preview off (local Whisper not installed); the full transcript is made after Stop" : "Rough live pass · refined with speaker names when you stop"}</span>
          </div>
          {lines.map((l) => (
            <div key={l.id} className="line" style={{ borderBottom: "1px solid #f0f0ec", borderRadius: 0 }}>
              <span className="small muted" style={{ flex: "0 0 48px", fontVariantNumeric: "tabular-nums", paddingTop: 2 }}>{fmt(l.start_ms)}</span>
              <div className="col" style={{ gap: 2 }}>
                <span className="who" style={{ color: LABEL_COLORS[l.label] ?? "#3A3F45" }}>{l.label}</span>
                <span className="txt">{l.text}</span>
              </div>
            </div>
          ))}
          {rec && <div className="small muted" style={{ paddingTop: 8 }}>{status.paused ? "Paused" : "Listening…"}</div>}
          <div ref={bottom} />
        </section>

        <section className="card narrow col" aria-label="Your notes" style={{ gap: 12 }}>
          <h2>Your notes</h2>
          <button className="btn" disabled={!rec} onClick={() => addNote("Bookmarked moment")} style={{ borderStyle: "dashed", borderColor: "#0F766E", color: "#0B5A54" }}>
            Bookmark this moment
          </button>
          <label htmlFor="note" className="small muted">Quick note (saved at this timestamp)</label>
          <div className="row" style={{ flexWrap: "nowrap" }}>
            <input id="note" type="text" value={draft} disabled={!rec} onChange={(e) => setDraft(e.target.value)} placeholder="e.g. Follow up on budget"
              onKeyDown={(e) => e.key === "Enter" && draft.trim() && addNote(draft.trim())} style={{ flex: 1 }} />
            <button className="btn primary" disabled={!rec || !draft.trim()} onClick={() => addNote(draft.trim())}>Add</button>
          </div>
          {notes.map((n, i) => (
            <div key={i} className="row" style={{ gap: 10 }}>
              <span className="small" style={{ color: "#0F766E", fontVariantNumeric: "tabular-nums" }}>{fmt(n.at_ms)}</span>
              <span>{n.note}</span>
            </div>
          ))}
        </section>
      </div>
    </>
  );
}
